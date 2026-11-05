from copy import deepcopy

import torch
import torch.nn as nn
from torch.nn import init
from torch.utils.checkpoint import checkpoint
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.roi_heads import RoIHeads
from torchvision.models.detection.rpn import AnchorGenerator, RegionProposalNetwork, RPNHead
from torchvision.models.detection.transform import GeneralizedRCNNTransform
from torchvision.ops import MultiScaleRoIAlign
from torchvision.ops import boxes as box_ops

from losses.oim import OIMLoss
from losses.det import detection_losses
from configs import config
from models.modules import (
    MultiPartSpliter,
    build_norm_layer_1d,
)
from models.backbones import build_backbone, build_roi_head


class GLCNet(nn.Module):
    def __init__(self):
        super(GLCNet, self).__init__()
        print('Using backbone:', config.bb)
        assert config.bb in config.bb_out_channels_collection, f'Unsupported backbone: {config.bb}'
        backbone, box_head = build_backbone(config.bb, pretrained=True)

        anchor_generator = AnchorGenerator(
            sizes=((32, 64, 128, 256, 512),), aspect_ratios=((0.5, 1.0, 2.0),)
        )
        head = RPNHead(
            in_channels=backbone.out_channels,
            num_anchors=anchor_generator.num_anchors_per_location()[0],
        )
        pre_nms_top_n = dict(
            training=config.rpn_pre_nms_topn_train, testing=config.rpn_pre_nms_topn_test
        )
        post_nms_top_n = dict(
            training=config.rpn_post_nms_topn_train, testing=config.rpn_post_nms_topn_test
        )
        rpn = RegionProposalNetwork(
            anchor_generator=anchor_generator,
            head=head,
            fg_iou_thresh=config.rpn_pos_thresh_train,
            bg_iou_thresh=config.rpn_neg_thresh_train,
            batch_size_per_image=config.rpn_batch_size_train,
            positive_fraction=config.rpn_pos_frac_train,
            pre_nms_top_n=pre_nms_top_n,
            post_nms_top_n=post_nms_top_n,
            nms_thresh=config.rpn_nms_thresh,
        )

        faster_rcnn_predictor = FastRCNNPredictor(config.roi_head_box_channels[1], 2)
        if config.roi_head_stage1 == 'dino_block':
            # The norm-free linear predictor needs a normalised input: res4_conv ends in BN + ReLU, while the
            # dino_block head returns the raw max-pooled ViT residual stream, on which stage-1 box training diverges.
            faster_rcnn_predictor = nn.Sequential(nn.BatchNorm2d(config.roi_head_box_channels[1], eps=1e-3), faster_rcnn_predictor)
        reid_head = deepcopy(box_head) if config.roi_head_stage2_copies_stage1 else build_roi_head('res4_conv', backbone)
        box_roi_pool = MultiScaleRoIAlign(
            featmap_names=["feat_res3"], output_size=config.roi_pool_output_size, sampling_ratio=config.roi_pool_sampling_ratio
        )
        box_predictor = BBoxRegressor(config.roi_head_box_channels[2], num_classes=2, bn_neck=config.roi_head_bn_neck)

        if config.multi_part_matching:
            self.mps = MultiPartSpliter()
        roi_heads = SeqRoIHeads(
            # OIM
            num_pids=config.lut_size,
            num_cq_size=config.cq_size,
            oim_momentum=config.oim_momentum,
            oim_scalar=config.oim_scalar,
            # GLCNet
            faster_rcnn_predictor=faster_rcnn_predictor,
            reid_head=reid_head,
            # parent class
            box_roi_pool=box_roi_pool,
            box_head=box_head,
            box_predictor=box_predictor,
            fg_iou_thresh=config.roi_head_pos_thresh_train,
            bg_iou_thresh=config.roi_head_neg_thresh_train,
            batch_size_per_image=config.roi_head_batch_size_train,
            positive_fraction=config.roi_head_pos_frac_train,
            bbox_reg_weights=None,
            score_thresh=config.roi_head_score_thresh_test,
            nms_thresh=config.roi_head_nms_thresh_test,
            detections_per_img=config.roi_head_detections_per_image_test,
            mps=self.mps if config.multi_part_matching else None,
        )

        transform = GeneralizedRCNNTransform(
            min_size=config.input_min_size,
            max_size=config.input_max_size,
            image_mean=[0.485, 0.456, 0.406],
            image_std=[0.229, 0.224, 0.225],
        )

        self.backbone = backbone
        self.rpn = rpn
        self.roi_heads = roi_heads
        self.transform = transform

        # loss weights
        self.lw_rpn_reg = config.lw_rpn_reg
        self.lw_rpn_cls = config.lw_rpn_cls
        self.lw_proposal_reg = config.lw_proposal_reg
        self.lw_proposal_cls = config.lw_proposal_cls
        self.lw_box_reg = config.lw_box_reg
        self.lw_box_reid = config.lw_box_reid

    def inference(self, images, targets=None, query_img_as_gallery=False):
        """
        query_img_as_gallery: Set to True to detect all people in the query image.
            Meanwhile, the gt box should be the first of the detected boxes.
            This option serves CBGM.
        """
        original_image_sizes = [img.shape[-2:] for img in images]
        images, targets = self.transform(images, targets)
        features = self.backbone(images.tensors)

        if query_img_as_gallery:
            assert targets is not None

        if targets is not None and not query_img_as_gallery:
            # with targets, inference on query boxes only.
            # query
            boxes = [t["boxes"] for t in targets]
            box_features = self.roi_heads.box_roi_pool(features, boxes, images.image_sizes)
            if config.multi_part_matching:
                mps_feat_dict = self.mps(box_features)
            box_features = self.roi_heads.reid_head(box_features)
            if config.multi_part_matching:
                box_features.update(mps_feat_dict)
            embeddings = self.roi_heads.embedding_head(box_features)
            return embeddings.split(1, 0)
        else:
            # if targets is None:   1. without targets, extracting gallery.
            # else:                 2. with targets, inference on query and its surrounding persons.
            # gallery
            proposals, _ = self.rpn(images, features, targets)
            detections, _ = self.roi_heads(
                features, proposals, images.image_sizes, targets, query_img_as_gallery
            )
            detections = self.transform.postprocess(
                detections, images.image_sizes, original_image_sizes
            )
            return detections

    def forward(self, images, targets=None, query_img_as_gallery=False):
        if not self.training:
            return self.inference(images, targets, query_img_as_gallery)

        images, targets = self.transform(images, targets)
        features = self.backbone(images.tensors)
        proposals, proposal_losses = self.rpn(images, features, targets)
        _, detector_losses = self.roi_heads(features, proposals, images.image_sizes, targets)

        # rename rpn losses to be consistent with detection losses
        proposal_losses["loss_rpn_reg"] = proposal_losses.pop("loss_rpn_box_reg")
        proposal_losses["loss_rpn_cls"] = proposal_losses.pop("loss_objectness")

        losses = {}
        losses.update(detector_losses)
        losses.update(proposal_losses)

        # apply loss weights - keep ALL losses in float32 for numerical stability
        # DO NOT convert back to bf16, as this causes gradient quantization
        losses["loss_rpn_reg"] = losses["loss_rpn_reg"].float() * self.lw_rpn_reg
        losses["loss_rpn_cls"] = losses["loss_rpn_cls"].float() * self.lw_rpn_cls
        losses["loss_proposal_reg"] = losses["loss_proposal_reg"].float() * self.lw_proposal_reg
        losses["loss_proposal_cls"] = losses["loss_proposal_cls"].float() * self.lw_proposal_cls
        losses["loss_box_reg"] = losses["loss_box_reg"].float() * self.lw_box_reg
        losses["loss_box_reid"] = losses["loss_box_reid"].float() * self.lw_box_reid
        return losses


class SeqRoIHeads(RoIHeads):
    def __init__(
        self,
        num_pids,
        num_cq_size,
        oim_momentum,
        oim_scalar,
        faster_rcnn_predictor,
        reid_head,
        mps,
        *args,
        **kwargs
    ):
        super(SeqRoIHeads, self).__init__(*args, **kwargs)
        featmap_names = list(config.roi_head_feats[2])
        in_channels = list(config.roi_head_channels[2])
        if config.multi_part_matching:
            self.mps = mps
            # Part feature names and channels come from the config (single source with MultiPartSpliter).
            for feat_name in config.mps_feat_names:
                featmap_names.append(feat_name)
                in_channels.append(config.mps_channels)
        self.embedding_head = NormAwareEmbedding(
            featmap_names=featmap_names,
            in_channels=in_channels,
            dim=config.nae_dims,
        )
        self.reid_loss = OIMLoss(self.embedding_head.dim_total, num_pids, num_cq_size, oim_momentum, oim_scalar)
        self.faster_rcnn_predictor = faster_rcnn_predictor
        self.reid_head = reid_head
        # rename the method inherited from parent class
        self.postprocess_proposals = self.postprocess_detections

    def forward(self, features, proposals, image_shapes, targets=None, query_img_as_gallery=False):
        """
        Arguments:
            features (OrderedDict[str, Tensor])
            proposals (List[Tensor[N, 4]])
            image_shapes (List[Tuple[H, W]])
            targets (List[Dict])
        """
        if self.training:
            proposals, _, proposal_pid_labels, proposal_reg_targets = self.select_training_samples(
                proposals, targets
            )

        # ------------------- Faster R-CNN head ------------------ #
        proposal_features = self.box_roi_pool(features, proposals, image_shapes)
        proposal_features = self.box_head(proposal_features)
        proposal_cls_scores, proposal_regs = self.faster_rcnn_predictor(
            proposal_features[config.roi_head_box_feat[1]]
        )

        if self.training:
            boxes = self.get_boxes(proposal_regs, proposals, image_shapes)
            boxes = [boxes_per_image.detach() for boxes_per_image in boxes]
            boxes, _, box_pid_labels, box_reg_targets = self.select_training_samples(boxes, targets)
            num_box_samples = sum(len(b) for b in boxes)
            if config.s2_pos_only:
                # Background boxes carry no stage-2 loss term (loss_box_reg sums over positives): drop them before the heads.
                keep = [y > 0 for y in box_pid_labels]
                boxes = [b[k] for b, k in zip(boxes, keep)]
                box_pid_labels = [y[k] for y, k in zip(box_pid_labels, keep)]
                box_reg_targets = [t[k] for t, k in zip(box_reg_targets, keep)]
        else:
            # invoke the postprocess method inherited from parent class to process proposals
            boxes, scores, _ = self.postprocess_proposals(
                proposal_cls_scores, proposal_regs, proposals, image_shapes
            )
            # 0-detection fallback for CBGM's query_img_as_gallery: with no detection, the query box becomes the
            # detection (score 0); postprocess_boxes then keeps only the force-included GT that eval.py checks first.
            if targets is not None and boxes[0].shape[0] == 0:
                boxes = [t["boxes"] for t in targets]
                scores = [torch.zeros(b.shape[0], device=b.device) for b in boxes]

        cws = True
        gt_det = None

        if boxes[0].shape[0] > 0:
            # --------------------- Baseline head -------------------- #
            # Basic forward process.
            box_features = self.box_roi_pool(features, boxes, image_shapes)
            if config.multi_part_matching:
                # box_features: (num_boxes, res3_channels, roi_pool_output_size, roi_pool_output_size)
                if self.training and config.gradient_checkpointing:
                    mps_feat_dict = checkpoint(self.mps, box_features, use_reentrant=False)
                else:
                    mps_feat_dict = self.mps(box_features)
            if self.training and config.gradient_checkpointing:
                box_features = checkpoint(self.reid_head, box_features, use_reentrant=False)
            else:
                box_features = self.reid_head(box_features)
            if config.multi_part_matching:
                box_features.update(mps_feat_dict)
            box_regs = self.box_predictor(box_features[config.roi_head_box_feat[2]])
            if not self.training and query_img_as_gallery:
                # CBGM: When regarding the query image as gallery, GT boxes may be excluded from detected boxes. To avoid this, we compulsorily include GT in the detection results.
                # Additionally, CWS should be disabled as the confidences of these people in query image are 1.
                cws = False
                gt_boxes = [targets[0]["boxes"]]
                gt_box_features = self.box_roi_pool(features, gt_boxes, image_shapes)
                if config.multi_part_matching:
                    mps_feat_dict = self.mps(gt_box_features)
                gt_box_features = self.reid_head(gt_box_features)
                if config.multi_part_matching:
                    gt_box_features.update(mps_feat_dict)
                embeddings = self.embedding_head(gt_box_features)
                gt_det = {"boxes": targets[0]["boxes"], "embeddings": embeddings}

            box_embeddings = self.embedding_head(box_features)
        else:
            # 0 detections. The 0-detection fallback (after postprocess_proposals) fills boxes from
            # targets whenever targets is provided, so this branch is reached only by a pure gallery
            # image (targets is None) with no person detected -> return an empty result.
            # (eval-only; training keeps >= 1 stage-2 box per image: fixed-size sampling, or with s2_pos_only its GT boxes as positives.)
            assert not self.training
            device = boxes[0].device
            return [dict(boxes=torch.zeros(0, 4, device=device), labels=torch.zeros(0, device=device),
                         scores=torch.zeros(0, device=device),
                         embeddings=torch.zeros(0, self.embedding_head.dim_total, device=device))], []

        result, losses = [], {}
        if self.training:
            proposal_labels = [y.clamp(0, 1) for y in proposal_pid_labels]
            box_labels = [y.clamp(0, 1) for y in box_pid_labels]
            losses = detection_losses(
                proposal_cls_scores,
                proposal_regs,
                proposal_labels,
                proposal_reg_targets,
                box_regs,
                box_labels,
                box_reg_targets,
                num_box_samples,
            )
            loss_box_reid = self.reid_loss(box_embeddings, box_pid_labels)
            losses.update(loss_box_reid=loss_box_reid)
            # the return value of cross_entropy() in pytorch was changed from `0.0 to nan` when target.numel() == 0.
            # reference: https://github.com/pytorch/pytorch/issues/50224
        else:
            # The IoUs of these boxes are higher than that of proposals,
            # so a higher NMS threshold is needed
            orig_thresh = self.nms_thresh
            self.nms_thresh = config.roi_head_post_box_nms_thresh_test
            boxes, scores, embeddings, labels = self.postprocess_boxes(
                box_regs,
                box_embeddings,
                boxes,
                image_shapes,
                fcs=scores,
                gt_det=gt_det,
                cws=cws,
            )
            # set to original thresh after finishing postprocess
            self.nms_thresh = orig_thresh
            num_images = len(boxes)
            for i in range(num_images):
                result.append(
                    dict(
                        boxes=boxes[i], labels=labels[i], scores=scores[i], embeddings=embeddings[i]
                    )
                )
        return result, losses

    def get_boxes(self, box_regression, proposals, image_shapes):
        """
        Get boxes from proposals.
        """
        boxes_per_image = [len(boxes_in_image) for boxes_in_image in proposals]
        pred_boxes = self.box_coder.decode(box_regression, proposals)
        pred_boxes = pred_boxes.split(boxes_per_image, 0)

        all_boxes = []
        for boxes, image_shape in zip(pred_boxes, image_shapes):
            boxes = box_ops.clip_boxes_to_image(boxes, image_shape)
            # remove predictions with the background label
            boxes = boxes[:, 1:].reshape(-1, 4)
            all_boxes.append(boxes)

        return all_boxes

    def postprocess_boxes(
        self,
        box_regression,
        embeddings,
        proposals,
        image_shapes,
        fcs,
        gt_det=None,
        cws=True,
    ):
        """
        Similar to RoIHeads.postprocess_detections, but can handle embeddings and implement
        First Classification Score (FCS).
        """
        device = embeddings.device

        boxes_per_image = [len(boxes_in_image) for boxes_in_image in proposals]
        # keep the person column of the two-class decode
        pred_boxes = self.box_coder.decode(box_regression, proposals)[:, 1]

        # Fist Classification Score (FCS) — concat per-image scores to align with the full
        # embeddings/pred_boxes batch (equivalent to fcs[0] when batch_size_test == 1).
        pred_scores = torch.cat(fcs)
        if cws:
            # Confidence Weighted Similarity (CWS) - compute in float32 for numerical stability
            embeddings = embeddings.float() * pred_scores.view(-1, 1).float()

        # split boxes and scores per image
        pred_boxes = pred_boxes.split(boxes_per_image, 0)
        pred_scores = pred_scores.split(boxes_per_image, 0)
        pred_embeddings = embeddings.split(boxes_per_image, 0)

        all_boxes = []
        all_scores = []
        all_labels = []
        all_embeddings = []
        for boxes, scores, embeddings, image_shape in zip(
            pred_boxes, pred_scores, pred_embeddings, image_shapes
        ):
            boxes = box_ops.clip_boxes_to_image(boxes, image_shape)

            # create labels for each prediction
            labels = torch.ones(scores.size(0), device=device)

            scores = scores.unsqueeze(1)
            labels = labels.unsqueeze(1)

            # batch everything, by making every class prediction be a separate instance
            scores = scores.flatten()
            labels = labels.flatten()
            embeddings = embeddings.reshape(-1, self.embedding_head.dim_total)

            # remove low scoring boxes (compare in float32 for bf16/fp16 precision)
            inds = torch.nonzero(scores.float() > float(self.score_thresh)).squeeze(1)
            boxes, scores, labels, embeddings = (
                boxes[inds],
                scores[inds],
                labels[inds],
                embeddings[inds],
            )

            # remove empty boxes (use larger min_size for bf16 numerical stability)
            keep = box_ops.remove_small_boxes(boxes.float(), min_size=config.roi_head_post_box_min_size)
            boxes, scores, labels, embeddings = (
                boxes[keep],
                scores[keep],
                labels[keep],
                embeddings[keep],
            )

            if gt_det is not None:
                # GT is prepended to stay at index 0 (GT-first asserts / CBGM rely on it): batched_nms breaks
                # score ties by input order, so a detection saturating to 1.0 (bf16) cannot suppress the GT.
                boxes = torch.cat((gt_det["boxes"], boxes), dim=0)
                labels = torch.cat((torch.full((gt_det["boxes"].shape[0],), 1.0, dtype=torch.float32, device=device), labels), dim=0)
                scores = torch.cat((torch.full((gt_det["boxes"].shape[0],), 1.0, dtype=torch.float32, device=device), scores), dim=0)
                embeddings = torch.cat((gt_det["embeddings"], embeddings), dim=0)

            # non-maximum suppression in float32 for precise IoU calculation
            keep = box_ops.batched_nms(boxes.float(), scores.float(), labels, self.nms_thresh)
            # keep only topk scoring predictions
            keep = keep[: self.detections_per_img]
            boxes, scores, labels, embeddings = (
                boxes[keep],
                scores[keep],
                labels[keep],
                embeddings[keep],
            )

            all_boxes.append(boxes)
            all_scores.append(scores)
            all_labels.append(labels)
            all_embeddings.append(embeddings)

        return all_boxes, all_scores, all_embeddings, all_labels


class NormAwareEmbedding(nn.Module):
    """
    Per-feature projections + L2 normalisation in the style of NAE (Chen et al., "Norm-aware embedding for efficient
    person search", CVPR 2020); NAE's norm-as-detection-score classifier is not used.
    """

    def __init__(self, featmap_names, in_channels, dim):
        super(NormAwareEmbedding, self).__init__()
        self.featmap_names = featmap_names
        self.in_channels = in_channels
        self.dim = dim

        self.projectors = nn.ModuleDict()
        indv_dims = list(dim)
        if config.multi_part_matching:
            num_parts = config.mps_num_parts    # one per stripe: sum(config.mps_parts_per_granularity); see MultiPartSpliter.
            for _ in range(num_parts):
                indv_dims.append(config.mps_norm_len)
        self.dim_total = sum(indv_dims)

        # featmap_names/in_channels/indv_dims must be 1:1 (nae_dims: configs/model.py); fail loud
        # here rather than let the zip below silently truncate to the shortest and mis-split the embedding.
        assert len(self.featmap_names) == len(self.in_channels) == len(indv_dims), (
            f"NAE dim mismatch: featmap_names={len(self.featmap_names)}, "
            f"in_channels={len(self.in_channels)}, indv_dims={len(indv_dims)}"
        )

        # Use eps=1e-3 for bf16 compatibility (default 1e-5 is borderline)
        bn_eps = 1e-3
        for ftname, in_channel, indv_dim in zip(self.featmap_names, self.in_channels, indv_dims):
            proj = nn.Sequential(nn.Linear(in_channel, indv_dim), build_norm_layer_1d(indv_dim, eps=bn_eps))
            init.normal_(proj[0].weight, std=0.01)
            init.constant_(proj[0].bias, 0)
            init.normal_(proj[1].weight, std=0.01)
            init.constant_(proj[1].bias, 0)
            self.projectors[ftname] = proj

    def forward(self, featmaps):
        """
        Arguments:
            featmaps: OrderedDict[Tensor], and in featmap_names you can choose which
                      featmaps to use
        Returns:
            tensor of size (BatchSize, dim), L2 normalized embeddings.
        """

        assert len(featmaps) == len(self.featmap_names)
        # During evaluation, keep embeddings in float32 for precision; during training, convert back to save memory
        cast_back_to_orig = self.training
        outputs = []
        orig_dtype = None
        for k, v in featmaps.items():
            v = self._flatten_fc_input(v)
            if orig_dtype is None:
                orig_dtype = v.dtype
            proj_feat = self.projectors[k](v)
            outputs.append(proj_feat)
        embeddings = torch.cat(outputs, dim=1)
        # Compute norm and division in float32 for numerical stability
        norms = embeddings.float().norm(2, 1, keepdim=True)
        embeddings = embeddings.float() / norms.clamp(min=1e-4).expand_as(embeddings)
        if cast_back_to_orig:
            embeddings = embeddings.to(orig_dtype)
        return embeddings

    def _flatten_fc_input(self, x):
        if x.ndimension() == 4:
            assert list(x.shape[2:]) == [1, 1]
            return x.flatten(start_dim=1)
        return x


class BBoxRegressor(nn.Module):
    """
    Bounding box regression layer.
    """

    def __init__(self, in_channels, num_classes=2, bn_neck=True):
        """
        Args:
            in_channels (int): Input channels.
            num_classes (int, optional): Defaults to 2 (background and pedestrian).
            bn_neck (bool, optional): Whether to use BN after Linear. Defaults to True.
        """
        super(BBoxRegressor, self).__init__()
        if bn_neck:
            # Use eps=1e-3 for bf16 compatibility
            self.bbox_pred = nn.Sequential(
                nn.Linear(in_channels, 4 * num_classes), build_norm_layer_1d(4 * num_classes, eps=1e-3)
            )
            init.normal_(self.bbox_pred[0].weight, std=0.01)
            init.constant_(self.bbox_pred[0].bias, 0)
            init.normal_(self.bbox_pred[1].weight, std=0.01)
            init.constant_(self.bbox_pred[1].bias, 0)
        else:
            self.bbox_pred = nn.Linear(in_channels, 4 * num_classes)
            init.normal_(self.bbox_pred.weight, std=0.01)
            init.constant_(self.bbox_pred.bias, 0)

    def forward(self, x):
        # Every RoI head already pools its features to 1x1; fail loud on anything else.
        if x.ndimension() == 4:
            assert list(x.shape[2:]) == [1, 1]
        x = x.flatten(start_dim=1)
        bbox_deltas = self.bbox_pred(x)
        return bbox_deltas
