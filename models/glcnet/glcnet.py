import math
from copy import deepcopy
from itertools import combinations_with_replacement

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import init
from torch.utils.checkpoint import checkpoint
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.roi_heads import RoIHeads
from torchvision.models.detection.rpn import AnchorGenerator, RegionProposalNetwork, RPNHead
from torchvision.models.detection.transform import GeneralizedRCNNTransform
from torchvision.ops import MultiScaleRoIAlign, roi_align
from torchvision.ops import boxes as box_ops

from losses.oim import OIMLoss
from losses.xbm import XBMLambdaAPLoss, XBMMultiPosLoss, XBMSceneProfileLambdaAPLoss, XBMSceneProfileLoss
from losses.det import detection_losses
from configs import config
from models.modules import (
    MultiPartSpliter,
    build_norm_layer_1d,
)
from models.modules.scene_cluster import frame_scene_codes, nearest_cluster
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
            if config.mps_share_s1_block:
                # After both trunks are built, so init draws the same RNG as with the switch off.
                self.mps.shared_head.blocks[0] = box_head.block.blocks[0]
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
        self.lw_box_reid_xbm = config.lw_box_reid_xbm

    def inference(self, images, targets=None, query_img_as_gallery=False):
        """
        query_img_as_gallery: Set to True to detect all people in the query image.
            Meanwhile, the gt box should be the first of the detected boxes.
            This option serves CBGM and the companion query route.
        """
        original_image_sizes = [img.shape[-2:] for img in images]
        images, targets = self.transform(images, targets)
        features = self.backbone(images.tensors)

        if query_img_as_gallery:
            assert targets is not None

        if targets is not None and not query_img_as_gallery:
            if config.companion_enabled:
                # The query frame takes the query_img_as_gallery route (GT forced in at row 0, asserted in postprocess_boxes;
                # no CWS), so the query person gets companion segments like a gallery person.
                assert len(targets) == 1 and targets[0]["boxes"].shape[0] == 1, "companion segments: one GT box per call (eval_use_gt needs one GT box per gallery image)"
                proposals, _ = self.rpn(images, features, targets)
                detections, _ = self.roi_heads(features, proposals, images.image_sizes, targets, True)
                return detections[0]["embeddings"][:1].split(1, 0)
            # with targets, inference on query boxes only.
            # query
            boxes = [t["boxes"] for t in targets]
            box_features = self.roi_heads.roi_pool(features, boxes, images.image_sizes)
            if config.multi_part_matching:
                mps_feat_dict = self.mps(self.roi_heads.mps_input(features, boxes, box_features))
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
        if config.oim_xbm_multi_pos:
            losses["loss_box_reid_xbm"] = losses["loss_box_reid_xbm"].float() * self.lw_box_reid_xbm
        if config.xbm_lambda_ap:
            losses["loss_box_reid_xbm_lambda_ap"] = losses["loss_box_reid_xbm_lambda_ap"].float() * self.lw_box_reid_xbm
        if config.xbm_scene_cluster_profile_kd_weight > 0:
            losses["loss_box_reid_profile_kd"] = losses["loss_box_reid_profile_kd"].float() * config.xbm_scene_cluster_profile_kd_weight
        return losses


def companion_monomials(rank, d):
    """Sorted degree-d index multisets over `rank` variables (combinations_with_replacement order) and their
    sqrt(d! / prod(mult!)) weights, so that the weighted monomial map phi_d has <phi_d(a), phi_d(b)> == (a . b) ** d."""
    idx = torch.tensor(list(combinations_with_replacement(range(rank), d)))
    ratio = [math.factorial(d) // math.prod(math.factorial(row.count(v)) for v in set(row)) for row in idx.tolist()]
    return idx, torch.tensor(ratio, dtype=torch.float32).sqrt()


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
        featmap_names = list(config.nae_feat_names)
        in_channels = list(config.nae_in_channels)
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
        if config.oim_xbm_multi_pos:
            if config.xbm_scene_cluster_profile_kd_weight > 0:
                xbm_cls = XBMSceneProfileLambdaAPLoss if config.xbm_lambda_ap else XBMSceneProfileLoss
            else:
                xbm_cls = XBMLambdaAPLoss if config.xbm_lambda_ap else XBMMultiPosLoss
            self.xbm_loss = xbm_cls(self.embedding_head.dim_total, num_pids, config.xbm_size, oim_scalar, self.reid_loss.lut.dtype)
        if config.xbm_exact_memory:
            self.exact_stats = [0, 0, 0]  # labeled GT boxes, labeled exact / loose stage-2 rows; reset by describe_companion()
        if config.companion_enabled:
            # gamma = softplus(logit - bias): weight decay pulls each logit to 0, i.e. back to the initial gamma (0.160).
            self.companion_logits = nn.ParameterList([nn.Parameter(torch.zeros(())) for _ in config.companion_segments])
            # R stays all-zero until the first epoch-end LUT-PCA refresh, so every segment is exactly zero in epoch 1.
            self.register_buffer("companion_basis", torch.zeros(config.companion_rank, self.embedding_head.dim_total))
            idx, coef = companion_monomials(config.companion_rank, config.companion_degree)
            self.register_buffer("companion_phi_index", idx, persistent=False)
            self.register_buffer("companion_phi_coef", coef.unsqueeze(0), persistent=False)
        self.faster_rcnn_predictor = faster_rcnn_predictor
        self.reid_head = reid_head
        # rename the method inherited from parent class
        self.postprocess_proposals = self.postprocess_detections
        if config.occl_feat_erase:
            # A CPU generator of its own: the erase draws leave the global streams (sampling, data order) untouched.
            self.occl_gen = torch.Generator().manual_seed(config.seed + 100003)
            self.occl_stats = dict(steps=0, erased=0, erased_tokens=0)
        if config.mps_roi_sampling != 'bilinear':
            self.token_stats = dict(nearest=0, distinct=0)  # training-time pools; reset by describe_token_sampling()
        if config.scene_clusters_enabled:
            # Written once by train.py's prescan, saved with the weights; training frames per cluster since the last epoch line.
            self.register_buffer("scene_centroids", torch.zeros(config.scene_cluster_k, config.bb_out_channels[0]))
            self.register_buffer("scene_cluster_frames", torch.zeros(config.scene_cluster_k, dtype=torch.long), persistent=False)

    def scene_cluster_ids(self, features, image_shapes):
        """(B,) nearest scene centroid of each frame (training only; the profile KD keys the xbm entries with it)."""
        return nearest_cluster(frame_scene_codes(features['feat_res3'], image_shapes), self.scene_centroids)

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
        proposal_features = self.roi_pool(features, proposals, image_shapes)
        proposal_features = self.box_head(proposal_features)
        proposal_cls_scores, proposal_regs = self.faster_rcnn_predictor(
            proposal_features[config.roi_head_box_feat[1]]
        )

        if self.training:
            boxes = self.get_boxes(proposal_regs, proposals, image_shapes)
            boxes = [boxes_per_image.detach() for boxes_per_image in boxes]
            boxes, box_matched_idxs, box_pid_labels, box_reg_targets = self.select_training_samples(boxes, targets)
            num_box_samples = sum(len(b) for b in boxes)
            if config.s2_pos_only:
                # Background boxes carry no stage-2 loss term (loss_box_reg sums over positives): drop them before the heads.
                keep = [y > 0 for y in box_pid_labels]
                boxes = [b[k] for b, k in zip(boxes, keep)]
                box_pid_labels = [y[k] for y, k in zip(box_pid_labels, keep)]
                box_reg_targets = [t[k] for t, k in zip(box_reg_targets, keep)]
                if config.companion_enabled:
                    box_matched_idxs = [m[k] for m, k in zip(box_matched_idxs, keep)]
        else:
            # invoke the postprocess method inherited from parent class to process proposals
            boxes, scores, _ = self.postprocess_proposals(
                proposal_cls_scores, proposal_regs, proposals, image_shapes
            )
            # 0-detection fallback for query_img_as_gallery (CBGM, companion query route): with no detection, the query box becomes the
            # detection (score 0); postprocess_boxes then keeps only the force-included GT that eval.py checks first.
            if targets is not None and boxes[0].shape[0] == 0:
                boxes = [t["boxes"] for t in targets]
                scores = [torch.zeros(b.shape[0], device=b.device) for b in boxes]

        cws = True
        gt_det = None

        if boxes[0].shape[0] > 0:
            # --------------------- Baseline head -------------------- #
            # Basic forward process.
            box_features = self.roi_pool(features, boxes, image_shapes)
            mps_features = self.mps_input(features, boxes, box_features) if config.multi_part_matching else box_features
            if self.training and config.occl_feat_erase:
                if mps_features is box_features:
                    box_features = mps_features = self.occl_erase(box_features, torch.cat(box_pid_labels))
                else:
                    # One draw of boxes and rectangles, applied to both grids (each filled with its own mean).
                    box_features, mps_features = self.occl_erase(box_features, torch.cat(box_pid_labels), mps_features)
            if config.multi_part_matching:
                # mps_features: (num_boxes, res3_channels, roi_pool_output_size, roi_pool_output_size)
                if self.training and config.gradient_checkpointing:
                    mps_feat_dict = checkpoint(self.mps, mps_features, use_reentrant=False)
                else:
                    mps_feat_dict = self.mps(mps_features)
            if self.training and config.gradient_checkpointing:
                box_features = checkpoint(self.reid_head, box_features, use_reentrant=False)
            else:
                box_features = self.reid_head(box_features)
            if config.multi_part_matching:
                box_features.update(mps_feat_dict)
            box_regs = self.box_predictor(box_features[config.roi_head_box_feat[2]])
            if not self.training and query_img_as_gallery:
                # CBGM and the companion query route: When regarding the query image as gallery, GT boxes may be excluded from detected boxes. To avoid this, we compulsorily include GT in the detection results.
                # Additionally, CWS should be disabled as the confidences of these people in query image are 1.
                cws = False
                gt_boxes = [targets[0]["boxes"]]
                gt_box_features = self.roi_pool(features, gt_boxes, image_shapes)
                if config.multi_part_matching:
                    mps_feat_dict = self.mps(self.mps_input(features, gt_boxes, gt_box_features))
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
                         embeddings=torch.zeros(0, self.embedding_head.dim_total + config.companion_embedding_len,
                                                device=device))], []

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
            if config.oim_xbm_multi_pos:
                box_frame_ids = torch.cat([t["frame_id"].expand(len(y)) for t, y in zip(targets, box_pid_labels)])
            if config.companion_enabled:
                companions = self.companion_train(box_embeddings, box_matched_idxs, box_pid_labels, targets)
                loss_box_reid = self.reid_loss(box_embeddings, box_pid_labels, companions, self.companion_gammas())
            else:
                loss_box_reid = self.reid_loss(box_embeddings, box_pid_labels)
            losses.update(loss_box_reid=loss_box_reid)
            box_exact = None
            if config.xbm_exact_memory:
                # Exact rows = the GT boxes select_training_samples appends to the stage-2 candidates (bitwise copies of targets).
                box_exact = torch.cat([(b[:, None] == t["boxes"].to(b.dtype)[None]).all(2).any(1) for b, t in zip(boxes, targets)])
                labeled = (torch.cat(box_pid_labels) > 0) & (torch.cat(box_pid_labels) <= self.reid_loss.num_pids)
                self.exact_stats[0] += int(sum(((t["labels"] > 0) & (t["labels"] <= self.reid_loss.num_pids)).sum() for t in targets))
                self.exact_stats[1] += int((labeled & box_exact).sum())
                self.exact_stats[2] += int((labeled & ~box_exact).sum())
            if config.oim_xbm_multi_pos:
                # Own embedding only: the companion segments enter OIM as separate terms and are appended at test time.
                if config.xbm_scene_cluster_profile_kd_weight > 0:
                    frame_clusters = self.scene_cluster_ids(features, image_shapes)
                    self.scene_cluster_frames += torch.bincount(frame_clusters, minlength=config.scene_cluster_k)
                    box_clusters = torch.cat([c.expand(len(y)) for c, y in zip(frame_clusters, box_pid_labels)])
                    loss_xbm, kd_terms = self.xbm_loss(box_embeddings, box_pid_labels, box_frame_ids, box_clusters, self.reid_loss.lut,
                                                       box_exact)
                    losses.update(loss_box_reid_xbm=loss_xbm, **kd_terms)
                elif config.xbm_lambda_ap:
                    loss_xbm, loss_lambda_ap = self.xbm_loss(box_embeddings, box_pid_labels, box_frame_ids, box_exact)
                    losses.update(loss_box_reid_xbm=loss_xbm, loss_box_reid_xbm_lambda_ap=loss_lambda_ap)
                else:
                    losses.update(loss_box_reid_xbm=self.xbm_loss(box_embeddings, box_pid_labels, box_frame_ids, box_exact))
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

    def companion_gammas(self):
        """One gamma per companion segment, in config.companion_segments order."""
        return [F.softplus(logit - config.companion_gamma_bias) for logit in self.companion_logits]

    def companion_phi(self, a):
        """Degree-d map of the projected rows: sqrt(d! / prod(mult!)) * prod of a over each sorted index multiset, so
        <phi(a), phi(b)> == (a . b) ** d (d = config.companion_degree)."""
        p = self.companion_phi_coef
        for col in self.companion_phi_index.t():
            p = p * a[:, col]
        return p

    def companion_mu(self):
        """Mean LUT row (removes the "more people, higher score" offset)."""
        return self.reid_loss.lut.float().mean(0)

    def companion_near(self, boxes_self, boxes_other):
        """(n, m) near mask: the companion's centre within companion_near_dx_over_h own-box heights horizontally and
        its height within companion_near_log_h_ratio in log ratio."""
        boxes_self, boxes_other = boxes_self.float(), boxes_other.float()
        h_self = (boxes_self[:, 3] - boxes_self[:, 1]).unsqueeze(1)
        dx = ((boxes_other[:, 0] + boxes_other[:, 2]) * 0.5 - (boxes_self[:, 0] + boxes_self[:, 2]).unsqueeze(1) * 0.5).abs()
        log_ratio = ((boxes_other[:, 3] - boxes_other[:, 1]).log() - h_self.log()).abs()
        return (dx / h_self < config.companion_near_dx_over_h) & (log_ratio < config.companion_near_log_h_ratio)

    def companion_train(self, embeddings, matched_idxs, pid_labels, targets):
        """Training companion segments (fp32): per image, phi of every sampled GT person's mean positive-box embedding
        (minus mu) in the basis, summed over the OTHER persons ('all') or the near ones ('near'), L2-normalised; zero for
        background / no companion. GT companions carry weight 1."""
        mu = self.companion_mu()
        out = [[] for _ in config.companion_segments]
        with torch.autocast(device_type=embeddings.device.type, enabled=False):
            for e, m, y, t in zip(embeddings.float().split([len(y) for y in pid_labels]), matched_idxs, pid_labels, targets):
                fg = y > 0
                a = F.one_hot(m, len(t["boxes"])).float() * fg.float().unsqueeze(1)    # (n, G): positive row -> its GT
                cnt = a.sum(0)
                d = (a.t() @ e / cnt.clamp(min=1).unsqueeze(1) - mu) * (cnt > 0).float().unsqueeze(1)
                p = self.companion_phi(d @ self.companion_basis.t())    # (G, segment_len); phi of an absent GT is 0
                for name, rows in zip(config.companion_segments, out):
                    if name == 'all':
                        c, has = p.sum(0, keepdim=True) - p[m], fg & ((cnt > 0).sum() > 1)
                    else:
                        near = self.companion_near(t["boxes"], t["boxes"]) & (cnt > 0).unsqueeze(0)
                        near.fill_diagonal_(False)
                        c, has = near[m].float() @ p, fg & near[m].any(1)
                    rows.append(torch.where(has.unsqueeze(1), F.normalize(c, dim=1), torch.zeros_like(c)))
        return [torch.cat(rows) for rows in out]

    def companion_infer(self, embeddings, boxes, scores):
        """Test-time companion segments of one image, each times sqrt(its gamma): phi of the image's other final
        detections (IoU < the RoI foreground threshold; 'near' adds the near mask), score-weighted, L2-normalised; zero
        when none qualifies."""
        mu = self.companion_mu()
        other = box_ops.box_iou(boxes.float(), boxes.float()) < config.roi_head_pos_thresh_train
        masks = [other if name == 'all' else other & self.companion_near(boxes, boxes) for name in config.companion_segments]
        with torch.autocast(device_type=embeddings.device.type, enabled=False):
            # Cubing the projection needs fp32: an active bf16 autocast would re-intercept these matmuls.
            p = self.companion_phi((embeddings.float() - mu) @ self.companion_basis.t())
            out = []
            for mask, gamma in zip(masks, self.companion_gammas()):
                c = (mask.float() * scores.float().unsqueeze(0)) @ p
                c = torch.where(mask.any(1, keepdim=True), F.normalize(c, dim=1), torch.zeros_like(c))
                out.append(c * gamma.sqrt())
            return torch.cat(out, dim=1)

    @torch.no_grad()
    def refresh_companion_basis(self):
        """Epoch-end LUT-PCA refresh: R = the top right singular vectors of the mean-removed LUT, Procrustes-rotated onto
        the previous R (kernel values only see R's row space; epoch 1 also rotates onto the all-zero R)."""
        lut = self.reid_loss.lut.float()
        basis = torch.linalg.svd(lut - lut.mean(0), full_matrices=False)[2][: config.companion_rank]
        u, _, vh = torch.linalg.svd(self.companion_basis @ basis.t())
        self.companion_basis.copy_((u @ vh) @ basis)

    def describe_companion(self):
        """One training.log line per epoch: per segment gamma, written companion-memory rows and their mean norm; with
        xbm_exact_memory on, also the exact / loose stage-2 row counts since the last call (they restart) and the filled xbm slots."""
        parts = []
        for i, (name, gamma) in enumerate(zip(config.companion_segments, self.companion_gammas())):
            n = self.reid_loss.lut_z[i].norm(dim=1)
            rows = int((n > 0).sum())
            parts.append(f'{name}: gamma={gamma.item():.5f} lut_z_rows={rows} lut_z_mean_norm={n.sum().item() / max(rows, 1):.4f}')
        text = f'companion: {" | ".join(parts)} basis_norm={self.companion_basis.norm().item():.4f}'
        if config.xbm_exact_memory:
            text += f' | exact_rows={self.exact_stats[1]}/{self.exact_stats[0]} labeled GT, loose_rows={self.exact_stats[2]}'
            text += f' | xbm_exact_memory: mem_rows={int((self.xbm_loss.pids >= 0).sum())}'
            self.exact_stats = [0, 0, 0]
        return text

    def describe_scene_clusters(self):
        """training.log line per epoch: the profile KD stats and the training frames per scene cluster since the last call (they restart)."""
        text = f'{self.xbm_loss.describe_kd()}, frames_per_cluster={self.scene_cluster_frames.tolist()}'
        self.scene_cluster_frames.zero_()
        return text

    def occl_pick(self, labels):
        """Host rows of this step's picked labelled boxes (a share config.occl_box_frac)."""
        self.occl_stats['steps'] += 1
        lab = labels.cpu()
        rows = ((lab >= 1) & (lab <= config.lut_size)).nonzero().flatten()
        return rows[torch.rand(rows.numel(), generator=self.occl_gen) < config.occl_box_frac]

    def occl_erase(self, x, labels, y=None):
        """Copy of the RoI maps x (N, C, H, W) where each picked box's random token rectangle holds the mean of its other tokens;
        with y (another grid of the same boxes, same shape) returns (x, y), y erased on the same rectangles with its own means."""
        assert y is None or y.shape == x.shape, (x.shape, None if y is None else y.shape)
        rows = self.occl_pick(labels)
        n, (gh, gw), g = rows.numel(), x.shape[-2:], self.occl_gen
        if n == 0:
            return x if y is None else (x, y)
        area = torch.empty(n).uniform_(*config.occl_erase_area, generator=g) * (gh * gw)
        log_r = math.log(config.occl_erase_max_aspect)
        aspect = torch.empty(n).uniform_(-log_r, log_r, generator=g).exp()
        h = (area * aspect).sqrt().round().clamp(1, gh).long()
        w = (area / aspect).sqrt().round().clamp(1, gw).long()
        y0 = (torch.rand(n, generator=g) * (gh - h + 1)).long()
        x0 = (torch.rand(n, generator=g) * (gw - w + 1)).long()
        ys, xs = torch.arange(gh).view(1, gh, 1), torch.arange(gw).view(1, 1, gw)
        hide = ((ys >= y0.view(-1, 1, 1)) & (ys < (y0 + h).view(-1, 1, 1)) &
                (xs >= x0.view(-1, 1, 1)) & (xs < (x0 + w).view(-1, 1, 1))).unsqueeze(1).to(x.device)
        rows = rows.to(x.device)
        out = [self.occl_fill(m, rows, hide) for m in ([x] if y is None else [x, y])]
        self.occl_stats['erased'] += n
        self.occl_stats['erased_tokens'] += int((h * w).sum())
        return out[0] if y is None else tuple(out)

    @staticmethod
    def occl_fill(x, rows, hide):
        sub = x[rows]
        keep = (~hide).float()
        fill = (sub.float() * keep).sum((2, 3), keepdim=True) / keep.sum((2, 3), keepdim=True)
        x = x.clone()
        x[rows] = torch.where(hide, fill.to(x.dtype), sub)
        return x

    def describe_occlusion(self):
        """training.log line with the erase counts since the last call; the counters restart."""
        s = self.occl_stats
        self.occl_stats = dict.fromkeys(s, 0)
        return (f"occlusion: steps {s['steps']} | erased boxes {s['erased']}, erased tokens {s['erased_tokens']} "
                f"(grid {config.roi_pool_output_size ** 2})")

    def mps_input(self, features, boxes, box_features):
        """MPM head input for `boxes`: the stage-2 grid box_features, or with mps_roi_sampling nearest_token the nearest tokens."""
        if config.mps_roi_sampling == 'nearest_token':
            return self.nearest_token_pool(features, boxes, tuple(box_features.shape[-2:]))
        return box_features

    def nearest_token_pool(self, features, boxes, grid):
        """(N, C, rows, cols): each cell copies the trunk token under its centre; token k spans [k, k + 1) / spatial_scale pixels,
        i.e. the token nearest to roi_align(aligned=True)'s sample point x * scale - 0.5."""
        feat = features[self.box_roi_pool.featmap_names[0]]
        rois = torch.cat(boxes).float()
        img = torch.cat([torch.full((len(b),), i, dtype=torch.long, device=feat.device) for i, b in enumerate(boxes)])
        ty = (torch.arange(grid[0], device=feat.device, dtype=torch.float32) + 0.5) / grid[0]
        tx = (torch.arange(grid[1], device=feat.device, dtype=torch.float32) + 0.5) / grid[1]
        xs = rois[:, 0:1] + (rois[:, 2:3] - rois[:, 0:1]) * tx
        ys = rois[:, 1:2] + (rois[:, 3:4] - rois[:, 1:2]) * ty
        ix = (xs * config.roi_pool_spatial_scale).floor().long().clamp(0, feat.shape[-1] - 1)
        iy = (ys * config.roi_pool_spatial_scale).floor().long().clamp(0, feat.shape[-2] - 1)
        if self.training:
            # Distinct tokens per box = distinct rows x distinct columns (indices are monotone along each axis).
            ny = (iy[:, 1:] != iy[:, :-1]).sum(1) + 1
            nx = (ix[:, 1:] != ix[:, :-1]).sum(1) + 1
            self.token_stats['nearest'] += len(rois)
            self.token_stats['distinct'] += int((ny * nx).sum())
        return feat[img.view(-1, 1, 1), :, iy.unsqueeze(2), ix.unsqueeze(1)].permute(0, 3, 1, 2).contiguous()

    def describe_token_sampling(self):
        """training.log line: nearest-token pools since the last call and their mean distinct trunk tokens; the counters restart."""
        s = self.token_stats
        self.token_stats = dict.fromkeys(s, 0)
        return (f"roi token sampling: mps {config.mps_roi_sampling} | nearest-token boxes {s['nearest']}, "
                f"distinct tokens per nearest box {s['distinct'] / max(s['nearest'], 1):.2f}")

    def roi_pool(self, features, boxes, image_shapes):
        # Every box_roi_pool call site goes through here; scope 'all' makes it aligned.
        if config.roi_align_aligned_scope == 'all':
            return self.aligned_roi_pool(features, boxes)
        return self.box_roi_pool(features, boxes, image_shapes)

    def aligned_roi_pool(self, features, boxes):
        # box_roi_pool's level and geometry with roi_align(aligned=True): torchvision's pooler (aligned=False) has no such option.
        return roi_align(
            features[self.box_roi_pool.featmap_names[0]],
            boxes,
            output_size=self.box_roi_pool.output_size,
            spatial_scale=config.roi_pool_spatial_scale,
            sampling_ratio=self.box_roi_pool.sampling_ratio,
            aligned=True,
        )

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
        if cws and not config.companion_enabled:    # companion: CWS moves after the companion segments below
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
            if gt_det is not None and config.companion_enabled:
                n_gt = gt_det["boxes"].shape[0]
                assert torch.equal(keep[:n_gt], torch.arange(n_gt, device=keep.device)), "companion: GT rows must stay first"
            boxes, scores, labels, embeddings = (
                boxes[keep],
                scores[keep],
                labels[keep],
                embeddings[keep],
            )
            if config.companion_enabled:
                # Companions = this image's final detections, on the unit embeddings before CWS; then CWS on [e ; z].
                embeddings = torch.cat([embeddings.float(), self.companion_infer(embeddings, boxes, scores)], dim=1)
                if cws:
                    embeddings = embeddings * scores.view(-1, 1).float()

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
        built = [(None, c, w) for c, w in config.nae_discarded] + list(zip(self.featmap_names, self.in_channels, indv_dims))
        for ftname, in_channel, indv_dim in built:
            proj = nn.Sequential(nn.Linear(in_channel, indv_dim), build_norm_layer_1d(indv_dim, eps=bn_eps))
            init.normal_(proj[0].weight, std=0.01)
            init.constant_(proj[0].bias, 0)
            init.normal_(proj[1].weight, std=0.01)
            init.constant_(proj[1].bias, 0)
            if ftname is not None:  # a discarded segment (config.nae_discarded) is built only for its RNG draws
                self.projectors[ftname] = proj

    def forward(self, featmaps):
        """
        Arguments:
            featmaps: OrderedDict[Tensor], and in featmap_names you can choose which
                      featmaps to use
        Returns:
            tensor of size (BatchSize, dim), L2 normalized embeddings.
        """

        assert set(self.featmap_names) <= set(featmaps)
        # During evaluation, keep embeddings in float32 for precision; during training, convert back to save memory
        cast_back_to_orig = self.training
        outputs = []
        # The first input map's dtype (feat_res3: float32 under bf16 autocast), also when its segment is dropped.
        orig_dtype = next(iter(featmaps.values())).dtype
        for k in self.featmap_names:
            v = self._flatten_fc_input(featmaps[k])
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
