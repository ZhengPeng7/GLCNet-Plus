import math
import os


class ConfigModel:
    def __init__(self, base) -> None:
        # Backbone settings
        self.bb = [
            'resnet50',                                                 # ResNet
            'swin_v1_l', 'swin_v1_b',                                   # Swin Transformer
            'dino_v3_b', 'dino_v3_l',                                   # DINOv3
            'pvt_v2_b2',                                                # PVT v2
        ][4]
        # Whole-backbone freeze: DINOv3 is always frozen; set the right-hand side to True to freeze any backbone.
        # ResNet-50 keeps conv1 / bn1 frozen regardless (models/backbones/resnet.py), as in the ICASSP code.
        self.freeze_bb = 'dino_v3' in self.bb or False
        # Trunk LoRA on the frozen DINOv3 trunk: trainable rank-r updates on qkv / proj / fc1 / fc2 of its last N built
        # blocks (counted back from the cut block); the pretrained weights stay frozen. Index 0 = off.
        self.trunk_lora_last_n_blocks = [0, 4, 8, 17][0]
        self.trunk_lora_rank = 16
        assert self.trunk_lora_last_n_blocks == 0 or ('dino_v3' in self.bb and self.freeze_bb), 'trunk_lora_last_n_blocks: frozen DINOv3 trunk only'
        # DINOv3 exposes a single feature stage: the block whose output is feat_res3 (stride 16).
        self.dino_v3_out_indices = {'dino_v3_b': (7,), 'dino_v3_l': (16,)}.get(self.bb)  # off: 'dino_v3_l': (17,)

        # Backbone output channels: [res3_channels, res4_channels]
        # For Swin: res3=stage2 (4*C), res4=stage3 (8*C) to match ResNet stride 16/32
        # For DINOv3: all stages have same channels (ViT architecture)
        self.bb_out_channels_collection = {
            'resnet50': [1024, 2048],
            'pvt_v2_b2': [320, 512],
            'swin_v1_l': [768, 1536], 'swin_v1_b': [512, 1024],
            'dino_v3_l': [1024, 1024],
            'dino_v3_b': [768, 768],
        }
        self.bb_out_channels = self.bb_out_channels_collection[self.bb]
        # Stage-1 RoI head on the RoI-pooled feat_res3 (DINOv3 only): 'res4_conv' = DinoRes4Head; 'dino_block' = one pretrained,
        # trainable DINOv3 block after dino_v3_out_indices ('input' prefix). The stage-2 RoI head is always res4_conv.
        self.roi_head_stage1 = 'dino_block' if 'dino_v3' in self.bb else 'res4_conv'
        assert self.roi_head_stage1 in ('res4_conv', 'dino_block'), f'unknown roi_head_stage1 {self.roi_head_stage1}'
        assert 'dino_v3' in self.bb or self.roi_head_stage1 == 'res4_conv', 'roi_head_stage1 dino_block: DINOv3 only'
        # Per stage: names / channels of the pooled features the head returns (both RoI heads return feat_res3 and feat_res4).
        self.roi_head_feats = {stage: ['feat_res3', 'feat_res4'] for stage in (1, 2)}
        self.roi_head_channels = {stage: self.bb_out_channels[:len(names)] for stage, names in self.roi_head_feats.items()}
        # Per stage: the pooled feature the stage's box predictor reads (the head's last output) and its channels.
        self.roi_head_box_feat = {stage: names[-1] for stage, names in self.roi_head_feats.items()}
        self.roi_head_box_channels = {stage: channels[-1] for stage, channels in self.roi_head_channels.items()}
        # SeqNet: stage 2 starts as a deepcopy of stage 1 when stage 1 is res4_conv too.
        self.roi_head_stage2_copies_stage1 = self.roi_head_stage1 == 'res4_conv'

        # Backbone weights
        self.weights_root_dir = os.path.join(base.sys_home_dir, 'weights/cv')
        model_name_to_weights_file = {
            'pvt_v2_b2': 'pvt_v2_b2.pth',
            'swin_v1_l': 'swin_large_patch4_window12_384_22kto1k.pth', 'swin_v1_b': 'swin_base_patch4_window12_384_22kto1k.pth',
            'dino_v3_l': 'vit_large_patch16_dinov3.lvd1689m.pth', 'dino_v3_b': 'vit_base_patch16_dinov3.lvd1689m.pth',
        }
        self.weights = {}
        for model_name, weights_file in model_name_to_weights_file.items():
            if 'dino_v3' in model_name:
                model_name_dir = 'DINOv3-timm'
            elif 'swin_v1' in model_name:
                model_name_dir = 'swin'
            elif 'pvt_v2' in model_name:
                model_name_dir = 'pvt'
            else:
                model_name_dir = ''
            self.weights[model_name] = os.path.join(self.weights_root_dir, model_name_dir, weights_file)

        # Memory optimization settings
        # NOTE: checkpointed segments re-run their forward during backward, so BatchNorm running
        # stats are EMA-updated twice per step while this is ON (effective momentum ~2x).
        self.gradient_checkpointing = False  # Save ~30-40% memory, slightly slower
        self.SDPA_enabled = True  # Use PyTorch scaled dot product attention

        # Multi-part matching settings (MultiPartSpliter, models/modules/parts.py): a part head runs on the RoI
        # feature map, then each granularity is max-pooled into horizontal stripes -> one embedding per stripe.
        self.multi_part_matching = True
        # One part head shared by all granularities: the pretrained, trainable DINOv3 block(s) right after dino_v3_out_indices
        # (input-layer cls / register prefix) on a DINOv3 backbone, else one ImageNet ResNet-50 layer4 (MGN-style, 2048-d).
        self.mps_head = 'dino_block' if 'dino_v3' in self.bb else 'resnet_layer4'
        self.mps_dino_blocks = 2          # 'dino_block' only: how many consecutive trunk blocks the head continues; off: 1
        assert self.mps_dino_blocks >= 1, 'a dino_block MPM head needs at least one block'
        # On: the MPM head's first block is the stage-1 dino_block head's block object (trained by the detection and re-ID
        # losses; cls / register tokens, RoPE and later blocks stay per head). Default: on iff both heads are dino_block.
        self.mps_share_s1_block = self.multi_part_matching and self.roi_head_stage1 == 'dino_block' and self.mps_head == 'dino_block'  # off: False
        assert not self.mps_share_s1_block or (self.multi_part_matching and self.roi_head_stage1 == 'dino_block' and
                                               self.mps_head == 'dino_block'), 'mps_share_s1_block needs dino_block stage-1 and MPM heads'
        self.mps_parts_per_granularity = [1, 2, 3]   # stripes per granularity on the one shared head; [1, 1, 1] = three global stripes, no split
        self.mps_num_parts = sum(self.mps_parts_per_granularity)
        self.mps_norm_len = [384, 192, 96][0] // self.mps_num_parts  # off: index 1
        self.mps_channels = 2048 if self.mps_head == 'resnet_layer4' else self.bb_out_channels[0]
        # Part feature names in embedding order; a granularity with a single stripe keeps the bare name.
        self.mps_feat_names = [name for i, n in enumerate(self.mps_parts_per_granularity, 1) for name in
                               ([f'feat_granularity_{i}'] if n == 1 else [f'feat_granularity_{i}_horizon_{j}' for j in range(1, n + 1)])]

        # SeqNet second stage (glcnet.py SeqRoIHeads): re-pool the RoI maps on the stage-1 refined boxes, run the stage-2
        # RoI head (reid_head) and regress the boxes again (BBoxRegressor). Test scores are stage-1.
        # On: the re-ID embedding drops the NAE segment of the stage-2 head's feat_res3 (its max-pooled RoI input); reid_head
        # still runs and the second box regression still reads feat_res4.
        self.reid_emb_drop_res3 = True  # off: False
        nae_widths = [256, 128]     # NAE widths of the stage-2 head's feat_res3 / feat_res4
        nae_keep = [not (self.reid_emb_drop_res3 and name == 'feat_res3') for name in self.roi_head_feats[2]]
        self.nae_feat_names = [x for x, keep in zip(self.roi_head_feats[2], nae_keep) if keep]
        self.nae_in_channels = [x for x, keep in zip(self.roi_head_channels[2], nae_keep) if keep]
        self.nae_dims = [x for x, keep in zip(nae_widths, nae_keep) if keep]
        # (in channels, width) per dropped segment: NAE builds its projector first and discards it, so the kept projectors
        # draw the same initial values as with the switch off (feat_res3 is the first segment).
        self.nae_discarded = [(c, w) for c, w, keep in zip(self.roi_head_channels[2], nae_widths, nae_keep) if not keep]
        # Training only: the stage-2 heads (MPM, reid_head, BBoxRegressor, NAE) see only the positive boxes of the stage-2
        # sample; loss_box_reg still divides by the full sample size. Test path unchanged.
        self.s2_pos_only = True
        # Companion segments appended to every embedding, [e ; sqrt(gamma_s) z_s per segment] (glcnet.py SeqRoIHeads): z_s is the
        # L2-normalised polynomial-kernel map of the frame's other people ('all') or of the near ones ('near').
        self.companion_segments = ['all', 'near']  # off: []
        self.companion_degree = 3           # phi with <phi(a), phi(b)> == (a . b) ** companion_degree
        self.companion_rank = 24            # rank of the projection R (LUT PCA, refreshed at every epoch end)
        self.companion_gamma_bias = 1.75    # learnt gamma = softplus(logit - bias)
        self.companion_near_dx_over_h = 1.5
        self.companion_near_log_h_ratio = 0.2
        assert len(set(self.companion_segments)) == len(self.companion_segments) and \
            set(self.companion_segments) <= {'all', 'near'}, f'bad companion_segments {self.companion_segments}'
        assert self.companion_degree >= 1, 'bad companion_degree'
        assert self.companion_rank <= base.lut_size, 'companion_rank exceeds the LUT size'
        self.companion_enabled = len(self.companion_segments) > 0
        self.companion_segment_len = math.comb(self.companion_rank + self.companion_degree - 1, self.companion_degree)
        self.companion_embedding_len = len(self.companion_segments) * self.companion_segment_len
        # torchvision's pooler samples with roi_align(aligned=False), a half-cell (8 px) offset; 'all' pools every RoI with
        # aligned=True (both RoI heads, MPM, GT and query boxes).
        self.roi_align_aligned_scope = 'all'  # off: 'none'
        assert self.roi_align_aligned_scope in ('none', 'all'), f'bad roi_align_aligned_scope {self.roi_align_aligned_scope}'
        # Stage-2 RoI head (reid_head = DinoRes4Head) conv kernel, stride 2 either way: 3 = 3x3; 1 = per-token linear on the
        # stride-2 token grid. A res4_conv stage 1 is a DinoRes4Head too, so 1 needs (and the default follows) dino_block.
        self.s2_head_conv_k = 1 if self.roi_head_stage1 == 'dino_block' else 3  # off: 3
        assert self.s2_head_conv_k == 3 or self.roi_head_stage1 == 'dino_block', 's2_head_conv_k != 3 needs roi_head_stage1 dino_block'

        # RPN settings
        self.rpn_nms_thresh = 0.7
        self.rpn_batch_size_train = 256
        self.rpn_pos_frac_train = 0.5
        self.rpn_pos_thresh_train = 0.7
        self.rpn_neg_thresh_train = 0.3
        self.rpn_pre_nms_topn_train = 12000
        self.rpn_pre_nms_topn_test = 6000
        self.rpn_post_nms_topn_train = 2000
        self.rpn_post_nms_topn_test = 100  # off: 300

        # ROI Head settings
        self.roi_head_bn_neck = True
        self.roi_head_batch_size_train = 128
        self.roi_head_pos_frac_train = 0.5
        self.roi_head_pos_thresh_train = 0.5
        self.roi_head_neg_thresh_train = 0.5
        self.roi_head_score_thresh_test = 0.5
        self.roi_head_nms_thresh_test = 0.4
        # Post-box NMS uses a higher threshold than proposal NMS: refined boxes have higher
        # mutual IoU, so a looser threshold is needed (see glcnet.py postprocess_boxes).
        self.roi_head_post_box_nms_thresh_test = 0.5
        # Minimum box edge length (px) to keep after post-box decoding (remove_small_boxes).
        self.roi_head_post_box_min_size = 0.1
        self.roi_head_detections_per_image_test = 300
        # RoI-align pooling geometry (consumed by box_roi_pool and aligned_roi_pool in glcnet.py).
        self.roi_pool_output_size = 14
        self.roi_pool_sampling_ratio = 2
        self.roi_pool_spatial_scale = 1 / 16  # feat_res3 is stride 16 for every backbone; read only by the aligned pooling
