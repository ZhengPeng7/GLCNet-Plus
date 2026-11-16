import math
import os


class ConfigModel:
    def __init__(self, base) -> None:
        # Backbone settings
        self.bb = ['dino_v3_b', 'dino_v3_l'][1]
        # The DINOv3 trunk is frozen as a whole (build_backbone); trunk LoRA below is its only trainable part.
        self.freeze_bb = True
        # Trunk LoRA on the frozen DINOv3 trunk: trainable rank-r updates on qkv / proj / fc1 / fc2 of its last N built
        # blocks (counted back from the cut block); the pretrained weights stay frozen. Index 0 = off.
        self.trunk_lora_last_n_blocks = [0, 4, 8, 17][0]
        self.trunk_lora_rank = 16
        assert self.trunk_lora_last_n_blocks == 0 or self.freeze_bb, 'trunk_lora_last_n_blocks: frozen trunk only'
        # DINOv3 exposes a single feature stage: the block whose output is feat_res3 (stride 16).
        self.dino_v3_out_indices = {'dino_v3_b': (7,), 'dino_v3_l': (16,)}.get(self.bb)  # off: 'dino_v3_l': (17,)

        # Backbone output channels: [res3_channels, res4_channels]
        # For DINOv3: all stages have same channels (ViT architecture)
        self.bb_out_channels_collection = {
            'dino_v3_l': [1024, 1024],
            'dino_v3_b': [768, 768],
        }
        self.bb_out_channels = self.bb_out_channels_collection[self.bb]
        # Stage-1 RoI head on the RoI-pooled feat_res3 (DINOv3 only): 'res4_conv' = DinoRes4Head; 'dino_block' = one pretrained,
        # trainable DINOv3 block after dino_v3_out_indices ('input' prefix). The stage-2 RoI head is always res4_conv.
        self.roi_head_stage1 = 'dino_block'
        assert self.roi_head_stage1 in ('res4_conv', 'dino_block'), f'unknown roi_head_stage1 {self.roi_head_stage1}'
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
            'dino_v3_l': 'vit_large_patch16_dinov3.lvd1689m.pth', 'dino_v3_b': 'vit_base_patch16_dinov3.lvd1689m.pth',
        }
        self.weights = {}
        for model_name, weights_file in model_name_to_weights_file.items():
            self.weights[model_name] = os.path.join(self.weights_root_dir, 'DINOv3-timm', weights_file)

        # Memory optimization settings
        # NOTE: checkpointed segments re-run their forward during backward, so BatchNorm running
        # stats are EMA-updated twice per step while this is ON (effective momentum ~2x).
        self.gradient_checkpointing = False  # Save ~30-40% memory, slightly slower

        # Multi-part matching settings (MultiPartSpliter, models/modules/parts.py): a part head runs on the RoI
        # feature map, then each granularity is max-pooled into horizontal stripes -> one embedding per stripe.
        self.multi_part_matching = True
        # One part head shared by all granularities: the pretrained, trainable DINOv3 block(s) right after dino_v3_out_indices
        # (input-layer cls / register prefix) on a DINOv3 backbone.
        self.mps_head = 'dino_block'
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
        self.mps_channels = self.bb_out_channels[0]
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
        # Scene context (frame-level external context): no method is implemented; a new scene context method plugs in here.
        self.scene_context = 'none'
        assert self.scene_context == 'none', f"scene_context = {self.scene_context!r}: no scene context method is implemented, only 'none'"
        # Test-time similarity only (eval_func.py PRW / protocol searches, in-training evals too; training losses unchanged):
        # s = s_self + sum_k s_k * sigmoid(kappa * (s_self - margin)) over [self | companion segments]; off = plain dot.
        self.ctx_confirm_only_gating_test = True  # off: False
        self.ctx_confirm_only_kappa = 10.0
        self.ctx_confirm_only_margin = 0.3
        self.ctx_confirm_only_seg_lens = [sum(self.nae_dims) + int(self.multi_part_matching) * self.mps_num_parts * self.mps_norm_len] + \
            [self.companion_segment_len] * len(self.companion_segments)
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
        self.roi_pool_spatial_scale = 1 / 16  # feat_res3 is stride 16 for every backbone; read by the aligned pooling and the nearest-token MPM input
        # MPM input: 'bilinear' = the stage-2 RoI grid shared with reid_head; 'nearest_token' = per cell the raw trunk token under
        # the cell centre (roi_align aligned=True convention); reid_head and the second box regression keep the bilinear grid.
        self.mps_roi_sampling = 'nearest_token'  # off: 'bilinear'
        assert self.mps_roi_sampling in ('bilinear', 'nearest_token'), f'bad mps_roi_sampling {self.mps_roi_sampling}'
        assert self.mps_roi_sampling == 'bilinear' or self.multi_part_matching, 'mps_roi_sampling acts on the MPM head (multi_part_matching)'

        # The erase (training only) acts on this share of the stage-2 labelled boxes, drawn by its own generator.
        self.occl_box_frac = 0.5
        # Erase: a random token rectangle of the box's RoI grid takes the mean of its other tokens, in place before every stage-2
        # head; the box keeps its identity target and its LUT write.
        self.occl_feat_erase = True  # off: False
        self.occl_erase_area = (0.1, 0.4)   # rectangle area as a share of the RoI grid
        self.occl_erase_max_aspect = 3.0    # rectangle h / w is log-uniform in [1 / max, max]
        assert not self.occl_feat_erase or self.s2_pos_only, 'occl_feat_erase: s2_pos_only boxes'
