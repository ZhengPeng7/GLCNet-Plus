import math
import os


class ConfigModel:
    def __init__(self, base) -> None:
        # Backbone settings
        self.bb = ['dino_v3_s', 'dino_v3_s_plus', 'dino_v3_b', 'dino_v3_l', 'dino_v3_h_plus', 'dino_v3_7b'][3]
        # Trunk cut (0-based block whose output is feat_res3), one per rule: 'round_0.7_depth' = the trunk keeps its first
        # round(0.7 * depth) blocks; 'birefnet_v2_stage_3_end' = BiRefNet-V2's third stage end. Only DINOv3-L's cut was compared (16 vs 17).
        dino_v3_cut_rules = ['round_0.7_depth', 'birefnet_v2_stage_3_end']
        self.dino_v3_trunk_cut_rule = dino_v3_cut_rules[0]  # other rule: index 1 (DINOv3-L: cut 17)
        # Per DINOv3 size: timm model (weights '<model>.pth'), width, cut under each rule above.
        dino_v3_sizes = {
            'dino_v3_s': ('vit_small_patch16_dinov3.lvd1689m', 384, (7, 7)),
            'dino_v3_s_plus': ('vit_small_plus_patch16_dinov3.lvd1689m', 384, (7, 7)),
            'dino_v3_b': ('vit_base_patch16_dinov3.lvd1689m', 768, (7, 7)),
            'dino_v3_l': ('vit_large_patch16_dinov3.lvd1689m', 1024, (16, 17)),
            'dino_v3_h_plus': ('vit_huge_plus_patch16_dinov3.lvd1689m', 1280, (21, 23)),
            'dino_v3_7b': ('vit_7b_patch16_dinov3.lvd1689m', 4096, (27, 29)),
        }
        self.dino_v3_timm_name, bb_width, bb_cut_per_rule = dino_v3_sizes[self.bb]
        bb_out_index = bb_cut_per_rule[dino_v3_cut_rules.index(self.dino_v3_trunk_cut_rule)]
        # The DINOv3 trunk is frozen as a whole (build_backbone); trunk LoRA below is its only trainable part.
        self.freeze_bb = True
        # Trunk LoRA on the frozen DINOv3 trunk: trainable rank-r updates on every attention / MLP Linear of its last N built blocks
        # (counted back from the cut block); pretrained weights stay frozen. Index 0 = off, 2 = the later half (floor), 3 = all built.
        self.trunk_lora_last_n_blocks = [0, 4, (bb_out_index + 1) // 2, bb_out_index + 1][2]  # off: index 0
        self.trunk_lora_rank = 16
        assert self.trunk_lora_last_n_blocks == 0 or self.freeze_bb, 'trunk_lora_last_n_blocks: frozen trunk only'
        # DINOv3 exposes a single feature stage: the block whose output is feat_res3 (stride 16); the trunk builds blocks
        # 0..it and the dino_block RoI / MPM heads continue from the next one (models/modules/parts.py DinoBlockHead).
        self.dino_v3_out_indices = (bb_out_index,)
        # Training only: the backbone runs on each image at its own size padded to the transform's size_divisible (the test-time
        # batch-1 input); each feature map goes top-left on the batch's feature canvas, zeros elsewhere (glcnet.py).
        self.frozen_trunk_runs_on_each_image_without_batch_padding = True  # off: False

        # Backbone output channels: [res3_channels, res4_channels]; a ViT keeps one width.
        self.bb_out_channels = [bb_width, bb_width]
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
        self.weights = {}
        for model_name, (timm_name, _, _) in dino_v3_sizes.items():
            self.weights[model_name] = os.path.join(self.weights_root_dir, 'DINOv3-timm', f'{timm_name}.pth')

        # Memory optimization settings
        # NOTE: checkpointed segments re-run their forward during backward, so BatchNorm running
        # stats are EMA-updated twice per step while this is ON (effective momentum ~2x).
        self.gradient_checkpointing = False  # trades training speed for activation memory

        # Multi-part matching settings (MultiPartSpliter, models/modules/parts.py): a part head runs on the RoI
        # feature map, then each granularity is max-pooled into horizontal stripes -> one embedding per stripe.
        self.multi_part_matching = True
        # One part head shared by all granularities: the pretrained, trainable DINOv3 block(s) right after dino_v3_out_indices
        # (input-layer cls / register prefix) on a DINOv3 backbone.
        self.mps_head = 'dino_block'
        self.mps_dino_blocks = 2          # 'dino_block' only: how many consecutive trunk blocks the head continues
        assert self.mps_dino_blocks >= 1, 'a dino_block MPM head needs at least one block'
        # On: the MPM head's first block is the stage-1 dino_block head's block object (trained by the detection and re-ID
        # losses; cls / register tokens, RoPE and later blocks stay per head). Default: on iff both heads are dino_block.
        self.mps_share_s1_block = self.multi_part_matching and self.roi_head_stage1 == 'dino_block' and self.mps_head == 'dino_block'  # off: False
        assert not self.mps_share_s1_block or (self.multi_part_matching and self.roi_head_stage1 == 'dino_block' and
                                               self.mps_head == 'dino_block'), 'mps_share_s1_block needs dino_block stage-1 and MPM heads'
        self.mps_parts_per_granularity = [1, 2, 3]   # stripes per granularity on the one shared head; [1, 1, 1] = three global stripes, no split
        self.mps_num_parts = sum(self.mps_parts_per_granularity)
        self.mps_norm_len = [384, 192, 96][0] // self.mps_num_parts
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
        # Test-time companion segments appended to every embedding, [e ; sqrt(gamma) z_s per segment] (glcnet.py SeqRoIHeads): z_s is the
        # L2-normalised polynomial-kernel map of the frame's other people ('all') or of them weighted by nearness ('near'); no training loss uses them.
        self.companion_segments = ['all', 'near']  # off: []
        self.companion_degree = 3           # phi with <phi(a), phi(b)> == (a . b) ** companion_degree
        self.companion_rank = 24            # rank of the projection R (LUT PCA, refreshed at every epoch end)
        self.companion_gamma = 0.16         # weight of each segment's dot product in the test score (each segment times sqrt = 0.4)
        self.companion_near_dx_over_h = 1.5
        self.companion_near_log_h_ratio = 0.2
        # 'near' weight, dx = |centre x offset| / own height, r = |log height ratio|, (a, b) = the two values above: 'hard_threshold' =
        # 1 if dx < a and r < b else 0; 'exponential_decay' = 2 ** -(dx / a) * 2 ** -(r / b).
        self.companion_near_weighting = 'exponential_decay'  # off: 'hard_threshold'
        assert self.companion_near_weighting in ('hard_threshold', 'exponential_decay'), f'bad companion_near_weighting {self.companion_near_weighting!r}'
        assert len(set(self.companion_segments)) == len(self.companion_segments) and \
            set(self.companion_segments) <= {'all', 'near'}, f'bad companion_segments {self.companion_segments}'
        assert self.companion_degree >= 1, 'bad companion_degree'
        assert self.companion_rank <= base.lut_size, 'companion_rank exceeds the LUT size'
        self.companion_enabled = len(self.companion_segments) > 0
        self.companion_segment_len = math.comb(self.companion_rank + self.companion_degree - 1, self.companion_degree)
        self.companion_embedding_len = len(self.companion_segments) * self.companion_segment_len
        # Scene context (frame-level external context): 'none' = off; 'glcnet_original_ungated' = the arXiv-era GLCNet scene context
        # (models/modules/scene_context_original.py): one vector per frame, one more NAE segment of the self embedding.
        self.scene_context = 'glcnet_original_ungated'  # off: 'none'
        assert self.scene_context in ('none', 'glcnet_original_ungated'), f'bad scene_context {self.scene_context!r}'
        if self.scene_context != 'none':
            self.scene_context_len = self.bb_out_channels[0]  # pooled scene feature = feat_res3 channels
            self.nae_feat_names = self.nae_feat_names + ['cxt_scene']
            self.nae_in_channels = self.nae_in_channels + [self.scene_context_len]
            self.nae_dims = self.nae_dims + [128]
            # Self-embedding columns [start, end) of the scene context segment: the NAE segments lead, in nae_feat_names order.
            scene_index = self.nae_feat_names.index('cxt_scene')
            self.scene_context_columns = (sum(self.nae_dims[:scene_index]), sum(self.nae_dims[:scene_index + 1]))
        # The scene extractor's three 3x3 convs become 1x1 convs (padding 0); channels, BN, ReLU and the max pool unchanged.
        self.scene_extractor_pointwise_convs = self.scene_context != 'none'  # off: False
        assert not self.scene_extractor_pointwise_convs or self.scene_context != 'none', 'scene_extractor_pointwise_convs needs scene_context'
        # Companion vectors ignore the scene context segment: refresh_companion_basis fits R on the LUT with scene_context_columns
        # zeroed and zeroes R there, so the projection never reads them (glcnet.py). Default: on iff scene context is on.
        self.companion_ignores_scene_context_segment = self.scene_context != 'none'  # off: False
        assert not self.companion_ignores_scene_context_segment or self.scene_context != 'none', 'companion_ignores_scene_context_segment needs scene_context'
        # Test-time similarity only (eval_func.py PRW / protocol searches, in-training evals too; training losses unchanged):
        # s = s_self + sum_k s_k * sigmoid(kappa * (s_self - margin)) over [self | companion segments]; off = plain dot.
        self.ctx_confirm_only_gating_test = False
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
        self.rpn_post_nms_topn_test = 100  # GLCNet: 300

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
