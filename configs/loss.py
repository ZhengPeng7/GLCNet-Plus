

class ConfigLoss:
    def __init__(self, base) -> None:
        # OIM Loss settings (cq_size is defined per-task in task.py)
        self.oim_momentum = 0.5
        self.oim_scalar = 20.0  # off: 30.0
        # Cross-batch memory of per-(identity, frame) embeddings + multi-positive loss (losses/xbm.py). Not multi-GPU
        # compatible (each process keeps its own queue; asserts under DDP): turn it off for multi-GPU training.
        self.oim_xbm_multi_pos = True  # single GPU only (see above); off: False
        self.xbm_size = 4096
        self.xbm_start_epoch = base.warmup_epochs + 1  # the loss joins after LR warmup; the queue fills from step 1
        # xbm entries = the GT (exact) box of each (identity, frame), anchors = labeled non-GT (loose) boxes only.
        self.xbm_exact_memory = self.oim_xbm_multi_pos  # off: False
        assert self.oim_xbm_multi_pos or not self.xbm_exact_memory, 'xbm_exact_memory needs the xbm queue (oim_xbm_multi_pos)'
        # LambdaRank term with exact AP-swap pair weights on the xbm queue, added to the multi-positive loss (losses/xbm.py);
        # kappa = oim_scalar, weight = lw_box_reid_xbm. Follows oim_xbm_multi_pos, so turning xbm off turns it off too.
        self.xbm_lambda_ap = self.oim_xbm_multi_pos  # off: False
        assert self.oim_xbm_multi_pos or not self.xbm_lambda_ap, 'xbm_lambda_ap needs the xbm queue (oim_xbm_multi_pos)'
        # KL of the anchor's softmax over the other LUT identities to the mean of that distribution over its identity's xbm entries
        # from another scene cluster (teacher detached); weight ramps 0 -> 1 over xbm_profile_kd_ramp_epochs from xbm_start_epoch.
        self.xbm_scene_cluster_profile_kd_weight = 1.0  # off: 0.0
        self.xbm_profile_kd_ramp_epochs = 1
        assert self.oim_xbm_multi_pos or not self.xbm_scene_cluster_profile_kd_weight, 'the profile KD reads the xbm queue'
        # Scene clusters (models/modules/scene_cluster.py): before training, train.py k-means (seeded) the training frames'
        # L2-normalised mean valid feat_res3 token into scene_cluster_k centroids, a model buffer; a frame takes its nearest centroid.
        self.scene_cluster_k = {'PRW': 6, 'CUHK-SYSU': 16}.get(base.task)  # no cluster count has been chosen for MVN
        self.scene_clusters_enabled = self.xbm_scene_cluster_profile_kd_weight > 0
        assert not self.scene_clusters_enabled or self.scene_cluster_k is not None, \
            f'scene clusters: no scene_cluster_k for task {base.task} (set one above, or xbm_scene_cluster_profile_kd_weight = 0.0)'

        # Detection loss weights
        self.lw_rpn_reg = 1
        self.lw_rpn_cls = 1
        self.lw_proposal_reg = 10
        self.lw_proposal_cls = 1
        self.lw_box_reg = 1
        self.lw_box_reid = 1
        self.lw_box_reid_xbm = 1
