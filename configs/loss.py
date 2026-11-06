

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

        # Detection loss weights
        self.lw_rpn_reg = 1
        self.lw_rpn_cls = 1
        self.lw_proposal_reg = 10
        self.lw_proposal_cls = 1
        self.lw_box_reg = 1
        self.lw_box_reid = 1
        self.lw_box_reid_xbm = 1
