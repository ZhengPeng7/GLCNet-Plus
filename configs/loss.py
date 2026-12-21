

class ConfigLoss:
    def __init__(self, base) -> None:
        # Loss dashboard: every training loss term by its loss_dict / training.log name -> weight; the total loss is the weighted sum.
        # 0 = off: a re-ID row is not computed and a memory no row uses is not built; a detection row is left out of the total.
        self.loss_weights = {
            # Detection: torchvision RPN, stage-1 Faster R-CNN head and stage-2 box regressor (losses/det.py)
            'loss_rpn_reg': 1,                  # RPN anchor box regression (smooth L1)
            'loss_rpn_cls': 1,                  # RPN objectness (binary cross-entropy)
            'loss_proposal_reg': 10,            # stage-1 box regression (smooth L1)
            'loss_proposal_cls': 1,             # stage-1 person / background cross-entropy
            'loss_box_reg': 1,                  # stage-2 (second) box regression (smooth L1)
            # Re-ID on the OIM memory (losses/oim.py): LUT of labeled identities + circular queue (CQ) of unlabeled boxes (oim_unlabeled_circular_queue)
            'loss_box_reid': 1,                 # OIM: softmax over [LUT; CQ]
            'loss_box_reid_cosface': 0,         # the same softmax, own-identity logit lowered by oim_scalar * reid_cosface_margin (CosFace)
            # Re-ID on the xbm queue (losses/xbm.py), one entry per (identity, frame); the queue is built iff one of these three rows
            # is > 0. Under several processes every rank's queue holds all ranks' entries.
            'loss_box_reid_xbm': 1,             # multi-positive softmax over the queue; off: 0
            'loss_box_reid_xbm_lambda_ap': 1,   # LambdaRank with exact AP-swap pair weights over the queue; off: 0
            'loss_box_reid_xbm_triplet': 0,     # triplet over the queue: hardest positive vs hardest negative cosine, margin reid_triplet_margin
        }
        assert all(w >= 0 for w in self.loss_weights.values()), f'loss_weights: negative or NaN weight in {self.loss_weights}'
        # Memories, each built iff one of its rows is on; the group-context segments (configs/model.py) read the OIM memory's LUT.
        w = self.loss_weights
        self.oim_enabled = w['loss_box_reid'] > 0 or w['loss_box_reid_cosface'] > 0
        self.xbm_enabled = w['loss_box_reid_xbm'] > 0 or w['loss_box_reid_xbm_lambda_ap'] > 0 or w['loss_box_reid_xbm_triplet'] > 0
        assert self.oim_enabled or not base.companion_enabled, ('group context (companion_segments) reads the OIM LUT (mean row, PCA basis): '
                                                                 'set loss_box_reid or loss_box_reid_cosface > 0, or companion_segments = []')

        # OIM memory; oim_scalar also scales the multi-positive and LambdaAP logits on the xbm queue.
        self.oim_momentum = 0.5
        self.oim_scalar = 20.0  # GLCNet: 30.0
        self.reid_cosface_margin = 0.35
        # Circular queue of unlabeled boxes in the OIM memory: on = its cq_size rows (per dataset, configs/task.py) are extra negative
        # classes of the OIM softmax; off = 0 rows, unlabeled boxes only enter the cross-entropy as ignore_index.
        self.oim_unlabeled_circular_queue = False
        self.cq_size = base.dataset_settings[base.task]['cq_size'] if self.oim_unlabeled_circular_queue else 0
        assert self.oim_enabled or not self.oim_unlabeled_circular_queue
        assert not self.oim_unlabeled_circular_queue or self.cq_size > 0
        # xbm queue
        self.xbm_size = 4096
        self.xbm_start_epoch = base.warmup_epochs + 1  # the queue rows join after LR warmup; the queue fills from step 1
        # xbm entries = the GT (exact) box of each (identity, frame), anchors = labeled non-GT (loose) boxes only.
        self.xbm_exact_memory = self.xbm_enabled  # off: False
        assert self.xbm_enabled or not self.xbm_exact_memory, \
            'xbm_exact_memory needs the xbm queue: loss_box_reid_xbm, loss_box_reid_xbm_lambda_ap or loss_box_reid_xbm_triplet > 0'
        self.reid_triplet_margin = 0.3
