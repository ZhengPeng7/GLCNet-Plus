

class ConfigMisc:
    def __init__(self, base) -> None:
        # Device settings
        self.device = ['cuda', 'cpu'][0]

        # Reproducibility
        self.seed = 1

        # Evaluation settings
        self.eval_period = 1
        self.eval_use_gt = False

        # Logging settings
        self.disp_period = 500
        self.tf_board = True

        # Structured result logging: one JSONL record per evaluation, written next to the
        # checkpoints. Purely additive output -- it changes no metric and no model state.
        self.results_log_enabled = True

        # Qualitative dump (per-query top-K gallery boxes, visualization only); only standalone eval.py writes it.
        self.vis_dump_enabled = False
        self.vis_dump_top_k = 10
