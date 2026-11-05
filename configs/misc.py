

class ConfigMisc:
    def __init__(self, base) -> None:
        # Device settings
        self.device = ['cuda', 'cpu'][0]
        # CPU cores of the standard training environment (Peng, 2026-11-02): the per-GPU rjob request (scripts/sub.sh)
        # and the evaluation ranking pool (eval_func.CPU_COUNT) both follow it. Execution-only, so not in the digest.
        self.cpu_cores = 16

        # Reproducibility
        self.seed = 1

        # Evaluation settings
        self.eval_period = 1
        self.eval_use_gt = False

        # Logging settings
        self.disp_period = 500
        self.tf_board = False
        # off = no epoch_best.pth is written; the best epoch is still tracked and its row still goes to eval_results.jsonl
        self.save_best_ckpt = False

        # Structured result logging: epochs_eval.jsonl (one row per training-time eval) and eval_results.jsonl (the run's
        # best-epoch row written by train.py, plus standalone eval.py rows). Off = no rows, and a zero-score run exits 0.
        self.results_log_enabled = True

        # Qualitative dump (per-query top-K gallery boxes, visualization only); only standalone eval.py writes it.
        self.vis_dump_enabled = False
        self.vis_dump_top_k = 10
