

class ConfigMisc:
    def __init__(self, base) -> None:
        # Device settings
        self.device = ['cuda', 'cpu'][0]
        # CPU cores per GPU, the size of the evaluation ranking pool (eval_func.CPU_COUNT): set it to your machine's.
        # Execution-only, so not in the digest.
        self.cpu_cores = 16

        # Reproducibility
        self.seed = 1

        # Evaluation settings
        self.eval_period = 1
        self.eval_use_gt = False
        # Several processes: each extracts a share of the test images with the main process's state; the main process ranks them.
        # Training and metrics are bit-for-bit those of off (the other processes' CPU generators are put back): not in the digest.
        self.eval_on_all_processes = True  # off: False
        # Standalone inference (eval.py, demo.py): bf16 weights in the compute-heavy networks and no autocast, whatever mixed_precision
        # says; detection geometry stays float32 (glcnet.py GLCNet.use_bf16_weights_for_inference). Off: eval.py autocast, demo.py float32.
        self.inference_with_bf16_weights_without_autocast = True  # off: False
        # CUDA only: CPUs without native bf16 support run bf16 matrix products far slower, so a CPU device keeps the off behaviour.
        self.inference_with_bf16_weights_without_autocast_in_effect = self.inference_with_bf16_weights_without_autocast and self.device == 'cuda'

        # Logging settings
        self.disp_period = 500
        self.tf_board = False
        # On: evaluate only the last epoch, after saving its weights as epoch_last.pth, and report it; eval_start_epoch, eval_period
        # and save_best_ckpt are unused. Off: evaluate from eval_start_epoch every eval_period epochs and the last; report the best.
        self.eval_only_last_ckpt = True  # off: False
        # Read with eval_only_last_ckpt off only. off = no epoch_best.pth is written; the best epoch is still tracked and its row
        # still goes to eval_results.jsonl
        self.save_best_ckpt = True  # off: False

        # Structured result logging: epochs_eval.jsonl (one row per training-time eval) and eval_results.jsonl (the run's
        # result row written by train.py, plus standalone eval.py rows). Off = no rows, and a zero-score run exits 0.
        self.results_log_enabled = True

        # Qualitative dump (per-query top-K gallery boxes, visualization only); only standalone eval.py writes it.
        self.vis_dump_enabled = False
        self.vis_dump_top_k = 10
