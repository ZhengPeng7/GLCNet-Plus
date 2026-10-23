#!/bin/bash
# Remove training/eval/cache artifacts (never tracked by git). Run dirs under ckpts/ also hold
# their logs (training.log, tf_log/, eval_*.log), JSONL rows and eval_cache.pth, removed with them.
rm -rf __pycache__ */__pycache__ */*/__pycache__

# Train / eval outputs
rm -rf ckpts/ .eval_done.*/
rm -rf vis/

# Inference result images (demo.py / infer.sh)
rm -rf e_preds/

# Logs / core dumps
rm -f *.out nohup.out* nohup.log* slurm* core-*-python-*

clear 2>/dev/null || true
