#!/bin/bash
# Usage: ./scripts/train_test.sh [train_gpus] [N_RUNS] [task_name]      e.g. ./scripts/train_test.sh 0 2 $(basename "$(pwd)")
# Trains N_RUNS runs one after another, stops at the first failed one; train.py writes each run's eval_results.jsonl row.
set -e
[ $# -le 3 ] || { echo "Usage: $0 [train_gpus] [N_RUNS] [task_name]" >&2; exit 2; }
devices=${1:-"0"} && devices=${devices%%,} && devices=${devices##,}
N_RUNS=${2:-1}
task_name=${3:-$(basename "$(pwd)")}
# RJOB_RECREATED_ATTEMPT=1 (scripts/sub_inner.sh, re-created idle attempt): runs that sub_idle_prepare_attempt.sh kept
# because their training had finished are skipped.
recreated_task=""; [ "${RJOB_RECREATED_ATTEMPT:-0}" = 1 ] && recreated_task=$(python3 -m configs --print_task)

echo "[train_test] host=$(hostname) train GPUs=${devices} N_RUNS=${N_RUNS} task_name=${task_name}"
for run_id in $(seq 0 $((N_RUNS - 1))); do
    # Run names <task_name>, <task_name>_1, ...; not via $( [ ] && echo ): that returns 1 at run 0 and set -e would exit.
    method=${task_name}; [ "${run_id}" -eq 0 ] || method=${task_name}_${run_id}
    # train.py prints "Total training time" only after its last epoch and after the run's result row.
    if [ -n "${recreated_task}" ] && grep -qs '^Total training time' "ckpts/${method}_${recreated_task}/training.log"; then
        echo "[train_test] train ${method}: training already finished in ckpts/${method}_${recreated_task}, skipped"
    else
        bash scripts/train.sh "${devices}" "${method}" || { st=$?; echo "[train_test] train ${method} failed (${st})." >&2; exit ${st}; }
    fi
done
