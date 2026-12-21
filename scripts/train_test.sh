#!/bin/bash
# Usage: ./scripts/train_test.sh <train_gpus> <N_RUNS> <task_name>      e.g. ./scripts/train_test.sh 0 2 exp1
# Trains N_RUNS runs one after another, stops at the first failed one; train.py writes each run's eval_results.jsonl row.
set -e
[ $# -eq 3 ] && [ -n "${3}" ] || { echo "Usage: $0 <train_gpus> <N_RUNS> <task_name>" >&2; exit 2; }
devices=${1:-"0"} && devices=${devices%%,} && devices=${devices##,}
N_RUNS=${2:-1}
task_name=${3}

echo "[train_test] host=$(hostname) train GPUs=${devices} N_RUNS=${N_RUNS} task_name=${task_name}"
for run_id in $(seq 0 $((N_RUNS - 1))); do
    # Run names <task_name>, <task_name>_1, ...; not via $( [ ] && echo ): that returns 1 at run 0 and set -e would exit.
    method=${task_name}; [ "${run_id}" -eq 0 ] || method=${task_name}_${run_id}
    bash scripts/train.sh "${devices}" "${method}" || { st=$?; echo "[train_test] train ${method} failed (${st})." >&2; exit ${st}; }
done
