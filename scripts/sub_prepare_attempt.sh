#!/bin/bash
# Runs INSIDE the cluster job, from sub_inner.sh (RJOB_MODE=idle only), before training. Makes a re-created attempt
# of the same job (platform restart after a preemption or a pod failure) start from a consistent state:
#   - FAILED_console_rjob_<task_name>_*.txt present -> the previous attempt failed on its own: exit 3 (do not retry);
#   - older console logs, all of this rjob job       -> the previous attempt was killed: archive its records into
#                                                       <cell>/preempted_attempt_<stamp>/; a run dir whose training.log
#                                                       has no "Total training time" line (train.py writes it only after
#                                                       the last epoch) is removed and trained again from scratch (never
#                                                       resumed); a run dir with that line is kept and its eval logs are
#                                                       copied into the archive (a recorded row keeps its log; a redone
#                                                       evaluation overwrites it), train_test.sh then skips its training
#                                                       and only evaluates it; exit 4 (re-created attempt);
#   - anything else (first attempt, another job's)   -> touch nothing, exit 0 (train.sh's run-dir guard decides).
# Usage: KUBEBRAIN_RJOB_NAME=<job> bash scripts/sub_prepare_attempt.sh <task_name> <task> <current_console_log> <N_RUNS>
task_name=${1:?task_name}
task=${2:?task}
current_console=${3:?current console log}
n_runs=${4:?N_RUNS}

failed_markers=$(ls FAILED_console_rjob_"${task_name}"_*.txt 2>/dev/null)
if [ -n "${failed_markers}" ]; then
    echo "[sub_prepare_attempt] previous attempt failed on its own ($(echo "${failed_markers}" | tr '\n' ' ')): not retrying"
    exit 3
fi
# Run dirs this job's train_test.sh creates (same naming): ckpts/<task_name>_<task>, ckpts/<task_name>_<run_id>_<task>.
run_dirs=$(for run_id in $(seq 0 $((n_runs - 1))); do
    d="ckpts/${task_name}$( [ ${run_id} -gt 0 ] && echo "_${run_id}" )_${task}"; [ -d "${d}" ] && echo "${d}"; done)
old_consoles=$(ls console_rjob_"${task_name}"_*.log 2>/dev/null | grep -v -x -F "${current_console}")
[ -n "${old_consoles}" ] || exit 0
for f in ${old_consoles}; do head -1 "${f}" | grep -q -F "rjob=${KUBEBRAIN_RJOB_NAME} " || exit 0; done
archive="preempted_attempt_$(date +%y%m%d-%H%M%S)"
mkdir "${archive}" || exit 1
for f in ${old_consoles}; do mv "${f}" "${archive}/"; done
kept=""; removed=""
for d in ${run_dirs}; do
    if grep -qs '^Total training time' "${d}/training.log"; then
        for f in "${d}"/eval_*.log; do
            [ -f "${f}" ] && cp -p "${f}" "${archive}/$(basename "${d}")__$(basename "${f}")"
        done
        kept="${kept} ${d}"
    else
        for f in "${d}"/training.log "${d}"/epochs_eval.jsonl "${d}"/eval_results.jsonl "${d}"/eval_*.log; do
            [ -f "${f}" ] && mv "${f}" "${archive}/$(basename "${d}")__$(basename "${f}")"
        done
        rm -rf "${d}"
        removed="${removed} ${d}"
    fi
done
rm -rf .eval_done.*
echo "[sub_prepare_attempt] previous attempt was killed: $(ls "${archive}" | wc -l) records archived to ${archive}/; trained runs kept:${kept:- none}; removed (trained again from scratch):${removed:- none}"
exit 4
