#!/bin/bash
# Runs INSIDE the submitted cluster job (see sub.sh): H-cluster env, train + queued no-CBGM standalone eval
# (+ CBGM eval of epoch_best with --cbgm), console copied beside the cell, then the job deletes its own rjob record.
devices=${1}
N_RUNS=${2:-1}
task_name=${3:-$(basename "$(pwd)")}
cbgm_flag=""; [ "${4}" = "--cbgm" ] && cbgm_flag="--cbgm"

# The rjob record and its log vanish with the self-delete below, so the console lives beside the cell
# (opened before the environment setup so that its errors are kept too).
console_log="console_rjob_${task_name}_$(date +%y%m%d-%H%M%S).log"
exec > >(tee -a "${console_log}") 2>&1
echo "[sub_inner] rjob=${KUBEBRAIN_RJOB_NAME:-none} host=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1) devices=${devices} N_RUNS=${N_RUNS} ${cbgm_flag} start=$(date)"

path_user=zhengpeng
p2p=/mnt/shared-storage-gpfs2/single-cell/${path_user}
source ${p2p}/scripts/append_me_to_bashrc.sh
conda activate cv
# Job pods have no torch hub cache and no internet: torchvision's ResNet-50 (MultiPartSpliter) is read from gpfs.
export TORCH_HOME=${p2p}/weights/cv/torch_home

EVAL_BLOCKING=1 bash scripts/train_test.sh ${devices} ${N_RUNS} ${task_name}
status=$?
if [ ${status} -eq 0 ] && [ -n "${cbgm_flag}" ]; then
    for run_id in $(seq 0 $((N_RUNS - 1))); do
        bash scripts/eval.sh ${devices%%,*} "${task_name}$( [ ${run_id} -gt 0 ] && echo "_${run_id}" )" best --cbgm || status=$?
    done
fi
peak_bytes=$(cat /sys/fs/cgroup/memory.peak 2>/dev/null || cat /sys/fs/cgroup/memory/memory.max_usage_in_bytes 2>/dev/null || echo 0)
echo "[sub_inner] exit=${status} peak_mem_MiB=$(( peak_bytes / 1048576 )) end=$(date)"
[ ${status} -eq 0 ] || echo "exit ${status} $(date)" > "FAILED_${console_log%.log}.txt"
sync
# Last action: remove this job's own rjob record (finished jobs leave no trace); this also ends the pod.
[ -n "${KUBEBRAIN_RJOB_NAME}" ] && ${p2p}/miniconda3/bin/rjob delete "${KUBEBRAIN_RJOB_NAME}"
exit ${status}
