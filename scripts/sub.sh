#!/bin/bash
# Submit the current cell as one GLCNet train+test job to the H cluster via rjob (run on the dev machine, inside the cell dir).
# Usage: [RJOB_MODE=normal|idle] bash scripts/sub.sh [GPU_num] [N_RUNS] [--cbgm]      e.g. bash scripts/sub.sh 1 1
#   --cbgm: after the no-CBGM standalone eval, also evaluate epoch_best with CBGM (see sub_inner.sh).
#   RJOB_MODE=normal (default): group quota (ailab_ai4sgi_pool), priority 9, --backoff_limit 5.
#   RJOB_MODE=idle: cluster idle GPUs (the rjob client drops the quota-group and private-machine labels), preemptible;
#   the platform re-creates a killed attempt (restartjobonfailure, --backoff_limit 100 = the rjob maximum) and
#   sub_prepare_attempt.sh makes it train again from scratch, or only evaluate when its training had finished.
# The job deletes its own rjob record when it ends (sub_inner.sh); its console is kept beside the cell.
GPU_num=${1:-1}
N_RUNS=${2:-1}
cbgm_flag=""; [ "${3}" = "--cbgm" ] && cbgm_flag="--cbgm"
work_dir=$(pwd -P)
task_name=$(basename "${work_dir}")
devices=$(seq -s, 0 $(( GPU_num - 1 )))
# One show-name per cell (lower case, '_' -> '-'); rjob appends its own unique numeric suffix to the real job name.
rjob_name=rjob-p-glc-$(echo "${task_name}" | tr '[:upper:]_' '[:lower:]-')
RJOB_MODE=${RJOB_MODE:-normal}
case "${RJOB_MODE}" in
    normal) task_type_arg="--task-type=normal"; retry_args="--priority=9 --backoff_limit 5"; mode_env="" ;;
    idle)   task_type_arg="--task-type=idle"
            retry_args="--restart-policy restartjobonfailure --backoff_limit 100 --termination-grace-period-seconds 30"
            mode_env="-e RJOB_MODE=idle" ;;
    *) echo "RJOB_MODE must be 'normal' or 'idle', got '${RJOB_MODE}'" >&2; exit 2 ;;
esac

# Memory per GPU = 2x the cgroup peak of the smoke job of 2026-10-22 (12746 MiB: PRW, DINOv3-B, batch 3, train + two evals).
rjob submit --name=${rjob_name} --gpu=${GPU_num} --memory=$(( GPU_num * 26000 )) --cpu=$(( GPU_num * 16 )) \
    --charged-group=ailab_ai4sgi_pool ${task_type_arg} \
    --mount=gpfs://gpfs2/single-cell:/mnt/shared-storage-gpfs2/single-cell \
    --image=registry.h.pjlab.org.cn/ailab-ai4sgi-ai4sgi_cpu/peng-images-ai4sgi_cpu:peng-dev-20261001011629 \
    ${retry_args} \
    --enable-sshd --private-machine=group --custom-resources brainpp.cn/fuse=1 \
    --auto-restart=false --gang-start=true -e DISTRIBUTED_JOB=true ${mode_env} \
    -- bash -c "cd ${work_dir} && bash ./scripts/sub_inner.sh ${devices} ${N_RUNS} ${task_name} ${cbgm_flag}"
