#!/bin/bash
# Submit the current cell as one GLCNet train+test job to the H cluster via rjob (run on the dev machine, inside the cell dir).
# Usage: bash scripts/sub.sh [GPU_num] [N_RUNS] [--cbgm]      e.g. bash scripts/sub.sh 1 1
#   --cbgm: after the no-CBGM standalone eval, also evaluate epoch_best with CBGM (see sub_inner.sh).
# The job deletes its own rjob record when it ends (sub_inner.sh); its console is kept beside the cell.
GPU_num=${1:-1}
N_RUNS=${2:-1}
cbgm_flag=""; [ "${3}" = "--cbgm" ] && cbgm_flag="--cbgm"
work_dir=$(pwd -P)
task_name=$(basename "${work_dir}")
devices=$(seq -s, 0 $(( GPU_num - 1 )))
# One show-name per cell (lower case, '_' -> '-'); rjob appends its own unique numeric suffix to the real job name.
rjob_name=rjob-p-glc-$(echo "${task_name}" | tr '[:upper:]_' '[:lower:]-')

# Memory per GPU = 2x the cgroup peak of the smoke job of 2026-10-22 (12746 MiB: PRW, DINOv3-B, batch 3, train + two evals).
rjob submit --name=${rjob_name} --gpu=${GPU_num} --memory=$(( GPU_num * 26000 )) --cpu=$(( GPU_num * 16 )) \
    --charged-group=ailab_ai4sgi_pool --task-type=normal \
    --mount=gpfs://gpfs2/single-cell:/mnt/shared-storage-gpfs2/single-cell \
    --image=registry.h.pjlab.org.cn/ailab-ai4sgi-ai4sgi_cpu/peng-images-ai4sgi_cpu:peng-dev-20261001011629 \
    --priority=9 --backoff_limit 5 \
    --enable-sshd --private-machine=group --custom-resources brainpp.cn/fuse=1 \
    --auto-restart=false --gang-start=true -e DISTRIBUTED_JOB=true \
    -- bash -c "cd ${work_dir} && bash ./scripts/sub_inner.sh ${devices} ${N_RUNS} ${task_name} ${cbgm_flag}"
