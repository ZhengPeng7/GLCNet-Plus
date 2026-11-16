#!/bin/bash
# Usage: ./scripts/train.sh [gpu_ids] [method] [--cbgm]
#   Single-GPU: ./scripts/train.sh 0 exp1
#   Multi-GPU:  ./scripts/train.sh 0,1,2,3 exp1   (first set oim_xbm_multi_pos = False and xbm_scene_cluster_profile_kd_weight = 0.0 in configs/loss.py:
#               xbm and the profile KD on its queue are single-GPU)
#   --cbgm: use CBGM in the in-training epoch evals.
# Task is read from configs/task.py. Output: ckpts/${method}_${task}/
start_time=$(date +%s)

devices=${1:-"0"} && devices=${devices%%,} && devices=${devices##,}
method=${2:-$(basename "$(pwd)")}
cbgm_flag=""; [ "${3}" = "--cbgm" ] && cbgm_flag="--cbgm"
task=$(python3 -m configs --print_task)
nproc_per_node=$(($(echo ${devices} | grep -o "," | wc -l) + 1))
output_dir="ckpts/${method}_${task}"
# Atomic mkdir: a second launch with the same run name must fail instead of clobbering logs/ckpts.
mkdir -p "$(dirname "${output_dir}")"
mkdir "${output_dir}" || { echo "Run dir ${output_dir} already exists (or cannot be created, see the mkdir error above): use a new run name, or move the old dir out of the cell and its group dir first." >&2; exit 1; }

echo "Training started at $(date)"
echo "Task: ${task} | GPUs: ${devices} (${nproc_per_node}-proc) | Output: ${output_dir} ${cbgm_flag}"
# Inductor starts min(32, CPU affinity) compile workers by default; 12 + 3 train loader workers + the trainer
# = the 16 vCPU per GPU of an H job (configs/misc.py cpu_cores, scripts/sub.sh; Peng 2026-11-02, was 4 + 3 + 1 = 8).
export TORCHINDUCTOR_COMPILE_THREADS=${TORCHINDUCTOR_COMPILE_THREADS:-12}

# torchrun turns Ctrl-C into exit 1; re-raise SIGINT at the end so the calling scripts stop (exit 130 would not).
interrupted=""; trap 'interrupted=1' INT
CUDA_VISIBLE_DEVICES=${devices} \
    torchrun --standalone --nproc_per_node ${nproc_per_node} \
    train.py --ckpt_dir ${output_dir} ${cbgm_flag}
train_status=$?

elapsed=$(( $(date +%s) - start_time ))
echo "Training finished at $(date) — elapsed $(date -ud @${elapsed} +'%H:%M:%S')"
[ -n "${interrupted}" ] && { trap - INT; kill -INT $$; }
exit ${train_status}
