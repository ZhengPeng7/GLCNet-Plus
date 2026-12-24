#!/bin/bash
# Usage: ./scripts/train.sh <gpu_ids> <method> [--cbgm]
#   Single-GPU: ./scripts/train.sh 0 exp1
#   Multi-GPU:  ./scripts/train.sh 0,1,2,3 exp1   (one process per listed GPU; needs train_num_processes = 4 in configs/train.py,
#   any other number is refused before the run dir is made)
#   --cbgm: use CBGM in the in-training epoch evals.
# Task is read from configs/task.py. Output: ckpts/${method}_${task}/
start_time=$(date +%s)

[ -n "${2}" ] || { echo "Usage: $0 <gpu_ids> <method> [--cbgm]" >&2; exit 2; }
devices=${1:-"0"} && devices=${devices%%,} && devices=${devices##,}
method=${2}
cbgm_flag=""; [ "${3}" = "--cbgm" ] && cbgm_flag="--cbgm"
task=$(python3 -m configs --print_task)
nproc_per_node=$(($(echo ${devices} | grep -o "," | wc -l) + 1))
config_nproc=$(python3 -m configs --print_train_num_processes) || exit 2
if [ "${nproc_per_node}" != "${config_nproc}" ]; then
    echo "train.sh: ${nproc_per_node} GPU(s) listed (${devices}), but train_num_processes = ${config_nproc} in configs/train.py" >&2
    exit 2
fi
output_dir="ckpts/${method}_${task}"
# Atomic mkdir: a second launch with the same run name must fail instead of clobbering logs/ckpts.
mkdir -p "$(dirname "${output_dir}")"
mkdir "${output_dir}" || { echo "Run dir ${output_dir} already exists (or cannot be created, see the mkdir error above): use a new run name, or move the old dir away first." >&2; exit 1; }

echo "Training started at $(date)"
echo "Task: ${task} | GPUs: ${devices} (${nproc_per_node}-proc) | Output: ${output_dir} ${cbgm_flag}"
# torch_compile only: Inductor otherwise starts min(32, CPU affinity) compile workers; 4 + 3 train loader workers
# (batch size 3) + the trainer = the 8 CPU cores per GPU of configs/misc.py cpu_cores.
export TORCHINDUCTOR_COMPILE_THREADS=${TORCHINDUCTOR_COMPILE_THREADS:-4}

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
