#!/bin/bash
# Evaluate a GLCNet+ checkpoint (GPU inference + metrics: do not share its GPUs with training); several GPUs: one torchrun process each.
# Usage: ./scripts/eval.sh <gpu_ids> <method> [best|last|latest|<path>.pth] [--cbgm] [--use_cache] [--save_cache]      e.g. ./scripts/eval.sh 0,1 exp1
start_time=$(date +%s)

[ -n "${2}" ] || { echo "Usage: $0 <gpu_ids> <method> [best|last|latest|<path>.pth] [--cbgm] [--use_cache] [--save_cache]" >&2; exit 2; }
devices=${1:-"0"}
method=${2}
which=${3:-}
cbgm_flag=""
cache_flag=""
save_cache_flag=""
for arg in "${@:4}"; do
    [ "${arg}" = "--cbgm" ] && cbgm_flag="--cbgm"
    [ "${arg}" = "--use_cache" ] && cache_flag="--use_cache"
    [ "${arg}" = "--save_cache" ] && save_cache_flag="--save_cache"
done
task=$(python3 -m configs --print_task)
ckpt_dir="ckpts/${method}_${task}"
# Non-empty entries only: one GPU, even written "0,", keeps the single-process command.
nproc_per_node=$(echo "${devices}" | tr ',' '\n' | grep -c .)
launcher="python"
if [ "${nproc_per_node}" -gt 1 ]; then
    # Off, every process would evaluate all the images and append its own result row.
    eval_on_all_processes=$(python3 -m configs --print_eval_on_all_processes) || exit 2
    if [ "${eval_on_all_processes}" != "True" ]; then
        echo "eval.sh: ${nproc_per_node} GPUs listed (${devices}), but eval_on_all_processes = ${eval_on_all_processes} in configs/misc.py" >&2
        exit 2
    fi
    launcher="torchrun --standalone --nproc_per_node ${nproc_per_node}"
fi

if [ -z "${which}" ]; then
    # Default = the weights training reports: epoch_last.pth with eval_only_last_ckpt on (configs/misc.py), else epoch_best.pth.
    eval_only_last_ckpt=$(python3 -m configs --print_eval_only_last_ckpt) || exit 2
    [ "${eval_only_last_ckpt}" = "True" ] && which=last || which=best
fi
case "${which}" in
    best)   ckpt="${ckpt_dir}/epoch_best.pth" ;;
    last)   ckpt="${ckpt_dir}/epoch_last.pth" ;;
    latest) ckpt=$(ls -t ${ckpt_dir}/epoch_*.pth 2>/dev/null | head -1) ;;   # epoch_* only: *.pth would match eval_cache.pth
    *)      ckpt="${which}" ;;
esac

[ -f "${ckpt}" ] || { echo "No checkpoint found (requested '${which}' under ${ckpt_dir})" >&2; exit 1; }

# Console log lands beside the checkpoint, i.e. the same dir eval.py appends its result row to.
log_dir=$(dirname "${ckpt}")
log_tag=$(basename "${which}" .pth)$( [ -n "${cbgm_flag}" ] && echo "_cbgm" )
eval_log="${log_dir}/eval_${log_tag}.log"
mkdir -p "${log_dir}"

echo "Evaluating: Task=${task} | GPU=${devices} | Checkpoint=${ckpt} ${cbgm_flag} ${cache_flag} ${save_cache_flag} | Log=${eval_log}"
# With several GPUs torchrun turns Ctrl-C into exit 1; re-raise SIGINT at the end so the calling scripts stop (exit 130 would not).
interrupted=""; trap 'interrupted=1' INT
CUDA_VISIBLE_DEVICES=${devices} ${launcher} eval.py --ckpt "${ckpt}" ${cbgm_flag} ${cache_flag} ${save_cache_flag} 2>&1 | tee "${eval_log}"
eval_status=${PIPESTATUS[0]}

elapsed=$(( $(date +%s) - start_time ))
echo "Evaluation finished at $(date) — elapsed $(date -ud @${elapsed} +'%H:%M:%S')"
[ -n "${interrupted}" ] && { trap - INT; kill -INT $$; }
exit ${eval_status}
