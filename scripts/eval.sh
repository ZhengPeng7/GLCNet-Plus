#!/bin/bash
# Evaluate a GLCNet checkpoint (GPU inference + metrics in one process: do not share its GPU with training).
# Usage: ./scripts/eval.sh [gpu] [method] [which] [--cbgm] [--use_cache] [--save_cache]
start_time=$(date +%s)

devices=${1:-"0"}
method=${2:-$(basename "$(pwd)")}
which=${3:-best}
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
CUDA_VISIBLE_DEVICES=${devices} python eval.py --ckpt "${ckpt}" ${cbgm_flag} ${cache_flag} ${save_cache_flag} 2>&1 | tee "${eval_log}"
eval_status=${PIPESTATUS[0]}

elapsed=$(( $(date +%s) - start_time ))
echo "Evaluation finished at $(date) — elapsed $(date -ud @${elapsed} +'%H:%M:%S')"
exit ${eval_status}
