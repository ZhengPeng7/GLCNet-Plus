#!/bin/bash
# Person-search inference / visualization on arbitrary images via demo.py (single-GPU).
# Usage: ./scripts/infer.sh <gpu> <method|ckpt> [query] [query_box] [gallery] [out_dir]
#   method|ckpt : an explicit .pth path, or a method name: the weights training reports under ckpts/${method}_${task}
#                 (epoch_last.pth with eval_only_last_ckpt on, else epoch_best.pth), as eval.sh takes by default
#   query_box  : 'x1,y1,x2,y2'    gallery : a directory or glob pattern
#   out_dir    : where result images go; defaults to e_preds/ (never next to the source images)
# Examples:
#   ./scripts/infer.sh 0 exp1                                         # bundled demo_imgs
#   ./scripts/infer.sh 0 exp1 my/q.jpg 10,20,120,400 my/gallery e_preds
start_time=$(date +%s)

[ -n "${2}" ] || { echo "Usage: $0 <gpu> <method|ckpt> [query] [query_box] [gallery] [out_dir]" >&2; exit 2; }
devices=${1:-"0"}
method=${2}
query=${3:-demo_imgs/query.jpg}
query_box=${4:-"0,0,466,943"}
gallery=${5:-demo_imgs/gallery-*.jpg}
out_dir=${6:-}
task=$(python3 -m configs --print_task)

# Resolve ckpt: explicit .pth path, else the weights training reports under ckpts/${method}_${task} (eval.sh's default).
if [ -f "${method}" ]; then
    ckpt="${method}"
else
    ckpt_dir="ckpts/${method}_${task}"
    eval_only_last_ckpt=$(python3 -m configs --print_eval_only_last_ckpt) || exit 2
    [ "${eval_only_last_ckpt}" = "True" ] && ckpt="${ckpt_dir}/epoch_last.pth" || ckpt="${ckpt_dir}/epoch_best.pth"
fi
[ -f "${ckpt}" ] || { echo "No checkpoint found ('${method}': ${ckpt})"; exit 1; }

out_arg=""; [ -n "${out_dir}" ] && out_arg="--out_dir ${out_dir}"
echo "Inferring: GPU=${devices} | Ckpt=${ckpt} | Query=${query} | Gallery=${gallery} ${out_arg}"
CUDA_VISIBLE_DEVICES=${devices} python demo.py \
    --ckpt "${ckpt}" --query "${query}" --query_box "${query_box}" --gallery "${gallery}" ${out_arg}
infer_status=$?
[ ${infer_status} -eq 0 ] || { echo "Inference FAILED (exit ${infer_status})"; exit ${infer_status}; }

elapsed=$(( $(date +%s) - start_time ))
echo "Inference finished in $(date -ud @${elapsed} +'%H:%M:%S')"
