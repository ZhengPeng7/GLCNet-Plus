import os
import argparse
import contextlib
import datetime
import re
import time
from itertools import chain

import torch
import torch.distributed as dist
import torch.utils.data

# Leading digits only: pre-release builds ship components like '0a0' (e.g. '2.5.0a0+...').
pytorch_version_tuple = tuple(int(re.match(r'\d+', x).group()) for x in torch.__version__.split('+')[0].split('.')[:3])
if pytorch_version_tuple >= (2, 5, 0):
    alloc_conf_key = 'PYTORCH_ALLOC_CONF' if pytorch_version_tuple >= (2, 9, 0) else 'PYTORCH_CUDA_ALLOC_CONF'
    os.environ[alloc_conf_key] = 'expandable_segments:True'

from copy import deepcopy
from tqdm import tqdm

from datasets import build_test_loader
from models.glcnet import GLCNet
from utils.utils import mkdir, load_weights, set_random_seed, append_jsonl, git_short_sha
from configs import config
from eval_func import eval_detection, eval_search_cuhk, eval_search_prw, eval_search_mvn


torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
import accelerate
accelerator = accelerate.Accelerator(
    mixed_precision=config.mixed_precision,
    gradient_accumulation_steps=1,
    kwargs_handlers=[
        # Must exceed one whole evaluation, during which the other ranks wait in a barrier.
        accelerate.utils.InitProcessGroupKwargs(backend="nccl", timeout=datetime.timedelta(hours=6)),
        accelerate.utils.DistributedDataParallelKwargs(find_unused_parameters=False),
        accelerate.utils.GradScalerKwargs(backoff_factor=0.5)],
)


@torch.no_grad()
def adopt_main_state(model):
    """Copies the main process's parameters and buffers over this process's where they differ (BN running statistics do);
    returns [(tensor, its own value)], so that the caller can put the own values back."""
    own = []
    for t in chain(model.parameters(), model.buffers()):
        if t.numel() == 0:  # e.g. the OIM queue with the unlabeled circular queue off
            continue
        main = t.detach().clone()
        dist.broadcast(main, src=0)
        if not torch.equal(main, t):
            own.append((t, t.detach().clone()))
            t.copy_(main)
    return own


def gather_in_order(results, n):
    """The n per-image results in dataset order on the main process (None on the others), from every process's results of its
    evaluation_shard; a share of the wrong length raises on the main process."""
    parts = [None] * accelerator.num_processes if accelerator.is_main_process else None
    dist.gather_object(results, parts, dst=0)
    if parts is None:
        return None
    merged = [None] * n
    for rank, part in enumerate(parts):
        merged[rank::accelerator.num_processes] = part
    return merged


@torch.no_grad()
def evaluate_performance(
    model, gallery_loader, query_loader, device, use_gt=False, use_cache=False, use_cbgm=False,
    save_cache=False, results_dir=None, vis_dump_path=None, ckpt_path=None, inference_with_bf16_weights_without_autocast=False,
):
    """
    Args:
        use_gt (bool, optional): Whether to use GT as detection results to verify the upper
                                bound of person search performance. Defaults to False.
        use_cache (bool, optional): Whether to use the cached features. Defaults to False.
        use_cbgm (bool, optional): Whether to use Context Bipartite Graph Matching algorithm.
                                Defaults to False.
        results_dir (str, optional): Run directory holding this evaluation's artifacts
                                (feature cache). Required when caching is requested.
        vis_dump_path (str, optional): Where to dump the qualitative per-query ranking.
                                None skips the dump.
        inference_with_bf16_weights_without_autocast (bool, optional): The model holds bf16 weights
                                (GLCNet.use_bf16_weights_for_inference), so no autocast; recorded in the row.
                                Defaults to False: float32 weights under autocast, as in training.

    Returns:
        dict: metrics plus a status field. On failure mAP and top1 stay 0, so checkpoint selection never picks the
        evaluation, and status='failed' tells the row apart from a genuine 0 in downstream statistics.
        With eval_on_all_processes and several processes, None on all but the main process: each process extracts the
        images of its loaders' shard with the main process's state, the main process gathers them and ranks.
    """
    several = config.eval_on_all_processes and accelerator.num_processes > 1
    forward_context = contextlib.nullcontext if inference_with_bf16_weights_without_autocast else accelerator.autocast
    model.eval()
    if use_cache or save_cache:
        assert results_dir, "results_dir is required when using or saving the evaluation cache"
        cache_path = os.path.join(results_dir, "eval_cache.pth")
        # Cached features are only valid for the exact checkpoint and flags that produced them;
        # a silent mismatch would report numbers under a wrong (and mis-recorded) protocol.
        cache_meta = {
            "use_cbgm": bool(use_cbgm),
            "use_gt": bool(use_gt),
            "ckpt": os.path.abspath(ckpt_path) if ckpt_path else None,
            "config_digest": config.digest,
        }
    if use_cache and several and not accelerator.is_main_process:
        return None
    if use_cache:
        eval_cache = torch.load(cache_path, weights_only=False)
        if eval_cache.get("cache_meta") != cache_meta:
            raise RuntimeError(
                f"eval_cache.pth provenance mismatch: cached {eval_cache.get('cache_meta')} vs "
                f"requested {cache_meta}. Regenerate the cache with --save_cache."
            )
        gallery_dets = eval_cache["gallery_dets"]
        gallery_feats = eval_cache["gallery_feats"]
        query_dets = eval_cache["query_dets"]
        query_feats = eval_cache["query_feats"]
        query_box_feats = eval_cache["query_box_feats"]
    else:
        if several:
            # Evaluation must leave the other processes as they were (off: they do not evaluate): parameters and buffers come back below,
            # as does the CPU generator their loader iterators draw a base seed from; the main process's moves as with off.
            rng_state = torch.get_rng_state()
            own_state = adopt_main_state(model)
        gallery_dets, gallery_feats = [], []
        accelerator.print(f'Extracting gallery at {time.asctime(time.gmtime())} ...')
        for images, targets in tqdm(gallery_loader, ncols=0, disable=not accelerator.is_main_process):
            # Move data to device (targets only feed the use_gt branch)
            images = [img.to(device) for img in images]
            if not use_gt:
                with forward_context():
                    outputs = model(images)
            else:
                targets = [{k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in t.items()} for t in targets]
                boxes = targets[0]["boxes"]
                n_boxes = boxes.size(0)
                with forward_context():
                    embeddings = model(images, targets)
                outputs = [
                    {
                        "boxes": boxes,
                        "embeddings": torch.cat(embeddings),
                        "labels": torch.ones(n_boxes).to(device),
                        "scores": torch.ones(n_boxes).to(device),
                    }
                ]

            for output in outputs:
                box_w_scores = torch.cat([output["boxes"], output["scores"].unsqueeze(1)], dim=1)
                # Convert to float32 before numpy for consistent precision with bf16/fp16
                gallery_dets.append(box_w_scores.float().cpu().numpy())
                gallery_feats.append(output["embeddings"].float().cpu().numpy())

        # regarding query image as gallery to detect all people
        # i.e. query person + surrounding people (context information)
        query_dets, query_feats = [], []
        if use_cbgm:
            accelerator.print(f'Extracting query context at {time.asctime(time.gmtime())} ...')
            for images, targets in tqdm(query_loader, ncols=0, disable=not accelerator.is_main_process):
                # Move data to device
                images = [img.to(device) for img in images]
                targets = [{k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in t.items()} for t in targets]
                # targets will be modified in the model, so deepcopy it
                with forward_context():
                    outputs = model(images, deepcopy(targets), query_img_as_gallery=True)

                # consistency check
                gt_box = targets[0]["boxes"].squeeze()
                assert (
                    gt_box - outputs[0]["boxes"][0]
                ).abs().sum() <= 0.001, "GT box must be the first one in the detected boxes of query image"

                for output in outputs:
                    box_w_scores = torch.cat([output["boxes"], output["scores"].unsqueeze(1)], dim=1)
                    # Convert to float32 before numpy for consistent precision with bf16/fp16
                    query_dets.append(box_w_scores.float().cpu().numpy())
                    query_feats.append(output["embeddings"].float().cpu().numpy())

        # extract the features of query boxes
        query_box_feats = []
        accelerator.print(f'Extracting query at {time.asctime(time.gmtime())} ...')
        for images, targets in tqdm(query_loader, ncols=0, disable=not accelerator.is_main_process):
            # Move data to device
            images = [img.to(device) for img in images]
            targets = [{k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in t.items()} for t in targets]
            with forward_context():
                embeddings = model(images, targets, query_img_as_gallery=False)
            assert len(embeddings) == 1, "batch size in test phase should be 1"
            # Convert to float32 before numpy for consistent precision with bf16/fp16
            query_box_feats.append(embeddings[0].float().cpu().numpy())
        if several:
            for t, own in own_state:
                t.copy_(own)
            if not accelerator.is_main_process:
                torch.set_rng_state(rng_state)
            n_gallery, n_query = len(gallery_loader.dataset), len(query_loader.dataset)
            gallery_dets, gallery_feats = gather_in_order(gallery_dets, n_gallery), gather_in_order(gallery_feats, n_gallery)
            if use_cbgm:
                query_dets, query_feats = gather_in_order(query_dets, n_query), gather_in_order(query_feats, n_query)
            query_box_feats = gather_in_order(query_box_feats, n_query)
            if not accelerator.is_main_process:
                return None
        accelerator.print(f'Finish feature extraction on gallery+query at {time.asctime(time.gmtime())} .')

        if save_cache:
            mkdir(results_dir)
            save_dict = {
                "cache_meta": cache_meta,
                "gallery_dets": gallery_dets,
                "gallery_feats": gallery_feats,
                "query_dets": query_dets,
                "query_feats": query_feats,
                "query_box_feats": query_box_feats,
            }
            torch.save(save_dict, cache_path)

    metrics = {
        "status": "ok",
        "error": None,
        "mAP": 0.0, "top1": 0.0, "top5": None, "top10": None,
        "det_recall": None, "det_ap": None,
        "n_query": len(query_loader.dataset),
        "n_gallery": len(gallery_loader.dataset),
        "gallery_size": None,
        "inference_with_bf16_weights_without_autocast": bool(inference_with_bf16_weights_without_autocast),
    }
    try:
        metrics["det_recall"], metrics["det_ap"] = eval_detection(
            gallery_loader.dataset, gallery_dets, det_thresh=0.01
        )
        if gallery_loader.dataset.name in ("CUHK-SYSU", "MVN"):
            eval_search = eval_search_cuhk if gallery_loader.dataset.name == "CUHK-SYSU" else eval_search_mvn
            metrics["gallery_size"] = config.eval_gallery_size
            ret = eval_search(
                gallery_loader.dataset, query_loader.dataset, gallery_dets, gallery_feats, query_box_feats, query_dets, query_feats,
                cbgm=use_cbgm, gallery_size=config.eval_gallery_size, vis_dump_path=vis_dump_path,
            )
            # Same detections and embeddings; the best epoch (eval_only_last_ckpt off) is still chosen on the first size. Kept
            # before the shared mAP / top1 assignment below so that a failure here leaves them at 0 (see Returns).
            for gs in config.eval_gallery_sizes[1:]:
                ret_gs = eval_search(
                    gallery_loader.dataset, query_loader.dataset, gallery_dets, gallery_feats, query_box_feats, query_dets, query_feats,
                    cbgm=use_cbgm, gallery_size=gs,
                )
                metrics[f"mAP_gs{gs}"] = float(ret_gs["mAP"])
                metrics[f"top1_gs{gs}"] = float(ret_gs["accs"][0])
        elif gallery_loader.dataset.name == "PRW":
            ret = eval_search_prw(
                gallery_loader.dataset, query_loader.dataset, gallery_dets, gallery_feats, query_box_feats, query_dets, query_feats,
                cbgm=use_cbgm, vis_dump_path=vis_dump_path,
            )
        accs = ret["accs"]
        metrics["mAP"] = float(ret["mAP"])
        metrics["top1"], metrics["top5"], metrics["top10"] = (float(accs[0]), float(accs[1]), float(accs[2]))
    except Exception as e:
        # Walk to the deepest frame: the outermost tb_lineno only names the call site here,
        # not the line that actually raised (usually inside eval_func).
        tb = e.__traceback__
        while tb.tb_next is not None:
            tb = tb.tb_next
        origin = f"{os.path.basename(tb.tb_frame.f_code.co_filename)}:{tb.tb_lineno}"
        print(f"{type(e).__name__} at {origin}: {e}")
        metrics["status"] = "failed"
        metrics["error"] = f"{type(e).__name__} at {origin}: {e}"
    return metrics


def build_eval_record(metrics, run_dir, ckpt=None, use_cbgm=False, epoch=None, source="eval"):
    """One JSONL row: the metrics plus provenance fields (e.g. git sha, config digest, eval protocol).

    `source` is 'train' for the per-epoch inline evaluation and 'eval' for a standalone run. In eval_results.jsonl the
    one 'train' row is the run's result row: train.py writes it at the end of training, from the evaluation of the best
    epoch, or of the last one with eval_only_last_ckpt.
    """
    record = {
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "source": source,
        "task": config.task,
        "eval_tag": config.eval_tag,
        "backbone": config.bb,
        "method": os.path.basename(os.path.normpath(run_dir)),
        "run_dir": os.path.abspath(run_dir),
        # The code tree's directory name (runs start from its root); tools/collect_results.py groups repeated runs by it.
        "cell": os.path.basename(os.getcwd()),
        "ckpt": os.path.abspath(ckpt) if ckpt else None,
        "epoch": epoch,
        "cbgm": bool(use_cbgm),
        "use_gt": bool(config.eval_use_gt),
        "git_sha": git_short_sha(os.path.dirname(os.path.abspath(__file__))),
        "config_digest": config.digest,
    }
    record.update(metrics)
    return record


def main(args):
    device = torch.device(config.device)
    if config.seed >= 0:
        set_random_seed(config.seed)

    print("Creating model")
    model = GLCNet()

    if config.precisionHigh:
        torch.set_float32_matmul_precision('high')

    assert args.ckpt, "--ckpt must be specified for evaluation"
    # Loaded and converted on the CPU: the float32 copies of the converted weights never take device memory.
    load_weights(args.ckpt, model)
    if config.inference_with_bf16_weights_without_autocast_in_effect:
        model.use_bf16_weights_for_inference()
    model.to(device)

    print("Loading data")
    gallery_loader, query_loader = build_test_loader(config)

    # Handle --cbgm flag
    use_cbgm = args.cbgm
    print('use_cbgm:', use_cbgm)

    # Every artifact of this evaluation lands beside the checkpoint being evaluated, so
    # concurrent evaluations of different runs never share a file.
    results_dir = args.results_dir or os.path.dirname(os.path.abspath(args.ckpt))
    vis_dump_path = (
        os.path.join(results_dir, f"vis_results-{config.eval_tag}.json")
        if config.vis_dump_enabled else None
    )

    metrics = evaluate_performance(
        model,
        gallery_loader,
        query_loader,
        device,
        use_gt=config.eval_use_gt,
        use_cache=args.use_cache,
        use_cbgm=use_cbgm,
        save_cache=args.save_cache,
        results_dir=results_dir,
        vis_dump_path=vis_dump_path,
        ckpt_path=args.ckpt,
        inference_with_bf16_weights_without_autocast=config.inference_with_bf16_weights_without_autocast_in_effect,
    )
    if metrics is None:  # eval_on_all_processes: the main process holds the result
        return
    print(f"Evaluation results: mAP={metrics['mAP']:.4f}, top-1={metrics['top1']:.4f}")

    if config.results_log_enabled:
        record = build_eval_record(metrics, results_dir, ckpt=args.ckpt, use_cbgm=use_cbgm, source="eval")
        log_path = os.path.join(results_dir, "eval_results.jsonl")
        append_jsonl(record, log_path)
        print(f"Result row appended to {log_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate a person search network.")
    parser.add_argument("--ckpt", required=True, help="Path to checkpoint to evaluate.")
    parser.add_argument("--cbgm", action="store_true", help="Use CBGM algorithm for evaluation.")
    parser.add_argument("--use_cache", action="store_true", help="Use cached features for evaluation.")
    parser.add_argument("--save_cache", action="store_true", help="Save extracted features to cache.")
    parser.add_argument("--results_dir", default='', help="Where result rows, logs and caches go; defaults to the checkpoint's directory.")
    args = parser.parse_args()
    main(args)
