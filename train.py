import os
import argparse
import datetime
import re
import time

import torch

# Leading digits only: pre-release builds ship components like '0a0' (e.g. '2.5.0a0+...').
pytorch_version_tuple = tuple(int(re.match(r'\d+', x).group()) for x in torch.__version__.split('+')[0].split('.')[:3])
if pytorch_version_tuple >= (2, 5, 0):
    alloc_conf_key = 'PYTORCH_ALLOC_CONF' if pytorch_version_tuple >= (2, 9, 0) else 'PYTORCH_CUDA_ALLOC_CONF'
    os.environ[alloc_conf_key] = 'expandable_segments:True'

from datasets import build_test_loader, build_train_loader
from datasets.build import build_dataset, collate_fn
from models.glcnet import GLCNet
from models.modules.scene_cluster import frame_scene_codes, kmeans
from utils.transforms import build_transforms
from utils.utils import mkdir, set_random_seed, MetricLogger, SmoothedValue, append_jsonl
from configs import config
from eval import evaluate_performance, build_eval_record


torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
import accelerate
accelerator = accelerate.Accelerator(
    mixed_precision=config.mixed_precision,
    gradient_accumulation_steps=1,
    kwargs_handlers=[
        accelerate.utils.InitProcessGroupKwargs(backend="nccl", timeout=datetime.timedelta(seconds=3600)),
        # broadcast_buffers=False: the OIM banks (lut / cq / header_cq; lut_z / cq_z with companion segments) are synced by the all-gather in OIMLoss._update_banks;
        # a rank-0 re-broadcast would drop ranks 1..N's updates. BN running stats are not synced; eval and epoch_best.pth use rank 0's.
        accelerate.utils.DistributedDataParallelKwargs(find_unused_parameters=False, broadcast_buffers=False)],
)


def train_one_epoch(model, optimizer, data_loader, epoch, output_dir, tb_writer=None, warmup_scheduler=None):
    """
    Args:
        warmup_scheduler: The single LinearLR spanning all warmup epochs, built in main(); stepped per
                          iteration during warmup (the MultiStepLR is stepped per epoch by the caller).
    """
    model.train()
    metric_logger = MetricLogger(delimiter="  ", log_file=os.path.join(output_dir, 'training.log'), append=True, main_process=accelerator.is_main_process)
    metric_logger.add_meter("lr", SmoothedValue(window_size=1, fmt="{value:.6f}"))
    header = "Epoch: [{}]".format(epoch)

    for i, (images, targets) in enumerate(
        metric_logger.log_every(data_loader, config.disp_period, header)
    ):
        if config.xbm_scene_cluster_profile_kd_weight > 0:
            # Linear 0 -> 1 over xbm_profile_kd_ramp_epochs, per iteration, from xbm_start_epoch on.
            done = (epoch - config.xbm_start_epoch) * len(data_loader) + i + 1
            ramp = min(max(done / (config.xbm_profile_kd_ramp_epochs * len(data_loader)), 0.0), 1.0)
            accelerator.unwrap_model(model, keep_torch_compile=False).roi_heads.xbm_loss.kd_ramp.fill_(ramp)
        with accelerator.accumulate(model):
            with accelerator.autocast():
                loss_dict = model(images, targets)
                # Sum losses in float32 for numerical stability with bf16/fp16
                loss = sum(loss_v.float() for loss_v in loss_dict.values())
            accelerator.backward(loss)
            if config.clip_gradients > 0:
                accelerator.clip_grad_value_(model.parameters(), config.clip_gradients)
            optimizer.step()
            optimizer.zero_grad()

        # Update lr scheduler
        if warmup_scheduler is not None and epoch <= config.warmup_epochs:
            warmup_scheduler.step()

        # Logging only. The .item() calls force host-device syncs, so run them after the step
        # and only on the process that actually logs.
        if accelerator.is_main_process:
            loss_dict_float = {k: v.float().item() if hasattr(v, 'float') else v for k, v in loss_dict.items()}
            metric_logger.update(loss=loss.item(), **loss_dict_float)
            metric_logger.update(lr=optimizer.param_groups[0]['lr'])
            if tb_writer:
                step = (epoch - 1) * len(data_loader) + i
                tb_writer.add_scalar('Hyper-Params/lr', optimizer.param_groups[0]['lr'], step)
                for k, v in loss_dict_float.items():
                    tb_writer.add_scalar(f'Loss/{k}', v, step)


@torch.no_grad()
def prescan_scene_clusters(model, device, output_dir):
    """Once before training: every training frame (test transform, batch 1, eval mode) through the model's frozen backbone,
    k-means (seed config.seed) of the frame scene codes into config.scene_cluster_k centroids, copied into the model's buffer;
    the fit is also saved as <run dir>/scene_clusters.pt (a record, never read back). Draws no global RNG. Returns the training.log line."""
    t0 = time.time()
    dataset = build_dataset(config.task, config.data_root, build_transforms(is_train=False), 'train', verbose=False)
    loader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False, num_workers=config.num_workers_test,
                                         collate_fn=collate_fn, generator=torch.Generator())
    model.eval()
    codes = []
    with accelerator.autocast():
        for images, _ in loader:
            image_list, _ = model.transform([img.to(device) for img in images])
            codes.append(frame_scene_codes(model.backbone(image_list.tensors)['feat_res3'], image_list.image_sizes).cpu())
    model.train()
    centroids, assign, iters = kmeans(torch.cat(codes), config.scene_cluster_k, config.seed)
    seconds = round(time.time() - t0, 1)
    path = os.path.join(output_dir, 'scene_clusters.pt')
    mkdir(output_dir)
    torch.save({'centroids': centroids, 'assign': assign, 'img_names': list(dataset.imgs), 'kmeans_iters': iters}, path)
    model.roi_heads.scene_centroids.copy_(centroids)
    counts = torch.bincount(assign, minlength=config.scene_cluster_k).tolist()
    return (f"scene_clusters prescan: {len(assign)} training frames, k={config.scene_cluster_k}, frames_per_cluster={counts}, "
            f"kmeans_iters={iters}, {seconds} s ({path})")


def main(args):
    # Override output_dir if --ckpt_dir is specified
    output_dir = args.ckpt_dir if args.ckpt_dir else config.output_dir
    epochs = config.max_epochs

    device = torch.device(config.device)
    if config.seed >= 0:
        set_random_seed(config.seed)

    print("Creating model")
    model = GLCNet()
    model.to(device)

    if config.precisionHigh:
        torch.set_float32_matmul_precision('high')

    print("Loading data")
    train_loader = build_train_loader(config)
    gallery_loader, query_loader = build_test_loader(config)

    # Handle --cbgm flag
    use_cbgm = args.cbgm
    print('use_cbgm:', use_cbgm)

    params = [param for param in model.parameters() if param.requires_grad]
    optimizer = torch.optim.SGD(
        params,
        lr=config.lr,
        momentum=config.sgd_momentum,
        weight_decay=config.sgd_weight_decay,
        nesterov=config.sgd_nesterov,
    )

    scene_cluster_line = prescan_scene_clusters(model, device, output_dir) if config.scene_clusters_enabled else None
    if scene_cluster_line:
        print(scene_cluster_line)

    # accelerate preparation
    # Only train_loader is sharded across processes. gallery/query loaders stay full so the
    # main-process eval (below) sees the complete dataset on every process count (1 or N).
    train_loader, model, optimizer = accelerator.prepare(train_loader, model, optimizer)
    if config.torch_compile:
        model = torch.compile(model)

    # Build LR scheduler
    iters_per_epoch = len(train_loader)
    lr_scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=config.multistep_milestones, gamma=config.multistep_gamma
    )

    # One chainable LinearLR spanning ALL warmup epochs (constructing it applies start_factor at once);
    # rebuilding it per epoch would reset lr to 0.1x at every warmup-epoch start.
    warmup_scheduler = None
    if config.warmup_enabled and config.warmup_epochs > 0:
        warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=0.1, end_factor=1.0,
            total_iters=config.warmup_epochs * iters_per_epoch,
        )

    print("Creating output folder")
    mkdir(output_dir)
    print(f"Output directory: {output_dir}")
    if accelerator.is_main_process:
        # A fresh training must not append to a previous run's per-epoch rows (stale rows would
        # contaminate collected statistics); rotate any existing file out of the way.
        epochs_jsonl = os.path.join(output_dir, "epochs_eval.jsonl")
        if os.path.exists(epochs_jsonl):
            rotated = epochs_jsonl + "." + datetime.datetime.now().strftime("%Y%m%d-%H%M%S") + ".bak"
            os.rename(epochs_jsonl, rotated)
            print(f"Rotated previous {epochs_jsonl} -> {rotated}")
    tb_writer = None
    if config.tf_board and accelerator.is_main_process:
        from torch.utils.tensorboard import SummaryWriter

        tf_log_path = os.path.join(output_dir, "tf_log")
        mkdir(tf_log_path)
        tb_writer = SummaryWriter(log_dir=tf_log_path)
        print(f"TensorBoard files are saved to {tf_log_path}")

    print("Start training")
    start_time = time.time()
    # Truncates once here at run start; every later writer (train_one_epoch) appends.
    main_logger = MetricLogger(log_file=os.path.join(output_dir, 'training.log'), append=False, main_process=accelerator.is_main_process)
    if scene_cluster_line:
        main_logger.log(scene_cluster_line)
    best_score, best_epoch, best_mAP, best_top1 = 0.0, 0, 0.0, 0.0
    for epoch in range(1, epochs+1):
        main_logger.log('Epoch {}:'.format(epoch))
        if config.oim_xbm_multi_pos:
            accelerator.unwrap_model(model, keep_torch_compile=False).roi_heads.xbm_loss.active.fill_(float(epoch >= config.xbm_start_epoch))
        train_one_epoch(model, optimizer, train_loader, epoch, output_dir, tb_writer, warmup_scheduler)
        if config.occl_feat_erase and accelerator.is_main_process:
            main_logger.log(accelerator.unwrap_model(model, keep_torch_compile=False).roi_heads.describe_occlusion())
        if config.mps_roi_sampling != 'bilinear' and accelerator.is_main_process:
            main_logger.log(accelerator.unwrap_model(model, keep_torch_compile=False).roi_heads.describe_token_sampling())
        # Classic semantics (matches SeqNet): step every epoch, so milestone N means
        # "decay after N epochs" regardless of warmup.
        lr_scheduler.step()
        if config.companion_enabled:
            # Every rank refreshes from its own LUT copy (kept identical by OIMLoss._update_banks); rank 0 logs. Multi-GPU has
            # never run, so cross-rank equality of the refreshed basis is unverified.
            roi_heads = accelerator.unwrap_model(model, keep_torch_compile=False).roi_heads
            roi_heads.refresh_companion_basis()
            if accelerator.is_main_process:
                main_logger.log(roi_heads.describe_companion())
        if config.xbm_scene_cluster_profile_kd_weight > 0 and accelerator.is_main_process:
            main_logger.log(accelerator.unwrap_model(model, keep_torch_compile=False).roi_heads.describe_scene_clusters())

        if(
            epoch >= epochs or
            (
                epoch % config.eval_period == 0 and
                epoch >= min(config.eval_start_epoch, epochs-3)
            ) or
            (
                'MVN' in config.task and
                epoch % 5 == 0
            )
        ):
            # Eval (inference + metrics) runs on the main process only, over the full (un-sharded)
            # gallery/query loaders, using the unwrapped model so no DDP collectives fire during the
            # solo eval. Other ranks skip straight to the unconditional epoch barrier below.
            if accelerator.is_main_process:
                metrics = evaluate_performance(
                    accelerator.unwrap_model(model, keep_torch_compile=False),
                    gallery_loader,
                    query_loader,
                    device,
                    use_gt=config.eval_use_gt,
                    use_cache=False,
                    use_cbgm=use_cbgm,
                    results_dir=output_dir,
                )
                mAP, top1 = metrics["mAP"], metrics["top1"]
                # Main-process-only block, so this append has a single writer by construction.
                if config.results_log_enabled:
                    append_jsonl(
                        build_eval_record(metrics, output_dir, use_cbgm=use_cbgm, epoch=epoch, source="train"),
                        os.path.join(output_dir, "epochs_eval.jsonl"),
                    )
                score = round(float(mAP + top1 * 0.5), 4)
                if score > best_score:
                    best_score, best_epoch, best_mAP, best_top1, best_metrics = score, epoch, mAP, top1, metrics
                    main_logger.log(f'New best! Epoch {epoch}: mAP={mAP:.4f}, top-1={top1:.4f}, score={score:.4f}')
                    if config.save_best_ckpt:
                        torch.save(accelerator.unwrap_model(model, keep_torch_compile=False).state_dict(), os.path.join(output_dir, "epoch_best.pth"))
                else:
                    main_logger.log(f'Epoch {epoch}: mAP={mAP:.4f}, top-1={top1:.4f}, score={score:.4f} (best: Epoch {best_epoch}, score={best_score:.4f})')
        accelerator.wait_for_everyone()

    if tb_writer:
        tb_writer.close()
    accelerator.end_training()
    # The run's result row = the one source 'train' row of eval_results.jsonl; written before "Total training time",
    # since a re-created idle attempt keeps (and never trains again) a run whose training.log has that line.
    if accelerator.is_main_process and config.results_log_enabled:
        if best_epoch == 0:
            raise RuntimeError('no evaluation scored above 0: no best epoch, no result row')
        append_jsonl(
            build_eval_record(best_metrics, output_dir, ckpt=os.path.join(output_dir, "epoch_best.pth") if config.save_best_ckpt else None,
                              use_cbgm=use_cbgm, epoch=best_epoch, source="train"),
            os.path.join(output_dir, "eval_results.jsonl"),
        )
    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    main_logger.log(f"Total training time {total_time_str}")
    if best_epoch > 0:
        main_logger.log(f"Best model: Epoch {best_epoch}, mAP={best_mAP:.4f}, top-1={best_top1:.4f}, score={best_score:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a person search network.")
    parser.add_argument("--ckpt_dir", default='', help="Path to save checkpoints.")
    parser.add_argument("--cbgm", action="store_true", help="Use CBGM algorithm for evaluation.")
    args = parser.parse_args()
    main(args)
