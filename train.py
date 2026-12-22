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
from models.glcnet import GLCNet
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
        # Kept equal to eval.py, whose Accelerator is built first (import above) and is the one that sets the process-group timeout.
        accelerate.utils.InitProcessGroupKwargs(backend="nccl", timeout=datetime.timedelta(hours=6)),
        # broadcast_buffers=False: the OIM banks and the xbm queue stay equal across ranks through all-gathers (OIMLoss._update_banks,
        # XBMLoss._enqueue), so no per-step broadcast is needed. BN running stats are not synced; eval, epoch_best.pth and epoch_last.pth use rank 0's.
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
        with accelerator.accumulate(model):
            with accelerator.autocast():
                loss_dict = model(images, targets)
                # Sum losses in float32 for numerical stability with bf16/fp16
                loss = sum(loss_v.float() for loss_v in loss_dict.values())
            accelerator.backward(loss)
            if config.clip_gradients_global_norm > 0:
                accelerator.clip_grad_norm_(model.parameters(), config.clip_gradients_global_norm)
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


def main(args):
    assert accelerator.num_processes == config.train_num_processes, (
        f'{accelerator.num_processes} training process(es) started, but train_num_processes = {config.train_num_processes} in configs/train.py')
    # Override output_dir if --ckpt_dir is specified
    output_dir = args.ckpt_dir if args.ckpt_dir else config.output_dir
    epochs = config.max_epochs

    device = torch.device(config.device)
    if config.seed >= 0:
        set_random_seed(config.seed)

    print("Creating model")
    model = GLCNet(pretrained=True)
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

    # accelerate preparation
    # Only train_loader is sharded here: gallery/query loaders stay full for the main-process eval (below), or hold this
    # process's shard with eval_on_all_processes (datasets/build.py).
    train_loader, model, optimizer = accelerator.prepare(train_loader, model, optimizer)
    if config.torch_compile:
        model = torch.compile(model)

    # Build LR scheduler
    iters_per_epoch = len(train_loader)
    lr_scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=config.multistep_milestones, gamma=config.multistep_gamma
    )

    # One chainable LinearLR over all warmup epochs, stepped per iteration (constructing it applies start_factor at once).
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
    best_score, best_epoch, best_mAP, best_top1 = 0.0, 0, 0.0, 0.0
    for epoch in range(1, epochs+1):
        main_logger.log('Epoch {}:'.format(epoch))
        if config.xbm_enabled:
            accelerator.unwrap_model(model, keep_torch_compile=False).roi_heads.xbm_loss.active.fill_(float(epoch >= config.xbm_start_epoch))
        train_one_epoch(model, optimizer, train_loader, epoch, output_dir, tb_writer, warmup_scheduler)
        if config.mps_roi_sampling != 'bilinear' and accelerator.is_main_process:
            main_logger.log(accelerator.unwrap_model(model, keep_torch_compile=False).roi_heads.describe_token_sampling())
        # Classic semantics (matches SeqNet): step every epoch, so milestone N means
        # "decay after N epochs" regardless of warmup.
        lr_scheduler.step()
        if config.companion_enabled:
            # Every rank refreshes from its own LUT copy (kept identical by OIMLoss._update_banks); rank 0 logs.
            roi_heads = accelerator.unwrap_model(model, keep_torch_compile=False).roi_heads
            roi_heads.refresh_companion_basis()
            if accelerator.is_main_process:
                main_logger.log(roi_heads.describe_companion())

        # Evaluate from eval_start_epoch on, and always the last epoch; a start beyond the run (shortened runs) falls back to
        # epochs-3. With eval_only_last_ckpt, the last epoch only.
        eval_from = config.eval_start_epoch if config.eval_start_epoch <= epochs else epochs - 3
        if epoch >= epochs or (not config.eval_only_last_ckpt and epoch % config.eval_period == 0 and epoch >= eval_from):
            if config.eval_only_last_ckpt and accelerator.is_main_process:
                # Before the eval, which changes no tensor: an eval that fails or scores 0 still leaves the weights.
                torch.save(accelerator.unwrap_model(model, keep_torch_compile=False).state_dict(), os.path.join(output_dir, "epoch_last.pth"))
            # Eval runs on the unwrapped model so no DDP collectives fire during it, on the main process only, the others
            # skipping to the barrier below; with eval_on_all_processes the others extract their share and get None here.
            if accelerator.is_main_process or config.eval_on_all_processes:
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
            if accelerator.is_main_process:
                mAP, top1 = metrics["mAP"], metrics["top1"]
                # Main-process-only block, so this append has a single writer by construction.
                if config.results_log_enabled:
                    append_jsonl(
                        build_eval_record(metrics, output_dir, use_cbgm=use_cbgm, epoch=epoch, source="train"),
                        os.path.join(output_dir, "epochs_eval.jsonl"),
                    )
                score = round(float(mAP + top1 * 0.5), 4)
                if config.eval_only_last_ckpt:
                    # The one eval is the result; a zero score leaves no result row, as with off.
                    if score > 0:
                        best_score, best_epoch, best_mAP, best_top1, best_metrics = score, epoch, mAP, top1, metrics
                    main_logger.log(f'Epoch {epoch}: mAP={mAP:.4f}, top-1={top1:.4f}, score={score:.4f}')
                elif score > best_score:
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
    # so a training.log that has that line always has its result row.
    if accelerator.is_main_process and config.results_log_enabled:
        if best_epoch == 0:
            raise RuntimeError('no evaluation scored above 0: no best epoch, no result row')
        append_jsonl(
            build_eval_record(best_metrics, output_dir, ckpt=os.path.join(output_dir, "epoch_last.pth") if config.eval_only_last_ckpt else
                              os.path.join(output_dir, "epoch_best.pth") if config.save_best_ckpt else None,
                              use_cbgm=use_cbgm, epoch=best_epoch, source="train"),
            os.path.join(output_dir, "eval_results.jsonl"),
        )
    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    main_logger.log(f"Total training time {total_time_str}")
    if best_epoch > 0:
        main_logger.log(f"{'Last epoch model' if config.eval_only_last_ckpt else 'Best model'}: Epoch {best_epoch}, mAP={best_mAP:.4f}, "
                        f"top-1={best_top1:.4f}, score={best_score:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a person search network.")
    parser.add_argument("--ckpt_dir", default='', help="Path to save checkpoints.")
    parser.add_argument("--cbgm", action="store_true", help="Use CBGM algorithm for evaluation.")
    args = parser.parse_args()
    main(args)
