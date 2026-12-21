import functools
import random

import torch
import torch.distributed as dist

from utils.transforms import build_transforms
from utils.utils import create_small_table

from .cuhk_sysu import CUHKSYSU
from .prw import PRW
from .mvn import MVN

from configs import config


def print_statistics(dataset):
    """
    Print dataset statistics.
    """
    num_imgs = len(dataset.annotations)
    num_boxes = 0
    pid_set = set()
    for anno in dataset.annotations:
        num_boxes += anno["boxes"].shape[0]
        for pid in anno["pids"]:
            pid_set.add(pid)
    statistics = {
        "dataset": dataset.name,
        "split": dataset.split,
        "num_images": num_imgs,
        "num_boxes": num_boxes,
    }
    if dataset.name == "PRW" or dataset.split != "query":
        pid_list = sorted(list(pid_set))
        has_unlabeled = dataset.split != "query"
        if has_unlabeled:
            # drop the unlabeled sentinel pid (config.unlabeled_pid)
            pid_list = [p for p in pid_list if p != config.unlabeled_pid]
        num_pids, min_pid, max_pid = len(pid_list), min(pid_list), max(pid_list)
        statistics.update(
            {
                "num_labeled_pids": num_pids,
                "min_labeled_pid": int(min_pid),
                "max_labeled_pid": int(max_pid),
            }
        )
        if has_unlabeled:
            statistics["unlabeled_pid"] = int(config.unlabeled_pid)
    print(f"=> {dataset.name}-{dataset.split} loaded:\n" + create_small_table(statistics))


def build_dataset(dataset_name, root, transforms, split, verbose=True):
    if dataset_name == "CUHK-SYSU":
        dataset = CUHKSYSU(root, transforms, split)
    elif dataset_name == "PRW":
        dataset = PRW(root, transforms, split)
    elif dataset_name == 'MVN':
        dataset = MVN(root, transforms, split)
    else:
        raise NotImplementedError(f"Unknown dataset: {dataset_name}")
    if verbose:
        print_statistics(dataset)
    return dataset


def collate_fn(batch):
    return tuple(zip(*batch))


def seed_augmentation_worker(worker_id, process_index, num_workers):
    """worker_init_fn: PyTorch seeds worker worker_id of every process alike (base seed + worker_id), so the processes would augment
    their samples identically; offset the augmentations' Python RNG by process_index workers (0 = unchanged, also single-process)."""
    random.seed(torch.initial_seed() + process_index * num_workers)


def build_train_loader(cfg):
    transforms = build_transforms(is_train=True)
    dataset = build_dataset(cfg.task, cfg.data_root, transforms, "train")
    process_index = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=cfg.batch_size_train,
        shuffle=True,
        num_workers=cfg.num_workers_train,
        worker_init_fn=functools.partial(seed_augmentation_worker, process_index=process_index, num_workers=cfg.num_workers_train),
        pin_memory=True,
        drop_last=True,
        collate_fn=collate_fn,
    )


def evaluation_shard(dataset, cfg):
    """Sampler of this process's share of a test set: images rank, rank + world, ... (gather_in_order in eval.py undoes it); None = all, in order."""
    if cfg.eval_on_all_processes and dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        return range(dist.get_rank(), len(dataset), dist.get_world_size())
    return None


def build_test_loader(cfg):
    transforms = build_transforms(is_train=False)
    gallery_set = build_dataset(cfg.task, cfg.data_root, transforms, "gallery")
    query_set = build_dataset(cfg.task, cfg.data_root, transforms, "query")
    gallery_loader = torch.utils.data.DataLoader(
        gallery_set,
        batch_size=cfg.batch_size_test,
        shuffle=False,
        sampler=evaluation_shard(gallery_set, cfg),
        num_workers=cfg.num_workers_test,
        persistent_workers=cfg.num_workers_test > 0,
        pin_memory=True,
        collate_fn=collate_fn,
    )
    query_loader = torch.utils.data.DataLoader(
        query_set,
        batch_size=cfg.batch_size_test,
        shuffle=False,
        sampler=evaluation_shard(query_set, cfg),
        num_workers=cfg.num_workers_test,
        persistent_workers=cfg.num_workers_test > 0,
        pin_memory=True,
        collate_fn=collate_fn,
    )
    return gallery_loader, query_loader
