"""CIFAR-100 sharded data loader."""

from __future__ import annotations

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from common import config


def get_cifar100_loaders(shard_id: int, total_shards: int = 3, data_dir: str = "./data"):
    normalize = transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761))
    train_tf = transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            normalize,
        ]
    )
    root = data_dir
    train_set = datasets.CIFAR100(root=root, train=True, download=True, transform=train_tf)
    indices = list(range(shard_id, len(train_set), total_shards))
    subset = Subset(train_set, indices)
    loader = DataLoader(subset, batch_size=config.BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=True)
    return loader
