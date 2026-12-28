"""Local dataset readers. No downloads, tracking or text logging during training."""

import hashlib
import json
import random
import struct
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, DistributedSampler, Subset, TensorDataset


def gpt_shards(root, check_hashes=False):
    manifest = json.loads(Path(__file__).with_name("fineweb.json").read_text())
    train, val = [], []
    for entry in manifest["files"]:
        path = root / entry["name"]
        if path.stat().st_size != entry["size"]:
            raise ValueError(f"Wrong shard size for {path.name}")
        if check_hashes:
            with path.open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != entry["sha256"]:
                    raise ValueError(f"SHA-256 mismatch for {path.name}")
        (val if "_val_" in path.name else train).append(path)
    if (len(train), len(val)) != (99, 1):
        raise ValueError("Expected 99 training shards and one validation shard")
    return train, val


def tokens(files, batch, length, rank, world, *, llama=False):
    """Read disjoint next-token batches. All ranks advance shards together."""
    count = batch * length
    while True:
        for path in files:
            if llama:
                data = np.memmap(path, dtype="<u4", mode="r")
            else:
                header = np.fromfile(path, dtype="<i4", count=256)
                if len(header) != 256 or tuple(header[:2]) != (20240520, 1):
                    raise ValueError("Invalid GPT-2 shard header")
                data = np.memmap(path, dtype="<u2", offset=1024, mode="r")
                if len(data) != header[2]:
                    raise ValueError("GPT-2 token count mismatch")
            if len(data) <= world * count:
                raise ValueError("Shard too small for one distributed batch")
            for offset in range(0, len(data) - world * count, world * count):
                start = offset + rank * count
                buf = torch.from_numpy(data[start : start + count + 1].astype(np.int64))
                yield buf[:-1].view(batch, length), buf[1:].view(batch, length)


def split_indices():
    order = list(range(50000))
    random.Random(20260715).shuffle(order)
    digest = hashlib.sha256(struct.pack(">50000I", *order)).hexdigest()
    if digest != "ba3c135bb18801ae074053baf27bd5f314ab077e3eb1548c563aa2f8ec29732f":
        raise ValueError("Unexpected CIFAR-100 permutation")
    return order[:45000], order[45000:]


def images(root, batch, seed, rank, world, smoke):
    if smoke:
        gen = torch.Generator().manual_seed(seed)

        def sample():
            n = 2 * batch * world
            return TensorDataset(
                torch.randn(n, 3, 32, 32, generator=gen), torch.randint(100, (n,), generator=gen)
            )

        train, val, test = sample(), sample(), sample()
    else:
        from torchvision import datasets
        from torchvision import transforms as T

        standard = [T.ToTensor(), T.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761))]
        augment = T.Compose(
            [T.RandomCrop(32, padding=4), T.RandomHorizontalFlip(), T.RandAugment(2, 9), *standard]
        )
        train_ids, val_ids = split_indices()
        train = Subset(datasets.CIFAR100(root, train=True, transform=augment), train_ids)
        val = Subset(datasets.CIFAR100(root, train=True, transform=T.Compose(standard)), val_ids)
        test = datasets.CIFAR100(root, train=False, transform=T.Compose(standard))

    def loader(ds, part, sampler=None):
        return DataLoader(
            ds,
            batch,
            sampler=sampler,
            drop_last=part == 0,
            num_workers=0 if smoke else 4,
            pin_memory=torch.cuda.is_available(),
            generator=torch.Generator().manual_seed(seed + part * 1000 + rank),
        )

    sampler = DistributedSampler(train, world, rank, seed=seed, drop_last=True)
    return (
        loader(train, 0, sampler),
        loader(Subset(val, range(rank, len(val), world)), 1),
        loader(Subset(test, range(rank, len(test), world)), 2),
    )


def mixup(x, y):
    lam = torch.distributions.Beta(0.2, 0.2).sample().item()
    perm = torch.randperm(len(x), device=x.device)
    y = torch.nn.functional.one_hot(y, 100).float()
    return (lam * x + (1 - lam) * x[perm], lam * y + (1 - lam) * y[perm])
