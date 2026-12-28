"""Check GPT shards, prepare CIFAR-100, or pack local Llama token sequences."""

import argparse
import json
from pathlib import Path

import numpy as np

from data import gpt_shards


def pack(source, root, eos):
    if not 0 <= eos < 128256:
        raise ValueError("Expected a valid EOS token ID")
    with source.open() as stream, (root / "packed.tmp").open("xb") as out:
        for line in stream:
            ids = json.loads(line)
            if not isinstance(ids, list) or any(
                type(i) is not int or not 0 <= i < 128256 for i in ids
            ):
                raise ValueError("Each line must be an array of Llama token IDs")
            if ids:
                np.asarray([*ids, eos], dtype="<u4").tofile(out)
    packed = np.memmap(root / "packed.tmp", mode="r", dtype="<u4")
    split = len(packed) - max(2_000_000, len(packed) // 100)
    if split <= 96 * 2048:
        raise ValueError("Insufficient tokens for the validation split and one training batch")
    with (root / "train.bin").open("xb") as train, (root / "val.bin").open("xb") as val:
        packed[:split].tofile(train)
        packed[split:].tofile(val)
    print(f"Training tokens {split}, validation tokens {len(packed) - split}")
    del packed
    (root / "packed.tmp").unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["gpt", "cifar100", "llama"])
    parser.add_argument("root", type=Path)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--eos", type=int)
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    if args.dataset == "gpt":
        gpt_shards(args.root, check_hashes=True)
        print("Verified 99 training shards and one validation shard")
    elif args.dataset == "cifar100":
        from torchvision.datasets import CIFAR100

        CIFAR100(args.root, train=True, download=True)
        CIFAR100(args.root, train=False, download=False)
    else:
        if args.input is None or args.eos is None:
            parser.error("llama requires --input and --eos")
        pack(args.input, args.root, args.eos)


if __name__ == "__main__":
    main()
