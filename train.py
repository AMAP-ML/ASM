"""Train ASM or Muon on a single device or with torchrun."""

import argparse
import json
import os
import random
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

from asm import ASM, RECIPES
from data import gpt_shards, images, mixup, tokens
from models.gpt import GPT, GPTConfig
from models.llama import LlamaModel
from models.vision import ViTBase, get_resnet50


def make_model(name, smoke=False):
    if name == "resnet50":
        return get_resnet50()
    if name == "vit-s":
        return (
            ViTBase(embed_dim=32, num_heads=2, depth=1)
            if smoke
            else ViTBase(embed_dim=384, num_heads=6, depth=12)
        )
    if name == "170m":
        if smoke:
            return LlamaModel(128, 1, 2, 32, 16, intermediate_size=64)
        return LlamaModel(128256, 10, 6, 768, 2048, intermediate_size=2048)
    depth, heads, width = (24, 8, 512) if name == "127m" else (32, 12, 768)
    config = GPTConfig(16, 128, 1, 2, 32) if smoke else GPTConfig(1024, 50304, depth, heads, width)
    model = GPT(config)
    model.init_weights()
    return model


def optimizers(model, recipe, method):
    matrices, decay, other = [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith(("head.", "fc.")) and p.ndim >= 2:
            decay.append(p)
        elif (
            p.ndim < 2
            or name in {"pos_embed", "cls_token"}
            or name.startswith(("transformer.wte.", "tok_emb.", "lm_head."))
        ):
            other.append(p)
        else:
            matrices.append(p)
    main = ASM(matrices, recipe, baseline=method == "muon")
    aux = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.1}, {"params": other, "weight_decay": 0.0}],
        lr=recipe.lr if recipe.length == 2048 else 0.001,
        betas=(0.9, 0.95),
    )
    return main, aux, torch.optim.lr_scheduler.LambdaLR(aux, recipe.factor)


def report(rank, **metrics):
    if rank == 0:
        print(json.dumps(metrics, allow_nan=False), flush=True)


def reduce_sum(values):
    if dist.is_initialized():
        dist.all_reduce(values)
    return values


def precision(device):
    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")


def update(model, opts, clip):
    if clip:
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    main, aux, scheduler = opts
    main.step()
    aux.step()
    scheduler.step()
    model.zero_grad(set_to_none=True)


def save(args, raw, rank, step, **metrics):
    if rank == 0:
        torch.save(
            dict(
                model=raw.state_dict(),
                step=step,
                recipe=args.recipe,
                method=args.method,
                seed=args.seed,
                smoke=args.smoke,
                **metrics,
            ),
            args.output / "model.pt",
        )
    if dist.is_initialized():
        dist.barrier()


def train_language(args, model, raw, opts, device, rank, world):
    r = RECIPES[args.recipe]
    llama = args.recipe == "170m"
    batch = args.micro_batch or (2 if llama else 16)
    if args.smoke:
        batch = 2
        accum, steps, val_steps = 2, 2, 2

        def batches(validation):
            rng = torch.Generator().manual_seed(args.seed + rank + 10000 * validation)
            while True:
                buf = torch.randint(128, (batch * 16 + 1,), generator=rng)
                yield buf[:-1].view(batch, 16), buf[1:].view(batch, 16)
    else:
        if batch <= 0 or r.batch % (batch * world):
            raise ValueError("Global batch must be divisible by micro-batch times world size")
        accum, steps = r.batch // (batch * world), r.steps
        if llama:
            train, val = [args.data / "train.bin"], [args.data / "val.bin"]
            if train[0].samefile(val[0]):
                raise ValueError("Validation and training data must be separate")
            val_steps = min(200, (val[0].stat().st_size // 4 - 1) // (batch * world * r.length))
            if val_steps < 1:
                raise ValueError("Validation file too short")
        else:
            train, val = gpt_shards(args.data)
            val_steps = 10485760 // (batch * world * r.length)

        def batches(validation):
            return tokens(val if validation else train, batch, r.length, rank, world, llama=llama)

    stream = batches(False)
    for step in range(1, steps + 1):
        model.train()
        for micro in range(accum):
            x, y = next(stream)
            sync = model.no_sync() if world > 1 and micro + 1 < accum else nullcontext()
            with sync:
                with precision(device):
                    loss = model(x.to(device), y.to(device)) / accum
                loss.backward()
        update(model, opts, clip=llama)
        if step % (500 if llama else 50) == 0 or step == steps:
            raw.eval()
            validation = batches(True)
            total = torch.zeros((), device=device)
            with torch.no_grad(), precision(device):
                for _ in range(val_steps):
                    x, y = next(validation)
                    total += raw(x.to(device), y.to(device))
            nll = reduce_sum(total).item() / (val_steps * world)
            report(rank, step=step, validation_nll=nll)
    save(args, raw, rank, steps, validation_nll=nll)


@torch.no_grad()
def evaluate(raw, loader, device):
    raw.eval()
    stats = torch.zeros(3, device=device, dtype=torch.float64)
    for x, y in loader:
        y = y.to(device)
        with precision(device):
            logits = raw(x.to(device))
        stats[0] += F.cross_entropy(logits.float(), y, reduction="sum")
        stats[1] += (logits.argmax(1) == y).sum()
        stats[2] += len(y)
    ce, correct, count = reduce_sum(stats).tolist()
    return {"top1": 100 * correct / count, "ce": ce / count, "examples": int(count)}


def train_images(args, model, raw, opts, device, rank, world):
    recipe = RECIPES[args.recipe]
    if not args.smoke and recipe.batch % world:
        raise ValueError("World size must divide 512")
    batch = 2 if args.smoke else recipe.batch // world
    train, val, test = images(args.data, batch, args.seed, rank, world, args.smoke)
    epochs = 1 if args.smoke else 200
    if not args.smoke and len(train) * epochs != recipe.steps:
        raise ValueError("Unexpected number of CIFAR-100 updates")
    best = None
    for epoch in range(1, epochs + 1):
        train.sampler.set_epoch(epoch - 1)
        model.train()
        for x, y in train:
            x, y = mixup(x.to(device), y.to(device))
            with precision(device):
                loss = F.cross_entropy(model(x), y)
            loss.backward()
            update(model, opts, clip=True)
        if epoch % 10 == 0 or epoch == epochs:
            metrics = evaluate(raw, val, device)
            report(rank, epoch=epoch, validation=metrics)
            score = (metrics["top1"], -metrics["ce"])
            if best is None or score > best:
                best = score
                save(args, raw, rank, epoch * len(train), validation=metrics)
    selected = torch.load(args.output / "model.pt", map_location=device, weights_only=True)
    raw.load_state_dict(selected["model"])
    report(rank, selected_step=selected["step"], test=evaluate(raw, test, device))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", choices=RECIPES)
    parser.add_argument("--method", choices=["asm", "muon"], default="asm")
    parser.add_argument("--seed", type=int, default=1423)
    parser.add_argument("--smoke", action="store_true", help="Two synthetic updates on CPU")
    parser.add_argument("--data", type=Path)
    parser.add_argument("--output", type=Path, required=True, help="New directory for this run")
    parser.add_argument("--micro-batch", type=int, help="Per-rank language-model batch")
    args = parser.parse_args()
    if not args.smoke and args.data is None:
        parser.error("provide --data or use --smoke")
    recipe = RECIPES[args.recipe]
    if args.micro_batch is not None and (args.micro_batch <= 0 or args.smoke or not recipe.length):
        parser.error("--micro-batch is a positive integer for full language runs only")
    world, rank = int(os.getenv("WORLD_SIZE", "1")), int(os.getenv("RANK", "0"))
    if args.smoke:
        torch.set_num_threads(2)
        device = torch.device("cpu")
    else:
        device = torch.device("cuda", int(os.getenv("LOCAL_RANK", "0")))
        torch.cuda.set_device(device)
        if not torch.cuda.is_bf16_supported():
            parser.error("full runs require BF16 support")
    if world > 1:
        dist.init_process_group("gloo" if args.smoke else "nccl")
    try:
        if args.output.exists():
            raise FileExistsError("Choose a new --output directory for each run")
        if world > 1:
            dist.barrier()
        if rank == 0:
            args.output.mkdir(parents=True, exist_ok=False)
        if world > 1:
            dist.barrier()
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        raw = make_model(args.recipe, args.smoke).to(device)
        if world > 1 and args.recipe == "resnet50" and not args.smoke:
            raw = torch.nn.SyncBatchNorm.convert_sync_batchnorm(raw)
        model = raw
        if world > 1:
            model = DDP(raw, device_ids=None if args.smoke else [device.index])
        opts = optimizers(raw, recipe, args.method)
        report(
            rank,
            recipe=args.recipe,
            method=args.method,
            seed=args.seed,
            smoke=args.smoke,
            parameters=sum(p.numel() for p in raw.parameters()),
            matrices=len(opts[0].param_groups[0]["params"]),
        )
        trainer = train_language if recipe.length else train_images
        trainer(args, model, raw, opts, device, rank, world)
    finally:
        if world > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
