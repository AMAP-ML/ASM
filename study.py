"""Two-view LeJEPA-style study. Use an authorized local snapshot or synthetic inputs."""

import argparse
import hashlib
import io
import json
import statistics
import time
from dataclasses import replace
from pathlib import Path

import torch
import torch.nn.functional as F
from asm import ASM, RECIPES
from fast_asm import MatrixASM
from models.vision import ViTBase
from serial_replay import SerialReplay
from torch import nn


def decode(row):
    import numpy as np
    from PIL import Image, ImageOps

    with Image.open(io.BytesIO(row["bytes"])) as image:
        image.draft("RGB", (160, 160))
        return np.asarray(
            ImageOps.fit(
                image.convert("RGB"), (160, 160), method=Image.Resampling.BILINEAR
            )
        )


GRID = {
    "original": [0.004, 0.008, 0.016, 0.024, 0.032, 0.048],
    "match_rms_adamw": [0.0005, 0.001, 0.002, 0.004, 0.006, 0.008],
    "serial": [0.5, 0.75, 0.875, 1.0, 1.25, 1.5],
    "replay": [1.5],
    "grouped": [1.5, 1.75, 2.0, 2.5, 3.0],
    "ns": [1.5],
    "native": [1.5],
}


def holdout(y, per=50):
    labels = y.cpu()
    rng = torch.Generator().manual_seed(20261223)
    mask = torch.zeros(len(labels), dtype=torch.bool)
    for c in range(100):
        ix = torch.where(labels == c)[0]
        assert len(ix) > per
        mask[ix[torch.randperm(len(ix), generator=rng)[:per]]] = True
    assert mask.sum() == per * 100
    print(
        "split_digest", hashlib.sha256(mask.numpy().tobytes()).hexdigest(), flush=True
    )
    return mask.to(y.device)


def dataset(path, device, search):
    import numpy as np
    import pyarrow.parquet as pq

    manifest = Path(__file__).parent / "study" / "checksums.json"
    files = json.loads(manifest.read_text())
    for split, n in [("train", 126689), ("validation", 5000)]:
        images = torch.empty(n, 3, 160, 160, dtype=torch.uint8, device=device)
        labels = torch.empty(n, dtype=torch.long, device=device)
        pos = 0
        for name, size, digest in files:
            if not name.startswith("data/" + split):
                continue
            file = path / name
            with file.open("rb") as f:
                if (
                    file.stat().st_size != size
                    or hashlib.file_digest(f, "sha256").hexdigest() != digest
                ):
                    raise ValueError(f"check snapshot version for {name}")
            parquet = pq.ParquetFile(file)
            for batch in parquet.iter_batches(
                batch_size=256, columns=["image", "label"]
            ):
                arr = np.stack([decode(v) for v in batch.column(0).to_pylist()])
                end = pos + len(arr)
                images[pos:end].copy_(torch.from_numpy(arr).permute(0, 3, 1, 2))
                labels[pos:end].copy_(torch.tensor(batch.column(1).to_pylist()))
                pos = end
        if pos != n:
            raise ValueError("wrong split size")
        if search:
            mask = holdout(labels)
            yield images[~mask], labels[~mask]
            yield images[mask], labels[mask]
            return
        yield images, labels


def normalize(x):
    return (
        x - x.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
    ) / x.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]


def views(x):
    x = x.float() / 255
    x = x.repeat(2, 1, 1, 1)

    def rand(c=1):
        return torch.rand(len(x), c, 1, 1, device=x.device)

    size = (0.2 + 0.8 * rand()).sqrt()
    axis = torch.linspace(-1, 1, 128, device=x.device)
    gx = axis[None, None, None, :] * size * torch.where(rand() < 0.5, -1.0, 1.0) + (
        2 * rand() - 1
    ) * (1 - size)
    gy = axis[None, None, :, None] * size + (2 * rand() - 1) * (1 - size)
    grid = torch.stack(torch.broadcast_tensors(gx[:, 0], gy[:, 0]), -1)
    x = F.grid_sample(x, grid, align_corners=True)
    x = ((x - 0.5) * (0.6 + 0.8 * rand()) + 0.5) * (0.6 + 0.8 * rand(3))
    x = torch.where(rand() < 0.2, x.mean(1, keepdim=True), x).clamp(0, 1)
    return normalize(x)


def objective(z):
    z = z.float().reshape(2, -1, z.shape[-1])
    inv = (z - z.mean(0)).square().mean()
    axes = F.normalize(torch.randn(z.size(-1), 256, device=z.device), dim=0)
    t = torch.linspace(0, 3, 17, device=z.device)
    gauss = (-0.5 * t.square()).exp()
    a = (z @ axes).unsqueeze(-1) * t
    err = (a.cos().mean(1) - gauss).square() + a.sin().mean(1).square()
    sig = z.size(1) * torch.trapezoid(err * gauss, t).mean()
    return 0.98 * inv + 0.02 * sig, inv, sig


def evaluate(net, data, small):
    net.eval()
    (x, y), (xt, yt) = data

    @torch.no_grad()
    def features(x):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
            return torch.cat(
                [
                    net(normalize(b[:, :, 16:144, 16:144].float() / 255)).float()
                    for b in x.split(512)
                ]
            )

    a, b = features(x), features(xt)
    net.train()
    var = a.var(0).mean().item()
    s = torch.linalg.svdvals((a[:4096] - a[:4096].mean(0)).cpu())
    p = s / s.sum().clamp_min(1e-10)
    rank = torch.exp(-torch.special.xlogy(p, p).sum()).item()
    keys = F.normalize(a).T
    votes = []
    for q in F.normalize(b).split(256):
        sim, idx = (q @ keys).topk(20)
        votes.append(
            (F.one_hot(y[idx], 100) * F.softmax(sim / 0.07, 1).unsqueeze(-1))
            .sum(1)
            .argmax(1)
        )
    knn = (torch.cat(votes) == yt).float().mean().item()
    torch.manual_seed(187)
    probe = nn.Sequential(
        nn.BatchNorm1d(a.size(1), affine=False), nn.Linear(a.size(1), 100)
    ).to(x.device)
    opt = torch.optim.AdamW(probe.parameters(), lr=0.005, weight_decay=0.0)
    epochs = 2 if small else 30
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    for _ in range(epochs):
        for idx in torch.randperm(len(y), device=x.device).split(512):
            opt.zero_grad()
            F.cross_entropy(probe(a[idx]), y[idx]).backward()
            opt.step()
        sched.step()
    probe.eval()
    return {
        "linear": (probe(b).argmax(1) == yt).float().mean().item(),
        "knn20": knn,
        "rank": rank,
        "variance": var,
    }


def train(args, data):
    small = args.smoke
    seed = args.seed
    variant = args.variant
    index = args.index
    value = GRID[variant][index]
    search = seed == 52
    method = "muon" if variant in ("original", "match_rms_adamw") else "asm"
    torch.manual_seed(seed)
    print("seed", seed, variant, index, value, "search", search, flush=True)
    x = data[0][0]
    d = 32 if small else 384
    net = ViTBase(
        img_size=128,
        patch_size=16,
        embed_dim=d,
        num_heads=2 if small else 6,
        depth=1 if small else 12,
        dropout=0.0,
    )
    net.head = nn.Identity()
    net.to(x.device)
    head = nn.Sequential(
        nn.Linear(d, 512), nn.BatchNorm1d(512), nn.GELU(), nn.Linear(512, 128)
    ).to(x.device)
    mats = {
        k: v
        for k, v in net.named_parameters()
        if v.ndim == 2 and k.startswith("blocks.")
    }
    aux = [v for k, v in net.named_parameters() if k not in mats] + list(
        head.parameters()
    )
    batch, epochs = (8, 2) if small else (512, 200)
    iters = len(x) // batch
    steps = iters * epochs
    recipe = replace(
        RECIPES["vit-s"],
        steps=steps,
        warmup=max(1, steps // 20),
        transition=max(2, round(steps * 0.1875)),
    )
    assert len(mats) == (4 if small else 48)
    assert len({id(p) for p in list(mats.values()) + aux}) == len(
        list(net.parameters())
    ) + len(list(head.parameters()))
    native_lr = None
    if method == "asm":
        recipe = replace(recipe, peak=recipe.peak * value)
        if variant == "replay":
            main = SerialReplay(list(mats.values()), recipe)
            if not small and main.graph is None:
                raise RuntimeError("full replay runs require a captured CUDA graph")
            print("graph_enabled", main.graph is not None, flush=True)
        elif variant == "serial":
            main = ASM(list(mats.values()), recipe, half_start=True)
        else:
            main = MatrixASM(list(mats.values()), recipe, mode=variant)
    else:
        main = torch.optim.Muon(
            list(mats.values()),
            lr=value,
            weight_decay=0.1,
            momentum=0.95,
            nesterov=True,
            adjust_lr_fn=variant,
        )
        assert (
            type(main) is torch.optim.Muon
            and main.param_groups[0]["adjust_lr_fn"] == variant
        )
        native_lr = torch.optim.lr_scheduler.LambdaLR(main, recipe.factor)
    adam = torch.optim.AdamW(
        [
            {
                "params": [p for p in aux if p.ndim == nd],
                "weight_decay": 0.05 if nd >= 2 else 0.0,
            }
            for nd in sorted({p.ndim for p in aux})
        ],
        lr=0.001,
        betas=(0.9, 0.95),
    )
    lr = torch.optim.lr_scheduler.LambdaLR(adam, recipe.factor)
    print(
        "engine",
        torch.__version__,
        type(main).__module__,
        type(main).__name__,
        variant,
        value,
        len(mats),
        sum(p.numel() for p in mats.values()),
        steps,
        flush=True,
    )
    if not small:
        assert torch.__version__.split("+")[0].startswith("2.10.")
        assert steps == (47400 if search else 49400)
        torch.cuda.synchronize()
    start = time.monotonic()
    for epoch in range(1, epochs + 1):
        torch.manual_seed(seed * 1000 + epoch)
        stats = torch.zeros(3, device=x.device)
        indices = torch.randperm(len(x), device=x.device)[: iters * batch].view(
            iters, batch
        )
        profile = not small and epoch % 10 == 0
        if profile:
            events = [
                tuple(torch.cuda.Event(enable_timing=True) for _ in range(4))
                for _ in range(iters)
            ]
        if not small:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        tick = time.perf_counter()
        for i, idx in enumerate(indices):
            if profile:
                events[i][0].record()
            adam.zero_grad(set_to_none=True)
            main.zero_grad(set_to_none=True)
            v = views(x[idx])
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
                z = head(net(v))
            losses = objective(z)
            losses[0].backward()
            if profile:
                events[i][1].record()
            main.step()
            if profile:
                events[i][2].record()
            adam.step()
            if native_lr is not None:
                native_lr.step()
            lr.step()
            stats += torch.stack(losses).detach()
            if profile:
                events[i][3].record()
            if epoch == 1 and i == 0:
                print("first_step", method, float(losses[0].detach()), flush=True)
        if not small:
            torch.cuda.synchronize()
        train_sec = time.perf_counter() - tick
        assert torch.isfinite(stats).all()
        row = {
            "variant": variant,
            "seed": seed,
            "index": index,
            "value": value,
            "search": search,
            "method": method,
            "epoch": epoch,
            "steps": iters,
            "train_sec": train_sec,
            "elapsed": time.monotonic() - start,
            "loss_inv_sig": (stats / iters).tolist(),
        }
        if not small:
            row.update(
                peak=torch.cuda.max_memory_allocated(),
                reserved=torch.cuda.max_memory_reserved(),
            )
        if profile:
            for key, i, j in [("step", 0, 3), ("matrix", 1, 2), ("optim", 1, 3)]:
                dt = [es[i].elapsed_time(es[j]) for es in events]
                row[key + "_ms"] = statistics.median(dt)
                row[key + "_avg_ms"] = statistics.mean(dt)
            del events
        if epoch % 20 == 0 or epoch == epochs:
            row.update(evaluate(net, data, small))
        print("METRIC", json.dumps(row, allow_nan=False), flush=True)
    assert lr.last_epoch == steps
    assert (
        native_lr.last_epoch if native_lr is not None else main.param_groups[0]["step"]
    ) == steps
    print("complete", method, steps, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=GRID, default="grouped")
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--seed", type=int, choices=[52, 53, 54, 55], default=53)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--smoke", action="store_true", help="Small synthetic CPU example"
    )
    mode.add_argument("--data", type=Path, help="Root containing data/*.parquet")
    args = parser.parse_args()
    if not 0 <= args.index < len(GRID[args.variant]):
        parser.error("index outside the variant grid")
    if not torch.__version__.startswith("2.10."):
        parser.error("use the separate PyTorch 2.10 environment in STUDY.md")
    torch.set_num_threads(2)
    if args.smoke:
        rng = torch.Generator().manual_seed(1)
        data = [
            (
                torch.randint(256, (n, 3, 160, 160), generator=rng, dtype=torch.uint8),
                torch.arange(n) % 8,
            )
            for n in (48, 24)
        ]
    else:
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            parser.error("full training requires a BF16-capable CUDA device")
        print(torch.__version__, torch.cuda.get_device_name())
        data = list(dataset(args.data, "cuda", args.seed == 52))
    train(args, data)


if __name__ == "__main__":
    main()
