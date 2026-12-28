"""Reproduce the CUDA Graph microbenchmark on a single H20, without a dataset."""

import json
import math
import statistics
import time
from collections import defaultdict
from dataclasses import replace

import torch
from asm import ASM, RECIPES, _nonzero, angular_delta, orthogonalize
from fast_asm import MatrixASM, _batched_ns, _norm
from models.vision import ViTBase
from serial_replay import SerialReplay


def make_batch(device, seed):
    torch.manual_seed(seed)
    model = ViTBase(
        img_size=128, patch_size=16, embed_dim=384, num_heads=6, depth=12, dropout=0.0
    )
    model.head = torch.nn.Identity()
    model.to(device)
    head = torch.nn.Sequential(
        torch.nn.Linear(384, 512),
        torch.nn.BatchNorm1d(512),
        torch.nn.GELU(),
        torch.nn.Linear(512, 128),
    ).to(device)
    mats = [
        p
        for name, p in model.named_parameters()
        if p.ndim == 2 and name.startswith("blocks.")
    ]
    assert len(mats) == 48 and sum(p.numel() for p in mats) == 21233664
    x = torch.randn(8, 3, 128, 128, device=device)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
        z = head(model(x))
    z = z.float().reshape(2, -1, z.shape[-1])
    inv = (z - z.mean(0)).square().mean()
    axes = torch.nn.functional.normalize(
        torch.randn(z.size(-1), 256, device=device), dim=0
    )
    t = torch.linspace(0, 3, 17, device=device)
    gauss = (-0.5 * t.square()).exp()
    a = (z @ axes).unsqueeze(-1) * t
    err = (a.cos().mean(1) - gauss).square() + a.sin().mean(1).square()
    sig = z.size(1) * torch.trapezoid(err * gauss, t).mean()
    (0.98 * inv + 0.02 * sig).backward()
    return [(p.detach(), p.grad.detach()) for p in mats]


def recipe():
    return replace(
        RECIPES["vit-s"],
        steps=49400,
        warmup=2470,
        transition=round(49400 * 0.1875),
        peak=0.01155 * 1.5,
    )


def stats(a, b):
    assert a.shape == b.shape and torch.isfinite(a).all() and torch.isfinite(b).all()
    a, b = a.float(), b.float()
    diff = (a - b).flatten(1)
    return {
        "matrices": len(a),
        "mismatches": int((diff != 0).any(1).sum()),
        "max_abs": diff.abs().max().item(),
        "max_rel": (diff.norm(dim=1) / a.flatten(1).norm(dim=1).clamp_min(1e-30))
        .max()
        .item(),
    }


@torch.no_grad()
def trace(pairs, dtype):
    groups = defaultdict(list)
    for p, g in pairs:
        groups[p.shape].append((p, g))
    rows = []
    mu = 0.95
    theta = recipe().theta(9262) * 0.5
    for shape, gp in groups.items():
        weights, grads = zip(*gp)
        w = torch.stack(weights)
        buffs = [torch.zeros_like(v) for v in grads]
        h = [g.add(b.mul_(mu).add_(g), alpha=mu) for b, g in zip(buffs, grads)]
        copies = [torch.zeros_like(v) for v in grads]
        torch._foreach_mul_(copies, mu)
        torch._foreach_add_(copies, grads)
        hb = torch.stack(torch._foreach_add(grads, copies, alpha=mu))
        single = [v.to(dtype) for v in h]
        stacked = hb.to(dtype)
        ys = torch.stack([orthogonalize(v).float() for v in single])
        yb = _batched_ns(stacked).float()

        def project(W, Y):
            rw = _norm(W)
            z = W + Y * (-theta * rw / _nonzero(_norm(Y)))
            return z * (rw / _nonzero(_norm(z)))

        def one(x, y):
            z = x + angular_delta(x, y, theta)
            return z * (x.norm() / _nonzero(z.norm()))

        ref = torch.stack([one(x, y) for x, y in zip(weights, ys)])
        alt = project(w, yb)
        hybrid = project(w, ys)
        rows.append(
            {
                "shape": list(shape),
                "count": len(gp),
                "h": stats(torch.stack(h), hb),
                "input_norm": stats(
                    torch.stack([v.norm() for v in single])[:, None],
                    _norm(stacked).view(len(gp), 1),
                ),
                "direction": stats(ys, yb),
                "radius": stats(
                    torch.stack([x.norm() for x in weights])[:, None],
                    _norm(w).view(len(gp), 1),
                ),
                "projection_only": stats(ref, hybrid),
                "combined": stats(ref, alt),
                "delta": stats(ref - w, alt - w),
            }
        )
    return rows


def measure(u, v):
    return {
        "bad": sum(not torch.equal(x, y) for x, y in zip(u, v)),
        "max_abs": max((x - y).abs().max().item() for x, y in zip(u, v)),
    }


def buffers(opt, pp):
    return [opt.state[x]["buffer"] for x in pp]


def check(pairs, device):
    ref = [p.clone() for p, g in pairs]
    test = [p.clone() for p, g in pairs]
    grouped = [p.clone() for p, g in pairs]
    r = recipe()
    a = ASM(ref, r, half_start=True)
    b = SerialReplay(test, r)
    c = MatrixASM(grouped, r)
    results = []
    assert all(torch.equal(x, y) for x, y in zip(ref, test))
    # Sample schedule boundaries while carrying forward the optimizer state.
    for i, t in enumerate([1, 2, 2470, 9262, 9880, 9881, 17300, 24700, 49400]):
        for x, y, z, (_, g) in zip(ref, test, grouped, pairs):
            grad = g * (1.0 if i == 0 else math.cos(i * 0.81))
            x.grad = y.grad = z.grad = grad
        for opt in (a, b, c):
            opt.param_groups[0]["step"] = t - 1
            opt.step()

        out = {
            "t": t,
            "params": measure(ref, test),
            "momentum": measure(buffers(a, ref), buffers(b, test)),
            "grouped": measure(ref, grouped),
            "grouped_momentum": measure(buffers(a, ref), buffers(c, grouped)),
        }
        results.append(out)
        print("EQUALITY", json.dumps(out, allow_nan=False), flush=True)
    info = {
        "device": device,
        "torch": torch.__version__,
        "graph": b.graph is not None,
        "checks": results,
    }
    if device == "cuda":
        # Wall time includes copying inputs and updating the graph's scalar.
        # Alternate order, unlike full-step training this is optimizer-only.
        info["gpu"] = torch.cuda.get_device_name()
        for opt in (a, b, c):
            opt.param_groups[0]["step"] = 10000
            for _ in range(10):
                opt.step()
        samples = {k: [] for k in ("serial", "replay", "grouped")}
        runs = list(zip(samples, (a, b, c)))
        for j in range(6):
            for name, opt in runs[j % 3 :] + runs[: j % 3]:
                torch.cuda.synchronize()
                start = time.perf_counter()
                for _ in range(50):
                    opt.step()
                torch.cuda.synchronize()
                samples[name].append((time.perf_counter() - start) * (1000 / 50))
        info["matrix_ms"] = {k: statistics.median(v) for k, v in samples.items()}
        info["samples_ms"] = samples
        info["end_params"] = measure(ref, test)
        info["end_momentum"] = measure(buffers(a, ref), buffers(b, test))
    return info


def emit(label, data):
    print(label, json.dumps(data, allow_nan=False), flush=True)


def main():
    torch.set_num_threads(2)
    if not torch.cuda.is_available():
        raise RuntimeError("this benchmark requires CUDA on an H20")
    gpu = torch.cuda.get_device_name()
    print("DEVICE", torch.__version__, gpu, torch.version.cuda, flush=True)
    if "H20" not in gpu or torch.__version__.split("+")[0] != "2.10.0":
        raise RuntimeError("expected PyTorch 2.10.0 on H20")
    pairs = make_batch("cuda", 53)
    result = check(pairs, "cuda")
    comparisons = result.pop("checks")
    emit("BENCH", result)
    exact = all(
        item[key]["bad"] == 0 for item in comparisons for key in ("params", "momentum")
    )
    exact &= result["end_params"]["bad"] == result["end_momentum"]["bad"] == 0
    samples = result["samples_ms"]
    finite = all(
        len(seq) == 6 and all(math.isfinite(v) and v > 0 for v in seq)
        for seq in samples.values()
    )
    faster = result["matrix_ms"]["replay"] < result["matrix_ms"]["serial"]
    passed = bool(
        result["graph"] and len(comparisons) == 9 and exact and finite and faster
    )
    # Extra matched-input check locates any grouped arithmetic differences.
    for row in trace(pairs, torch.bfloat16):
        emit("STAGE", row)
    emit(
        "GATE",
        {
            "passed": passed,
            "exact": exact,
            "faster": faster,
            "matrices": len(pairs),
            "steps": len(comparisons),
            "warmup": 10,
            "timed": 300,
        },
    )
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
