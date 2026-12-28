"""Experimental norm-preserving ASM for dense hidden matrices.

The standard paper presets live in asm.py. This module adds a half-start
schedule and two opt-in controls tied to PyTorch 2.10's private Muon API.
"""
from collections import defaultdict

import torch
from asm import _nonzero, angular_delta, half_start_theta, orthogonalize


def _norm(x):
    return torch.linalg.vector_norm(x, dim=(-2, -1), keepdim=True)


def _batched_ns(h):
    # Same coefficient schedule as asm.orthogonalize (licenses/MIT.txt).
    x = h.bfloat16() if h.is_cuda else h
    tall = x.size(-2) > x.size(-1)
    x = x.mT if tall else x
    x = x / (_norm(x) + 1e-7)
    for a, b, c in (
        (4.0848, -6.8946, 2.9270),
        (3.9505, -6.3029, 2.6377),
        (3.7418, -5.5913, 2.3037),
        (2.8769, -3.1427, 1.2046),
        (2.8366, -3.0525, 1.2012),
    ):
        gram = x @ x.mT
        x = a * x + (b * gram + c * (gram @ gram)) @ x
    return (x.mT if tall else x).to(h.dtype)


def _native_ns(h):
    from torch.optim import _muon

    return _muon._zeropower_via_newtonschulz(
        h, (_muon.DEFAULT_A, _muon.DEFAULT_B, _muon.DEFAULT_C),
        _muon.DEFAULT_NS_STEPS, _muon.EPS,
    ).to(h.dtype)


def _grouped_step(p, m, mu, theta):
    gradients = [w.grad for w in p]
    torch._foreach_mul_(m, mu)
    torch._foreach_add_(m, gradients)
    y = _batched_ns(torch.stack(torch._foreach_add(gradients, m, alpha=mu)))
    w = torch.stack(p)
    radius = _norm(w)
    z = w + y * (-theta * radius / _nonzero(_norm(y)))
    # If z is exactly zero the projected tensor also remains zero.
    z.mul_(radius / _nonzero(_norm(z)))
    torch._foreach_copy_(p, z.unbind(0))


class MatrixASM(torch.optim.Optimizer):
    """Apply the half-start vision schedule to 2-D block weights only.

    grouped and serial share the same rule, with different reduction order.
    ns replaces only the orthogonalizer, native also matches Muon momentum.
    Recreate with the same recipe before restoring optimizer state.
    """

    def __init__(self, params, recipe, *, mode="grouped", momentum=0.95):
        if not recipe.preserve or not 0 <= momentum < 1:
            raise ValueError("requires a norm-preserving recipe and 0 <= momentum < 1")
        if mode not in ("serial", "grouped", "ns", "native"):
            raise ValueError("unknown matrix update")
        if mode in ("ns", "native") and not torch.__version__.startswith("2.10."):
            raise RuntimeError("Muon controls require PyTorch 2.10.x")
        super().__init__(params, {"momentum": momentum, "step": 0, "mode": mode})
        self.recipe = recipe
        for group in self.param_groups:
            if any(p.ndim != 2 or not p.is_floating_point() for p in group["params"]):
                raise ValueError("expected real floating-point matrices")

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            t = group["step"] + 1
            mu, mode = group["momentum"], group["mode"]
            theta = half_start_theta(self.recipe, t)
            buckets = defaultdict(list)
            for p in group["params"]:
                if p.grad is None:
                    continue
                if p.grad.layout != torch.strided:
                    raise ValueError("expected dense gradients")
                state = self.state[p]
                if "buffer" not in state:
                    state["buffer"] = torch.zeros_like(p)
                buf = state["buffer"]
                if mode == "grouped":
                    buckets[p.device, p.dtype, p.shape].append((p, buf))
                    continue
                if mode == "native":
                    buf.lerp_(p.grad, 1 - mu)
                    h = p.grad.lerp(buf, mu)
                else:
                    h = p.grad.add(buf.mul_(mu).add_(p.grad), alpha=mu)
                y = orthogonalize(h) if mode == "serial" else _native_ns(h)
                z = p + angular_delta(p, y, theta)
                p.copy_(z * (p.norm() / _nonzero(z.norm())))
            for pairs in buckets.values():
                weights, buffers = zip(*pairs)
                _grouped_step(weights, buffers, mu, theta)
            group["step"] = t
        return loss
