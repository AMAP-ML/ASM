"""CUDA Graph replay for half-start ASM, one fixed set of dense FP32 matrices.

Use a fresh optimizer after moving a model. CPU executes the same math without
capture for tests. On CUDA, capture errors propagate to the caller.
"""

import torch
from asm import ASM, _nonzero, angular_delta, half_start_theta, orthogonalize


class SerialReplay(ASM):
    """Only for the half-start projected recipe. No dynamic gradient masks."""

    def __init__(self, params, r):
        super().__init__(params, r, half_start=True)
        if not r.preserve or len(self.param_groups) != 1:
            raise ValueError("need one projected ASM group")
        self.weights = tuple(self.param_groups[0]["params"])
        dev = self.weights[0].device
        if any(
            w.device != dev
            or w.ndim != 2
            or w.dtype != torch.float32
            or not w.is_contiguous()
            for w in self.weights
        ):
            raise ValueError("need contiguous FP32 matrices on one device")
        self.mu = self.param_groups[0]["momentum"]
        self.graph = None
        self.inputs = [torch.zeros_like(w) for w in self.weights]
        self.angle = torch.zeros((), device=dev, dtype=torch.float32)
        for w in self.weights:
            self.state[w]["buffer"] = torch.zeros_like(w)
        self.buffers = tuple(self.state[w]["buffer"] for w in self.weights)
        self.address = tuple(w.data_ptr() for w in self.weights + self.buffers)
        if dev.type == "cuda":
            self._capture(dev)
        elif dev.type != "cpu":
            raise ValueError("unsupported device")

    def load_state_dict(self, state_dict):
        raise NotImplementedError(
            "replay expects fresh optimizer state and fixed storage"
        )

    @torch.no_grad()
    def _body(self, weights, buffers):
        for p, m, g in zip(weights, buffers, self.inputs):
            m.mul_(self.mu).add_(g)
            y = orthogonalize(g.add(m, alpha=self.mu))
            z = p + angular_delta(p, y, self.angle)
            radius = z.norm()
            projected = z * (p.norm() / _nonzero(radius))
            p.copy_(torch.where(radius == 0, z, projected))

    @torch.no_grad()
    def _capture(self, device):
        # Warm up on scratch tensors. No weight or optimizer step on real state.
        with torch.cuda.device(device):
            stream = torch.cuda.Stream()
            current = torch.cuda.current_stream()
            stream.wait_stream(current)
            with torch.cuda.stream(stream):
                scratch = [p.clone() for p in self.weights]
                tmp = [torch.zeros_like(p) for p in scratch]
                for _ in range(3):
                    self._body(scratch, tmp)
            current.wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                self._body(self.weights, self.buffers)
            self.graph = graph

    @torch.no_grad()
    def step(self, closure=None):
        if closure is not None:
            raise ValueError("SerialReplay does not support closures")
        group = self.param_groups[0]
        if len(self.param_groups) != 1 or group["momentum"] != self.mu:
            raise RuntimeError("optimizer configuration changed")
        ps = tuple(group["params"])
        if len(ps) != len(self.weights) or any(
            p is not w for p, w in zip(ps, self.weights)
        ):
            raise RuntimeError("rebuild after changing parameters")
        ms = tuple(self.state[p]["buffer"] for p in ps)
        if tuple(p.data_ptr() for p in ps + ms) != self.address:
            raise RuntimeError("rebuild after replacing weights or loading state")
        grads = [w.grad for w in ps]
        if any(
            g is None or g.layout != torch.strided or g.shape != d.shape
            for g, d in zip(grads, self.inputs)
        ):
            raise RuntimeError("all matrices must have dense, fixed-shape gradients")
        t = group["step"] + 1
        theta = half_start_theta(self.recipe, t)
        # Refreshed outside capture, including when backward allocates new grads.
        self.angle.fill_(theta)
        torch._foreach_copy_(self.inputs, grads)
        if self.graph is None:
            self._body(self.weights, self.buffers)
        else:
            self.graph.replay()
        group["step"] = t
