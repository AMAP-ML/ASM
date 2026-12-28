"""Tied Llama-style model for the cosine recipe."""

import math

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

# ============================================================
# RoPE (Rotary Position Embedding)
# ============================================================


def precompute_rope_freqs(dim: int, max_seq_len: int, theta: float = 500000.0):
    """Precompute RoPE frequency tensor. Uses Llama 3.1 default theta=500000."""
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2).float() / dim))
    t = torch.arange(max_seq_len, dtype=torch.float32)
    freqs = torch.outer(t, freqs)
    cos = freqs.cos()
    sin = freqs.sin()
    return cos, sin  # (max_seq_len, dim//2) each


def apply_rope(x, cos, sin):
    """Apply rotary position embedding to input tensor.
    x: (batch, n_head, seq_len, head_dim)
    cos, sin: (seq_len, head_dim//2)
    """
    d = x.shape[-1] // 2
    x1 = x[..., :d]
    x2 = x[..., d:]
    cos = cos[: x.shape[2]].unsqueeze(0).unsqueeze(0)  # (1, 1, seq, d)
    sin = sin[: x.shape[2]].unsqueeze(0).unsqueeze(0)
    out1 = x1 * cos - x2 * sin
    out2 = x2 * cos + x1 * sin
    return torch.cat([out1, out2], dim=-1)


# ============================================================
# Model Components
# ============================================================


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        rms = x.float().pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * rms).to(x.dtype) * self.weight


class CausalSelfAttention(nn.Module):
    def __init__(self, n_embd, n_head):
        super().__init__()
        assert n_embd % n_head == 0
        self.n_head = n_head
        self.head_dim = n_embd // n_head
        self.q_proj = nn.Linear(n_embd, n_embd, bias=False)
        self.k_proj = nn.Linear(n_embd, n_embd, bias=False)
        self.v_proj = nn.Linear(n_embd, n_embd, bias=False)
        self.o_proj = nn.Linear(n_embd, n_embd, bias=False)

    def forward(self, x, rope_cos, rope_sin):
        B, T, C = x.shape
        q = self.q_proj(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        q = apply_rope(q, rope_cos, rope_sin)
        k = apply_rope(k, rope_cos, rope_sin)

        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.o_proj(y)


class SwiGLUMLP(nn.Module):
    def __init__(self, n_embd, intermediate_size=None):
        super().__init__()
        if intermediate_size is None:
            # Default SwiGLU: hidden = 8/3 * n_embd, rounded to multiple of 64
            intermediate_size = int(n_embd * 8 / 3)
            intermediate_size = ((intermediate_size + 63) // 64) * 64
        self.gate_proj = nn.Linear(n_embd, intermediate_size, bias=False)
        self.up_proj = nn.Linear(n_embd, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, n_embd, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class TransformerBlock(nn.Module):
    def __init__(self, n_embd, n_head, intermediate_size=None):
        super().__init__()
        self.ln1 = RMSNorm(n_embd)
        self.attn = CausalSelfAttention(n_embd, n_head)
        self.ln2 = RMSNorm(n_embd)
        self.mlp = SwiGLUMLP(n_embd, intermediate_size)

    def forward(self, x, rope_cos, rope_sin):
        x = x + self.attn(self.ln1(x), rope_cos, rope_sin)
        x = x + self.mlp(self.ln2(x))
        return x


class LlamaModel(nn.Module):
    """Llama-style transformer for causal language modeling."""

    def __init__(
        self,
        vocab_size,
        n_layer,
        n_head,
        n_embd,
        max_seq_len=8192,
        rope_theta=500000.0,
        intermediate_size=None,
        gradient_checkpointing=False,
    ):
        super().__init__()
        self.n_embd = n_embd
        self.n_layer = n_layer
        self.vocab_size = vocab_size
        self.gradient_checkpointing = gradient_checkpointing

        self.tok_emb = nn.Embedding(vocab_size, n_embd)
        self.layers = nn.ModuleList(
            [TransformerBlock(n_embd, n_head, intermediate_size) for _ in range(n_layer)]
        )
        self.ln_f = RMSNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size, bias=False)
        # Weight tying
        self.lm_head.weight = self.tok_emb.weight

        # Precompute RoPE frequencies
        head_dim = n_embd // n_head
        rope_cos, rope_sin = precompute_rope_freqs(head_dim, max_seq_len, rope_theta)
        self.register_buffer("rope_cos", rope_cos, persistent=False)
        self.register_buffer("rope_sin", rope_sin, persistent=False)

        # Initialize weights
        self.apply(self._init_weights)
        # Scale residual projections
        for pn, p in self.named_parameters():
            if pn.endswith(("o_proj.weight", "down_proj.weight")):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * n_layer))

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        x = self.tok_emb(idx)
        for layer in self.layers:
            if self.gradient_checkpointing and self.training:
                x = checkpoint(layer, x, self.rope_cos, self.rope_sin, use_reentrant=False)
            else:
                x = layer(x, self.rope_cos, self.rope_sin)
        x = self.ln_f(x)

        if targets is not None:
            # Chunked cross-entropy to avoid materializing full logits
            # Process in chunks of 4096 tokens
            x_flat = x.view(-1, self.n_embd)
            targets_flat = targets.view(-1)
            chunk_size = 4096
            total_loss = 0.0
            for i in range(0, x_flat.size(0), chunk_size):
                logits_chunk = F.linear(x_flat[i : i + chunk_size], self.lm_head.weight)
                loss_chunk = F.cross_entropy(
                    logits_chunk, targets_flat[i : i + chunk_size], reduction="sum"
                )
                total_loss = total_loss + loss_chunk
            loss = total_loss / targets_flat.numel()
            return loss
        else:
            logits = self.lm_head(x)
            return logits
