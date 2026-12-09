"""Decoder-only transformer with GPT-2 defaults and Llama-style options.

Config flag        GPT-2 (default, = notebook)        Llama-style option
norm               layernorm                          rmsnorm  (weight only, eps 1e-6, fp32)
pos                learned position embedding         rope     (rotary, base 10000, fp32)
mlp                gelu (4d hidden)                   swiglu   (8/3 d hidden, rounded up to 32)
n_kv_head          n_head (multi-head attention)      < n_head (grouped-query attention)

With the defaults, parameters, initial weights and logits are identical to the notebook model
(tests/test_baseline_equivalence.py runs the notebook's own code to check this).
"""
from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
from torch.nn import functional as F

from .config import Config

_SDPA_GQA: Optional[bool] = None


def sdpa_supports_gqa() -> bool:
    """True if this torch has ``enable_gqa`` in scaled_dot_product_attention (torch >= 2.5)."""
    global _SDPA_GQA
    if _SDPA_GQA is None:
        try:
            q = torch.zeros(1, 2, 1, 2)
            kv = torch.zeros(1, 1, 1, 2)
            F.scaled_dot_product_attention(q, kv, kv, enable_gqa=True)
            _SDPA_GQA = True
        except (TypeError, RuntimeError):
            _SDPA_GQA = False
    return _SDPA_GQA


# ---------------------------------------------------------------- norms
class RMSNorm(nn.Module):
    """x / sqrt(mean(x^2) + eps) * weight, computed in fp32 and cast back to the input dtype."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (xf * self.weight.float()).type_as(x)


def make_norm(cfg: Config) -> nn.Module:
    if cfg.norm == "rmsnorm":
        return RMSNorm(cfg.n_embd, cfg.norm_eps)
    return nn.LayerNorm(cfg.n_embd)


# ---------------------------------------------------------------- RoPE
def rope_tables(head_dim: int, max_len: int, base: float = 10000.0) -> Tuple[torch.Tensor, torch.Tensor]:
    """cos/sin tables of shape [max_len, head_dim // 2], fp32."""
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    t = torch.arange(max_len, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)
    return freqs.cos(), freqs.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate pairs (x[i], x[i + d/2]) of the last dim ("rotate-half" layout, as GPT-NeoX).

    x: [B, H, T, D]; cos/sin: [T, D/2]. Computed in fp32, cast back to x's dtype."""
    xf = x.float()
    half = xf.shape[-1] // 2
    x1, x2 = xf[..., :half], xf[..., half:]
    out = torch.cat((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)
    return out.type_as(x)


# ---------------------------------------------------------------- attention
class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.n_head, self.n_kv_head, self.head_dim = cfg.n_head, cfg.kv_heads, cfg.head_dim
        self.dropout = cfg.dropout
        q_dim, kv_dim = self.n_head * self.head_dim, self.n_kv_head * self.head_dim
        self.split_sizes = [q_dim, kv_dim, kv_dim]
        # one fused projection; with n_kv_head == n_head this is the notebook's 3 * n_embd qkv
        self.qkv = nn.Linear(cfg.n_embd, q_dim + 2 * kv_dim, bias=False)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
        self.proj.is_residual_proj = True                 # gets the scaled init
        self.resid_drop = nn.Dropout(cfg.dropout)

    def forward(self, x, rope=None, kv_cache=None, layer_idx: int = 0, start_pos: int = 0):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(self.split_sizes, dim=2)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)
        if rope is not None:
            cos, sin = rope
            q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        if kv_cache is not None:
            # the cache stores only n_kv_head heads; returns keys/values for positions [0, start_pos + T)
            k, v = kv_cache.update(layer_idx, k, v, start_pos)

        Tk = k.size(2)
        mask, causal = None, False
        if Tk == T:
            causal = True                                 # plain training / prefill from position 0
        elif T > 1:
            # chunk of T new queries after start_pos cached tokens: query i sees keys <= start_pos + i
            qpos = torch.arange(start_pos, start_pos + T, device=x.device).unsqueeze(1)
            mask = torch.arange(Tk, device=x.device).unsqueeze(0) <= qpos
        # T == 1 with a cache: the single new query may attend to every cached key

        kw = {}
        if self.n_kv_head != self.n_head:
            if sdpa_supports_gqa():
                kw["enable_gqa"] = True
            else:
                rep = self.n_head // self.n_kv_head
                k, v = k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1)
        y = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, is_causal=causal,
            dropout_p=self.dropout if self.training else 0.0, **kw)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_drop(self.proj(y))


# ---------------------------------------------------------------- MLPs
class MLP(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(cfg.n_embd, 4 * cfg.n_embd, bias=False),
            nn.GELU(),
            nn.Linear(4 * cfg.n_embd, cfg.n_embd, bias=False),
            nn.Dropout(cfg.dropout),
        )
        self.net[2].is_residual_proj = True               # gets the scaled init

    def forward(self, x):
        return self.net(x)


def swiglu_hidden(n_embd: int) -> int:
    """8/3 * n_embd rounded up to a multiple of 32 (1376 at n_embd = 512)."""
    h = -(-8 * n_embd // 3)            # ceil(8 * n_embd / 3)
    return 32 * -(-h // 32)


class SwiGLU(nn.Module):
    """w2(silu(w1 x) * w3 x): three matrices with hidden 8/3 d, about the GELU MLP's 2 x 4d."""

    def __init__(self, cfg: Config):
        super().__init__()
        h = swiglu_hidden(cfg.n_embd)
        self.w1 = nn.Linear(cfg.n_embd, h, bias=False)    # gate
        self.w3 = nn.Linear(cfg.n_embd, h, bias=False)    # up
        self.w2 = nn.Linear(h, cfg.n_embd, bias=False)    # down
        self.w2.is_residual_proj = True                   # gets the scaled init
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x):
        return self.drop(self.w2(F.silu(self.w1(x)) * self.w3(x)))


# ---------------------------------------------------------------- model
class Block(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.ln1 = make_norm(cfg)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = make_norm(cfg)
        self.mlp = SwiGLU(cfg) if cfg.mlp == "swiglu" else MLP(cfg)

    def forward(self, x, rope=None, kv_cache=None, layer_idx: int = 0, start_pos: int = 0):
        x = x + self.attn(self.ln1(x), rope, kv_cache, layer_idx, start_pos)
        x = x + self.mlp(self.ln2(x))
        return x


class GPT(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.n_embd) if cfg.pos == "learned" else None
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.Sequential(*[Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = make_norm(cfg)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight          # weight tying
        if cfg.pos == "rope":
            cos, sin = rope_tables(cfg.head_dim, cfg.block_size, cfg.rope_base)
            self.register_buffer("rope_cos", cos, persistent=False)
            self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init_weights)
        # Scaled init for layers that write into the residual stream. They are marked with
        # an explicit attribute (not matched by name), so renaming a layer cannot skip it.
        # Iteration order equals the notebook's named_parameters order, so the RNG stream
        # and therefore the initial weights are unchanged.
        for m in self.residual_projections():
            nn.init.normal_(m.weight, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))

    def residual_projections(self):
        return [m for m in self.modules() if getattr(m, "is_residual_proj", False)]

    def _init_weights(self, m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if getattr(m, 'bias', None) is not None:
                nn.init.zeros_(m.bias)

    def num_params(self, non_embedding: bool = False) -> int:
        """Unique parameters (the tied lm_head is counted once). ``non_embedding``
        excludes the token embedding and, if present, the learned position embedding."""
        n = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n -= self.tok_emb.weight.numel()
            if self.pos_emb is not None:
                n -= self.pos_emb.weight.numel()
        return n

    def forward(self, idx, targets=None, kv_cache=None, start_pos: int = 0):
        """idx: [B, T] token ids occupying positions start_pos .. start_pos + T - 1.

        With ``kv_cache`` the keys/values of earlier positions come from the cache, so a
        prefill (T > 1) or a decode step (T == 1) only computes the new positions."""
        B, T = idx.shape
        if start_pos + T > self.cfg.block_size:
            raise ValueError(f"positions up to {start_pos + T} exceed block_size {self.cfg.block_size}")
        x = self.tok_emb(idx)
        rope = None
        if self.pos_emb is not None:
            pos = torch.arange(start_pos, start_pos + T, device=idx.device)
            x = x + self.pos_emb(pos)
        else:
            rope = (self.rope_cos[start_pos:start_pos + T], self.rope_sin[start_pos:start_pos + T])
        x = self.drop(x)
        for i, block in enumerate(self.blocks):
            x = block(x, rope, kv_cache, i, start_pos)
        x = self.ln_f(x)
        logits = self.lm_head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)).float(), targets.view(-1))
        return logits, loss
