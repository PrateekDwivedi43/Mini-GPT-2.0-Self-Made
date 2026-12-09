"""Key/value cache for incremental decoding.

One preallocated key tensor and one value tensor per layer, each [B, n_kv_head, max_len, head_dim].
With grouped-query attention only the n_kv_head shared heads are stored, so the cache is
n_head / n_kv_head times smaller than with multi-head attention.

Usage (what ``minigpt.generate.generate`` does):
    cache = KVCache.for_model(model, batch_size=B)
    logits, _ = model(prompt, kv_cache=cache, start_pos=0)          # prefill
    logits, _ = model(next_tok, kv_cache=cache, start_pos=prompt_len)  # decode one token
"""
from __future__ import annotations

from typing import Optional

import torch


class KVCache:
    def __init__(self, n_layer: int, batch_size: int, n_kv_head: int, max_len: int, head_dim: int,
                 device="cpu", dtype=torch.float32):
        shape = (batch_size, n_kv_head, max_len, head_dim)
        self.k = [torch.zeros(shape, device=device, dtype=dtype) for _ in range(n_layer)]
        self.v = [torch.zeros(shape, device=device, dtype=dtype) for _ in range(n_layer)]
        self.max_len = max_len
        self.length = 0          # number of positions filled (after the last layer was updated)

    @classmethod
    def for_model(cls, model, batch_size: int, max_len: Optional[int] = None,
                  dtype: Optional[torch.dtype] = None, device=None) -> "KVCache":
        cfg = model.cfg
        p = next(model.parameters())
        return cls(cfg.n_layer, batch_size, cfg.kv_heads, max_len or cfg.block_size, cfg.head_dim,
                   device=device or p.device, dtype=dtype or p.dtype)

    def update(self, layer: int, k: torch.Tensor, v: torch.Tensor, start_pos: int):
        """Write k, v ([B, n_kv_head, T, head_dim]) at positions start_pos..start_pos+T-1 and
        return the keys/values for positions 0..start_pos+T-1."""
        end = start_pos + k.size(2)
        if end > self.max_len:
            raise ValueError(f"KV cache holds {self.max_len} positions, asked for {end}")
        if k.size(0) != self.k[layer].size(0):
            raise ValueError("batch size differs from the cache's")
        self.k[layer][:, :, start_pos:end] = k
        self.v[layer][:, :, start_pos:end] = v
        if layer == len(self.k) - 1:
            self.length = end
        return self.k[layer][:, :, :end], self.v[layer][:, :, :end]

    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in self.k + self.v)

    def reset(self) -> None:
        self.length = 0


def kv_cache_bytes(cfg, batch_size: int, max_len: int, bytes_per_elem: int = 2) -> int:
    """Analytic cache size: 2 (k, v) x layers x B x n_kv_head x max_len x head_dim x bytes."""
    return 2 * cfg.n_layer * batch_size * cfg.kv_heads * max_len * cfg.head_dim * bytes_per_elem
