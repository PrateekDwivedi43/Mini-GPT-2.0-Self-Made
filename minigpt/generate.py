"""Sampling (moved from GPT.generate in gpt.ipynb)."""
from __future__ import annotations

import torch
from torch.nn import functional as F


@torch.no_grad()
def generate(model, idx, max_new_tokens, temperature=0.8, top_k=50, eot=None):
    block_size = model.cfg.block_size
    for _ in range(max_new_tokens):
        logits, _ = model(idx[:, -block_size:])
        logits = logits[:, -1, :].float() / temperature
        if top_k is not None:
            v, _ = torch.topk(logits, top_k)
            logits[logits < v[:, [-1]]] = float('-inf')
        nxt = torch.multinomial(F.softmax(logits, dim=-1), 1)
        idx = torch.cat((idx, nxt), dim=1)
        if eot is not None and nxt.item() == eot:          # stop at end of story
            break
    return idx
