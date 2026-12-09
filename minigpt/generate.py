"""Sampling with or without a KV cache.

Length policy: generation never runs past ``block_size`` positions. A prompt longer than
``block_size`` raises ValueError; otherwise generation stops early once the sequence reaches
``block_size`` tokens (``max_new_tokens`` is clamped). The notebook instead slid a window over
the last 256 tokens, which a cache with absolute positions cannot do.

CLI:  python -m minigpt.generate --ckpt runs/<run>/final.pt --prompt "Once upon a time"
"""
from __future__ import annotations

import argparse
from typing import Optional

import torch
from torch.nn import functional as F

from .kv_cache import KVCache


def sample_next(logits: torch.Tensor, temperature: float = 1.0, top_k: Optional[int] = None,
                generator: Optional[torch.Generator] = None) -> torch.Tensor:
    """logits [B, V] -> next ids [B, 1]. temperature == 0 means greedy (argmax)."""
    logits = logits.float()
    if temperature == 0:
        return logits.argmax(dim=-1, keepdim=True)
    logits = logits / temperature
    if top_k is not None:
        v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
        logits = logits.masked_fill(logits < v[:, [-1]], float('-inf'))
    probs = F.softmax(logits, dim=-1)
    if generator is not None and generator.device != probs.device:
        # sample on the generator's device so the same seed gives the same ids everywhere
        return torch.multinomial(probs.to(generator.device), 1, generator=generator).to(probs.device)
    return torch.multinomial(probs, 1, generator=generator)


@torch.no_grad()
def generate(model, idx: torch.Tensor, max_new_tokens: int, temperature: float = 1.0,
             top_k: Optional[int] = None, use_cache: bool = True, eot: Optional[int] = None,
             generator: Optional[torch.Generator] = None) -> torch.Tensor:
    """Append up to ``max_new_tokens`` tokens to ``idx`` [B, T0].

    With ``eot`` set, a row that produced ``eot`` keeps emitting ``eot`` and generation stops
    when every row has finished (for B = 1 this is the notebook's stop-at-end-of-story)."""
    block_size = model.cfg.block_size
    B, T0 = idx.shape
    if T0 > block_size:
        raise ValueError(f"prompt has {T0} tokens but block_size is {block_size}")
    n_new = min(max_new_tokens, block_size - T0)
    if n_new <= 0:
        return idx
    was_training = model.training
    model.eval()
    out = idx
    done = torch.zeros(B, 1, dtype=torch.bool, device=idx.device)
    cache = None
    if use_cache:
        cache = KVCache.for_model(model, B, max_len=T0 + n_new)
        logits, _ = model(idx, kv_cache=cache, start_pos=0)          # prefill
    for i in range(n_new):
        if not use_cache:
            logits, _ = model(out)                                   # full recompute
        nxt = sample_next(logits[:, -1, :], temperature, top_k, generator)
        if eot is not None:
            nxt = torch.where(done, torch.full_like(nxt, eot), nxt)
            done = done | (nxt == eot)
        out = torch.cat((out, nxt), dim=1)
        if eot is not None and bool(done.all()):
            break
        if use_cache and i < n_new - 1:
            logits, _ = model(nxt, kv_cache=cache, start_pos=out.size(1) - 1)   # decode one step
    model.train(was_training)
    return out


def main(argv=None):
    from .config import Config
    from .model import GPT
    from .tokenizer import get_tokenizer
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--prompt", default="Once upon a time")
    p.add_argument("--tokenizer", default=None, help="default: from the checkpoint's data meta, else gpt2")
    p.add_argument("--max_new_tokens", type=int, default=250)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top_k", type=int, default=40)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no_cache", action="store_true")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args(argv)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = Config.from_dict(ck["config"])
    model = GPT(cfg)
    model.load_state_dict(ck["model"])
    model.to(args.device)
    tok_name = args.tokenizer
    if tok_name is None:
        try:
            from .data import load_meta
            tok_name = load_meta(cfg.data_dir)["tokenizer"]
        except (OSError, KeyError):
            tok_name = "gpt2"
    enc = get_tokenizer(tok_name)
    idx = torch.tensor([enc.encode_ordinary(args.prompt)], dtype=torch.long, device=args.device)
    g = torch.Generator(device=args.device).manual_seed(args.seed)
    out = generate(model, idx, args.max_new_tokens, args.temperature, args.top_k,
                   use_cache=not args.no_cache, eot=enc.eot_token, generator=g)[0].tolist()
    print(enc.decode([t for t in out if t != enc.eot_token]))


if __name__ == "__main__":
    main()
