"""Deterministic evaluation, full-pass evaluation and bits per byte.

CLI:  python -m minigpt.evaluate --ckpt runs/<run>/final.pt [--out results/<name>.json]
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math

import numpy as np
import torch
from torch.nn import functional as F

from .data import fixed_offsets, load_meta, load_split, to_device, windows_to_batch


def autocast_ctx(device: str, amp: bool):
    if not amp:
        return contextlib.nullcontext()
    return torch.autocast(device_type="cuda" if device.startswith("cuda") else "cpu", dtype=torch.float16)


def _nll_sum(model, x, y, device, amp) -> torch.Tensor:
    with autocast_ctx(device, amp):
        logits, _ = model(x)
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), y.reshape(-1), reduction="sum")


@torch.no_grad()
def eval_windows(model, data: np.ndarray, offsets: list, block_size: int, batch_size: int,
                 device: str, amp: bool) -> float:
    """Mean per-token cross-entropy over the given windows (every window has block_size targets)."""
    was_training = model.training
    model.eval()
    total = torch.zeros((), dtype=torch.float64, device=device)
    for i in range(0, len(offsets), batch_size):
        x, y = to_device(*windows_to_batch(data, offsets[i:i + batch_size], block_size), device)
        total += _nll_sum(model, x, y, device, amp).double()
    model.train(was_training)
    return (total / (len(offsets) * block_size)).item()


@torch.no_grad()
def full_pass(model, data: np.ndarray, block_size: int, batch_size: int, device: str, amp: bool) -> dict:
    """Score every token of ``data`` except the first exactly once, using non-overlapping
    windows (window i predicts tokens i*block_size+1 .. (i+1)*block_size). The first token of
    each window therefore has no context from the previous window."""
    was_training = model.training
    model.eval()
    n = len(data)
    starts = list(range(0, n - 1, block_size))
    full = [s for s in starts if s + block_size + 1 <= n]
    tail = [s for s in starts if s + block_size + 1 > n]
    total = torch.zeros((), dtype=torch.float64, device=device)
    count = 0
    for i in range(0, len(full), batch_size):
        x, y = to_device(*windows_to_batch(data, full[i:i + batch_size], block_size), device)
        total += _nll_sum(model, x, y, device, amp).double()
        count += y.numel()
    for s in tail:  # at most one, shorter window
        t = n - 1 - s
        x, y = to_device(*windows_to_batch(data, [s], t), device)
        total += _nll_sum(model, x, y, device, amp).double()
        count += y.numel()
    model.train(was_training)
    assert count == n - 1
    nll = total.item()
    return {"nll_sum_nats": nll, "n_predicted_tokens": count, "loss": nll / count}


def bits_per_byte(nll_sum_nats: float, n_bytes: int) -> float:
    """bpb = total NLL in nats / (ln 2 * UTF-8 bytes of the text)."""
    return nll_sum_nats / (math.log(2) * n_bytes)


def official_eval(model, cfg, device: str, amp: bool) -> dict:
    """Full pass over val_official.bin with the bits-per-byte counting rule used in this repo:
    numerator = NLL of every token after the leading <|endoftext|> (all story tokens and the
    <|endoftext|> after each story); denominator = UTF-8 bytes of the story texts only."""
    meta = load_meta(cfg.data_dir)
    data = load_split(cfg.data_dir, "val_official")
    out = full_pass(model, data, cfg.block_size, cfg.eval_batch_size, device, amp)
    out["perplexity"] = math.exp(out["loss"])
    if meta.get("val_official_utf8_bytes"):
        out["utf8_bytes"] = meta["val_official_utf8_bytes"]
        out["bits_per_byte"] = bits_per_byte(out["nll_sum_nats"], meta["val_official_utf8_bytes"])
        out["bytes_per_token"] = meta["val_official_utf8_bytes"] / (meta["val_official_tokens"] - 1)
    return out


def main(argv=None):
    from .config import Config
    from .model import GPT
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--data_dir", default=None)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", default=None)
    args = p.parse_args(argv)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = Config.from_dict(ck["config"])
    if args.data_dir:
        cfg = cfg.replace(data_dir=args.data_dir)
    model = GPT(cfg)
    model.load_state_dict(ck["model"])
    model.to(args.device)
    amp = args.device.startswith("cuda")
    val = load_split(cfg.data_dir, "val")
    offs = fixed_offsets(len(val), cfg.eval_batches * cfg.eval_batch_size, cfg.block_size, cfg.eval_seed)
    res = {"ckpt": args.ckpt,
           "val_fixed": eval_windows(model, val, offs, cfg.block_size, cfg.eval_batch_size, args.device, amp),
           "val_official": official_eval(model, cfg, args.device, amp)}
    print(json.dumps(res, indent=2))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
