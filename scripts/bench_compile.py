"""Training throughput, eager vs torch.compile, for one config. Writes results/bench_compile.json.

Times ``--steps`` full optimizer steps (forward, backward, clip, AdamW) after ``--warmup`` steps,
with torch.cuda.synchronize() around the timed region. Batches are random windows of the real
training data if it exists (speed does not depend on token values).

  python scripts/bench_compile.py --config configs/baseline.yaml
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from minigpt.config import add_config_args, load_config  # noqa: E402
from minigpt.train import (configure_optimizer, env_info, forward_backward, make_grad_scaler,  # noqa: E402
                           resolve_device, use_amp)
from minigpt.model import GPT  # noqa: E402


def batches(cfg, device, n):
    g = torch.Generator().manual_seed(0)
    try:
        from minigpt.data import get_batch, load_split
        data = load_split(cfg.data_dir, "train")
        return [get_batch(data, cfg.batch_size, cfg.block_size, device, g) for _ in range(n)]
    except FileNotFoundError:
        warnings.warn("training data not found: using random tokens")
        return [(torch.randint(0, cfg.vocab_size, (cfg.batch_size, cfg.block_size), generator=g).to(device),
                 torch.randint(0, cfg.vocab_size, (cfg.batch_size, cfg.block_size), generator=g).to(device))
                for _ in range(n)]


def bench(cfg, compiled: bool, steps: int, warmup: int) -> dict:
    device, amp = resolve_device(cfg), None
    amp = use_amp(cfg, device)
    torch.manual_seed(cfg.seed)
    model = GPT(cfg).to(device)
    fmodel = model
    out = {"mode": "compile" if compiled else "eager", "ok": True, "error": None}
    t_compile = time.time()
    if compiled:
        try:
            fmodel = torch.compile(model)
        except Exception as e:  # noqa: BLE001
            return {**out, "ok": False, "error": f"{type(e).__name__}: {e}"[:500]}
    opt = configure_optimizer(model, cfg)
    scaler = make_grad_scaler(amp)
    data = batches(cfg, device, warmup + steps)

    def step(x, y):
        opt.zero_grad(set_to_none=True)
        forward_backward(fmodel, x, y, cfg.grad_accum, device, amp, scaler)
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        scaler.step(opt)
        scaler.update()

    try:
        for x, y in data[:warmup]:
            step(x, y)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        out["warmup_seconds_incl_compile"] = time.time() - t_compile
        if device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        for x, y in data[warmup:]:
            step(x, y)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        dt = time.time() - t0
    except Exception as e:  # noqa: BLE001
        return {**out, "ok": False, "error": f"{type(e).__name__}: {e}"[:500]}
    out.update({
        "timed_steps": steps,
        "seconds": dt,
        "tokens_per_sec": steps * cfg.batch_size * cfg.block_size / dt,
        "ms_per_step": 1000 * dt / steps,
        "peak_mem_bytes": torch.cuda.max_memory_allocated() if device.startswith("cuda") else None,
    })
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(p)
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--out", default="results/bench_compile.json")
    args = p.parse_args()
    cfg = load_config(args.config, args.set)
    device = resolve_device(cfg)
    res = {"kind": "bench_compile", "config": cfg.to_dict(), "env": env_info(device),
           "eager": bench(cfg, False, args.steps, args.warmup),
           "compile": bench(cfg, True, args.steps, args.warmup)}
    e, c = res["eager"], res["compile"]
    if e.get("ok") and c.get("ok"):
        res["speedup"] = c["tokens_per_sec"] / e["tokens_per_sec"]
    print(json.dumps({k: res[k] for k in ("eager", "compile")}, indent=2))
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
