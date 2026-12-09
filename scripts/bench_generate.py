"""KV-cache generation benchmark. Writes results/bench_generate.json.

Grid: model {MHA n_kv_head=8, GQA n_kv_head=2} x batch {1, 4, 16} x prompt {16, 128} x
{uncached, cached}. Each generation runs until the 256-token block_size limit (no early stop),
greedy decoding. One warm-up generation per cell, then the median of --repeats timed runs.
torch.cuda.synchronize() is called around every timed region.

Recorded per cell: prefill latency, decode tokens/s, per-token (per decode step) latency
p50/p95, peak GPU memory, KV-cache bytes. Speed does not depend on the weight values, so the
default uses a randomly initialised model with the A5 architecture; pass --ckpt to use trained
weights instead (its config then defines the architecture).

  python scripts/bench_generate.py                      # GPU, full grid
  python scripts/bench_generate.py --quick --out /tmp/b.json   # tiny CPU smoke run
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from minigpt.config import load_config  # noqa: E402
from minigpt.evaluate import autocast_ctx  # noqa: E402
from minigpt.kv_cache import KVCache  # noqa: E402
from minigpt.model import GPT  # noqa: E402
from minigpt.train import env_info  # noqa: E402


def sync(device):
    if device.startswith("cuda"):
        torch.cuda.synchronize()


@torch.no_grad()
def run_once(model, prompt, n_new, cached, device, amp):
    """Greedy generation of n_new tokens. Returns prefill seconds, per-step seconds, cache bytes."""
    B, T0 = prompt.shape
    cache = None
    if cached:
        dtype = torch.float16 if amp else next(model.parameters()).dtype
        cache = KVCache.for_model(model, B, max_len=T0 + n_new, dtype=dtype)
    sync(device)
    t0 = time.perf_counter()
    with autocast_ctx(device, amp):
        logits, _ = model(prompt, kv_cache=cache, start_pos=0) if cached else model(prompt)
    nxt = logits[:, -1].argmax(-1, keepdim=True)
    sync(device)
    prefill = time.perf_counter() - t0
    out = torch.cat((prompt, nxt), dim=1)
    steps = []
    for _ in range(n_new - 1):
        t = time.perf_counter()
        with autocast_ctx(device, amp):
            if cached:
                logits, _ = model(nxt, kv_cache=cache, start_pos=out.size(1) - 1)
            else:
                logits, _ = model(out)
        nxt = logits[:, -1].argmax(-1, keepdim=True)
        out = torch.cat((out, nxt), dim=1)
        sync(device)
        steps.append(time.perf_counter() - t)
    assert out.size(1) == T0 + n_new <= model.cfg.block_size
    return prefill, steps, (cache.nbytes() if cache is not None else 0)


def bench_cell(model, B, T0, cached, device, amp, repeats, vocab):
    n_new = model.cfg.block_size - T0
    g = torch.Generator().manual_seed(0)
    prompt = torch.randint(0, vocab, (B, T0), generator=g).to(device)
    run_once(model, prompt, n_new, cached, device, amp)                # warm-up
    pre, tps, p50, p95, total, peak = [], [], [], [], [], 0
    kv_bytes = 0
    for _ in range(repeats):
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        prefill, steps, kv_bytes = run_once(model, prompt, n_new, cached, device, amp)
        if device.startswith("cuda"):
            peak = max(peak, torch.cuda.max_memory_allocated())
        pre.append(prefill)
        tps.append(B * len(steps) / sum(steps) if steps else float("nan"))
        p50.append(float(np.percentile(steps, 50)) if steps else float("nan"))
        p95.append(float(np.percentile(steps, 95)) if steps else float("nan"))
        total.append(prefill + sum(steps))
    med = statistics.median
    return {
        "batch": B, "prompt_len": T0, "new_tokens": n_new, "mode": "cached" if cached else "uncached",
        "repeats": repeats,
        "prefill_ms": 1000 * med(pre),
        "decode_tokens_per_s": med(tps),
        "per_token_ms_p50": 1000 * med(p50),
        "per_token_ms_p95": 1000 * med(p95),
        "total_ms": 1000 * med(total),
        "peak_mem_bytes": peak if device.startswith("cuda") else None,
        "kv_cache_bytes": kv_bytes,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="configs/llama_style.yaml")
    p.add_argument("--ckpt", default=None)
    p.add_argument("--kv_heads", nargs="*", type=int, default=[8, 2])
    p.add_argument("--batches", nargs="*", type=int, default=[1, 4, 16])
    p.add_argument("--prompts", nargs="*", type=int, default=[16, 128])
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--quick", action="store_true", help="tiny model on CPU, for testing the script")
    p.add_argument("--out", default="results/bench_generate.json")
    args = p.parse_args()

    sets = []
    if args.quick:
        sets = ["n_layer=2", "n_embd=64", "n_head=4", "block_size=32", "vocab_size=97"]
        args.kv_heads, args.batches, args.prompts, args.repeats = [4, 1], [1, 2], [4], 1
    device = args.device
    amp = device.startswith("cuda")
    rows, models = [], []
    for kv in args.kv_heads:
        if args.ckpt:
            ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
            from minigpt.config import Config
            cfg = Config.from_dict(ck["config"])
            if cfg.kv_heads != kv:
                print(f"[skip] checkpoint has n_kv_head={cfg.kv_heads}, not {kv}")
                continue
            model = GPT(cfg)
            model.load_state_dict(ck["model"])
            weights = args.ckpt
        else:
            cfg = load_config(args.config, sets + [f"n_kv_head={kv}"])
            torch.manual_seed(0)
            model = GPT(cfg)
            weights = "random init (speed does not depend on weight values)"
        model.to(device).eval()
        label = f"{'MHA' if kv == cfg.n_head else 'GQA'} (n_kv_head={kv})"
        models.append({"label": label, "n_kv_head": kv, "params_total": model.num_params(),
                       "weights": weights, "config": cfg.to_dict()})
        for B in args.batches:
            for T0 in args.prompts:
                for cached in (False, True):
                    r = bench_cell(model, B, T0, cached, device, amp, args.repeats, cfg.vocab_size)
                    r.update({"model": label, "n_kv_head": kv})
                    rows.append(r)
                    print(f"{label:<20} B={B:<3} prompt={T0:<4} {r['mode']:<9} "
                          f"prefill {r['prefill_ms']:8.2f} ms | decode {r['decode_tokens_per_s']:10.1f} tok/s | "
                          f"p50 {r['per_token_ms_p50']:7.2f} ms p95 {r['per_token_ms_p95']:7.2f} ms | "
                          f"kv {r['kv_cache_bytes'] / 2**20:7.2f} MiB", flush=True)
        del model
        if device.startswith("cuda"):
            torch.cuda.empty_cache()

    res = {"kind": "bench_generate", "quick": args.quick, "device": device, "amp_fp16": amp,
           "env": env_info(device), "models": models, "rows": rows}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
