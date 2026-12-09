"""Training loop (moved from gpt.ipynb without behaviour change).

Usage:  python -m minigpt.train --config configs/baseline.yaml [--set key=value ...]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import subprocess
import sys
import time

import torch

from .config import Config, add_config_args, load_config, save_config_yaml
from .data import get_batch, load_meta, load_split
from .model import GPT


def resolve_device(cfg: Config) -> str:
    if cfg.device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return cfg.device


def use_amp(cfg: Config, device: str) -> bool:
    if cfg.amp == "auto":
        return device.startswith("cuda")
    return cfg.amp == "on"


def make_grad_scaler(enabled: bool):
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):  # torch < 2.3
        return torch.cuda.amp.GradScaler(enabled=enabled)


def get_lr(it: int, cfg: Config) -> float:
    """Linear warmup, then cosine decay to ``min_lr_frac`` of the peak LR."""
    lr = cfg.learning_rate
    if it < cfg.warmup_iters:
        return lr * (it + 1) / cfg.warmup_iters
    t = (it - cfg.warmup_iters) / max(1, cfg.max_iters - cfg.warmup_iters)
    m = cfg.min_lr_frac
    return m * lr + (1 - m) * lr * 0.5 * (1 + math.cos(math.pi * t))


def configure_optimizer(model: torch.nn.Module, cfg: Config) -> torch.optim.Optimizer:
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    return torch.optim.AdamW(
        [{'params': decay, 'weight_decay': cfg.weight_decay},
         {'params': no_decay, 'weight_decay': 0.0}],
        lr=cfg.learning_rate, betas=(cfg.beta1, cfg.beta2))


def env_info(device: str) -> dict:
    info = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "device": device,
        "gpu": torch.cuda.get_device_name(0) if device.startswith("cuda") else None,
    }
    try:
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        info["git_commit"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, stderr=subprocess.DEVNULL).decode().strip()
        info["git_dirty"] = bool(subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=no"], cwd=root,
            stderr=subprocess.DEVNULL).decode().strip())
    except Exception:
        info["git_commit"], info["git_dirty"] = None, None
    return info


def train(cfg: Config) -> dict:
    device = resolve_device(cfg)
    amp = use_amp(cfg, device)
    torch.manual_seed(cfg.seed)

    meta = load_meta(cfg.data_dir)
    if meta["vocab_size"] != cfg.vocab_size:
        raise ValueError(f"vocab_size {cfg.vocab_size} != data vocab {meta['vocab_size']}")
    train_data = load_split(cfg.data_dir, "train")
    val_data = load_split(cfg.data_dir, "val")

    model = GPT(cfg).to(device)
    n_params = model.num_params()
    print(f"Parameters: {n_params/1e6:.1f}M | tokens per step: {cfg.batch_size*cfg.block_size:,}")
    optimizer = configure_optimizer(model, cfg)
    scaler = make_grad_scaler(amp)
    autocast = lambda: torch.autocast(device_type="cuda" if device.startswith("cuda") else "cpu",
                                      dtype=torch.float16, enabled=amp)

    def batch(split):
        d = train_data if split == 'train' else val_data
        return get_batch(d, cfg.batch_size, cfg.block_size, device)

    @torch.no_grad()
    def estimate_loss():
        model.eval()
        out = {}
        for split in ('train', 'val'):
            losses = torch.zeros(cfg.eval_iters)
            for k in range(cfg.eval_iters):
                X, Y = batch(split)
                with autocast():
                    _, loss = model(X, Y)
                losses[k] = loss.item()
            out[split] = losses.mean().item()
        model.train()
        return out

    history = {'step': [], 'train': [], 'val': []}
    start = time.time()
    model.train()
    for it in range(cfg.max_iters + 1):
        if it % cfg.eval_interval == 0 or it == cfg.max_iters:
            l = estimate_loss()
            history['step'].append(it); history['train'].append(l['train']); history['val'].append(l['val'])
            el = time.time() - start
            print(f"step {it:5d} | train {l['train']:.3f} | val {l['val']:.3f} (ppl {math.exp(l['val']):7.1f}) "
                  f"| lr {get_lr(it, cfg):.1e} | {el/60:5.1f} min", flush=True)
        if it == cfg.max_iters:
            break

        for g in optimizer.param_groups:
            g['lr'] = get_lr(it, cfg)
        xb, yb = batch('train')
        with autocast():
            _, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        scaler.step(optimizer)
        scaler.update()

    total = time.time() - start
    tok_s = cfg.max_iters * cfg.batch_size * cfg.block_size / total
    print(f"\nDone in {total/60:.1f} min | {tok_s:,.0f} tokens/sec | final val loss {history['val'][-1]:.3f}")

    result = {
        "run_name": cfg.run_name,
        "config": cfg.to_dict(),
        "params": {"total": n_params, "non_embedding": model.num_params(non_embedding=True)},
        "metrics": {"final_train_legacy": history['train'][-1], "final_val_legacy": history['val'][-1]},
        "history": history,
        "timings": {"wall_seconds": total, "tokens_per_sec_wall": tok_s},
        "env": env_info(device),
        "data_meta": meta,
    }
    run_dir = os.path.join(cfg.out_dir, cfg.run_name)
    os.makedirs(run_dir, exist_ok=True)
    torch.save({'model': model.state_dict(), 'config': cfg.to_dict(), 'history': history},
               os.path.join(run_dir, "final.pt"))
    os.makedirs(cfg.results_dir, exist_ok=True)
    with open(os.path.join(cfg.results_dir, f"{cfg.run_name}.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    save_config_yaml(cfg, os.path.join(run_dir, "config.yaml"))
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    add_config_args(p)
    args = p.parse_args(argv)
    cfg = load_config(args.config, args.set)
    train(cfg)


if __name__ == "__main__":
    main()
