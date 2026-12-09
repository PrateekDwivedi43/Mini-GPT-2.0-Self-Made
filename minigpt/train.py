"""Training loop: gradient accumulation, resumable checkpoints, optional torch.compile,
deterministic evaluation. One run writes ``results/<run_name>.json``.

Usage:
  python -m minigpt.train --config configs/baseline.yaml [--set key=value ...]
  python -m minigpt.train --config configs/baseline.yaml --set resume=auto out_dir=/content/drive/MyDrive/minigpt
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import platform
import random
import re
import signal
import subprocess
import sys
import time
import warnings
from typing import Callable, Optional

import numpy as np
import torch

from .config import Config, add_config_args, load_config, save_config_yaml
from .data import TrainSampler, fixed_offsets, get_batch, load_meta, load_split
from .evaluate import autocast_ctx, eval_windows, official_eval
from .model import GPT

# Config fields that may differ between a checkpoint and the resuming run.
RESUME_SAFE_KEYS = {"resume", "stop_at_step", "compile", "device", "out_dir", "results_dir",
                    "ckpt_interval", "keep_ckpts", "grad_accum", "micro_batch", "eval_official",
                    "data_dir"}


# ---------------------------------------------------------------- helpers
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


def forward_backward(model, x, y, grad_accum: int, device: str, amp: bool, scaler) -> torch.Tensor:
    """Accumulate gradients of the mean loss over ``x`` in ``grad_accum`` equal micro-batches.

    Each micro-batch loss is divided by ``grad_accum`` so the summed gradient equals the
    gradient of the full-batch mean loss. Returns the (detached) full-batch mean loss.
    The caller unscales once per optimizer step."""
    total = torch.zeros((), device=x.device)
    for xm, ym in zip(x.chunk(grad_accum), y.chunk(grad_accum)):
        with autocast_ctx(device, amp):
            _, loss = model(xm, ym)
        scaler.scale(loss / grad_accum).backward()
        total += loss.detach().float()
    return total / grad_accum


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


def atomic_save(obj, path: str) -> None:
    """Write to a temp file in the same directory, fsync, then os.replace (atomic on POSIX,
    Windows and Google Drive mounts): a crash never leaves a half-written checkpoint."""
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


_CKPT_RE = re.compile(r"ckpt_(\d+)\.pt$")


def list_checkpoints(run_dir: str) -> list:
    """[(step, path)] sorted by step; ignores temp files."""
    out = []
    for p in glob.glob(os.path.join(run_dir, "ckpt_*.pt")):
        m = _CKPT_RE.search(os.path.basename(p))
        if m:
            out.append((int(m.group(1)), p))
    return sorted(out)


def find_latest_checkpoint(run_dir: str) -> Optional[str]:
    ck = list_checkpoints(run_dir)
    return ck[-1][1] if ck else None


def unwrap(model):
    return getattr(model, "_orig_mod", model)


# ---------------------------------------------------------------- trainer
class Trainer:
    def __init__(self, cfg: Config, step_hook: Optional[Callable] = None):
        self.cfg = cfg
        self.step_hook = step_hook
        self.device = resolve_device(cfg)
        self.amp = use_amp(cfg, self.device)
        self.run_dir = os.path.join(cfg.out_dir, cfg.run_name)
        os.makedirs(self.run_dir, exist_ok=True)

        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed)
        random.seed(cfg.seed)

        self.meta = load_meta(cfg.data_dir)
        if self.meta["vocab_size"] != cfg.vocab_size:
            raise ValueError(f"vocab_size {cfg.vocab_size} != data vocab {self.meta['vocab_size']}")
        self.train_data = load_split(cfg.data_dir, "train")
        if cfg.train_tokens_frac < 1.0:      # data scaling: only the first fraction of the stream
            self.train_data = self.train_data[:int(cfg.train_tokens_frac * len(self.train_data))]
        self.val_data = load_split(cfg.data_dir, "val")

        self.model = GPT(cfg).to(self.device)   # built on CPU first, as in the notebook
        self.fmodel = self.model                # module used for forward passes (maybe compiled)
        self.optimizer = configure_optimizer(self.model, cfg)
        self.scaler = make_grad_scaler(self.amp)
        self.sampler = TrainSampler(self.train_data, cfg.block_size, seed=cfg.seed)

        # fixed evaluation windows: identical for every run on the same data
        bs = cfg.eval_batch_size
        self.val_offsets = fixed_offsets(len(self.val_data), cfg.eval_batches * bs, cfg.block_size, cfg.eval_seed)
        self.train_offsets = fixed_offsets(len(self.train_data), cfg.eval_train_batches * bs, cfg.block_size,
                                           cfg.eval_seed + 1)

        self.step = 0
        self.history = {"step": [], "lr": [], "train_running": [], "train_eval": [], "val": [], "elapsed_s": []}
        self.run_loss_sum = 0.0
        self.run_loss_n = 0
        self.train_seconds = 0.0    # optimizer steps only (eval excluded)
        self.wall_seconds = 0.0     # everything inside the loop, summed over sessions
        self.sessions = 0
        self.compile_info = {"requested": cfg.compile, "used": False, "error": None}
        self._stop_requested = False

    # ---------------- checkpointing
    def state(self) -> dict:
        return {
            "model": unwrap(self.model).state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scaler": self.scaler.state_dict(),
            "step": self.step,
            "config": self.cfg.to_dict(),
            "history": self.history,
            "run_loss": (self.run_loss_sum, self.run_loss_n),
            "timers": (self.train_seconds, self.wall_seconds, self.sessions),
            "sampler": self.sampler.state_dict(),
            "rng": {
                "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                "numpy": np.random.get_state(),
                "python": random.getstate(),
            },
        }

    def save_checkpoint(self) -> str:
        path = os.path.join(self.run_dir, f"ckpt_{self.step:07d}.pt")
        atomic_save(self.state(), path)
        for _, old in list_checkpoints(self.run_dir)[:-max(1, self.cfg.keep_ckpts)]:
            try:
                os.remove(old)
            except OSError:
                pass
        print(f"[ckpt] saved {path}", flush=True)
        return path

    def load_checkpoint(self, path: str) -> None:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        old = ck["config"]
        new = self.cfg.to_dict()
        diff = {k for k in new if k not in RESUME_SAFE_KEYS and old.get(k) != new[k]}
        if diff:
            raise ValueError(f"checkpoint config differs from this run in {sorted(diff)}; refusing to resume")
        unwrap(self.model).load_state_dict(ck["model"])
        self.optimizer.load_state_dict(ck["optimizer"])
        self.scaler.load_state_dict(ck["scaler"])
        self.step = ck["step"]
        self.history = ck["history"]
        self.run_loss_sum, self.run_loss_n = ck["run_loss"]
        self.train_seconds, self.wall_seconds, self.sessions = ck["timers"]
        self.sampler.load_state_dict(ck["sampler"])
        rng = ck["rng"]
        torch.set_rng_state(rng["torch"])
        if rng["cuda"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(rng["cuda"])
        np.random.set_state(rng["numpy"])
        random.setstate(rng["python"])
        print(f"[ckpt] resumed from {path} at step {self.step}", flush=True)

    def maybe_resume(self) -> None:
        r = self.cfg.resume
        if not r:
            return
        path = find_latest_checkpoint(self.run_dir) if r == "auto" else r
        if path is None:
            print(f"[ckpt] resume=auto: no checkpoint in {self.run_dir}, starting fresh", flush=True)
            return
        self.load_checkpoint(path)

    # ---------------- compile
    def maybe_compile(self) -> None:
        if not self.cfg.compile:
            return
        try:
            compiled = torch.compile(self.model)
            # compile is lazy: run one real step on a throwaway batch to surface errors now,
            # restoring every RNG so the probe does not change the run
            cpu_rng = torch.get_rng_state()
            cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
            x, y = get_batch(self.train_data, self.cfg.micro_batch_size, self.cfg.block_size, self.device,
                             generator=torch.Generator().manual_seed(0))
            forward_backward(compiled, x, y, 1, self.device, self.amp, make_grad_scaler(self.amp))
            self.optimizer.zero_grad(set_to_none=True)
            torch.set_rng_state(cpu_rng)
            if cuda_rng is not None:
                torch.cuda.set_rng_state_all(cuda_rng)
            self.fmodel = compiled
            self.compile_info["used"] = True
        except Exception as e:  # noqa: BLE001
            self.optimizer.zero_grad(set_to_none=True)
            self.compile_info["error"] = f"{type(e).__name__}: {e}"[:500]
            warnings.warn(f"torch.compile failed, falling back to eager: {self.compile_info['error']}")

    # ---------------- evaluation
    def evaluate(self, n_val_batches: int) -> dict:
        bs, T = self.cfg.eval_batch_size, self.cfg.block_size
        val = eval_windows(self.fmodel, self.val_data, self.val_offsets[:n_val_batches * bs], T, bs,
                           self.device, self.amp)
        tr = eval_windows(self.fmodel, self.train_data, self.train_offsets, T, bs, self.device, self.amp)
        return {"val": val, "train_eval": tr}

    @torch.no_grad()
    def legacy_estimate(self) -> dict:
        """The notebook's estimate_loss: eval_iters random batches per split (noisy; kept only
        to compare with the original 1.681)."""
        g = torch.Generator().manual_seed(self.cfg.seed + 999)
        self.fmodel.eval()
        out = {}
        for split, d in (("train", self.train_data), ("val", self.val_data)):
            losses = []
            for _ in range(self.cfg.eval_iters):
                x, y = get_batch(d, self.cfg.batch_size, self.cfg.block_size, self.device, generator=g)
                with autocast_ctx(self.device, self.amp):
                    _, loss = self.fmodel(x, y)
                losses.append(loss.item())
            out[split] = float(np.mean(losses))
        self.fmodel.train()
        return out

    def _sync(self):
        if self.device.startswith("cuda"):
            torch.cuda.synchronize()

    def _log_eval(self, it: int, t_wall: float) -> None:
        n = self.cfg.eval_batches if it == self.cfg.max_iters else self.cfg.eval_batches_interval
        ev = self.evaluate(n)
        run = self.run_loss_sum / self.run_loss_n if self.run_loss_n else None
        self.run_loss_sum, self.run_loss_n = 0.0, 0
        h = self.history
        h["step"].append(it); h["lr"].append(get_lr(it, self.cfg)); h["train_running"].append(run)
        h["train_eval"].append(ev["train_eval"]); h["val"].append(ev["val"])
        h["elapsed_s"].append(self.wall_seconds + time.time() - t_wall)
        rs = f"{run:.3f}" if run is not None else "  -  "
        print(f"step {it:5d} | train(run) {rs} | train(eval) {ev['train_eval']:.3f} | val {ev['val']:.3f} "
              f"(ppl {math.exp(ev['val']):6.2f}) | lr {get_lr(it, self.cfg):.1e} | "
              f"{h['elapsed_s'][-1] / 60:5.1f} min", flush=True)

    # ---------------- main loop
    def request_stop(self, *_):
        if self._stop_requested:   # second Ctrl-C: give up immediately
            raise KeyboardInterrupt
        self._stop_requested = True
        print("\n[signal] stop requested: finishing the current step, then saving a checkpoint", flush=True)

    def _install_signals(self):
        old = {}
        for s in (signal.SIGINT, signal.SIGTERM):
            try:
                old[s] = signal.signal(s, self.request_stop)
            except (ValueError, OSError):   # not in the main thread
                pass
        return old

    def run(self) -> dict:
        cfg = self.cfg
        self.maybe_resume()
        self.maybe_compile()
        self.sessions += 1
        n_params = unwrap(self.model).num_params()
        n_nonemb = unwrap(self.model).num_params(non_embedding=True)
        print(f"Parameters: {n_params/1e6:.2f}M total | {n_nonemb/1e6:.2f}M non-embedding | "
              f"tokens per step: {cfg.batch_size * cfg.block_size:,} "
              f"({cfg.grad_accum} x {cfg.micro_batch_size} sequences)", flush=True)
        if self.device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()

        old_handlers = self._install_signals()
        session_start_step = self.step
        t_wall = time.time()
        status = "complete"
        # running training loss is accumulated on the device: no per-step host sync
        run_sum = torch.zeros((), device=self.device)
        run_n = 0
        self.fmodel.train()

        def flush_running():
            nonlocal run_sum, run_n
            self.run_loss_sum += run_sum.item()
            self.run_loss_n += run_n
            run_sum = torch.zeros((), device=self.device)
            run_n = 0

        def end_segment(t_seg):
            self._sync()
            self.train_seconds += time.time() - t_seg

        try:
            it = self.step
            evaluated_now = bool(self.history["step"]) and self.history["step"][-1] == it
            t_seg = time.time()
            while True:
                eval_due = (it % cfg.eval_interval == 0 or it == cfg.max_iters) and not evaluated_now
                stop_due = self._stop_requested or (cfg.stop_at_step is not None and it >= cfg.stop_at_step)
                ckpt_due = (cfg.ckpt_interval and it > 0 and it % cfg.ckpt_interval == 0
                            and it != session_start_step and it != cfg.max_iters)
                if eval_due or stop_due or ckpt_due or it == cfg.max_iters:
                    end_segment(t_seg)
                    flush_running()
                    if eval_due:
                        self._log_eval(it, t_wall)
                    if it == cfg.max_iters:
                        break
                    if stop_due:
                        status = "interrupted"
                        break
                    if ckpt_due:
                        self.wall_seconds += time.time() - t_wall; t_wall = time.time()
                        self.save_checkpoint()
                    t_seg = time.time()
                evaluated_now = False

                for g in self.optimizer.param_groups:
                    g['lr'] = get_lr(it, cfg)
                x, y = self.sampler.next(cfg.batch_size, self.device)
                self.optimizer.zero_grad(set_to_none=True)
                loss = forward_backward(self.fmodel, x, y, cfg.grad_accum, self.device, self.amp, self.scaler)
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), cfg.grad_clip)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                run_sum += loss
                run_n += 1

                it += 1
                self.step = it
                if self.step_hook is not None:
                    self.step_hook(self, it)
        finally:
            for s, h in old_handlers.items():
                signal.signal(s, h)
        self.wall_seconds += time.time() - t_wall

        if status == "interrupted":
            self.save_checkpoint()
            print(f"[stop] checkpoint saved at step {self.step}; continue with --set resume=auto", flush=True)
            return {"status": "interrupted", "step": self.step, "run_dir": self.run_dir}
        return self.finish()

    def finish(self) -> dict:
        cfg = self.cfg
        t0 = time.time()
        legacy = self.legacy_estimate()
        official = official_eval(self.fmodel, cfg, self.device, self.amp) if cfg.eval_official else None
        final_eval_seconds = time.time() - t0
        tokens = cfg.max_iters * cfg.batch_size * cfg.block_size
        m = unwrap(self.model)
        result = {
            "run_name": cfg.run_name,
            "status": "complete",
            "config": cfg.to_dict(),
            "params": {"total": m.num_params(), "non_embedding": m.num_params(non_embedding=True),
                       "embedding": m.num_params() - m.num_params(non_embedding=True)},
            "metrics": {
                "final_val": self.history["val"][-1],                 # 200 fixed batches (eval_seed)
                "final_train_eval": self.history["train_eval"][-1],   # fixed train windows, eval mode
                "final_train_running": self.history["train_running"][-1],
                "final_val_legacy": legacy["val"],                    # notebook-style 40 random batches
                "final_train_legacy": legacy["train"],
                "val_official": official,
                "eval_protocol": {"val_windows": cfg.eval_batches * cfg.eval_batch_size,
                                  "val_tokens": cfg.eval_batches * cfg.eval_batch_size * cfg.block_size,
                                  "train_windows": cfg.eval_train_batches * cfg.eval_batch_size,
                                  "eval_seed": cfg.eval_seed},
            },
            "history": self.history,
            "train_tokens_available": int(len(self.train_data)),
            "timings": {
                "train_seconds": self.train_seconds,
                "wall_seconds": self.wall_seconds,
                "final_eval_seconds": final_eval_seconds,
                "tokens_trained": tokens,
                "tokens_per_sec_train": tokens / self.train_seconds if self.train_seconds else None,
                "tokens_per_sec_wall": tokens / self.wall_seconds if self.wall_seconds else None,
                "sessions": self.sessions,
                "peak_mem_bytes": torch.cuda.max_memory_allocated() if self.device.startswith("cuda") else None,
            },
            "compile": self.compile_info,
            "env": env_info(self.device),
            "data_meta": self.meta,
        }
        atomic_save({"model": m.state_dict(), "config": cfg.to_dict(), "history": self.history},
                    os.path.join(self.run_dir, "final.pt"))
        save_config_yaml(cfg, os.path.join(self.run_dir, "config.yaml"))
        os.makedirs(cfg.results_dir, exist_ok=True)
        out = os.path.join(cfg.results_dir, f"{cfg.run_name}.json")
        with open(out, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
        print(f"Done: val {result['metrics']['final_val']:.4f} (fixed windows) | "
              f"val_legacy {legacy['val']:.4f} | train {self.train_seconds/60:.1f} min | "
              f"{result['timings']['tokens_per_sec_train'] or 0:,.0f} tok/s | wrote {out}", flush=True)
        return result


def train(cfg: Config, step_hook: Optional[Callable] = None) -> dict:
    return Trainer(cfg, step_hook).run()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(p)
    p.add_argument("--resume", default=None, help="shortcut for --set resume=... (auto or a path)")
    p.add_argument("--compile", action="store_true", help="shortcut for --set compile=true")
    args = p.parse_args(argv)
    overrides = list(args.set)
    if args.resume:
        overrides.append(f"resume={args.resume}")
    if args.compile:
        overrides.append("compile=true")
    cfg = load_config(args.config, overrides)
    res = train(cfg)
    if res.get("status") == "interrupted":
        sys.exit(130)


if __name__ == "__main__":
    main()
