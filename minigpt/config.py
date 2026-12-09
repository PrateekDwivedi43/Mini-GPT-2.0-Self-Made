"""Run configuration: one dataclass, YAML files and ``key=value`` CLI overrides.

The dataclass defaults are the globals of the original notebook (``gpt.ipynb``),
so ``Config()`` with no arguments describes the baseline run.
"""
from __future__ import annotations

import argparse
import dataclasses
from dataclasses import dataclass, field, fields
from typing import Any, Optional

import yaml


@dataclass
class Config:
    # ---- data ----
    data_dir: str = "data/tinystories_gpt2"  # output of scripts/prepare_data.py
    n_stories: int = 300_000                 # stories used by prepare_data.py
    val_frac: float = 0.02                   # contiguous tail of the token stream
    vocab_size: int = 50_257                 # GPT-2 BPE via tiktoken
    train_tokens_frac: float = 1.0           # train on the first fraction of train.bin (data scaling)

    # ---- model ----
    block_size: int = 256
    n_embd: int = 512
    n_head: int = 8
    n_layer: int = 8
    dropout: float = 0.1
    # architecture options; the defaults reproduce the notebook model exactly
    norm: str = "layernorm"                  # layernorm | rmsnorm
    pos: str = "learned"                     # learned | rope
    mlp: str = "gelu"                        # gelu | swiglu
    n_kv_head: Optional[int] = None          # None = n_head (MHA); fewer = grouped-query attention
    rope_base: float = 10000.0
    norm_eps: float = 1e-6                   # RMSNorm only (LayerNorm keeps torch's 1e-5, as in the notebook)

    # ---- training ----
    batch_size: int = 32
    max_iters: int = 8000
    eval_interval: int = 400
    eval_iters: int = 40
    learning_rate: float = 5e-4
    warmup_iters: int = 300
    min_lr_frac: float = 0.1                 # cosine decays to 10% of the peak LR
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    beta1: float = 0.9
    beta2: float = 0.95
    seed: int = 1337
    grad_accum: int = 1                      # micro_batch = batch_size // grad_accum
    micro_batch: Optional[int] = None        # alternative to grad_accum; must divide batch_size

    # ---- evaluation (deterministic: same windows for every run) ----
    eval_seed: int = 4242                    # seeds the fixed eval windows, never the training stream
    eval_batch_size: int = 32                # windows per eval forward pass (independent of training batch)
    eval_batches: int = 200                  # final val score: 200 x 32 x 256 = 1.6M tokens
    eval_batches_interval: int = 40          # curve points every eval_interval: first 40 of the same batches
    eval_train_batches: int = 40             # fixed train windows scored in eval mode (like-for-like)
    eval_official: bool = True               # full pass over val_official.bin at the end of the run

    # ---- runtime ----
    device: str = "auto"                     # auto | cuda | cpu
    amp: str = "auto"                        # auto (fp16 on cuda) | on | off
    compile: bool = False                    # torch.compile; falls back to eager on failure
    run_name: str = "baseline"
    out_dir: str = "runs"                    # checkpoints live in out_dir/run_name (may be on Drive)
    results_dir: str = "results"
    ckpt_interval: int = 500                 # save every N optimizer steps (0 = only on stop/end)
    keep_ckpts: int = 2                      # how many step checkpoints to keep
    resume: str = ""                         # "" | auto | path/to/ckpt.pt
    stop_at_step: Optional[int] = None       # save a checkpoint and exit at this step (split sessions)

    def __post_init__(self):
        if self.norm not in ("layernorm", "rmsnorm"):
            raise ValueError(f"norm must be layernorm or rmsnorm, got {self.norm!r}")
        if self.pos not in ("learned", "rope"):
            raise ValueError(f"pos must be learned or rope, got {self.pos!r}")
        if self.mlp not in ("gelu", "swiglu"):
            raise ValueError(f"mlp must be gelu or swiglu, got {self.mlp!r}")
        if self.n_embd % self.n_head:
            raise ValueError("n_embd must be divisible by n_head")
        if self.n_head % self.kv_heads:
            raise ValueError("n_head must be divisible by n_kv_head")
        if self.pos == "rope" and (self.n_embd // self.n_head) % 2:
            raise ValueError("RoPE needs an even head dimension")
        if not 0 < self.train_tokens_frac <= 1:
            raise ValueError("train_tokens_frac must be in (0, 1]")
        if self.micro_batch is not None:
            if self.batch_size % self.micro_batch:
                raise ValueError("micro_batch must divide batch_size")
            ga = self.batch_size // self.micro_batch
            if self.grad_accum not in (1, ga):
                raise ValueError(f"grad_accum={self.grad_accum} conflicts with micro_batch={self.micro_batch}")
            self.grad_accum = ga
            self.micro_batch = None          # canonical form: grad_accum only
        if self.batch_size % self.grad_accum:
            raise ValueError("grad_accum must divide batch_size")

    @property
    def kv_heads(self) -> int:
        return self.n_head if self.n_kv_head is None else self.n_kv_head

    @property
    def head_dim(self) -> int:
        return self.n_embd // self.n_head

    @property
    def micro_batch_size(self) -> int:
        return self.batch_size // self.grad_accum

    # ------------------------------------------------------------------
    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Config":
        known = {f.name for f in fields(cls)}
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        return cls(**d)

    def replace(self, **kw) -> "Config":
        return dataclasses.replace(self, **kw)


def _coerce(name: str, raw: str) -> Any:
    """Convert a CLI string to the type of the dataclass field ``name``."""
    ftypes = {f.name: f.type for f in fields(Config)}
    if name not in ftypes:
        raise ValueError(f"unknown config key: {name}")
    val = yaml.safe_load(raw)  # handles ints, floats, bools, null, strings
    t = str(ftypes[name])
    if val is None:
        return None
    if "bool" in t:
        if isinstance(val, bool):
            return val
        raise ValueError(f"{name} expects true/false, got {raw!r}")
    if "int" in t and "float" not in t:
        if isinstance(val, bool) or not isinstance(val, (int, float)) or int(val) != val:
            raise ValueError(f"{name} expects an int, got {raw!r}")
        return int(val)
    if "float" in t:
        return float(val)
    if "str" in t:
        return str(raw)
    return val


def load_config(path: Optional[str] = None, overrides: Optional[list] = None) -> Config:
    """Defaults <- YAML file <- ``key=value`` overrides (later wins)."""
    d = Config().to_dict()
    if path:
        with open(path, "r", encoding="utf-8") as f:
            y = yaml.safe_load(f) or {}
        Config.from_dict({**d, **y})  # validates keys
        d.update(y)
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"override must be key=value, got {item!r}")
        k, v = item.split("=", 1)
        d[k.strip()] = _coerce(k.strip(), v.strip())
    cfg = Config.from_dict(d)
    # YAML may give e.g. 5e-4 as a string in old PyYAML; normalise floats/ints
    for f in fields(Config):
        v = getattr(cfg, f.name)
        if isinstance(v, str) and ("float" in str(f.type) or "int" in str(f.type)):
            setattr(cfg, f.name, _coerce(f.name, v))
    return cfg


def add_config_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--config", type=str, default=None, help="YAML config file")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                   help="override config fields, e.g. --set max_iters=100 seed=2024")


def save_config_yaml(cfg: Config, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg.to_dict(), f, sort_keys=False)
