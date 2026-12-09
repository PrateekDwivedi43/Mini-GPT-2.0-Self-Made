"""Run the architecture ablation grid on the compressed budget (configs/ablation.yaml).

Runs (one change at a time from the baseline A0):
  A0 baseline   A1 +RMSNorm   A2 +RoPE   A3 +SwiGLU   A4 +GQA (n_kv_head=2)   A5 all four
Optional: A6 = A5 with dropout 0.0; L1-L4 = leave-one-out from A5.

Seeds: 1337 and 2024 for every run, plus 42 for A0 (noise floor).
Each run writes results/ablation_<run>_seed<seed>.json. Finished runs are skipped and
interrupted runs resume from their last checkpoint, so the script can be re-run after a
Colab disconnect until the grid is complete.

  python scripts/run_ablation.py                      # core grid A0-A5 (14 runs)
  python scripts/run_ablation.py --runs A0 A1 --seeds 1337
  python scripts/run_ablation.py --runs A6 L1 L2 L3 L4   # optional runs
  python scripts/run_ablation.py --dry_run            # list runs, param counts, status
  python scripts/run_ablation.py --set out_dir=/content/drive/MyDrive/minigpt_runs
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from minigpt.config import load_config  # noqa: E402

BASE = {"norm": "layernorm", "pos": "learned", "mlp": "gelu", "n_kv_head": 8}
ALL4 = {"norm": "rmsnorm", "pos": "rope", "mlp": "swiglu", "n_kv_head": 2}
VARIANTS = {
    "A0": ("baseline", {}),
    "A1": ("+RMSNorm", {"norm": "rmsnorm"}),
    "A2": ("+RoPE", {"pos": "rope"}),
    "A3": ("+SwiGLU", {"mlp": "swiglu"}),
    "A4": ("+GQA (kv=2)", {"n_kv_head": 2}),
    "A5": ("all four", ALL4),
    # optional
    "A6": ("all four, dropout 0", {**ALL4, "dropout": 0.0}),
    "L1": ("A5 without RMSNorm", {**ALL4, "norm": "layernorm"}),
    "L2": ("A5 without RoPE", {**ALL4, "pos": "learned"}),
    "L3": ("A5 without SwiGLU", {**ALL4, "mlp": "gelu"}),
    "L4": ("A5 without GQA", {**ALL4, "n_kv_head": 8}),
}
CORE = ["A0", "A1", "A2", "A3", "A4", "A5"]
SEEDS = [1337, 2024]
EXTRA_SEEDS = {"A0": [42]}


def run_name(run: str, seed: int) -> str:
    return f"ablation_{run}_seed{seed}"


def planned(runs, seeds):
    out = []
    for r in runs:
        ss = list(seeds) if seeds else SEEDS + EXTRA_SEEDS.get(r, [])
        out += [(r, s) for s in ss]
    return out


def build_config(config_path, run, seed, overrides):
    flags = {k: v for k, v in VARIANTS[run][1].items()}
    sets = [f"{k}={v}" for k, v in flags.items()] + [f"seed={seed}", f"run_name={run_name(run, seed)}"]
    return load_config(config_path, sets + list(overrides))


def is_done(cfg) -> bool:
    p = os.path.join(cfg.results_dir, f"{cfg.run_name}.json")
    if not os.path.exists(p):
        return False
    with open(p, encoding="utf-8") as f:
        return json.load(f).get("status") == "complete"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="configs/ablation.yaml")
    p.add_argument("--runs", nargs="*", default=CORE, choices=list(VARIANTS))
    p.add_argument("--seeds", nargs="*", type=int, default=None, help="default: 1337 2024 (+42 for A0)")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="extra overrides for every run")
    p.add_argument("--dry_run", action="store_true")
    args = p.parse_args()

    import torch
    from minigpt.model import GPT

    plan = planned(args.runs, args.seeds)
    print(f"{'run':<26} {'change':<22} {'total':>12} {'non-emb':>12}  status")
    for run, seed in plan:
        cfg = build_config(args.config, run, seed, args.set)
        with torch.device("meta"):
            m = GPT(cfg)
        print(f"{cfg.run_name:<26} {VARIANTS[run][0]:<22} {m.num_params():>12,} "
              f"{m.num_params(non_embedding=True):>12,}  {'done' if is_done(cfg) else 'pending'}")
    if args.dry_run:
        return

    from minigpt.train import train
    for run, seed in plan:
        cfg = build_config(args.config, run, seed, args.set)
        if is_done(cfg):
            print(f"[skip] {cfg.run_name}: results exist")
            continue
        print(f"\n===== {cfg.run_name}: {VARIANTS[run][0]} =====", flush=True)
        res = train(cfg.replace(resume="auto"))
        if res.get("status") != "complete":
            print("[stop] run interrupted; re-run this script to resume")
            sys.exit(130)


if __name__ == "__main__":
    main()
