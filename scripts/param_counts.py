"""Total and non-embedding parameter counts for every config and ablation variant.
Writes results/param_counts.json. Models are built on the meta device (no memory, no data).

  python scripts/param_counts.py
"""
from __future__ import annotations

import glob
import json
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from minigpt.config import load_config  # noqa: E402
from minigpt.model import GPT, swiglu_hidden  # noqa: E402
from run_ablation import VARIANTS, build_config  # noqa: E402


def counts(cfg) -> dict:
    with torch.device("meta"):
        m = GPT(cfg)
    total, nonemb = m.num_params(), m.num_params(non_embedding=True)
    mlp = m.blocks[0].mlp
    return {"run_name": cfg.run_name, "n_layer": cfg.n_layer, "n_embd": cfg.n_embd, "n_head": cfg.n_head,
            "n_kv_head": cfg.kv_heads, "vocab_size": cfg.vocab_size, "norm": cfg.norm, "pos": cfg.pos,
            "mlp": cfg.mlp, "mlp_hidden": swiglu_hidden(cfg.n_embd) if cfg.mlp == "swiglu" else 4 * cfg.n_embd,
            "mlp_params_per_layer": sum(p.numel() for p in mlp.parameters()),
            "total": total, "non_embedding": nonemb, "embedding": total - nonemb}


def main():
    out = {"kind": "param_counts", "configs": {}, "ablation": {}}
    for path in sorted(glob.glob(os.path.join(ROOT, "configs", "*.yaml"))):
        name = os.path.splitext(os.path.basename(path))[0]
        out["configs"][name] = counts(load_config(path))
    for run, (label, _) in VARIANTS.items():
        c = counts(build_config(os.path.join(ROOT, "configs", "ablation.yaml"), run, 1337, []))
        c["change"] = label
        out["ablation"][run] = c
    for k, v in {**out["configs"], **{f"ablation {k}": v for k, v in out["ablation"].items()}}.items():
        print(f"{k:<22} total {v['total']:>12,}  non-embedding {v['non_embedding']:>12,}  mlp/layer {v['mlp_params_per_layer']:>10,}")
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "param_counts.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
