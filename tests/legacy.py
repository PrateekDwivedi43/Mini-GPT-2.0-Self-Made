"""Build the original notebook model by executing the notebook's own cells.

This lets tests compare the refactored package against the code it replaced,
instead of against a hand-copied version that could drift.
"""
import json
import math
import os

import torch
import torch.nn as nn
from torch.nn import functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CANDIDATES = [os.path.join(ROOT, "notebooks", "legacy_gpt.ipynb"), os.path.join(ROOT, "gpt.ipynb")]


def notebook_path():
    for p in CANDIDATES:
        if os.path.exists(p):
            return p
    raise FileNotFoundError("original notebook not found")


def _cells():
    with open(notebook_path(), "r", encoding="utf-8") as f:
        nb = json.load(f)
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def legacy_namespace(**hp):
    """Return a namespace with the notebook's model classes, ``get_lr`` and globals.

    ``hp`` sets the notebook globals (n_embd, n_head, ...). Only model-definition cells
    and the ``get_lr`` function are executed: no data download, no training."""
    ns = {"math": math, "torch": torch, "nn": nn, "F": F, **hp}
    for src in _cells():
        if "class CausalSelfAttention" in src or "class GPT(nn.Module)" in src:
            exec(src, ns)
        if "def get_lr(it)" in src:
            start = src.index("def get_lr(it)")
            end = src.index("@torch.no_grad()", start)
            exec(src[start:end], ns)
    return ns


def notebook_globals():
    """Parse the hyperparameter cell's ``name = value`` lines."""
    for src in _cells():
        if "n_stories =" in src and "block_size =" in src:
            out = {}
            for line in src.splitlines():
                line = line.split("#")[0].strip()
                if "=" in line and not line.startswith(("device", "use_amp", "print", "if")):
                    k, v = [s.strip() for s in line.split("=", 1)]
                    out[k] = eval(v, {})
            return out
    raise RuntimeError("hyperparameter cell not found")
