"""Model-free evidence about the train/val gap. Writes results/data_stats_<data>.json.

The notebook reported val loss (1.681) below train loss (1.733). One possible cause is that the
validation slice (the contiguous last 2% of the token stream) is easier text than the
training data on average. This script tests that without a neural model:

1. Split train.bin into 1M-token blocks. Fit an interpolated bigram model
   (0.9 * bigram MLE + 0.1 * add-one unigram) on the even-numbered blocks only.
2. Score held-out text with it: the odd-numbered train blocks (spread across the whole train
   stream, like the notebook's random train batches), the val tail (val.bin), and the official
   TinyStories validation split (val_official.bin).
3. Report the cross-entropy (nats/token) per split, per tenth of the train stream, and mean
   story length in tokens.

A lower bigram cross-entropy on val.bin than on held-out train blocks would mean the val slice
is intrinsically more predictable. It is evidence, not proof: a bigram model is not the GPT.

  python scripts/data_stats.py --data_dir data/tinystories_gpt2
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from minigpt.data import load_meta, load_split  # noqa: E402

LAMBDA = 0.9
BLOCK = 1_000_000


def pairs(a: np.ndarray, V: int) -> np.ndarray:
    a = a.astype(np.int64)
    return a[:-1] * V + a[1:]


class Bigram:
    def __init__(self, chunks, V):
        self.V = V
        uni = np.zeros(V, dtype=np.int64)
        keys = []
        for c in chunks:
            uni += np.bincount(c, minlength=V)
            keys.append(pairs(c, V))
        k = np.concatenate(keys)
        self.keys, self.counts = np.unique(k, return_counts=True)
        self.ctx = np.zeros(V, dtype=np.int64)
        np.add.at(self.ctx, self.keys // V, self.counts)
        self.p_uni = (uni + 1) / (uni.sum() + V)

    def nll(self, a: np.ndarray) -> np.ndarray:
        k = pairs(a, self.V)
        pos = np.searchsorted(self.keys, k)
        pos = np.minimum(pos, len(self.keys) - 1)
        c = np.where(self.keys[pos] == k, self.counts[pos], 0)
        prev = k // self.V
        nxt = k % self.V
        ctx = self.ctx[prev]
        p_bi = np.divide(c, ctx, out=np.zeros(len(k)), where=ctx > 0)
        p = LAMBDA * p_bi + (1 - LAMBDA) * self.p_uni[nxt]
        return -np.log(p)


def story_len(a: np.ndarray, eot: int) -> float:
    n = int((a == eot).sum())
    return len(a) / n if n else float("nan")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_dir", default="data/tinystories_gpt2")
    p.add_argument("--results_dir", default="results")
    args = p.parse_args()
    t0 = time.time()
    meta = load_meta(args.data_dir)
    V, eot = meta["vocab_size"], meta["eot_token"]
    train = np.asarray(load_split(args.data_dir, "train"))
    val = np.asarray(load_split(args.data_dir, "val"))
    voff = np.asarray(load_split(args.data_dir, "val_official"))

    blocks = [train[i:i + BLOCK] for i in range(0, len(train), BLOCK)]
    even, odd = blocks[0::2], blocks[1::2]
    model = Bigram(even, V)

    odd_nll = [model.nll(b) for b in odd]
    out = {
        "kind": "data_stats",
        "data_dir": args.data_dir,
        "model": f"interpolated bigram, lambda={LAMBDA}, add-one unigram, fit on even 1M-token train blocks",
        "fit_tokens": int(sum(len(b) for b in even)),
        "cross_entropy_nats_per_token": {
            "train_heldout_odd_blocks": float(np.concatenate(odd_nll).mean()),
            "val_tail": float(model.nll(val).mean()),
            "val_official": float(model.nll(voff).mean()),
        },
        "mean_story_tokens": {
            "train": story_len(train, eot), "val_tail": story_len(val, eot), "val_official": story_len(voff, eot),
        },
    }
    # where in the stream is the text easier? tenths of the train stream (odd blocks only)
    tenths = []
    n_odd = len(odd)
    for t in range(10):
        sel = [odd_nll[i] for i in range(n_odd) if int(10 * i / n_odd) == t]
        tenths.append(float(np.concatenate(sel).mean()) if sel else None)
    out["train_heldout_by_tenth_of_stream"] = tenths
    out["seconds"] = round(time.time() - t0, 1)
    print(json.dumps(out, indent=2))
    os.makedirs(args.results_dir, exist_ok=True)
    name = os.path.basename(os.path.normpath(args.data_dir))
    with open(os.path.join(args.results_dir, f"data_stats_{name}.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
