"""Tokenise TinyStories once and write uint16 token files plus meta.json.

Outputs in --out_dir:
  train.bin         first (1 - val_frac) of the token stream of the first --n_stories train stories
  val.bin           the contiguous last val_frac of that stream (identical to the notebook split)
  val_official.bin  the full TinyStories `validation` split: [eot] + story_1 + [eot] + story_2 + [eot] ...
  meta.json         tokenizer, vocab size, token counts, byte counts, dataset revision, sha256 of each file

Usage:
  python scripts/prepare_data.py                                   # GPT-2 BPE (tiktoken)
  python scripts/prepare_data.py --tokenizer tokenizers/bpe8k.json --out_dir data/tinystories_bpe8k
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from minigpt.tokenizer import get_tokenizer  # noqa: E402
from minigpt.tokenizer.bpe import BPETokenizer  # noqa: E402

DATASET = "roneneldan/TinyStories"


def dataset_sha(revision):
    try:
        from huggingface_hub import HfApi
        return HfApi().dataset_info(DATASET, revision=revision).sha
    except Exception as e:  # offline or API change: record why
        return f"unknown ({type(e).__name__})"


def tokenize_stories(enc, stories, chunk=5000, leading_eot=False, num_proc=1):
    """Each story is followed by <|endoftext|>; optionally the stream starts with one."""
    from tqdm.auto import tqdm
    eot = enc.eot_token
    parts = [np.array([eot], dtype=np.uint16)] if leading_eot else []
    parallel = num_proc > 1 and isinstance(enc, BPETokenizer)   # tiktoken is already multithreaded
    if parallel:
        chunk = max(chunk, 50_000)          # amortise worker start-up
    for i in tqdm(range(0, len(stories), chunk), desc="Tokenizing"):
        batch = stories[i:i + chunk]
        encoded = enc.encode_ordinary_batch(batch, num_proc=num_proc) if parallel else enc.encode_ordinary_batch(batch)
        for toks in encoded:
            parts.append(np.array(toks + [eot], dtype=np.uint16))
    return np.concatenate(parts)


def write_bin(arr: np.ndarray, path: str) -> str:
    arr.astype(np.uint16).tofile(path)
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tokenizer", default="gpt2")
    p.add_argument("--out_dir", default="data/tinystories_gpt2")
    p.add_argument("--n_stories", type=int, default=300_000)
    p.add_argument("--val_frac", type=float, default=0.02)
    p.add_argument("--revision", default=None, help="dataset git revision (default: main)")
    p.add_argument("--results_dir", default="results")
    p.add_argument("--num_proc", type=int, default=os.cpu_count() or 1, help="worker processes (own BPE only)")
    p.add_argument("--max_val_official", type=int, default=None, help="debug: cap official val stories")
    args = p.parse_args()

    from datasets import load_dataset
    enc = get_tokenizer(args.tokenizer)
    assert enc.n_vocab <= 65536, "uint16 storage needs vocab <= 65536"
    os.makedirs(args.out_dir, exist_ok=True)
    t0 = time.time()

    ds = load_dataset(DATASET, split="train", streaming=True, revision=args.revision)
    stories = [ex["text"] for ex in ds.take(args.n_stories)]
    print(f"Loaded {len(stories):,} train stories")
    train_bytes = sum(len(s.encode("utf-8")) for s in stories)
    data = tokenize_stories(enc, stories, num_proc=args.num_proc)
    del stories
    n = int((1 - args.val_frac) * len(data))
    train, val = data[:n], data[n:]

    vds = load_dataset(DATASET, split="validation", streaming=True, revision=args.revision)
    vstories = [ex["text"] for ex in (vds.take(args.max_val_official) if args.max_val_official else vds)]
    print(f"Loaded {len(vstories):,} official validation stories")
    val_off_bytes = sum(len(s.encode("utf-8")) for s in vstories)
    val_off = tokenize_stories(enc, vstories, leading_eot=True, num_proc=args.num_proc)

    meta = {
        "tokenizer": args.tokenizer,
        "vocab_size": enc.n_vocab,
        "eot_token": enc.eot_token,
        "dtype": "uint16",
        "dataset": DATASET,
        "dataset_revision_requested": args.revision or "main",
        "dataset_sha": dataset_sha(args.revision),
        "n_stories": args.n_stories,
        "val_frac": args.val_frac,
        "tokens_total": int(len(data)),
        "tokens_train": int(len(train)),
        "tokens_val": int(len(val)),
        "train_source_utf8_bytes": int(train_bytes),
        "val_official_stories": len(vstories),
        "val_official_tokens": int(len(val_off)),
        "val_official_utf8_bytes": int(val_off_bytes),
        "val_official_bytes_per_token": val_off_bytes / (len(val_off) - 1),   # tokens after the leading eot
        "val_official_layout": "[eot] + story + [eot] + story + [eot] ...; bytes count story text only",
        "sha256": {},
    }
    for name, arr in (("train", train), ("val", val), ("val_official", val_off)):
        meta["sha256"][name] = write_bin(arr, os.path.join(args.out_dir, f"{name}.bin"))
    with open(os.path.join(args.out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    # a copy in results/ so token counts quoted in the docs come from a committed results file
    os.makedirs(args.results_dir, exist_ok=True)
    res_path = os.path.join(args.results_dir, f"data_{os.path.basename(os.path.normpath(args.out_dir))}.json")
    with open(res_path, "w", encoding="utf-8") as f:
        json.dump({"kind": "data", "seconds": round(time.time() - t0, 1), **meta}, f, indent=2)
    print(f"Vocab size: {enc.n_vocab:,}")
    print(f"Total tokens: {len(data):,} | train {len(train):,} | val {len(val):,} | "
          f"val_official {len(val_off):,} | {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
