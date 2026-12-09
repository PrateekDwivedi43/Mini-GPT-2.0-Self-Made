"""Train the byte-level BPE tokenizer on TinyStories train text. Writes the tokenizer JSON and
results/tokenizer_<name>.json (corpus size, timings per stage, bytes/token).

The training text is the first --n_stories stories of the train split, which all lie inside
train.bin's region (val.bin is the tail of the first 300,000 stories), so the tokenizer never
sees validation text.

  python scripts/train_tokenizer.py --vocab_size 8192 --n_stories 120000 --out tokenizers/bpe8k.json
"""
from __future__ import annotations

import argparse
import cProfile
import json
import os
import platform
import pstats
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from minigpt.tokenizer.bpe import BPETokenizer  # noqa: E402

DATASET = "roneneldan/TinyStories"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--vocab_size", type=int, default=8192)
    p.add_argument("--n_stories", type=int, default=120_000)
    p.add_argument("--out", default="tokenizers/bpe8k.json")
    p.add_argument("--results_dir", default="results")
    p.add_argument("--profile", action="store_true", help="cProfile the training and save the top entries")
    args = p.parse_args()
    from datasets import load_dataset

    t0 = time.time()
    ds = load_dataset(DATASET, split="train", streaming=True)
    stories = [ex["text"] for ex in ds.take(args.n_stories)]
    load_s = time.time() - t0
    n_bytes = sum(len(s.encode("utf-8")) for s in stories)
    print(f"{len(stories):,} stories, {n_bytes / 1e6:.1f} MB of UTF-8 text (loaded in {load_s:.0f}s)")

    prof = cProfile.Profile() if args.profile else None
    t1 = time.time()
    if prof:
        prof.enable()
    tok = BPETokenizer.train(stories, args.vocab_size, verbose=True)
    if prof:
        prof.disable()
    train_s = time.time() - t1
    print(f"trained {args.vocab_size:,}-token vocabulary in {train_s:.1f}s")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    tok.save(args.out)

    # compression on the training text itself (bytes per token, end-of-text not counted)
    t2 = time.time()
    sample = stories[:5000]
    n_tok = sum(len(x) for x in tok.encode_ordinary_batch(sample))
    enc_s = time.time() - t2
    sample_bytes = sum(len(s.encode("utf-8")) for s in sample)

    res = {
        "kind": "tokenizer",
        "name": os.path.splitext(os.path.basename(args.out))[0],
        "path": args.out,
        "vocab_size": tok.n_vocab,
        "n_merges": len(tok.merges),
        "corpus": {"dataset": DATASET, "split": "train", "first_n_stories": len(stories), "utf8_bytes": n_bytes},
        "timings": {"load_seconds": load_s, "train_seconds": train_s, "profiled": bool(args.profile),
                    "encode_seconds_5000_stories": enc_s},
        "bytes_per_token_first_5000_train_stories": sample_bytes / n_tok,
        "longest_tokens": sorted((tok.vocab[i] for i in range(256, 256 + len(tok.merges))), key=len)[-10:],
        "machine": {"platform": platform.platform(), "python": sys.version.split()[0], "cpu_count": os.cpu_count()},
    }
    res["longest_tokens"] = [b.decode("utf-8", errors="replace") for b in res["longest_tokens"]]
    if prof:
        st = pstats.Stats(prof).sort_stats("cumulative")
        res["profile_top"] = [f"{k[2]} ({os.path.basename(k[0])}:{k[1]}): {v[3]:.2f}s cumulative"
                              for k, v in sorted(st.stats.items(), key=lambda kv: -kv[1][3])[:15]]
    os.makedirs(args.results_dir, exist_ok=True)
    out = os.path.join(args.results_dir, f"tokenizer_{res['name']}.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print(json.dumps({k: res[k] for k in ("vocab_size", "corpus", "timings",
                                           "bytes_per_token_first_5000_train_stories")}, indent=2))


if __name__ == "__main__":
    main()
