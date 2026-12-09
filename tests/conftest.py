import json
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from minigpt.config import Config  # noqa: E402

TINY = dict(vocab_size=97, block_size=32, n_embd=64, n_head=2, n_layer=2, dropout=0.0,
            batch_size=8, max_iters=10, eval_interval=5, eval_iters=2, warmup_iters=2,
            device="cpu", amp="off")


@pytest.fixture
def tiny_cfg(tmp_path):
    return Config(**TINY, out_dir=str(tmp_path / "runs"), results_dir=str(tmp_path / "results"))


def write_synthetic_data(path, vocab_size=97, n_train=20_000, n_val=4_000, n_val_off=3_000, seed=0):
    """A learnable synthetic stream (noisy repeating pattern) in the prepare_data.py format."""
    rng = np.random.default_rng(seed)
    os.makedirs(path, exist_ok=True)
    eot = vocab_size - 1

    def stream(n):
        base = np.arange(n) % (vocab_size - 1)
        noise = rng.integers(0, vocab_size - 1, size=n)
        mask = rng.random(n) < 0.2
        return np.where(mask, noise, base).astype(np.uint16)

    stream(n_train).tofile(os.path.join(path, "train.bin"))
    stream(n_val).tofile(os.path.join(path, "val.bin"))
    vo = stream(n_val_off)
    vo[0] = eot
    vo.tofile(os.path.join(path, "val_official.bin"))
    meta = {"tokenizer": "synthetic", "vocab_size": vocab_size, "eot_token": eot, "dtype": "uint16",
            "tokens_train": n_train, "tokens_val": n_val, "val_official_tokens": n_val_off,
            "val_official_utf8_bytes": n_val_off * 3}
    with open(os.path.join(path, "meta.json"), "w") as f:
        json.dump(meta, f)
    return path


@pytest.fixture
def tiny_data(tmp_path):
    return write_synthetic_data(str(tmp_path / "data"))
