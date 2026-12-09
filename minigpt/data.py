"""Token data on disk (uint16 .bin files read through numpy.memmap) and batch sampling."""
from __future__ import annotations

import json
import os
from typing import Optional

import numpy as np
import torch


def load_meta(data_dir: str) -> dict:
    with open(os.path.join(data_dir, "meta.json"), "r", encoding="utf-8") as f:
        return json.load(f)


def load_split(data_dir: str, split: str) -> np.memmap:
    """``split`` is one of train, val, val_official."""
    meta = load_meta(data_dir)
    dtype = np.dtype(meta.get("dtype", "uint16"))
    return np.memmap(os.path.join(data_dir, f"{split}.bin"), dtype=dtype, mode="r")


def windows_to_batch(data: np.ndarray, ix, block_size: int):
    """Stack input/target windows starting at offsets ``ix`` into int64 tensors."""
    ix = [int(i) for i in ix]
    x = torch.from_numpy(np.stack([data[i:i + block_size].astype(np.int64) for i in ix]))
    y = torch.from_numpy(np.stack([data[i + 1:i + 1 + block_size].astype(np.int64) for i in ix]))
    return x, y


def to_device(x: torch.Tensor, y: torch.Tensor, device: str):
    if device.startswith("cuda"):
        return x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
    return x.to(device), y.to(device)


def get_batch(data: np.ndarray, batch_size: int, block_size: int, device: str,
              generator: Optional[torch.Generator] = None):
    """Random windows, drawn exactly as in the notebook: torch.randint over
    ``len(data) - block_size - 1`` start offsets."""
    ix = torch.randint(len(data) - block_size - 1, (batch_size,), generator=generator)
    x, y = windows_to_batch(data, ix.tolist(), block_size)
    return to_device(x, y, device)


class TrainSampler:
    """Random training windows from a dedicated generator.

    The training stream does not share an RNG with evaluation or dropout, so evaluating
    more or less often, or resuming, never changes which batches the model sees. One call
    draws the full (effective) batch; gradient accumulation splits it afterwards, so
    ``grad_accum`` does not change the data either."""

    def __init__(self, data: np.ndarray, block_size: int, seed: int):
        self.data, self.block_size = data, block_size
        self.gen = torch.Generator().manual_seed(seed)

    def next(self, batch_size: int, device: str):
        return get_batch(self.data, batch_size, self.block_size, device, generator=self.gen)

    def state_dict(self) -> dict:
        return {"generator": self.gen.get_state()}

    def load_state_dict(self, sd: dict) -> None:
        self.gen.set_state(sd["generator"])


def fixed_offsets(n_tokens: int, n_windows: int, block_size: int, seed: int) -> list:
    """Deterministic window start offsets: same seed and data length -> same windows,
    on any machine and for any model."""
    g = torch.Generator().manual_seed(seed)
    return torch.randint(n_tokens - block_size - 1, (n_windows,), generator=g).tolist()
