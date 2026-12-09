"""Tokenizer factory: ``gpt2`` (tiktoken) or a path to a JSON file saved by ``BPETokenizer``."""
from __future__ import annotations


def get_tokenizer(name: str):
    """Return an object with ``n_vocab``, ``eot_token``, ``encode_ordinary``,
    ``encode_ordinary_batch`` and ``decode`` (the tiktoken interface)."""
    if name == "gpt2":
        import tiktoken
        return tiktoken.get_encoding("gpt2")
    if name.endswith(".json"):
        from .bpe import BPETokenizer
        return BPETokenizer.load(name)
    raise ValueError(f"unknown tokenizer {name!r}: use 'gpt2' or a .json file from scripts/train_tokenizer.py")
