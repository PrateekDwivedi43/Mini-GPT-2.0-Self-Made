"""Byte-level BPE tokenizer, written from scratch (no tokenizer library).

* Pre-tokenisation: the GPT-2 regex (``regex`` package), so merges never cross the
  pre-token boundaries GPT-2 uses (spaces attach to the following word, etc.).
* Base vocabulary: the 256 raw byte values, ids 0..255. Any UTF-8 text round-trips.
* Merges: ids 256..256+n_merges-1, learned by ``train``.
* Special token: ``<|endoftext|>`` gets the last id (``vocab_size - 1``).

Training counts pre-token frequencies once, then runs the merges over the *unique*
pre-tokens with incremental pair-count updates and a lazy max-heap, so each merge only
touches the words that contain the merged pair.

Tie-breaking (deterministic): the most frequent pair wins; among equal counts the pair
with the smallest ``(left_id, right_id)`` wins.
"""
from __future__ import annotations

import heapq
import json
from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Optional, Tuple

import regex

GPT2_PATTERN = r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
EOT = "<|endoftext|>"


def _merge_word(ids: List[int], pair: Tuple[int, int], new_id: int) -> List[int]:
    """Replace every non-overlapping occurrence of ``pair`` (left to right)."""
    out, i, n = [], 0, len(ids)
    a, b = pair
    while i < n:
        if i < n - 1 and ids[i] == a and ids[i + 1] == b:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


class BPETokenizer:
    def __init__(self, merges: Optional[List[Tuple[int, int]]] = None,
                 special_tokens: Optional[Dict[str, int]] = None, pattern: str = GPT2_PATTERN):
        self.pattern = pattern
        self._re = regex.compile(pattern)
        self.merges: List[Tuple[int, int]] = [tuple(m) for m in (merges or [])]
        self.ranks: Dict[Tuple[int, int], int] = {m: i for i, m in enumerate(self.merges)}
        self.vocab: Dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        for i, (a, b) in enumerate(self.merges):
            self.vocab[256 + i] = self.vocab[a] + self.vocab[b]
        if special_tokens is None:
            special_tokens = {EOT: 256 + len(self.merges)}
        self.special_tokens = dict(special_tokens)
        self.inverse_special = {v: k for k, v in self.special_tokens.items()}
        self._special_re = (regex.compile("(" + "|".join(regex.escape(s) for s in self.special_tokens) + ")")
                            if self.special_tokens else None)
        self._cache: Dict[str, List[int]] = {}

    # ---- tiktoken-like interface ----
    @property
    def n_vocab(self) -> int:
        return 256 + len(self.merges) + len(self.special_tokens)

    @property
    def eot_token(self) -> int:
        return self.special_tokens[EOT]

    # ---- training ----
    @classmethod
    def train(cls, text_iterator: Iterable[str], vocab_size: int, pattern: str = GPT2_PATTERN,
              verbose: bool = False) -> "BPETokenizer":
        """Learn ``vocab_size - 257`` merges (256 byte tokens + 1 special token)."""
        n_merges = vocab_size - 256 - 1
        if n_merges < 0:
            raise ValueError("vocab_size must be at least 257")
        pat = regex.compile(pattern)

        # 1. pre-token frequencies, counted once (special tokens never take part in merges)
        freq: Counter = Counter()
        for text in text_iterator:
            for piece in text.split(EOT):
                freq.update(pat.findall(piece))

        words: List[List[int]] = [list(w.encode("utf-8")) for w in freq]
        counts: List[int] = list(freq.values())
        del freq

        # 2. initial pair counts and pair -> words index
        pair_counts: Dict[Tuple[int, int], int] = defaultdict(int)
        where: Dict[Tuple[int, int], set] = defaultdict(set)
        for wi, w in enumerate(words):
            c = counts[wi]
            for p in zip(w, w[1:]):
                pair_counts[p] += c
                where[p].add(wi)
        heap = [(-c, p) for p, c in pair_counts.items()]
        heapq.heapify(heap)

        merges: List[Tuple[int, int]] = []
        while len(merges) < n_merges and heap:
            negc, pair = heapq.heappop(heap)
            cur = pair_counts.get(pair, 0)
            if cur <= 0:
                continue
            if -negc != cur:            # stale entry: re-push with the current count
                heapq.heappush(heap, (-cur, pair))
                continue
            new_id = 256 + len(merges)
            merges.append(pair)
            changed = set()
            for wi in where.pop(pair, ()):
                w = words[wi]
                if len(w) < 2:
                    continue
                nw = _merge_word(w, pair, new_id)
                if len(nw) == len(w):
                    continue
                c = counts[wi]
                for p in zip(w, w[1:]):
                    pair_counts[p] -= c
                    changed.add(p)
                for p in zip(nw, nw[1:]):
                    pair_counts[p] += c
                    where[p].add(wi)
                    changed.add(p)
                words[wi] = nw
            pair_counts.pop(pair, None)
            for p in changed:
                c = pair_counts.get(p, 0)
                if c > 0:
                    heapq.heappush(heap, (-c, p))
                elif p in pair_counts:
                    del pair_counts[p]
            if verbose and len(merges) % 500 == 0:
                print(f"  merges {len(merges):,}/{n_merges:,}", flush=True)
        if len(merges) < n_merges:
            raise ValueError(f"corpus only supports {len(merges)} merges, asked for {n_merges}")
        return cls(merges, {EOT: 256 + len(merges)}, pattern)

    # ---- encoding ----
    def _encode_chunk(self, chunk: str) -> List[int]:
        ids = self._cache.get(chunk)
        if ids is not None:
            return ids
        ids = list(chunk.encode("utf-8"))
        ranks = self.ranks
        while len(ids) >= 2:
            best, best_rank = None, None
            for p in zip(ids, ids[1:]):
                r = ranks.get(p)
                if r is not None and (best_rank is None or r < best_rank):
                    best, best_rank = p, r
            if best is None:
                break
            ids = _merge_word(ids, best, 256 + best_rank)
        if len(self._cache) < 1_000_000:
            self._cache[chunk] = ids
        return ids

    def encode_ordinary(self, text: str) -> List[int]:
        """Encode treating special-token strings as ordinary text."""
        out: List[int] = []
        for chunk in self._re.findall(text):
            out.extend(self._encode_chunk(chunk))
        return out

    def encode(self, text: str, allowed_special="all") -> List[int]:
        """``allowed_special="all"`` maps ``<|endoftext|>`` to its id; ``"none"`` treats it as text."""
        if allowed_special == "none" or not self._special_re:
            return self.encode_ordinary(text)
        out: List[int] = []
        for part in self._special_re.split(text):
            if part in self.special_tokens:
                out.append(self.special_tokens[part])
            elif part:
                out.extend(self.encode_ordinary(part))
        return out

    def encode_ordinary_batch(self, texts: List[str], num_proc: int = 1) -> List[List[int]]:
        if num_proc <= 1 or len(texts) < 1000:
            return [self.encode_ordinary(t) for t in texts]
        import multiprocessing as mp
        chunks = [texts[i::num_proc] for i in range(num_proc)]
        with mp.get_context("spawn").Pool(num_proc, initializer=_init_worker,
                                          initargs=(self.merges, self.special_tokens, self.pattern)) as pool:
            parts = pool.map(_worker_encode, chunks)
        out: List[List[int]] = [None] * len(texts)  # type: ignore
        for i, part in enumerate(parts):
            out[i::num_proc] = part
        return out

    # ---- decoding ----
    def decode_bytes(self, ids: Iterable[int]) -> bytes:
        parts = []
        for i in ids:
            if i in self.inverse_special:
                parts.append(self.inverse_special[i].encode("utf-8"))
            else:
                parts.append(self.vocab[i])
        return b"".join(parts)

    def decode(self, ids: Iterable[int], errors: str = "replace") -> str:
        return self.decode_bytes(ids).decode("utf-8", errors=errors)

    # ---- persistence ----
    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"type": "byte-level-bpe", "version": 1, "pattern": self.pattern,
                       "vocab_size": self.n_vocab, "special_tokens": self.special_tokens,
                       "merges": [list(m) for m in self.merges]}, f)

    @classmethod
    def load(cls, path: str) -> "BPETokenizer":
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        if d.get("type") != "byte-level-bpe":
            raise ValueError(f"{path} is not a byte-level-bpe tokenizer file")
        tok = cls([tuple(m) for m in d["merges"]], {k: int(v) for k, v in d["special_tokens"].items()},
                  d["pattern"])
        assert tok.n_vocab == d["vocab_size"]
        return tok


_WORKER: Optional[BPETokenizer] = None


def _init_worker(merges, special, pattern):
    global _WORKER
    _WORKER = BPETokenizer(merges, special, pattern)


def _worker_encode(texts):
    return [_WORKER.encode_ordinary(t) for t in texts]
