import os
from collections import Counter

import pytest
import regex

from minigpt.tokenizer import get_tokenizer
from minigpt.tokenizer.bpe import EOT, GPT2_PATTERN, BPETokenizer, _merge_word

from conftest import ROOT

ODD = [
    "",
    "Hello, world!",
    "naïve café — déjà vu",
    "日本語のテキスト、中文字符",
    "emoji 👩‍👩‍👧‍👦 family 🏳️‍🌈 flag 👍🏽",
    "é combining acute, ä",
    "مرحبا بالعالم עברית",
    "tabs\tand\nnewlines\r\n  double  spaces   \n\n",
    "\x00 null and \x7f del",
    "zero​width‍joiner﻿bom",
    "'s 't 're 've 'm 'll 'd it's",
    "numbers 12345 3.14159 1,000,000",
    "a" * 3000,
    "𝔘𝔫𝔦𝔠𝔬𝔡𝔢 𝕞𝕒𝕥𝕙 and \U0010FFFF",
]

CORPUS = ["Once upon a time, there was a little girl named Lily. She liked to play.",
          "Tom and his dog went to the park. They played all day!",
          "The big dragon was sad because it had no friends.",
          "Lily said, \"Mom, can I play outside?\" Her mom smiled."] * 20


def small_tok(vocab=300):
    return BPETokenizer.train(CORPUS, vocab)


def test_hand_checked_merges():
    # Classic example: aaabdaaabac. Pair counts: aa=4 (overlaps count), ab=2, ...
    # merge 1: (a, a) -> 256;   word = [256, a, b, d, 256, a, b, a, c]
    # merge 2: (256, a)=2 and (a, b)=2 tie -> smallest pair (97, 98) wins -> 257 = "ab"
    # merge 3: (256, 257) = 2 -> 258 = "aaab";  word = [258, d, 258, a, c]
    tok = BPETokenizer.train(["aaabdaaabac"], 256 + 3 + 1)
    assert tok.merges == [(97, 97), (97, 98), (256, 257)]
    assert tok.vocab[258] == b"aaab"
    assert tok.encode("aaabdaaabac") == [258, ord("d"), 258, ord("a"), ord("c")]
    assert tok.eot_token == 259 and tok.n_vocab == 260


def test_merge_word_left_to_right():
    assert _merge_word([1, 1, 1], (1, 1), 9) == [9, 1]
    assert _merge_word([1, 1, 1, 1], (1, 1), 9) == [9, 9]
    assert _merge_word([1, 2, 1, 2], (1, 2), 9) == [9, 9]


def naive_bpe(texts, vocab_size):
    """Reference: recount every pair from scratch before each merge (slow, obviously right)."""
    pat = regex.compile(GPT2_PATTERN)
    freq = Counter()
    for t in texts:
        freq.update(pat.findall(t))
    words = {w: list(w.encode()) for w in freq}
    merges = []
    for i in range(vocab_size - 257):
        pc = Counter()
        for w, ids in words.items():
            for p in zip(ids, ids[1:]):
                pc[p] += freq[w]
        if not pc:
            break
        best = min(pc, key=lambda p: (-pc[p], p))
        merges.append(best)
        words = {w: _merge_word(ids, best, 256 + i) for w, ids in words.items()}
    return merges


def test_incremental_training_equals_naive_reference():
    texts = CORPUS + ["aaaa bbbb aaaa abab abab 🙂🙂🙂 x"] * 3
    assert BPETokenizer.train(texts, 390).merges == naive_bpe(texts, 390)


def test_training_is_deterministic_and_exact_size():
    a, b = small_tok(), small_tok()
    assert a.merges == b.merges
    assert a.n_vocab == 300 and len(a.merges) == 300 - 257


@pytest.mark.parametrize("text", ODD)
def test_roundtrip_odd_unicode(text):
    tok = small_tok()
    ids = tok.encode(text)
    assert tok.decode(ids) == text
    assert all(0 <= i < tok.n_vocab for i in ids)


def test_special_token_handling():
    tok = small_tok()
    eot = tok.eot_token
    t = "a story.<|endoftext|>Another one"
    ids = tok.encode(t)
    assert ids.count(eot) == 1 and tok.decode(ids) == t
    plain = tok.encode(t, allowed_special="none")
    assert eot not in plain and tok.decode(plain) == t
    assert eot not in tok.encode_ordinary(t)
    assert tok.encode(EOT) == [eot]
    # merges are never learned across the special token
    # without the split, pairs like (b"<", b"|") would be the most frequent ones here
    tok2 = BPETokenizer.train(["xy" + EOT + "zw" + EOT * 5] * 10, 259)
    assert sorted(tok2.vocab[256 + i] for i in range(len(tok2.merges))) == [b"xy", b"zw"]


def test_save_load_roundtrip(tmp_path):
    tok = small_tok()
    p = tmp_path / "t.json"
    tok.save(str(p))
    tok2 = get_tokenizer(str(p))
    assert tok2.merges == tok.merges and tok2.special_tokens == tok.special_tokens
    for t in ODD + CORPUS[:4]:
        assert tok2.encode(t) == tok.encode(t)


def test_batch_encode_multiprocessing_matches():
    tok = small_tok()
    texts = (CORPUS + ODD) * 40
    assert tok.encode_ordinary_batch(texts, num_proc=2) == [tok.encode_ordinary(t) for t in texts]


TRAINED = os.path.join(ROOT, "tokenizers", "bpe8k.json")
VAL_BIN = os.path.join(ROOT, "data", "tinystories_gpt2", "val.bin")


@pytest.mark.skipif(not (os.path.exists(TRAINED) and os.path.exists(VAL_BIN)),
                    reason="needs tokenizers/bpe8k.json and data/tinystories_gpt2/val.bin")
def test_trained_tokenizer_roundtrips_every_val_story():
    """Every story in val.bin's source text (recovered by decoding val.bin with tiktoken)."""
    import numpy as np
    import tiktoken
    text = tiktoken.get_encoding("gpt2").decode(np.fromfile(VAL_BIN, dtype=np.uint16).tolist())
    stories = text.split(EOT)[1:-1]          # drop the partial first story and the empty tail
    assert len(stories) > 5000
    tok = BPETokenizer.load(TRAINED)
    bad = [s for s in stories if tok.decode(tok.encode_ordinary(s)) != s]
    assert not bad, f"{len(bad)} stories failed, e.g. {bad[0][:80]!r}"
    assert tok.n_vocab == 8192
