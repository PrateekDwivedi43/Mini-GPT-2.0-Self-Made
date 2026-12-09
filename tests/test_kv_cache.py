import itertools

import pytest
import torch

from minigpt.config import Config
from minigpt.generate import generate
from minigpt.kv_cache import KVCache, kv_cache_bytes
from minigpt.model import GPT

TINY = dict(vocab_size=97, block_size=32, n_embd=64, n_head=4, n_layer=2, dropout=0.0)
FLAGS = list(itertools.product(["layernorm", "rmsnorm"], ["learned", "rope"], ["gelu", "swiglu"], [4, 2, 1]))
IDS = [f"{n}-{p}-{m}-kv{k}" for n, p, m, k in FLAGS]


def make(norm, pos, mlp, kv, seed=0):
    torch.manual_seed(seed)
    return GPT(Config(**TINY, norm=norm, pos=pos, mlp=mlp, n_kv_head=kv)).eval()


@pytest.mark.parametrize("flags", FLAGS, ids=IDS)
def test_cached_logits_equal_uncached(flags):
    m = make(*flags)
    idx = torch.randint(0, 97, (3, 32), generator=torch.Generator().manual_seed(1))
    full, _ = m(idx)
    cache = KVCache.for_model(m, 3)
    with torch.no_grad():
        pre, _ = m(idx[:, :10], kv_cache=cache, start_pos=0)            # prefill
        assert torch.allclose(pre, full[:, :10], atol=1e-4)
        for t in range(10, 20):                                          # decode, one token at a time
            step, _ = m(idx[:, t:t + 1], kv_cache=cache, start_pos=t)
            assert torch.allclose(step[:, 0], full[:, t], atol=1e-4), t
        chunk, _ = m(idx[:, 20:32], kv_cache=cache, start_pos=20)       # chunked prefill after a prefix
        assert torch.allclose(chunk, full[:, 20:32], atol=1e-4)
    assert cache.length == 32


@pytest.mark.parametrize("flags", FLAGS, ids=IDS)
def test_greedy_and_seeded_sampling_identical(flags):
    m = make(*flags)
    prompt = torch.randint(0, 97, (2, 5), generator=torch.Generator().manual_seed(2))
    a = generate(m, prompt, 27, temperature=0, use_cache=True)
    b = generate(m, prompt, 27, temperature=0, use_cache=False)
    assert torch.equal(a, b) and a.shape == (2, 32)
    s1 = generate(m, prompt, 27, temperature=1.0, top_k=20, use_cache=True,
                  generator=torch.Generator().manual_seed(7))
    s2 = generate(m, prompt, 27, temperature=1.0, top_k=20, use_cache=False,
                  generator=torch.Generator().manual_seed(7))
    assert torch.equal(s1, s2)


def test_cache_stores_only_kv_heads():
    for kv in (4, 2, 1):
        m = make("rmsnorm", "rope", "swiglu", kv)
        c = KVCache.for_model(m, 3)
        assert c.k[0].shape == (3, kv, 32, 16)
        assert c.nbytes() == kv_cache_bytes(m.cfg, 3, 32, bytes_per_elem=4)
    mha = KVCache.for_model(make("layernorm", "learned", "gelu", 4), 1).nbytes()
    gqa = KVCache.for_model(make("layernorm", "learned", "gelu", 1), 1).nbytes()
    assert mha == 4 * gqa


def test_generation_never_exceeds_block_size():
    m = make("layernorm", "learned", "gelu", 4)
    prompt = torch.randint(0, 97, (1, 30))
    for use_cache in (True, False):
        out = generate(m, prompt, 100, temperature=0, use_cache=use_cache)
        assert out.shape[1] == 32                        # clamped: stops at block_size
    full = torch.randint(0, 97, (1, 32))
    assert torch.equal(generate(m, full, 5, use_cache=True), full)
    with pytest.raises(ValueError, match="block_size"):
        generate(m, torch.randint(0, 97, (1, 33)), 1)
    with pytest.raises(ValueError, match="block_size"):
        m(torch.randint(0, 97, (1, 4)), kv_cache=KVCache.for_model(m, 1), start_pos=30)


def test_learned_positions_use_start_pos():
    """Without start_pos the learned-position model would see position 0 for every decoded token."""
    m = make("layernorm", "learned", "gelu", 4)
    idx = torch.randint(0, 97, (1, 8))
    full, _ = m(idx)
    cache = KVCache.for_model(m, 1)
    with torch.no_grad():
        m(idx[:, :7], kv_cache=cache, start_pos=0)
        good, _ = m(idx[:, 7:8], kv_cache=cache, start_pos=7)
    assert torch.allclose(good[:, 0], full[:, 7], atol=1e-4)


def test_batched_eot_stopping():
    m = make("layernorm", "learned", "gelu", 4)
    prompt = torch.randint(0, 96, (4, 3), generator=torch.Generator().manual_seed(3))
    out = generate(m, prompt, 29, temperature=1.0, eot=96, generator=torch.Generator().manual_seed(0))
    for row in out[:, 3:]:
        hits = (row == 96).nonzero()
        if len(hits):
            assert (row[hits[0, 0]:] == 96).all()           # finished rows only emit eot
