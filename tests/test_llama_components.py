import itertools

import pytest
import torch

import minigpt.model as model_mod
from minigpt.config import Config
from minigpt.model import GPT, RMSNorm, apply_rope, rope_tables, swiglu_hidden

TINY = dict(vocab_size=97, block_size=32, n_embd=64, n_head=4, n_layer=2, dropout=0.0)
FLAGS = list(itertools.product(["layernorm", "rmsnorm"], ["learned", "rope"], ["gelu", "swiglu"], [4, 2, 1]))


def cfg_for(norm, pos, mlp, kv, **kw):
    return Config(**{**TINY, **kw}, norm=norm, pos=pos, mlp=mlp, n_kv_head=kv)


@pytest.mark.parametrize("norm,pos,mlp,kv", FLAGS)
def test_causality_every_flag_combination(norm, pos, mlp, kv):
    torch.manual_seed(0)
    m = GPT(cfg_for(norm, pos, mlp, kv)).eval()
    idx = torch.randint(0, 97, (2, 32))
    logits, _ = m(idx)
    for t in [0, 5, 17, 30]:
        idx2 = idx.clone()
        idx2[:, t + 1:] = (idx2[:, t + 1:] + 1 + torch.randint(0, 50, idx2[:, t + 1:].shape)) % 97
        logits2, _ = m(idx2)
        assert torch.allclose(logits[:, :t + 1], logits2[:, :t + 1], atol=1e-5), t
        assert not torch.allclose(logits[:, t + 1:], logits2[:, t + 1:])


def test_rope_scores_depend_only_on_position_difference():
    D, L = 64, 64
    cos, sin = rope_tables(D, L)
    g = torch.Generator().manual_seed(0)
    q = torch.randn(1, 1, 1, D, generator=g)
    k = torch.randn(1, 1, 1, D, generator=g)

    def score(m, n):
        qm = apply_rope(q, cos[m:m + 1], sin[m:m + 1])
        kn = apply_rope(k, cos[n:n + 1], sin[n:n + 1])
        return (qm * kn).sum().item()

    for m, n, s in [(5, 2, 10), (20, 20, 7), (3, 9, 30), (40, 0, 13)]:
        assert score(m, n) == pytest.approx(score(m + s, n + s), abs=1e-4)
    assert score(5, 2) != pytest.approx(score(5, 3), abs=1e-3)     # but it does depend on m - n
    # rotation preserves norms
    assert apply_rope(q, cos[7:8], sin[7:8]).norm().item() == pytest.approx(q.norm().item(), rel=1e-5)
    # position 0 is the identity
    assert torch.allclose(apply_rope(q, cos[0:1], sin[0:1]), q)


def test_rope_is_fp32_then_cast():
    cos, sin = rope_tables(8, 4)
    x = torch.randn(1, 1, 4, 8).half()
    y = apply_rope(x, cos, sin)
    assert y.dtype == torch.float16
    ref = apply_rope(x.float(), cos, sin).half()
    assert torch.equal(y, ref)


def test_rmsnorm_matches_reference_formula():
    torch.manual_seed(0)
    n = RMSNorm(16, eps=1e-6)
    with torch.no_grad():
        n.weight.copy_(torch.randn(16))
    x = torch.randn(3, 5, 16) * 4
    ref = x / torch.sqrt((x ** 2).mean(-1, keepdim=True) + 1e-6) * n.weight
    assert torch.allclose(n(x), ref, atol=1e-6)
    assert not hasattr(n, "bias") or n.bias is None
    xh = x.half()
    assert n(xh).dtype == torch.float16
    assert torch.allclose(n(xh).float(), ref, atol=1e-2)


def test_final_norm_follows_flag():
    m = GPT(Config(**TINY, norm="rmsnorm"))
    assert isinstance(m.ln_f, RMSNorm) and isinstance(m.blocks[0].ln1, RMSNorm)
    m = GPT(Config(**TINY))
    assert isinstance(m.ln_f, torch.nn.LayerNorm)


def test_rope_removes_position_embedding():
    m = GPT(Config(**TINY, pos="rope"))
    assert m.pos_emb is None
    assert not any("pos_emb" in k or "rope" in k for k in m.state_dict())


def test_gqa_with_all_heads_equals_mha():
    torch.manual_seed(0)
    a = GPT(Config(**TINY))                    # n_kv_head = None -> n_head
    torch.manual_seed(0)
    b = GPT(Config(**TINY, n_kv_head=4))       # explicit n_kv_head == n_head
    idx = torch.randint(0, 97, (2, 32))
    assert torch.equal(a.eval()(idx)[0], b.eval()(idx)[0])


def test_gqa_equals_mha_with_repeated_kv_heads():
    """A GQA model equals an MHA model whose K/V heads are copies of the shared GQA heads."""
    torch.manual_seed(0)
    g = GPT(Config(**TINY, n_kv_head=2)).eval()
    m = GPT(Config(**TINY)).eval()
    sd = g.state_dict()
    H, KV, D = 4, 2, 16
    for i in range(TINY["n_layer"]):
        w = sd[f"blocks.{i}.attn.qkv.weight"]               # [(H + 2 KV) D, C]
        q, k, v = w.split([H * D, KV * D, KV * D])
        rep = lambda t: t.view(KV, D, -1).repeat_interleave(H // KV, dim=0).reshape(H * D, -1)  # noqa: E731
        sd[f"blocks.{i}.attn.qkv.weight"] = torch.cat([q, rep(k), rep(v)])
    m.load_state_dict(sd)
    idx = torch.randint(0, 97, (2, 32))
    assert torch.allclose(g(idx)[0], m(idx)[0], atol=1e-5)


def test_gqa_enable_gqa_path_equals_repeat_interleave_path(monkeypatch):
    torch.manual_seed(0)
    m = GPT(Config(**TINY, n_kv_head=1, pos="rope")).eval()
    idx = torch.randint(0, 97, (2, 32))
    monkeypatch.setattr(model_mod, "_SDPA_GQA", None)
    if not model_mod.sdpa_supports_gqa():
        pytest.skip("this torch has no enable_gqa; only the repeat_interleave path exists")
    a = m(idx)[0]                                         # enable_gqa=True path
    monkeypatch.setattr(model_mod, "_SDPA_GQA", False)
    b = m(idx)[0]                                         # repeat_interleave fallback
    assert torch.allclose(a, b, atol=1e-5)


def test_gqa_reduces_kv_projection():
    full = GPT(Config(**TINY)).blocks[0].attn.qkv.weight.shape[0]
    gqa = GPT(Config(**TINY, n_kv_head=1)).blocks[0].attn.qkv.weight.shape[0]
    assert full == 3 * 64 and gqa == 64 + 2 * 16


def test_swiglu_hidden_size_and_param_match():
    assert swiglu_hidden(512) == 1376
    for d in (128, 256, 384, 512):
        h = swiglu_hidden(d)
        assert h % 32 == 0 and h >= 8 * d / 3
        gelu, swiglu = 2 * d * 4 * d, 3 * d * h
        assert abs(swiglu - gelu) / gelu < 0.04            # within 1% at d=512 (see below)
    assert abs(3 * 512 * 1376 - 2 * 512 * 2048) / (2 * 512 * 2048) < 0.01
    with torch.device("meta"):
        a = GPT(Config()).num_params()
        b = GPT(Config(mlp="swiglu")).num_params()
    assert abs(b - a) / a < 0.01


@pytest.mark.parametrize("norm,pos,mlp,kv", [("rmsnorm", "rope", "swiglu", 2)])
def test_residual_init_covers_swiglu(norm, pos, mlp, kv):
    m = GPT(cfg_for(norm, pos, mlp, kv))
    assert len(m.residual_projections()) == 2 * TINY["n_layer"]


def test_baseline_flags_reproduce_baseline_logits():
    torch.manual_seed(1337)
    a = GPT(Config(**TINY)).eval()
    torch.manual_seed(1337)
    b = GPT(Config(**TINY, norm="layernorm", pos="learned", mlp="gelu", n_kv_head=TINY["n_head"])).eval()
    idx = torch.randint(0, 97, (2, 32))
    assert torch.equal(a(idx)[0], b(idx)[0])


def test_bad_flags_rejected():
    for kw in [dict(norm="batchnorm"), dict(pos="alibi"), dict(mlp="relu"), dict(n_kv_head=3)]:
        with pytest.raises(ValueError):
            Config(**TINY, **kw)
