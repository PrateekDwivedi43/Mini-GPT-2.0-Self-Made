"""The refactor must not change behaviour: compare against the notebook's own code."""
import dataclasses
import os

import pytest
import torch

from minigpt.config import Config, load_config
from minigpt.model import GPT
from minigpt.train import get_lr

from legacy import ROOT, legacy_namespace, notebook_globals

TINY_HP = dict(vocab_size=97, block_size=32, n_embd=64, n_head=2, n_layer=2, dropout=0.0)


def test_config_defaults_equal_notebook_globals():
    nb = notebook_globals()
    cfg = Config()
    for k, v in nb.items():
        assert getattr(cfg, k) == v, k
    assert cfg.vocab_size == 50257 and cfg.seed == 1337


def test_baseline_yaml_equals_defaults():
    cfg = load_config(os.path.join(ROOT, "configs", "baseline.yaml"))
    d0 = dataclasses.asdict(Config())
    d1 = dataclasses.asdict(cfg)
    d0.pop("run_name"); d1.pop("run_name")
    assert d0 == d1


@pytest.mark.parametrize("seed", [0, 1337])
def test_model_matches_notebook(seed):
    """Explicit baseline flags (norm=layernorm, pos=learned, mlp=gelu, n_kv_head=n_head)."""
    ns = legacy_namespace(**TINY_HP)
    torch.manual_seed(seed)
    ref = ns["GPT"]()
    torch.manual_seed(seed)
    new = GPT(Config(**TINY_HP, norm="layernorm", pos="learned", mlp="gelu", n_kv_head=TINY_HP["n_head"]))
    sd_ref, sd_new = ref.state_dict(), new.state_dict()
    assert sd_ref.keys() == sd_new.keys()
    for k in sd_ref:
        assert torch.equal(sd_ref[k], sd_new[k]), k
    idx = torch.randint(0, 97, (3, 32), generator=torch.Generator().manual_seed(1))
    tgt = torch.randint(0, 97, (3, 32), generator=torch.Generator().manual_seed(2))
    ref.eval(); new.eval()
    lr, lossr = ref(idx, tgt)
    ln, lossn = new(idx, tgt)
    assert torch.equal(lr, ln)
    assert torch.equal(lossr, lossn)


def test_lr_schedule_matches_notebook():
    cfg = Config()
    ns = legacy_namespace(learning_rate=cfg.learning_rate, warmup_iters=cfg.warmup_iters,
                          max_iters=cfg.max_iters)
    for it in [0, 1, 150, 299, 300, 301, 4000, 7999, 8000]:
        assert get_lr(it, cfg) == pytest.approx(ns["get_lr"](it), rel=1e-12, abs=0)


def test_param_count_of_baseline():
    # Notebook output: "Parameters: 51.0M"
    with torch.device("meta"):
        m = GPT(Config())
    assert round(m.num_params() / 1e6, 1) == 51.0
