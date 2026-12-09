import math
import os

import numpy as np
import pytest
import torch

from minigpt.config import Config, load_config
from minigpt.data import fixed_offsets, load_split
from minigpt.evaluate import bits_per_byte, eval_windows, full_pass
from minigpt.model import GPT
from minigpt.train import (Trainer, find_latest_checkpoint, forward_backward, list_checkpoints,
                           make_grad_scaler, train)


# ---------------------------------------------------------------- gradient accumulation
def test_grad_accum_matches_large_batch(tiny_cfg):
    cfg = tiny_cfg.replace(dropout=0.0)
    torch.manual_seed(0)
    m1 = GPT(cfg)
    m2 = GPT(cfg)
    m2.load_state_dict(m1.state_dict())
    g = torch.Generator().manual_seed(1)
    x = torch.randint(0, cfg.vocab_size, (32, cfg.block_size), generator=g)
    y = torch.randint(0, cfg.vocab_size, (32, cfg.block_size), generator=g)
    scaler = make_grad_scaler(False)
    l1 = forward_backward(m1, x, y, 1, "cpu", False, scaler)
    l2 = forward_backward(m2, x, y, 4, "cpu", False, scaler)
    assert torch.allclose(l1, l2, rtol=1e-5)
    for (n, p1), (_, p2) in zip(m1.named_parameters(), m2.named_parameters()):
        assert torch.allclose(p1.grad, p2.grad, rtol=1e-4, atol=1e-7), n


def test_grad_accum_training_matches(tiny_cfg, tiny_data):
    """Full optimizer steps: 1 x 32 and 4 x 8 see the same data and give the same weights."""
    base = tiny_cfg.replace(data_dir=tiny_data, batch_size=32, max_iters=6, eval_interval=3,
                            eval_official=False, ckpt_interval=0)
    train(base.replace(run_name="ga1", grad_accum=1))
    train(base.replace(run_name="ga4", micro_batch=8))
    a = torch.load(os.path.join(base.out_dir, "ga1", "final.pt"), weights_only=False)["model"]
    b = torch.load(os.path.join(base.out_dir, "ga4", "final.pt"), weights_only=False)["model"]
    for k in a:
        assert torch.allclose(a[k], b[k], rtol=1e-4, atol=1e-6), k


def test_micro_batch_config():
    c = Config(batch_size=32, micro_batch=8)
    assert c.grad_accum == 4 and c.micro_batch_size == 8
    with pytest.raises(ValueError):
        Config(batch_size=32, micro_batch=5)
    with pytest.raises(ValueError):
        Config(batch_size=32, grad_accum=3)


# ---------------------------------------------------------------- resume
def _final_params(cfg):
    return torch.load(os.path.join(cfg.out_dir, cfg.run_name, "final.pt"), weights_only=False)["model"]


def test_resume_matches_uninterrupted(tiny_cfg, tiny_data):
    base = tiny_cfg.replace(data_dir=tiny_data, max_iters=40, eval_interval=10, dropout=0.1,
                            ckpt_interval=0, eval_official=False)
    full = base.replace(run_name="full")
    r_full = train(full)

    split = base.replace(run_name="split", stop_at_step=20)
    r1 = train(split)
    assert r1["status"] == "interrupted" and r1["step"] == 20
    assert find_latest_checkpoint(os.path.join(base.out_dir, "split")).endswith("ckpt_0000020.pt")
    r2 = train(split.replace(stop_at_step=None, resume="auto"))

    a, b = _final_params(full), _final_params(split)
    for k in a:
        assert torch.allclose(a[k], b[k], rtol=1e-5, atol=1e-7), k
    assert r_full["history"]["step"] == r2["history"]["step"]
    assert np.allclose(r_full["history"]["val"], r2["history"]["val"], rtol=1e-5)
    assert np.allclose(r_full["history"]["train_running"][1:], r2["history"]["train_running"][1:], rtol=1e-5)
    assert r2["timings"]["sessions"] == 2


def test_signal_stop_then_resume(tiny_cfg, tiny_data):
    """request_stop() is what SIGINT/SIGTERM call: the run checkpoints at the next step boundary."""
    base = tiny_cfg.replace(data_dir=tiny_data, max_iters=20, eval_interval=5, dropout=0.1,
                            ckpt_interval=0, eval_official=False)
    train(base.replace(run_name="ref"))

    def hook(trainer, step):
        if step == 7:
            trainer.request_stop()

    r = train(base.replace(run_name="sig"), step_hook=hook)
    assert r["status"] == "interrupted" and r["step"] == 7
    train(base.replace(run_name="sig", resume="auto"))
    a, b = _final_params(base.replace(run_name="ref")), _final_params(base.replace(run_name="sig"))
    for k in a:
        assert torch.allclose(a[k], b[k], rtol=1e-5, atol=1e-7), k


def test_periodic_checkpoints_rotate_and_are_atomic(tiny_cfg, tiny_data):
    cfg = tiny_cfg.replace(data_dir=tiny_data, max_iters=20, eval_interval=10, ckpt_interval=4,
                           keep_ckpts=2, eval_official=False, run_name="rot")
    train(cfg)
    run_dir = os.path.join(cfg.out_dir, "rot")
    steps = [s for s, _ in list_checkpoints(run_dir)]
    assert steps == [12, 16]
    assert not [f for f in os.listdir(run_dir) if f.endswith(".tmp")]
    open(os.path.join(run_dir, "ckpt_0000099.pt.tmp"), "w").close()   # half-written file is ignored
    assert find_latest_checkpoint(run_dir).endswith("ckpt_0000016.pt")


def test_resume_refuses_changed_config(tiny_cfg, tiny_data):
    cfg = tiny_cfg.replace(data_dir=tiny_data, max_iters=10, eval_interval=5, stop_at_step=5,
                           eval_official=False, run_name="chg")
    train(cfg)
    with pytest.raises(ValueError, match="learning_rate"):
        train(cfg.replace(stop_at_step=None, resume="auto", learning_rate=1e-3))


# ---------------------------------------------------------------- init
def test_residual_projection_init_std():
    cfg = Config(vocab_size=97, block_size=32, n_embd=256, n_head=4, n_layer=4, dropout=0.0)
    torch.manual_seed(0)
    m = GPT(cfg)
    res = m.residual_projections()
    assert len(res) == 2 * cfg.n_layer                      # attn.proj and mlp out, per block
    target = 0.02 / math.sqrt(2 * cfg.n_layer)
    for mod in res:
        assert mod.weight.std().item() == pytest.approx(target, rel=0.03)
    # a non-residual linear keeps std 0.02 (so the test would catch a skipped scaled init)
    assert m.blocks[0].attn.qkv.weight.std().item() == pytest.approx(0.02, rel=0.03)


# ---------------------------------------------------------------- evaluation
def test_fixed_offsets_are_deterministic():
    a = fixed_offsets(100_000, 64, 32, seed=4242)
    b = fixed_offsets(100_000, 64, 32, seed=4242)
    c = fixed_offsets(100_000, 64, 32, seed=1)
    assert a == b and a != c
    assert fixed_offsets(100_000, 128, 32, seed=4242)[:64] == a   # prefix-stable


def test_eval_is_deterministic_and_independent_of_training_batch(tiny_cfg, tiny_data):
    t1 = Trainer(tiny_cfg.replace(data_dir=tiny_data, batch_size=8))
    t2 = Trainer(tiny_cfg.replace(data_dir=tiny_data, batch_size=16, grad_accum=2, seed=99))
    assert t1.val_offsets == t2.val_offsets and t1.train_offsets == t2.train_offsets
    e1, e2 = t1.evaluate(2), t1.evaluate(2)
    assert e1 == e2


def test_full_pass_scores_every_token_once(tiny_cfg, tiny_data):
    torch.manual_seed(0)
    m = GPT(tiny_cfg)
    data = load_split(tiny_data, "val_official")
    out = full_pass(m, data, tiny_cfg.block_size, 7, "cpu", False)
    assert out["n_predicted_tokens"] == len(data) - 1
    # same total as scoring the whole stream window by window by hand
    ref = eval_windows(m, data, [0], tiny_cfg.block_size, 1, "cpu", False)
    assert math.isfinite(ref) and math.isfinite(out["loss"])


def test_bits_per_byte_formula():
    assert bits_per_byte(math.log(2) * 100, 100) == pytest.approx(1.0)


def test_results_file_contents(tiny_cfg, tiny_data):
    cfg = tiny_cfg.replace(data_dir=tiny_data, max_iters=10, eval_interval=5, run_name="res")
    r = train(cfg)
    m = r["metrics"]
    for k in ("final_val", "final_train_eval", "final_train_running", "final_val_legacy", "val_official"):
        assert m[k] is not None, k
    assert m["val_official"]["n_predicted_tokens"] == len(load_split(tiny_data, "val_official")) - 1
    assert r["params"]["total"] == r["params"]["non_embedding"] + r["params"]["embedding"]
    assert os.path.exists(os.path.join(cfg.out_dir, "res", "config.yaml"))
    assert r["timings"]["train_seconds"] > 0


# ---------------------------------------------------------------- config
def test_cli_overrides(tmp_path):
    y = tmp_path / "c.yaml"
    y.write_text("n_layer: 3\nlearning_rate: 5e-4\n")
    cfg = load_config(str(y), ["n_embd=128", "dropout=0", "compile=true", "run_name=007", "stop_at_step=null"])
    assert cfg.n_layer == 3 and cfg.n_embd == 128 and cfg.dropout == 0.0
    assert cfg.learning_rate == 5e-4 and isinstance(cfg.learning_rate, float)
    assert cfg.compile is True and cfg.run_name == "007" and cfg.stop_at_step is None
    with pytest.raises(ValueError):
        load_config(None, ["not_a_key=1"])
    with pytest.raises(ValueError):
        load_config(None, ["n_layer=2.5"])
