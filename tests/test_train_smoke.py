import json
import os

from minigpt.train import train


def test_tiny_training_run_writes_results(tiny_cfg, tiny_data):
    cfg = tiny_cfg.replace(data_dir=tiny_data, max_iters=30, eval_interval=10, run_name="smoke")
    res = train(cfg)
    path = os.path.join(cfg.results_dir, "smoke.json")
    assert os.path.exists(path)
    with open(path) as f:
        saved = json.load(f)
    assert saved["config"]["max_iters"] == 30
    assert saved["params"]["total"] > saved["params"]["non_embedding"] > 0
    h = res["history"]
    assert h["step"][-1] == 30
    assert h["val"][-1] < h["val"][0]  # it learns the synthetic pattern
