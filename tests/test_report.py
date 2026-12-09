"""make_report.py works on real (tiny) result files and on an empty results directory."""
import json
import os
import shutil
import subprocess
import sys

from conftest import ROOT
from minigpt.train import train


def report(results, docs, readme):
    return subprocess.run([sys.executable, "scripts/make_report.py", "--results_dir", str(results),
                           "--docs_dir", str(docs), "--readme", str(readme)],
                          cwd=ROOT, capture_output=True, text=True, timeout=600)


def test_report_with_no_results(tmp_path):
    readme = tmp_path / "README.md"
    readme.write_text("x\n<!-- RESULTS:START -->\nold\n<!-- RESULTS:END -->\ny\n")
    (tmp_path / "res").mkdir()
    r = report(tmp_path / "res", tmp_path / "docs", readme)
    assert r.returncode == 0, r.stderr
    text = (tmp_path / "docs" / "RESULTS.md").read_text(encoding="utf-8")
    assert "TBD (run pending)" in text
    rd = readme.read_text(encoding="utf-8")
    assert "old" not in rd and rd.startswith("x\n") and rd.endswith("y\n") and "TBD (run pending)" in rd


def test_report_with_tiny_runs(tiny_cfg, tiny_data, tmp_path):
    res = tmp_path / "res"
    base = tiny_cfg.replace(data_dir=tiny_data, max_iters=6, eval_interval=3, results_dir=str(res))
    names = ["baseline_8000_seed1337", "llama_style_8000_seed1337", "scale_2x128_8000_seed1337",
             "scale_4x256_8000_seed1337"]
    names += [f"ablation_A0_seed{s}" for s in (1337, 2024, 42)] + [f"ablation_A1_seed{s}" for s in (1337, 2024)]
    for i, n in enumerate(names):
        train(base.replace(run_name=n, seed=i))
    for f in ("param_counts.json", "data_tinystories_gpt2.json", "data_stats_tinystories_gpt2.json"):
        if os.path.exists(os.path.join(ROOT, "results", f)):
            shutil.copy(os.path.join(ROOT, "results", f), res / f)
    subprocess.run([sys.executable, "scripts/bench_generate.py", "--quick", "--device", "cpu",
                    "--out", str(res / "bench_generate.json")], cwd=ROOT, check=True, capture_output=True)
    b = json.loads((res / "bench_generate.json").read_text())
    b["quick"] = False                                     # render it as if it were the GPU benchmark
    (res / "bench_generate.json").write_text(json.dumps(b))
    readme = tmp_path / "README.md"
    readme.write_text("<!-- RESULTS:START -->\n<!-- RESULTS:END -->\n")
    r = report(res, tmp_path / "docs", readme)
    assert r.returncode == 0, r.stderr
    text = (tmp_path / "docs" / "RESULTS.md").read_text(encoding="utf-8")
    assert any(v in text for v in ("better", "worse", "inconclusive"))
    assert "Least-squares fit over 4 points" in text or "Least-squares fit over" in text
    for fig in ("val_curves", "ablation", "scaling", "cache"):
        assert (tmp_path / "docs" / "figures" / f"{fig}.png").exists(), fig
