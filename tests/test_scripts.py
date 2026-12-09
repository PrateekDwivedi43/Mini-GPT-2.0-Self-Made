"""Smoke tests: the experiment scripts run end to end on tiny settings (CPU)."""
import json
import os
import subprocess
import sys

from conftest import ROOT


def run(args, **kw):
    return subprocess.run([sys.executable] + args, cwd=ROOT, capture_output=True, text=True, timeout=600, **kw)


def test_bench_generate_quick(tmp_path):
    out = tmp_path / "bench.json"
    r = run(["scripts/bench_generate.py", "--quick", "--device", "cpu", "--out", str(out)])
    assert r.returncode == 0, r.stderr
    res = json.loads(out.read_text())
    assert {row["mode"] for row in res["rows"]} == {"cached", "uncached"}
    kv = {row["n_kv_head"]: row["kv_cache_bytes"] for row in res["rows"] if row["mode"] == "cached" and row["batch"] == 1}
    assert kv[4] == 4 * kv[1]


def test_run_ablation_dry_run():
    r = run(["scripts/run_ablation.py", "--dry_run"])
    assert r.returncode == 0, r.stderr
    assert r.stdout.count("ablation_A0_seed") == 3 and "ablation_A5_seed2024" in r.stdout
