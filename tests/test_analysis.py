import math

import pytest

from minigpt.analysis import ablation_rows, fit_power_law, mean_half_range, verdict


def test_mean_half_range():
    assert mean_half_range([1.0, 1.2, 1.1]) == (pytest.approx(1.1), pytest.approx(0.1))


def test_verdict_rule():
    # intervals [1.98, 2.02] and [1.90, 1.94] do not overlap -> better
    assert verdict(2.00, 0.02, 1.92, 0.02) == "better"
    assert verdict(2.00, 0.02, 2.08, 0.02) == "worse"
    # delta 0.03 < 0.02 + 0.02 -> inconclusive
    assert verdict(2.00, 0.02, 1.97, 0.02) == "inconclusive"
    assert verdict(2.00, 0.02, 1.90, float("nan")).startswith("inconclusive")


def test_ablation_rows():
    rows = {r["run"]: r for r in ablation_rows({"A0": [2.0, 2.02, 1.98], "A1": [1.9, 1.92], "A2": []})}
    assert "delta" not in rows["A0"]
    assert rows["A1"]["delta"] == pytest.approx(1.91 - 2.0)
    assert rows["A1"]["verdict"] == "better"
    assert rows["A2"]["n_seeds"] == 0


def test_power_law_fit_recovers_exponent():
    xs = [1e5, 1e6, 1e7, 2e7]
    ys = [5.0 * x ** -0.07 for x in xs]
    f = fit_power_law(xs, ys)
    assert f["b"] == pytest.approx(-0.07, abs=1e-9)
    assert f["a"] == pytest.approx(5.0, rel=1e-9)
    assert f["r2_log"] == pytest.approx(1.0)
