"""Small, tested statistics used by scripts/make_report.py."""
from __future__ import annotations

import math
from typing import Dict, List, Sequence

import numpy as np


def mean_half_range(values: Sequence[float]) -> tuple:
    """(mean, (max - min) / 2) of a list of per-seed results."""
    v = list(values)
    return float(np.mean(v)), (max(v) - min(v)) / 2 if len(v) > 1 else float("nan")


def verdict(mean_a0: float, hr_a0: float, mean_v: float, hr_v: float) -> str:
    """Significance rule fixed before any run (docs/DECISIONS.md, Phase 2):
    a change is real only if |delta| > half-range(A0) + half-range(variant), i.e. the
    mean +/- half-range intervals do not overlap. Lower loss is better."""
    if any(math.isnan(x) for x in (hr_a0, hr_v)):
        return "inconclusive (single seed)"
    delta = mean_v - mean_a0
    if abs(delta) > hr_a0 + hr_v:
        return "better" if delta < 0 else "worse"
    return "inconclusive"


def ablation_rows(per_run: Dict[str, List[float]], baseline: str = "A0") -> List[dict]:
    """per_run: run id -> final val losses over seeds. Returns one row per run."""
    m0, h0 = mean_half_range(per_run[baseline]) if per_run.get(baseline) else (float("nan"), float("nan"))
    rows = []
    for run, vals in per_run.items():
        if not vals:
            rows.append({"run": run, "n_seeds": 0})
            continue
        m, h = mean_half_range(vals)
        row = {"run": run, "n_seeds": len(vals), "mean": m, "half_range": h}
        if run != baseline and not math.isnan(m0):
            row["delta"] = m - m0
            row["verdict"] = verdict(m0, h0, m, h)
        rows.append(row)
    return rows


def fit_power_law(x: Sequence[float], y: Sequence[float]) -> dict:
    """Least-squares fit of log y = log a + b log x, i.e. y = a * x^b. Returns a, b and R^2
    (in log space). Four points on a one-epoch run are a description, not a scaling law."""
    lx, ly = np.log(np.asarray(x, float)), np.log(np.asarray(y, float))
    if len(lx) < 2:
        raise ValueError("need at least two points")
    b, la = np.polyfit(lx, ly, 1)
    pred = la + b * lx
    ss_res = float(((ly - pred) ** 2).sum())
    ss_tot = float(((ly - ly.mean()) ** 2).sum())
    return {"a": float(math.exp(la)), "b": float(b), "r2_log": 1 - ss_res / ss_tot if ss_tot > 0 else float("nan"),
            "n_points": int(len(lx))}
