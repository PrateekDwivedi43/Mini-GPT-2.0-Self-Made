"""Build docs/RESULTS.md, docs/figures/*.png and the README results block from results/*.json.

Tables are generated, never hand-typed: a value that has no results file prints as
"TBD (run pending)". Re-run after every finished run:

  python scripts/make_report.py
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import sys
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from minigpt.analysis import ablation_rows, fit_power_law  # noqa: E402
from run_ablation import CORE, VARIANTS  # noqa: E402

TBD = "TBD (run pending)"
NB_VAL = None  # filled from results/legacy_notebook_baseline.json

# figure style (reference palette, light mode; validated: 3 slots pass, relief = direct labels + tables)
S1, S2, S3 = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"


# ---------------------------------------------------------------- loading
def load_results(results_dir):
    out = {}
    for p in sorted(glob.glob(os.path.join(results_dir, "*.json"))):
        with open(p, encoding="utf-8") as f:
            try:
                out[os.path.splitext(os.path.basename(p))[0]] = json.load(f)
            except json.JSONDecodeError:
                print(f"[warn] {p} is not valid JSON; ignored")
    return out


def runs_of(res):
    """Completed training runs: name -> result."""
    return {k: v for k, v in res.items() if isinstance(v, dict) and v.get("status") == "complete" and "metrics" in v}


# ---------------------------------------------------------------- formatting
def f(x, nd=3):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return TBD
    if isinstance(x, int):
        return f"{x:,}"
    return f"{x:,.{nd}f}"


def fm(x):  # millions
    return TBD if x is None else f"{x / 1e6:.2f}M"


def mib(x):
    return TBD if x is None else f"{x / 2**20:,.1f}"


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    out += ["| " + " | ".join(str(c).replace("|", "\\|") for c in r) + " |" for r in rows]
    return "\n".join(out)


def get(d, *keys):
    for k in keys:
        if d is None:
            return None
        d = d.get(k) if isinstance(d, dict) else None
    return d


def src(*names):
    return "Source: " + ", ".join(f"`results/{n}.json`" for n in names)


# ---------------------------------------------------------------- figures
def setup_mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "legend.frameon": False, "lines.linewidth": 2, "figure.dpi": 120, "savefig.bbox": "tight",
    })
    return plt


def fig_curves(runs, figdir):
    names = [("baseline_8000_seed1337", "baseline (GPT-2 style)", S1),
             ("llama_style_8000_seed1337", "A5 (Llama-style)", S2)]
    have = [(n, l, c) for n, l, c in names if n in runs]
    if not have:
        return None
    plt = setup_mpl()
    fig, ax = plt.subplots(figsize=(7, 4))
    for n, label, color in have:
        h = runs[n]["history"]
        steps, val = h["step"][1:], h["val"][1:]            # skip step 0 (loss ~10.9) for scale
        ax.plot(steps, val, color=color, label=f"{label}: final {val[-1]:.4f}")
    ax.set_xlabel("optimizer step")
    ax.set_ylabel("val loss (fixed windows, nats/token)")
    ax.set_title("Validation loss, 8,000-step runs", loc="left")
    ax.legend(loc="upper right")
    p = os.path.join(figdir, "val_curves.png")
    fig.savefig(p)
    plt.close(fig)
    return p


def fig_ablation(per_run, labels, figdir):
    runs = [r for r in per_run if per_run[r]]
    if not runs:
        return None
    plt = setup_mpl()
    fig, ax = plt.subplots(figsize=(7, 0.5 * len(runs) + 1.2))
    ys = list(range(len(runs)))[::-1]
    a0 = per_run.get("A0") or []
    if len(a0) > 1:
        m0 = sum(a0) / len(a0)
        h0 = (max(a0) - min(a0)) / 2
        ax.axvspan(m0 - h0, m0 + h0, color=GRID, alpha=0.8, lw=0, label="A0 mean ± half-range")
    for y, r in zip(ys, runs):
        v = per_run[r]
        m = sum(v) / len(v)
        h = (max(v) - min(v)) / 2 if len(v) > 1 else 0
        ax.errorbar(m, y, xerr=h, fmt="o", color=S1, ms=7, capsize=4, lw=2)
        ax.scatter(v, [y] * len(v), s=14, color=INK2, zorder=3)
        ax.annotate(f"{m:.3f}", (m + h, y), xytext=(8, 0), textcoords="offset points", va="center", fontsize=9)
    ax.set_yticks(ys)
    ax.set_yticklabels([f"{r} {labels[r]}" for r in runs])
    ax.set_xlabel("final val loss, 3,000 steps (mean ± half-range; grey dots = seeds)")
    ax.set_title("Ablation", loc="left")
    if len(a0) > 1:
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.28), fontsize=8)
    ax.margins(y=0.25)
    p = os.path.join(figdir, "ablation.png")
    fig.savefig(p)
    plt.close(fig)
    return p


def fig_scaling(points, fit, figdir):
    if not points:
        return None
    plt = setup_mpl()
    fig, ax = plt.subplots(figsize=(6, 4))
    xs = [p["non_embedding"] for p in points]
    ys = [p["val"] for p in points]
    ax.scatter(xs, ys, s=50, color=S1, zorder=3)
    for p in points:
        ax.annotate(f"{p['n_layer']}x{p['n_embd']}  {p['val']:.3f}", (p["non_embedding"], p["val"]),
                    xytext=(6, 4), textcoords="offset points", fontsize=9)
    if fit:
        import numpy as np
        gx = np.geomspace(min(xs) * 0.8, max(xs) * 1.25, 50)
        ax.plot(gx, fit["a"] * gx ** fit["b"], color=INK2, lw=1.5, ls="--",
                label=f"least-squares fit: L = {fit['a']:.3f} N^({fit['b']:.4f})")
        ax.legend(loc="upper right", fontsize=8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    import numpy as np
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    lo, hi = min(ys) * 0.98, max(ys) * 1.02
    ax.set_ylim(lo, hi)
    ax.yaxis.set_major_locator(FixedLocator(np.geomspace(lo, hi, 5)))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.3f}"))
    ax.set_xlabel("non-embedding parameters N (log)")
    ax.set_ylabel("val loss (log)")
    ax.set_title("Val loss vs model size (one epoch, fixed data)", loc="left")
    p = os.path.join(figdir, "scaling.png")
    fig.savefig(p)
    plt.close(fig)
    return p


def fig_cache(bench, figdir, name):
    rows = bench["rows"]
    if not rows:
        return None
    plt = setup_mpl()
    prompt = min(r["prompt_len"] for r in rows)
    models = []
    for r in rows:
        if r["model"] not in models:
            models.append(r["model"])
    batches = sorted({r["batch"] for r in rows})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    # left: decode speed, cached vs uncached, first model
    ax = axes[0]
    m0 = models[-1]
    w = 0.3
    for i, (mode, color) in enumerate((("uncached", S1), ("cached", S2))):
        vals = [next((r["decode_tokens_per_s"] for r in rows if r["model"] == m0 and r["batch"] == b
                      and r["prompt_len"] == prompt and r["mode"] == mode), 0) for b in batches]
        xs = [j + (i - 0.5) * (w + 0.02) for j in range(len(batches))]
        ax.bar(xs, vals, width=w, color=color, label=mode)
        for x, v in zip(xs, vals):
            ax.annotate(f"{v:,.1f}" if v < 100 else f"{v:,.0f}", (x, v), xytext=(0, 3),
                        textcoords="offset points", ha="center", fontsize=8)
    ax.set_xticks(range(len(batches)))
    ax.set_xticklabels([f"batch {b}" for b in batches])
    ax.set_ylabel("decode tokens/s")
    ax.set_title(f"{m0}, prompt {prompt}", loc="left", fontsize=10)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.12)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
    # right: KV cache size, MHA vs GQA
    ax = axes[1]
    colors = [S1, S2, S3]
    for i, m in enumerate(models[:3]):
        vals = [next((r["kv_cache_bytes"] / 2**20 for r in rows if r["model"] == m and r["batch"] == b
                      and r["prompt_len"] == prompt and r["mode"] == "cached"), 0) for b in batches]
        xs = [j + (i - (len(models[:3]) - 1) / 2) * (w + 0.02) for j in range(len(batches))]
        ax.bar(xs, vals, width=w, color=colors[i], label=m)
        for x, v in zip(xs, vals):
            ax.annotate(f"{v:,.1f}", (x, v), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8)
    ax.set_xticks(range(len(batches)))
    ax.set_xticklabels([f"batch {b}" for b in batches])
    ax.set_ylabel("KV cache (MiB)")
    ax.set_title("cache size at 256-token capacity", loc="left", fontsize=10)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.12)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=8)
    p = os.path.join(figdir, f"{name}.png")
    fig.savefig(p)
    plt.close(fig)
    return p


# ---------------------------------------------------------------- sections
def run_metric(run, *keys):
    return get(run, *keys) if run else None


def section_status(res, runs):
    expected = (["baseline_8000_seed1337"]
                + [f"ablation_{r}_seed{s}" for r in CORE for s in ([1337, 2024, 42] if r == "A0" else [1337, 2024])]
                + ["llama_style_8000_seed1337", "scale_2x128_8000_seed1337", "scale_4x256_8000_seed1337",
                   "scale_6x384_8000_seed1337", "bpe8k_8000_seed1337"])
    others = ["bench_generate", "bench_compile", "data_tinystories_bpe8k", "tokenizer_bpe8k"]
    done = sum(1 for e in expected if e in runs) + sum(1 for o in others if o in res)
    rows = [[e, "done" if e in runs else "pending"] for e in expected]
    rows += [[o, "done" if o in res else "pending"] for o in others]
    return (f"## Run status\n\n{done} of {len(rows)} required result files exist. "
            f"Pending runs are listed with their commands in `RUNBOOK.md`.\n\n"
            + table(["result file (results/*.json)", "status"], rows))


def section_data(res):
    d = res.get("data_tinystories_gpt2")
    st = res.get("data_stats_tinystories_gpt2")
    out = ["## 1. Data", ""]
    out.append(table(["quantity", "value"], [
        ["stories (first N of the train split)", f(get(d, "n_stories"))],
        ["tokens total (GPT-2 BPE)", f(get(d, "tokens_total"))],
        ["tokens train", f(get(d, "tokens_train"))],
        ["tokens val (contiguous last 2%)", f(get(d, "tokens_val"))],
        ["official validation stories", f(get(d, "val_official_stories"))],
        ["official validation tokens (incl. separators)", f(get(d, "val_official_tokens"))],
        ["official validation UTF-8 bytes (story text)", f(get(d, "val_official_utf8_bytes"))],
        ["dataset revision (HF sha)", f"`{get(d, 'dataset_sha')}`" if d else TBD],
    ]))
    out += ["", src("data_tinystories_gpt2")]
    if st:
        ce = st["cross_entropy_nats_per_token"]
        out += ["", "**Is the val slice easier text?** A bigram model fitted on half the train blocks "
                "(no neural network) scores held-out text:", "",
                table(["held-out text", "bigram cross-entropy (nats/token)", "mean story length (tokens)"], [
                    ["train, odd 1M-token blocks", f(ce["train_heldout_odd_blocks"], 4), f(st["mean_story_tokens"]["train"], 1)],
                    ["val.bin (last 2% of the stream)", f(ce["val_tail"], 4), f(st["mean_story_tokens"]["val_tail"], 1)],
                    ["official validation split", f(ce["val_official"], 4), f(st["mean_story_tokens"]["val_official"], 1)],
                ]),
                "", "Train blocks by tenth of the stream: "
                + ", ".join(f(x, 3) for x in st["train_heldout_by_tenth_of_stream"]) + ".",
                "", src("data_stats_tinystories_gpt2")]
    return "\n".join(out)


def section_baseline(res, runs):
    nb = res.get("legacy_notebook_baseline")
    b = runs.get("baseline_8000_seed1337")
    m = get(b, "metrics")
    t = get(b, "timings")
    legacy_val = get(m, "final_val_legacy")
    gap = abs(legacy_val - nb["final_val_loss"]) if (legacy_val is not None and nb) else None
    accept = TBD if gap is None else ("PASS (within 0.05)" if gap <= 0.05 else "FAIL (gap > 0.05: explain before continuing)")
    rows = [
        ["parameters (total)", f"{get(nb, 'params_total_millions')}M" if nb else TBD, fm(get(b, "params", "total"))],
        ["parameters (non-embedding)", "n/a", fm(get(b, "params", "non_embedding"))],
        ["final train loss, notebook-style (40 random batches)", f(get(nb, "final_train_loss")), f(get(m, "final_train_legacy"))],
        ["final val loss, notebook-style (40 random batches)", f(get(nb, "final_val_loss")), f(legacy_val)],
        ["abs(refactor - notebook) val loss (acceptance: <= 0.05)", "", f(gap) + (f" -> {accept}" if gap is not None else "")],
        ["final val loss, fixed windows (200 x 32 x 256 tokens)", "n/a", f(get(m, "final_val"), 4)],
        ["final train loss, fixed train windows, eval mode", "n/a", f(get(m, "final_train_eval"), 4)],
        ["official validation split, full pass: loss", "n/a", f(get(m, "val_official", "loss"), 4)],
        ["official validation split: perplexity", "n/a", f(get(m, "val_official", "perplexity"), 2)],
        ["wall-clock minutes (incl. evaluation)", f(get(nb, "wall_minutes"), 1),
         f(get(t, "wall_seconds") / 60, 1) if get(t, "wall_seconds") else TBD],
        ["tokens/s, wall-clock", f(get(nb, "tokens_per_sec_wall")), f(get(t, "tokens_per_sec_wall"), 0)],
        ["tokens/s, training steps only", "n/a", f(get(t, "tokens_per_sec_train"), 0)],
        ["GPU", "Colab T4 (per the upgrade brief; not printed by the notebook)", get(b, "env", "gpu") or TBD],
    ]
    out = ["## 2. Baseline reproduction (8,000 steps, seed 1337)", "",
           table(["metric", "original notebook", "this repo (`configs/baseline.yaml`)"], rows), "",
           src("legacy_notebook_baseline", "baseline_8000_seed1337")]
    # train/val gap
    if m:
        te, vf, vo = m["final_train_eval"], m["final_val"], get(m, "val_official", "loss")
        out += ["", "**Train vs val, like for like (all in eval mode):**", "",
                table(["split", "loss"], [["train (fixed windows)", f(te, 4)], ["val.bin (fixed windows)", f(vf, 4)],
                                          ["official validation (full pass)", f(vo, 4)]]),
                "", f"val.bin - train = {vf - te:+.4f}; official val - train = "
                + (f"{vo - te:+.4f}." if vo is not None else f"{TBD}.")
                + " The official-val pass uses non-overlapping windows (the first token of each window has no "
                  "carried-over context), which raises its loss slightly relative to random windows."]
    return "\n".join(out)


def section_ablation(runs, params):
    per_run = defaultdict(list)
    seeds = defaultdict(list)
    for name, r in runs.items():
        mt = re.match(r"ablation_(\w+?)_seed(\d+)$", name)
        if mt and mt.group(1) in VARIANTS:
            per_run[mt.group(1)].append(r["metrics"]["final_val"])
            seeds[mt.group(1)].append((int(mt.group(2)), r["metrics"]["final_val"]))
    order = CORE + [k for k in VARIANTS if k not in CORE and per_run.get(k)]
    data = {k: per_run.get(k, []) for k in order}
    rows_by = {r["run"]: r for r in ablation_rows(data)} if data.get("A0") else {}
    out = ["## 3. Architecture ablation (3,000 steps, batch 32 x 256, warmup 100, cosine to 10%)", "",
           "Metric: final val loss on the fixed 200-batch window set. Half-range = (max - min) / 2 over seeds. "
           "Verdict rule (fixed before any run): a change is *better* or *worse* only if "
           "|Δ| > half-range(A0) + half-range(variant); otherwise *inconclusive*.", ""]
    rows = []
    for k in order:
        r = rows_by.get(k, {})
        pc = get(params, "ablation", k, "total")
        vals = sorted(seeds.get(k, []))
        rows.append([k, VARIANTS[k][0], fm(pc), f(r.get("mean"), 4) if vals else TBD,
                     f(r.get("half_range"), 4) if len(vals) > 1 else (TBD if not vals else "n/a (1 seed)"),
                     "n/a" if k == "A0" else (f(r.get("delta"), 4) if "delta" in r else TBD),
                     "n/a" if k == "A0" else r.get("verdict", TBD),
                     ", ".join(f"{s}: {v:.4f}" for s, v in vals) or TBD])
    out.append(table(["run", "change", "total params", "val loss mean", "half-range", "Δ vs A0", "verdict",
                      "per seed"], rows))
    out += ["", "Sources: `results/ablation_<run>_seed<seed>.json`; parameter counts `results/param_counts.json`. "
            "GQA (A4, A5) has 6.2% fewer parameters than A0, so its effect is not separable from the capacity it removes."]
    return "\n".join(out), data


def section_a5_full(runs):
    b, a = runs.get("baseline_8000_seed1337"), runs.get("llama_style_8000_seed1337")
    rows = []
    for label, keys, nd in [("total params", ("params", "total"), None), ("non-embedding params", ("params", "non_embedding"), None),
                            ("val loss, fixed windows", ("metrics", "final_val"), 4),
                            ("official validation loss", ("metrics", "val_official", "loss"), 4),
                            ("val loss, notebook-style", ("metrics", "final_val_legacy"), 3),
                            ("train minutes (steps only)", ("timings", "train_seconds"), "min"),
                            ("tokens/s (steps only)", ("timings", "tokens_per_sec_train"), 0)]:
        def cell(r):
            v = get(r, *keys)
            if v is None:
                return TBD
            if nd is None:
                return fm(v)
            if nd == "min":
                return f(v / 60, 1)
            return f(v, nd)
        rows.append([label, cell(b), cell(a)])
    d = None
    if b and a:
        d = a["metrics"]["final_val"] - b["metrics"]["final_val"]
    return "\n".join(["## 4. A5 at the full budget vs the baseline (8,000 steps, seed 1337)", "",
                      table(["", "baseline (GPT-2 style)", "A5 (RMSNorm + RoPE + SwiGLU + GQA kv=2)"], rows), "",
                      f"Δ val (A5 - baseline) = {f(d, 4)}. One seed per arm: compare this Δ with the 3,000-step "
                      "A0 seed half-range in section 3 before reading anything into it.", "",
                      src("baseline_8000_seed1337", "llama_style_8000_seed1337")])


def bench_tables(bench, name):
    rows = bench["rows"]
    out = [table(["model", "batch", "prompt", "mode", "prefill ms", "decode tok/s", "p50 ms/token",
                  "p95 ms/token", "peak mem MiB", "KV cache MiB"],
                 [[r["model"], r["batch"], r["prompt_len"], r["mode"], f(r["prefill_ms"], 2),
                   f(r["decode_tokens_per_s"], 1), f(r["per_token_ms_p50"], 2), f(r["per_token_ms_p95"], 2),
                   mib(r["peak_mem_bytes"]) if r["peak_mem_bytes"] else "n/a (CPU)",
                   f(r["kv_cache_bytes"] / 2**20, 2) if r["mode"] == "cached" else "-"] for r in rows])]
    sp = []
    keyed = {(r["model"], r["batch"], r["prompt_len"], r["mode"]): r for r in rows}
    for (model, b, p, mode), r in keyed.items():
        if mode != "cached" or (model, b, p, "uncached") not in keyed:
            continue
        u = keyed[(model, b, p, "uncached")]
        sp.append([model, b, p, f(r["decode_tokens_per_s"] / u["decode_tokens_per_s"], 2) + "x",
                   f(u["total_ms"] / r["total_ms"], 2) + "x"])
    out += ["", "Cached vs uncached:", "", table(["model", "batch", "prompt", "decode tok/s ratio", "end-to-end time ratio"], sp)]
    kv = defaultdict(dict)
    for r in rows:
        if r["mode"] == "cached":
            kv[(r["batch"], r["prompt_len"])][r["n_kv_head"]] = r["kv_cache_bytes"]
    gq = []
    for (b, p), d in sorted(kv.items()):
        if len(d) >= 2:
            hi, lo = max(d), min(d)
            gq.append([b, p, f(d[hi] / 2**20, 2), f(d[lo] / 2**20, 2), f(100 * (1 - d[lo] / d[hi]), 1) + "%"])
    if gq:
        hi_l = max(next(iter(kv.values())))
        lo_l = min(next(iter(kv.values())))
        out += ["", f"KV-cache size, n_kv_head={hi_l} (MHA) vs n_kv_head={lo_l} (GQA):", "",
                table(["batch", "prompt", "MHA MiB", "GQA MiB", "reduction"], gq)]
    out += ["", f"Source: `results/{name}.json` ({bench['env'].get('gpu') or 'CPU: ' + bench['env'].get('platform', '')}, "
                f"torch {bench['env'].get('torch')}, weights: {bench['models'][0]['weights'] if bench['models'] else '?'})."]
    return "\n".join(out)


def section_cache(res):
    out = ["## 5. KV-cache generation", ""]
    g = res.get("bench_generate")
    if g and not g.get("quick"):
        out += ["### GPU (the benchmark the brief asks for)", "", bench_tables(g, "bench_generate")]
    else:
        out += ["### GPU", "", f"{TBD}: `python scripts/bench_generate.py` (RUNBOOK 4.1)."]
    c = res.get("bench_generate_cpu")
    if c:
        out += ["", "### CPU (development machine, batch 1 only; not representative of GPU speed)", "",
                bench_tables(c, "bench_generate_cpu")]
    return "\n".join(out)


SCALE = [("scale_2x128_8000_seed1337", "scale_2x128"), ("scale_4x256_8000_seed1337", "scale_4x256"),
         ("scale_6x384_8000_seed1337", "scale_6x384"), ("llama_style_8000_seed1337", "scale_8x512")]


def section_scaling(runs, params):
    rows, points = [], []
    for rn, cfgname in SCALE:
        r = runs.get(rn)
        pc = get(params, "configs", cfgname)
        val = get(r, "metrics", "final_val")
        rows.append([get(pc, "n_layer") or TBD, get(pc, "n_embd") or TBD,
                     f"{get(pc, 'n_head')}/{get(pc, 'n_kv_head')}" if pc else TBD,
                     fm(get(pc, "total")), fm(get(pc, "non_embedding")), f(val, 4),
                     f(get(r, "metrics", "val_official", "loss"), 4),
                     f(get(r, "timings", "train_seconds") / 60, 1) if get(r, "timings", "train_seconds") else TBD,
                     f(get(r, "timings", "tokens_per_sec_train"), 0), mib(get(r, "timings", "peak_mem_bytes"))])
        if val is not None and pc:
            points.append({"n_layer": pc["n_layer"], "n_embd": pc["n_embd"], "non_embedding": pc["non_embedding"], "val": val})
    fit = fit_power_law([p["non_embedding"] for p in points], [p["val"] for p in points]) if len(points) >= 2 else None
    out = ["## 6. Scaling (A5 architecture, 8,000 steps, same data and eval windows)", "",
           table(["layers", "dims", "heads/kv", "total params", "non-emb params", "val loss", "official val loss",
                  "train min", "tokens/s", "peak MiB"], rows), ""]
    if fit:
        out.append(f"Least-squares fit over {fit['n_points']} points: val loss = {fit['a']:.3f} x N^({fit['b']:.4f}), "
                   f"R² (log space) = {fit['r2_log']:.3f}, N = non-embedding parameters."
                   + ("" if fit["n_points"] == 4 else f" Only {fit['n_points']} of 4 sizes have results."))
    else:
        out.append(f"Power-law fit: {TBD} (needs at least two sizes).")
    out += ["", f"Reading: these are {len(points)} models trained for one pass over the same 66M tokens with one fixed "
            f"learning-rate schedule. The fit describes these {len(points)} points; it is not a compute-optimal scaling law "
            "and is not comparable to published scaling exponents. Total parameters are dominated by the "
            "50,257 x d embedding table, which is why the x-axis is non-embedding parameters.", "",
            "Sources: `results/scale_*_8000_seed1337.json`, `results/llama_style_8000_seed1337.json` (8x512), "
            "`results/param_counts.json`."]
    return "\n".join(out), points, fit


def section_tokenizer(res, runs, params):
    tk = res.get("tokenizer_bpe8k")
    dg, db = res.get("data_tinystories_gpt2"), res.get("data_tinystories_bpe8k")

    def bpt(d):
        if not d:
            return None
        return d["val_official_utf8_bytes"] / (d["val_official_tokens"] - 1)

    rows = []
    for label, d, rn, cfgname in [("GPT-2 BPE (tiktoken)", dg, "llama_style_8000_seed1337", "llama_style"),
                                  ("own byte-level BPE", db, "bpe8k_8000_seed1337", "bpe8k")]:
        r = runs.get(rn)
        pc = get(params, "configs", cfgname)
        rows.append([label, f(get(d, "vocab_size")) if d else (f(get(pc, "vocab_size")) if pc else TBD), f(bpt(d), 3),
                     f(get(r, "metrics", "val_official", "bits_per_byte"), 4),
                     f(get(r, "metrics", "val_official", "loss"), 4), fm(get(pc, "total")), fm(get(pc, "non_embedding"))])
    out = ["## 7. Tokenizer: own byte-level BPE vs GPT-2 BPE (A5 architecture, 8,000 steps)", "",
           table(["tokenizer", "vocab", "bytes/token (official val)", "bits per byte", "loss per token (not comparable)",
                  "total params", "non-emb params"], rows), "",
           "Counting rule for bits per byte (same for both): numerator = summed NLL (nats) of every token of "
           "`val_official.bin` after the leading `<|endoftext|>`, i.e. every story token plus the end-of-text after "
           "each story; denominator = ln 2 x UTF-8 bytes of the 21,990 story texts (separators not counted). "
           "Both runs take 8,000 steps of 32 x 256 tokens, which is a different amount of text per step for the two "
           "tokenizers, and the smaller vocabulary changes the output softmax: treat any difference as indicative.", "",
           src("data_tinystories_gpt2", "data_tinystories_bpe8k", "llama_style_8000_seed1337", "bpe8k_8000_seed1337",
               "param_counts")]
    if tk:
        out += ["", "Tokenizer training:", "",
                table(["quantity", "value"], [
                    ["vocabulary", f(tk["vocab_size"])], ["merges", f(tk["n_merges"])],
                    ["training text", f"first {tk['corpus']['first_n_stories']:,} train stories, "
                                      f"{tk['corpus']['utf8_bytes'] / 1e6:.1f} MB"],
                    ["training time (CPU, single process)", f"{tk['timings']['train_seconds']:.1f} s"
                     + (" (with cProfile on)" if tk["timings"].get("profiled") else "")],
                    ["machine", f"{tk['machine']['platform']}, {tk['machine']['cpu_count']} logical CPUs"],
                    ["bytes/token on the first 5,000 training stories", f(tk["bytes_per_token_first_5000_train_stories"], 3)],
                ]), "", src("tokenizer_bpe8k")]
    return "\n".join(out)


def section_compile(res):
    c = res.get("bench_compile")
    if not c:
        return "## 8. torch.compile\n\n" + f"{TBD}: `python scripts/bench_compile.py --config configs/baseline.yaml` (RUNBOOK 2.2)."
    rows = [[m, "yes" if c[m].get("ok") else f"no: {c[m].get('error')}", f(c[m].get("tokens_per_sec"), 0),
             f(c[m].get("ms_per_step"), 1), mib(c[m].get("peak_mem_bytes"))] for m in ("eager", "compile")]
    return "\n".join(["## 8. torch.compile (training throughput, baseline config)", "",
                      table(["mode", "ran", "tokens/s", "ms/step", "peak MiB"], rows), "",
                      f"Speed-up: {f(c.get('speedup'), 2)}x. " + src("bench_compile")])


def section_optional(runs):
    rows = []
    for rn in ["data_scale_10pct_8000_seed1337", "data_scale_30pct_8000_seed1337"]:
        r = runs.get(rn)
        if r:
            rows.append([rn, f(r["config"]["train_tokens_frac"], 2), f(r["metrics"]["final_val"], 4),
                         f(get(r, "metrics", "val_official", "loss"), 4)])
    if not rows:
        return "## 9. Optional runs\n\nData scaling (10% / 30% of the training tokens): not run. Optional ablation runs (A6, L1-L4) appear in section 3 when they exist."
    return "\n".join(["## 9. Optional: data scaling (8x512 A5, 8,000 steps)", "",
                      table(["run", "fraction of train tokens", "val loss", "official val loss"], rows)])


def readme_block(res, runs, abl, points, fit):
    b = runs.get("baseline_8000_seed1337")
    a = runs.get("llama_style_8000_seed1337")
    nb = res.get("legacy_notebook_baseline")
    d = res.get("data_tinystories_gpt2")
    rows = [
        ["training tokens (GPT-2 BPE, first 300k stories)", f(get(d, "tokens_train")), "`data_tinystories_gpt2.json`"],
        ["original notebook: val loss (40 random batches)", f(get(nb, "final_val_loss")), "`legacy_notebook_baseline.json`"],
        ["original notebook: wall-clock training time", f"{get(nb, 'wall_minutes')} min" if nb else TBD, "`legacy_notebook_baseline.json`"],
        ["refactored baseline: val loss, notebook-style", f(get(b, "metrics", "final_val_legacy")), "`baseline_8000_seed1337.json`"],
        ["baseline: val loss, fixed 1.6M-token windows", f(get(b, "metrics", "final_val"), 4), "`baseline_8000_seed1337.json`"],
        ["baseline: official validation loss", f(get(b, "metrics", "val_official", "loss"), 4), "`baseline_8000_seed1337.json`"],
        ["A5 (Llama-style), 8,000 steps: val loss, fixed windows", f(get(a, "metrics", "final_val"), 4), "`llama_style_8000_seed1337.json`"],
    ]
    a0 = abl.get("A0") or []
    rows.append(["ablation noise floor: A0 half-range over seeds",
                 f((max(a0) - min(a0)) / 2, 4) if len(a0) > 1 else TBD, "`ablation_A0_seed*.json`"])
    rows.append(["scaling fit exponent (val loss vs non-embedding params)",
                 f(fit["b"], 4) + f" ({fit['n_points']} sizes)" if fit else TBD, "`scale_*.json`"])
    g = res.get("bench_generate")
    sp = TBD
    if g and not g.get("quick"):
        k = {(r["model"], r["batch"], r["prompt_len"], r["mode"]): r for r in g["rows"]}
        cands = [(m, bb, p) for (m, bb, p, mode) in k if mode == "cached" and (m, bb, p, "uncached") in k]
        if cands:
            m, bb, p = max(cands, key=lambda c: (c[1], -c[2]))
            sp = f"{k[(m, bb, p, 'cached')]['decode_tokens_per_s'] / k[(m, bb, p, 'uncached')]['decode_tokens_per_s']:.2f}x " \
                 f"(batch {bb}, prompt {p}, {m})"
    rows.append(["KV cache: decode speed-up, GPU", sp, "`bench_generate.json`"])
    one = TBD
    if g and not g.get("quick"):
        ratios = [k[(m, bb, p, "cached")]["decode_tokens_per_s"] / k[(m, bb, p, "uncached")]["decode_tokens_per_s"]
                  for m, bb, p in cands if bb == 1]
        if ratios:
            one = f"{min(ratios):.2f}x to {max(ratios):.2f}x (range over prompt lengths, MHA and GQA)"
    rows.append(["KV cache: decode speed-up, GPU, batch 1", one, "`bench_generate.json`"])
    tb = runs.get("bpe8k_8000_seed1337")
    rows.append(["bits per byte, GPT-2 BPE vs own 8k BPE",
                 f"{f(get(a, 'metrics', 'val_official', 'bits_per_byte'), 4)} vs {f(get(tb, 'metrics', 'val_official', 'bits_per_byte'), 4)}",
                 "`llama_style_8000_seed1337.json`, `bpe8k_8000_seed1337.json`"])
    return table(["result", "value", "file in `results/`"], rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results_dir", default=os.path.join(ROOT, "results"))
    p.add_argument("--docs_dir", default=os.path.join(ROOT, "docs"))
    p.add_argument("--readme", default=os.path.join(ROOT, "README.md"))
    args = p.parse_args()
    res = load_results(args.results_dir)
    runs = runs_of(res)
    params = res.get("param_counts")
    figdir = os.path.join(args.docs_dir, "figures")
    os.makedirs(figdir, exist_ok=True)

    abl_text, abl = section_ablation(runs, params)
    scale_text, points, fit = section_scaling(runs, params)
    figs = {
        "val_curves": fig_curves(runs, figdir),
        "ablation": fig_ablation({k: v for k, v in abl.items() if v}, {k: v[0] for k, v in VARIANTS.items()}, figdir),
        "scaling": fig_scaling(points, fit, figdir),
        "cache": fig_cache(res["bench_generate"], figdir, "cache") if res.get("bench_generate") and not res["bench_generate"].get("quick") else None,
        "cache_cpu": fig_cache(res["bench_generate_cpu"], figdir, "cache_cpu") if res.get("bench_generate_cpu") else None,
    }

    def img(key, alt):
        return f"\n\n![{alt}](figures/{key}.png)" if figs.get(key) else f"\n\nFigure `{key}.png`: {TBD}."

    parts = [
        "# Results",
        "> Generated by `scripts/make_report.py` from `results/*.json`. Do not edit by hand: re-run the script. "
        f"Any value without a results file reads \"{TBD}\"; `RUNBOOK.md` lists the command that produces it.",
        section_status(res, runs),
        section_data(res),
        section_baseline(res, runs) + img("val_curves", "validation curves"),
        abl_text + img("ablation", "ablation results"),
        section_a5_full(runs),
        section_cache(res) + img("cache", "KV cache speed and memory (GPU)")
        + (img("cache_cpu", "KV cache speed and memory (CPU)") if figs.get("cache_cpu") else ""),
        scale_text + img("scaling", "scaling plot"),
        section_tokenizer(res, runs, params),
        section_compile(res),
        section_optional(runs),
    ]
    with open(os.path.join(args.docs_dir, "RESULTS.md"), "w", encoding="utf-8") as fh:
        fh.write("\n\n".join(parts) + "\n")

    if os.path.exists(args.readme):
        with open(args.readme, encoding="utf-8") as fh:
            readme = fh.read()
        start, end = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"
        if start in readme and end in readme:
            block = (f"{start}\n<!-- generated by scripts/make_report.py; do not edit -->\n"
                     f"{readme_block(res, runs, abl, points, fit)}\n{end}")
            readme = re.sub(re.escape(start) + ".*?" + re.escape(end), lambda _: block, readme, flags=re.S)
            with open(args.readme, "w", encoding="utf-8") as fh:
                fh.write(readme)
    print(f"wrote {os.path.join(args.docs_dir, 'RESULTS.md')} ({len(runs)} training runs, "
          f"{sum(1 for v in figs.values() if v)} figures)")


if __name__ == "__main__":
    main()
