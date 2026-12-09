# RUNBOOK

Exact commands, in run order, for every result this repo reports. Time estimates are the
**planning estimates from the upgrade brief for a Colab T4**, not measurements; the real
timings are written to `results/*.json` by the runs themselves.

Status legend: **pending** = not yet executed by anyone; **done** = a results file exists.

## 0. Setup (once per machine / Colab session)

```bash
git clone -b upgrade/llama-style https://github.com/Dailydevloper/Mini-GPT-2.0-Self-Made.git
cd Mini-GPT-2.0-Self-Made
pip install -r requirements.txt
pytest                                   # CPU tests, ~1-2 min
```

## 1. Data (CPU, ~5-10 min, needs network)

| # | Status | Command | Estimate |
|---|---|---|---|
| 1.1 | done (dev machine, CPU) | `python scripts/prepare_data.py` | ~5 min (took 200 s) |
| 1.2 | done (dev machine, CPU) | `python scripts/data_stats.py` | ~1 min |

Check: `data/tinystories_gpt2/meta.json` must report `tokens_total = 67701057`,
`tokens_train = 66347035`, `tokens_val = 1354022` (the notebook's printed counts).

## 2. Baseline reproduction (GPU)

| # | Status | Command | Estimate |
|---|---|---|---|
| 2.1 | pending | `python -m minigpt.train --config configs/baseline.yaml` | ~45 min |

Acceptance: `metrics.final_val_legacy` in `results/baseline_8000_seed1337.json` within 0.05 of 1.681.

On Colab, put checkpoints on Drive so a disconnect loses at most 500 steps, and re-run the
same command with `--resume auto` after a disconnect:

```bash
python -m minigpt.train --config configs/baseline.yaml --set out_dir=/content/drive/MyDrive/minigpt_runs --resume auto
```

| # | Status | Command | Estimate |
|---|---|---|---|
| 2.2 | pending | `python scripts/bench_compile.py --config configs/baseline.yaml` | ~5 min |
