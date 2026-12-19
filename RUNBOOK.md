# RUNBOOK

Exact commands, in run order, for every result this repo reports. Time estimates are the
**planning estimates from the upgrade brief for a Colab T4**, not measurements; the real
timings are written to `results/*.json` by the runs themselves.

Status legend: **pending** = not yet executed by anyone; **done** = a results file exists.

`data/` is git-ignored, so on every new machine or Colab session re-run the data steps
(1.1, and 6.2 before 6.3) even when they are marked done; the token counts must match the committed
`results/data_*.json` files.

## 0. Setup (once per machine / Colab session)

```bash
git clone https://github.com/Dailydevloper/Mini-GPT-2.0-Self-Made.git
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
| 2.1 | done (Colab T4) | `python -m minigpt.train --config configs/baseline.yaml` | ~45 min |

Acceptance: `metrics.final_val_legacy` in `results/baseline_8000_seed1337.json` within 0.05 of 1.681.

On Colab, put checkpoints on Drive so a disconnect loses at most 500 steps, and re-run the
same command with `--resume auto` after a disconnect:

```bash
python -m minigpt.train --config configs/baseline.yaml --set out_dir=/content/drive/MyDrive/minigpt_runs --resume auto
```

| # | Status | Command | Estimate |
|---|---|---|---|
| 2.2 | done (Colab T4) | `python scripts/bench_compile.py --config configs/baseline.yaml` | ~5 min |

## 3. Ablation (GPU, compressed budget: 3,000 steps)

`scripts/run_ablation.py` skips finished runs and resumes interrupted ones, so after a Colab
disconnect just run the same command again. Add `--set out_dir=/content/drive/MyDrive/minigpt_runs`
to keep checkpoints on Drive. `--dry_run` prints each run's parameter counts and status.

| # | Status | Command | Estimate |
|---|---|---|---|
| 3.1 | done (Colab T4) | `python scripts/run_ablation.py --runs A0` (seeds 1337, 2024, 42) | ~16 min x 3 |
| 3.2 | done (Colab T4) | `python scripts/run_ablation.py --runs A1 A2 A3 A4 A5` (seeds 1337, 2024) | ~16 min x 10 |
| 3.3 | done (Colab T4) | `python -m minigpt.train --config configs/llama_style.yaml` (A5, 8,000 steps) | ~45 min |
| 3.4 | optional | `python scripts/run_ablation.py --runs A6 L1 L2 L3 L4` | ~16 min x 10 |

## 4. KV-cache benchmark (GPU)

| # | Status | Command | Estimate |
|---|---|---|---|
| 4.1 | done (Colab T4) | `python scripts/bench_generate.py` (writes `results/bench_generate.json`) | a few minutes |
| 4.3 | done (dev machine, CPU, batch 1 only) | `python scripts/bench_generate.py --device cpu --batches 1 --prompts 16 128 --out results/bench_generate_cpu.json` | ~25 min CPU |
| 4.2 | optional | `python scripts/bench_generate.py --ckpt runs/llama_style_8000_seed1337/final.pt --kv_heads 2 --out results/bench_generate_trained.json` | a few minutes |

Try a trained model: `python -m minigpt.generate --ckpt runs/llama_style_8000_seed1337/final.pt --prompt "Once upon a time"`.

## 5. Scaling study (GPU, A5 architecture, 8,000 steps each)

The 8x512 point is run 3.3 (`configs/llama_style.yaml`); `configs/scale_8x512.yaml` is the
same config and shares its results file, so do not run it twice.

| # | Status | Command | Estimate |
|---|---|---|---|
| 5.1 | done (Colab T4) | `python -m minigpt.train --config configs/scale_2x128.yaml` | ~5 min |
| 5.2 | done (Colab T4) | `python -m minigpt.train --config configs/scale_4x256.yaml` | ~10 min |
| 5.3 | done (Colab T4) | `python -m minigpt.train --config configs/scale_6x384.yaml` | ~25 min |
| 5.4 | optional | `python -m minigpt.train --config configs/data_scale_10pct.yaml` | ~45 min |
| 5.5 | optional | `python -m minigpt.train --config configs/data_scale_30pct.yaml` | ~45 min |

Parameter counts (no GPU needed): `python scripts/param_counts.py` (done; `results/param_counts.json`).

## 6. Own BPE tokenizer

| # | Status | Command | Estimate |
|---|---|---|---|
| 6.1 | done (dev machine, CPU: 36.7 s training) | `python scripts/train_tokenizer.py --vocab_size 8192 --n_stories 120000 --out tokenizers/bpe8k.json` | < 15 min CPU (target) |
| 6.2 | done (dev machine, CPU: 234 s) | `python scripts/prepare_data.py --tokenizer tokenizers/bpe8k.json --out_dir data/tinystories_bpe8k` | CPU, all cores |
| 6.3 | done (Colab T4) | `python -m minigpt.train --config configs/bpe8k.yaml` (GPU) | ~40 min |

## 7. Report (after any run)

```bash
python scripts/extract_notebook_results.py   # once; parses the legacy notebook's saved outputs
python scripts/param_counts.py               # once per config change
python scripts/make_report.py                # docs/RESULTS.md, docs/figures/, README table
```

## Order and total

Run in this order: 1 -> 2 -> 3 -> 4 -> 5 -> 6 -> 7. The brief's planning estimate for the GPU part
is about 7-8 T4 hours. Spread it over several Colab sessions, with checkpoints and results on Drive
(`notebooks/colab_runner.ipynb` sets this up).
