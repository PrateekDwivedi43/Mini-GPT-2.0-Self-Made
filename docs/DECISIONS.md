# Decisions

Choices made where the upgrade brief did not specify behaviour. Newest phase at the bottom.

## Environment

- **No GPU on the development machine.** Code was written and every test run on CPU (torch CPU
  wheel, Python 3.11, Windows). No training run in this repo has been executed by the agent;
  every GPU result is `TBD (run pending)` and listed in `RUNBOOK.md`.
- A local `.venv/` (git-ignored) holds the CPU dependencies used for tests.

## Phase 0: refactor

- **Ground truth check.** The notebook matches the brief, with three differences:
  `requirements.txt` already existed (commit 33a7500, but without `regex`, `pyyaml`, `pytest`);
  the old README said "~60M tokens" while the notebook printed 67,701,057; and
  `GPT.generate` used `nxt.item()`, which only works for batch size 1.
- **Equivalence is tested against the notebook itself.** `tests/legacy.py` executes the model
  cells of the original notebook, so `tests/test_baseline_equivalence.py` compares the package
  with the code it replaced (identical state dict and logits for the same seed, identical LR
  schedule, config defaults equal the notebook globals).
- **Data files.** `prepare_data.py` keeps the notebook's stream layout (each story followed by
  `<|endoftext|>`, split at `int((1 - val_frac) * n_tokens)`), stored as uint16 and read through
  `numpy.memmap`. `val_official.bin` additionally starts with one `<|endoftext|>`, so that the
  first token of the first story is also predicted (needed for a clean bits-per-byte count).
- **Config system in Phase 0.** The YAML loader and `--set key=value` overrides were added
  together with the dataclass, because `configs/baseline.yaml` is needed to run the baseline.

## Phase 1: training engineering

- **Training batches come from a dedicated generator** (`TrainSampler`, seeded with `seed`),
  not the global torch RNG. Evaluation and dropout therefore cannot shift the training stream,
  and resuming is exact. Consequence: the batch sequence differs from the notebook's (whose
  `estimate_loss` consumed the same global RNG between training steps); the distribution is
  the same.
- **One draw per optimizer step.** The sampler draws all 32 sequences, then gradient
  accumulation splits them, so `grad_accum` never changes the data a step sees.
- **Evaluation protocol.** Windows are drawn once from `eval_seed = 4242` (independent of the
  training seed). Final score = 200 batches x 32 windows x 256 tokens (1.64M tokens) of
  `val.bin`. Curve points every `eval_interval` use the *first 40* of those batches (same cost
  as the notebook's evaluation, and still identical across runs). A fixed set of 40 x 32 train
  windows is scored in eval mode at every point, so train and val are compared like for like.
- **Training loss** is also logged as the running mean of the full-batch losses used for the
  backward pass since the previous evaluation point. That loss is in train mode (dropout on), so
  it is expected to sit above the eval-mode train loss.
- **The notebook-style estimate is kept** (`final_val_legacy`: `eval_iters = 40` random batches
  per split from a generator seeded with `seed + 999`) only to check the baseline against 1.681.
- **Official validation pass.** Non-overlapping 256-token windows over all of
  `val_official.bin`; every token after the leading `<|endoftext|>` is predicted exactly once.
  The first token of each window has no context from the previous window, so this loss is
  slightly higher than a sliding-window evaluation would give.
- **Timing.** `train_seconds` covers optimizer steps only (synchronised at segment boundaries,
  not every step); `wall_seconds` also includes evaluation and checkpointing. The notebook's
  43.3 min and 25,246 tokens/s were wall-clock numbers including evaluation, so compare them
  with `tokens_per_sec_wall`.
- **Checkpoints.** `runs/<run_name>/ckpt_<step>.pt` every 500 steps (two kept), written to
  `*.tmp`, fsynced, then `os.replace`d. SIGINT/SIGTERM set a flag; the run saves at the next
  step boundary and exits with status 130. A second Ctrl-C aborts immediately. `stop_at_step`
  does the same at a chosen step, for splitting work across Colab sessions. Resuming refuses a
  checkpoint whose config differs except in run-placement fields (`RESUME_SAFE_KEYS` in
  `train.py`; `grad_accum` is allowed to change because it does not change the data).
- **`torch.compile`** is probed with one real training step on a throwaway batch (RNG states
  restored afterwards) because compilation is lazy; any exception falls back to eager and is
  recorded under `compile` in the results file. On the Windows dev machine compile fails (no
  MSVC `cl`), which exercised the fallback path. Tests never enable compile.
- **Non-embedding parameters** = total unique parameters minus the token embedding (tied with
  `lm_head`, counted once) minus the learned position embedding when present.
- **Train/val gap evidence.** `scripts/data_stats.py` fits a bigram model on half of the train
  blocks and scores held-out text. Result in `results/data_stats_tinystories_gpt2.json`: the
  val tail is more predictable than held-out train text (3.657 vs 3.697 nats/token) and than
  every tenth of the train stream, while the official validation split matches train (3.697).
  This is consistent with the 2% tail being easier text. The trained baseline gives train 1.7470,
  `val.bin` 1.6825 and official val 1.7724; the bigram difference (about 0.04 nats) covers part of
  the 0.065 train/`val.bin` gap, not all of it.

## Phase 2: Llama-style components

- **RoPE layout.** "Rotate-half" pairing (dimension i with i + d/2, as in GPT-NeoX), not
  Llama's interleaved pairs; the two are equivalent up to a fixed permutation of head
  dimensions. Tables are precomputed in fp32 to `block_size` as non-persistent buffers (not in
  the state dict), and rotation is applied to q and k in fp32, then cast back.
- **RMSNorm** multiplies by the weight in fp32 before casting back (the brief says "computed in
  fp32"); Llama multiplies after casting. `norm_eps = 1e-6` applies to RMSNorm only;
  LayerNorm keeps torch's default 1e-5, as in the notebook.
- **GQA projection.** The fused `qkv` linear has `(n_head + 2 * n_kv_head) * head_dim` outputs,
  so at `n_kv_head == n_head` it is exactly the notebook's `3 * n_embd` layer (same state-dict
  keys and initial weights). Query head h uses KV head `h // (n_head / n_kv_head)`, which is
  what both `enable_gqa=True` and `repeat_interleave` do; a test checks the two paths agree.
- **GQA is not parameter-matched.** `n_kv_head = 2` removes 3,145,728 parameters at d=512
  (51,045,888 -> 47,900,160 total, -6.2%). The brief asks for GQA as a single change, so A4 and
  A5 have fewer parameters than A0, and a loss increase from GQA cannot be separated from the
  capacity it removes. The ablation table lists total parameters next to every result.
- **GQA speed caveat on a T4.** Following the brief, GQA uses `enable_gqa=True` when torch supports
  it. Flash attention needs an sm80+ GPU, so on a T4 (sm75) SDPA may serve `enable_gqa` with the math
  kernel instead of the memory-efficient one. That can make A4/A5 *slower per step* than A0 for reasons
  unrelated to GQA itself. Losses are unaffected. Compare tokens/s across variants with this in mind;
  the KV-cache benchmark measures GQA's real benefit (cache size).
- **SwiGLU** hidden = `ceil(8d/3)` rounded up to a multiple of 32 (1376 at d=512): MLP
  parameters 2,113,536 vs 2,097,152 for GELU (+0.78%), +131,072 for the whole model.
- **Ablation seeds:** 1337 and 2024 for every run, plus 42 for A0. Third seed value chosen
  arbitrarily before any run.
- **Significance rule (decided before any run).** For each variant, mean and half-range
  (max - min) / 2 of the final fixed-window val loss over its seeds. A change is called
  better/worse only if |mean - mean_A0| > half-range_A0 + half-range_variant, i.e. the
  mean +/- half-range intervals do not overlap; otherwise "inconclusive". With two or three seeds
  this is a weak test; the report says so.
- **A0 runs the baseline architecture on the compressed budget** (3,000 steps, warmup 100),
  so A0 is not the 8,000-step baseline; the 8,000-step comparison is baseline vs
  `configs/llama_style.yaml`.
- **Eval interval on the compressed budget** is 300 steps (11 curve points).

## Phase 3: KV cache

- **Length policy: stop, do not slide.** `generate()` raises `ValueError` if the prompt is
  longer than `block_size`, and otherwise clamps `max_new_tokens` so the sequence never exceeds
  `block_size` (256) tokens. `GPT.forward` itself raises if `start_pos + T > block_size`. The
  notebook's `complete(..., max_new_tokens=300)` slid a 256-token window instead; a cache with
  absolute positions cannot slide without recomputing everything, and the training data never
  had positions beyond 255 anyway.
- **Masking with a cache.** Prefill from position 0 uses `is_causal=True`; one-token decode
  uses no mask (the new query may see every cached key); a multi-token chunk after a cached
  prefix uses an explicit boolean mask (query i sees keys <= start_pos + i), because SDPA's
  `is_causal` aligns the mask to the top-left corner when query and key lengths differ.
- **Batched stopping.** With `eot` set, a finished row keeps emitting `eot` and generation
  stops when every row has finished; for batch 1 this is the notebook's behaviour. (The
  notebook's `nxt.item() == eot` only worked for batch 1.)
- **Same seed, same ids.** Cached and uncached generation share `sample_next`, so they make the
  same sequence of `torch.multinomial` calls; tests check identical ids for greedy and seeded
  sampling for all 24 flag combinations.
- **Benchmark choices.** Randomly initialised A5-architecture weights by default (speed does
  not depend on weight values; `--ckpt` uses trained weights), greedy decoding, no stop at
  end-of-text so every cell generates up to the 256-token limit. fp16 autocast and an fp16
  cache on CUDA, fp32 on CPU. "Prefill" for the uncached mode is the first full forward over the
  prompt. "Decode tokens/s" = batch x decode steps / decode time, where a decode step is one
  forward pass plus argmax after the prefill; per-token latency p50/p95 are over the decode
  steps of one generation (median over repeats). Synchronising every step to time it adds a
  little overhead to both modes equally. Peak GPU memory includes the weights.

## Phase 4: scaling study

- **The 8x512 point reuses the A5 full-budget run.** `configs/scale_8x512.yaml` is identical
  to `configs/llama_style.yaml` (n_kv_head = 8 // 4 = 2) and writes the same results file, so
  that run is done once. This is the brief's "3 extra sizes".
- **GQA ratio changes with size.** n_kv_head = max(1, n_head // 4) gives 1 KV head at 2, 4 and
  6 heads and 2 KV heads at 8 heads, so the smaller models share K/V more aggressively. All
  sizes keep head dim 64.
- **Same hyperparameters at every size** (LR 5e-4, warmup 300, 8,000 steps, batch 32 x 256).
  Nothing is tuned per size, so smaller models may be under- or over-trained relative to their
  own optimum; this is one reason the fit is not a scaling law.
- **Fit.** Least squares on log(val loss) = log a + b log(N_non-embedding) (`minigpt/analysis.py`),
  reported with R^2 in log space. No irreducible-loss term: four points cannot pin down three
  parameters.
- **Data scaling (optional)** uses `train_tokens_frac` (the first 10% / 30% of `train.bin`;
  100% is the A5 run). The fixed train-eval windows of those runs are drawn from the subset
  they train on; the val windows are the usual ones.
- **Parameter counts** for every config and ablation variant are computed by
  `scripts/param_counts.py` on the meta device (`results/param_counts.json`), so they are
  available before any GPU run.

## Phase 5: byte-level BPE tokenizer

- **Token ids.** 0-255 are raw bytes (no GPT-2 byte-to-unicode remapping; that only exists to make
  vocab files printable), merges are 256..8190, and `<|endoftext|>` is the last id (8191), so the
  vocabulary is exactly 8,192. Saved as JSON: pattern, merges as id pairs, special tokens.
- **Tie-breaking** (deterministic): highest pair count wins; among equal counts the smallest
  `(left_id, right_id)` wins. Overlapping pairs such as "aaa" count twice (standard BPE practice);
  a merge applies left to right without overlap. A test checks the incremental algorithm against
  a brute-force reference that recounts every pair before every merge.
- **Training text.** The first 120,000 train stories (at least 100 MB), all inside `train.bin`'s
  region, so the tokenizer never sees `val.bin` or the official validation split. Special-token
  strings are split out before counting, so no merge crosses `<|endoftext|>`.
- **Encoding** applies merges by rank (lowest first) within each pre-token, with a per-pre-token
  cache. `prepare_data.py` encodes with one process per CPU core for this tokenizer.
- **Full round-trip test.** `tests/test_bpe.py` decodes `val.bin` with tiktoken to recover its source
  text and checks `decode(encode(story)) == story` for every complete story in it. The test needs the
  local data and the trained tokenizer, so CI skips it; it was run on the dev machine.
- **Bits-per-byte counting rule** (same for both tokenizers): numerator = NLL of every token of
  `val_official.bin` after the leading `<|endoftext|>` (story tokens plus one end-of-text per story);
  denominator = UTF-8 bytes of the story texts only. The end-of-text prediction is included because
  both models must spend probability on it; the separator has no bytes in the text.
- **Same steps, different text per step.** The BPE run keeps 8,000 steps x 32 x 256 tokens, as the brief
  asks. The two tokenizers have different bytes per token (measured in
  `results/data_tinystories_*.json`), so the runs see different amounts of text and the 256-token context
  spans a different number of bytes. The comparison therefore mixes tokenizer quality with data exposure
  and context length, and the report says so.
- **The local `regex` wheel.** On the Windows dev machine an Application Control policy blocked the
  newest `regex` wheel's DLL, so `regex==2025.9.18` was installed in `.venv`. `requirements.txt` stays
  unpinned.

## Phase 6: report and docs

- **The original notebook's numbers get a results file.** `scripts/extract_notebook_results.py`
  parses the saved outputs of `notebooks/legacy_gpt.ipynb` into `results/legacy_notebook_baseline.json`
  (rounded as printed). The README's 43.3 min and 1.681 come from there. The notebook does not print the
  GPU name; "Colab T4" comes from the brief.
- **Generated README block.** The "Results at a glance" table sits between
  `<!-- RESULTS:START -->` / `<!-- RESULTS:END -->` markers and is rewritten by `make_report.py`, like
  every table in `docs/RESULTS.md`.
- **Figures** use the dataviz skill's reference palette (the first three categorical slots passed the
  validator in light mode). Two slots are below 3:1 contrast on white, so every figure has direct value
  labels and RESULTS.md carries the same numbers as tables.
- **The old sample stories were dropped from the README.** They came from the legacy notebook and are
  still in its saved outputs.

## Phase 7: final checks (dev machine, CPU)

- `pytest`: 140 passed locally. In a fresh clone of the branch, 139 passed and 1 was skipped (the
  full val-story tokenizer round trip needs the local `data/`, which is not committed).
- In the fresh clone, `scripts/param_counts.py` and `scripts/make_report.py` reproduce the
  committed `results/param_counts.json`, `docs/RESULTS.md`, figures and README block exactly
  (no diff).
- Every number in the README was checked against `results/*.json`. The ones not stored verbatim
  are config values (steps, seeds, sizes), credits years, the old README's "~60M" quoted as a
  correction, and three derived values: bytes per token (bytes / predicted tokens from the data
  files), the 6.2% GQA parameter reduction (`param_counts.json`) and the 1.6M-token eval set
  (200 x 32 x 256). `prepare_data.py` now stores bytes per token directly for future runs.
- CI (`.github/workflows/ci.yml`) runs the same `pytest` on Python 3.10 and 3.11 with CPU torch on
  every push; locally only Python 3.11 was tested. The work was developed on `upgrade/llama-style`
  (one commit per phase) and then fast-forwarded onto `main`.
