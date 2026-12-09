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
