"""Turn the saved outputs of the original notebook into results/legacy_notebook_baseline.json,
so the numbers the old README quoted (51.0M params, val 1.681, 43.3 min, ...) have a results
file like every other claim. Values are parsed from the printed log, so they carry the
notebook's rounding (3 decimals for losses, 0.1 min for time).

  python scripts/extract_notebook_results.py
"""
from __future__ import annotations

import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CANDIDATES = [os.path.join(ROOT, "notebooks", "legacy_gpt.ipynb"), os.path.join(ROOT, "gpt.ipynb")]


def outputs(nb) -> str:
    text = []
    for c in nb["cells"]:
        for o in c.get("outputs", []):
            if "text" in o:
                text.append("".join(o["text"]))
    return "\n".join(text)


def main():
    path = next((p for p in CANDIDATES if os.path.exists(p)), None)
    if path is None:
        sys.exit("legacy notebook not found")
    with open(path, encoding="utf-8") as f:
        log = outputs(json.load(f))

    num = lambda s: float(s.replace(",", ""))  # noqa: E731
    m = re.search(r"Parameters: ([\d.]+)M \| tokens per step: ([\d,]+)", log)
    t = re.search(r"Total tokens: ([\d,]+) \| train ([\d,]+) \| val ([\d,]+)", log)
    d = re.search(r"Done in ([\d.]+) min \| ([\d,]+) tokens/sec \| final val loss ([\d.]+)", log)
    steps = re.findall(r"step\s+(\d+) \| train ([\d.]+) \| val ([\d.]+) \(ppl\s+([\d.]+)\) \| lr ([\d.e+-]+) \|\s+([\d.]+) min", log)
    if not (m and t and d and steps):
        sys.exit("could not parse the notebook log")
    hist = {"step": [int(s[0]) for s in steps], "train": [float(s[1]) for s in steps],
            "val": [float(s[2]) for s in steps], "elapsed_min": [float(s[5]) for s in steps]}
    res = {
        "kind": "legacy_notebook",
        "source": os.path.relpath(path, ROOT).replace("\\", "/"),
        "note": "parsed from the notebook's saved output (seed 1337; GPU per the upgrade brief: Colab T4, not printed by the notebook); rounded as printed; "
                "losses from estimate_loss = 40 random batches per split",
        "params_total_millions": float(m.group(1)),
        "tokens_per_step": int(num(m.group(2))),
        "tokens_total": int(num(t.group(1))), "tokens_train": int(num(t.group(2))), "tokens_val": int(num(t.group(3))),
        "wall_minutes": float(d.group(1)),
        "tokens_per_sec_wall": int(num(d.group(2))),
        "final_val_loss": float(d.group(3)),
        "final_train_loss": hist["train"][-1],
        "max_iters": hist["step"][-1],
        "history": hist,
    }
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    out = os.path.join(ROOT, "results", "legacy_notebook_baseline.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(json.dumps({k: v for k, v in res.items() if k != "history"}, indent=2))


if __name__ == "__main__":
    main()
