# ==================================================================================================
# Project: Small Local LMs for Clinical Medication Extraction (NLP final project)
# Group:   Celine Isaacs, Swaroop Nayak, Akash Deep Singh, Sebastian Thomas
#
# What it does: Explains why extracted values were not found in the note text, grouped into
#               categories, for every run.
# Output: Counts printed to the screen; per-value rows in
#         data/processed/grounding/ungrounded_values.csv (gitignored).
# Pipeline stage: 7. Evaluate (error analysis of the grounding step, E7).
# ==================================================================================================
"""E7 grounding breakdown for every run in runs/ (see medext.eval.grounding_analysis).

    python scripts/grounding_analysis.py                  # all runs in runs/
    python scripts/grounding_analysis.py runs/E1__...     # chosen runs

Prints per-run counts and a summary by stage (both safe to paste into the paper), and writes one row
per ungrounded value to data/processed/grounding/ungrounded_values.csv (gitignored) for hand-checking.
"""

import csv
import sys
from collections import Counter
from pathlib import Path

from medext.data.registry import load_examples
from medext.eval.grounding_analysis import CATEGORIES, analyze_run, schema_examples

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "processed" / "grounding" / "ungrounded_values.csv"
SHORT = {"gold_quirk": "quirk", "reworded": "reword", "near_miss": "near", "placeholder": "placeh",
         "wrong_field": "wrongf", "schema_example": "schema", "unsupported_route_frequency": "uns_rf",
         "unsupported_dose_drug": "uns_dd"}


def main(argv: list[str]) -> int:
    runs_root = ROOT / "runs"
    found = sorted(p for p in runs_root.iterdir() if (p / "predictions.jsonl").exists()) \
        if runs_root.is_dir() else []
    run_dirs = [Path(a) for a in argv] or found
    if not run_dirs:
        print("No runs found: put run folders in runs/ (each with predictions.jsonl)")
        return 1
    vocab = schema_examples()
    results, rows = [], []
    for d in run_dirs:
        try:
            r = analyze_run(d, load_examples, vocab)
        except Exception as err:            # one bad run should not stop the rest
            print(f"skipped {d.name}: {type(err).__name__}: {err}")
            continue
        results.append(r)
        rows += r.rows

    print(f"{'run':<52} {'values':>6} {'halluc':>6} " + " ".join(f"{SHORT[c]:>6}" for c in CATEGORIES)
          + f" {'borrowed':>9}")
    for r in results:
        cats = " ".join(f"{r.by_category[c]:>6}" for c in CATEGORIES)
        print(f"{r.run_id[:52]:<52} {r.n_values:>6} {r.hallucination_rate:>6.1%} {cats} "
              f"{r.borrowed:>4}/{r.wrong_grounded:<4}")

    print("\nShare of ungrounded values by category, per stage:")
    stages = sorted({r.stage for r in results})
    totals = {s: Counter() for s in stages}
    for r in results:
        totals[r.stage].update(r.by_category)
    print(f"{'category':<30} " + " ".join(f"{s:>14}" for s in stages))
    for c in CATEGORIES:
        cells = []
        for s in stages:
            n = sum(totals[s].values())
            cells.append(f"{totals[s][c]:>5} ({totals[s][c] / n:>5.1%})" if n else f"{'-':>14}")
        print(f"{c:<30} " + " ".join(f"{x:>14}" for x in cells))
    print(f"{'total ungrounded':<30} " + " ".join(f"{sum(totals[s].values()):>14}" for s in stages))

    print("\nhalluc = ungrounded / all values. Column codes: " +
          ", ".join(f"{SHORT[c]}={c}" for c in CATEGORIES) + ".")
    print("borrowed = grounded-but-wrong values that belong to another drug in the same note, out of all")
    print("grounded-but-wrong attribute values. Schema examples found:", len(vocab))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["run_id", "id", "field", "drug", "value", "category"])
        w.writeheader()
        w.writerows(rows)
    print(f"\nWrote {len(rows)} ungrounded values to {OUT} (gitignored) for hand-checking.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
