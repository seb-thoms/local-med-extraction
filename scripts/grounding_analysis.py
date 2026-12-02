"""E7 grounding breakdown for every run in runs/ (see medext.eval.grounding_analysis).

    python scripts/grounding_analysis.py                  # all runs in runs/
    python scripts/grounding_analysis.py runs/E1__...     # chosen runs

Prints an aggregate table (safe to paste into the paper) and writes one row per ungrounded value to
data/processed/grounding/ungrounded_values.csv (gitignored) for hand-checking a sample.
"""

import csv
import sys
from pathlib import Path

from medext.data.registry import load_examples
from medext.eval.grounding_analysis import CATEGORIES, analyze_run

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "processed" / "grounding" / "ungrounded_values.csv"


def main(argv: list[str]) -> int:
    runs_root = ROOT / "runs"
    found = sorted(p for p in runs_root.iterdir() if (p / "predictions.jsonl").exists()) \
        if runs_root.is_dir() else []
    run_dirs = [Path(a) for a in argv] or found
    if not run_dirs:
        print("No runs found: put run folders in runs/ (each with predictions.jsonl)")
        return 1
    results, rows = [], []
    for d in run_dirs:
        try:
            r = analyze_run(d, load_examples)
        except Exception as err:            # one bad run should not stop the rest
            print(f"skipped {d.name}: {type(err).__name__}: {err}")
            continue
        results.append(r)
        rows += r.rows
    head = f"{'run':<58} {'values':>7} {'halluc':>7} " + " ".join(f"{c:>11}" for c in CATEGORIES) \
        + f" {'borrowed':>9}"
    print(head)
    for r in results:
        cats = " ".join(f"{r.by_category[c]:>11}" for c in CATEGORIES)
        print(f"{r.run_id[:58]:<58} {r.n_values:>7} {r.hallucination_rate:>7.1%} {cats} "
              f"{r.borrowed:>4}/{r.wrong_grounded:<4}")
    print("\nhalluc = ungrounded / all values (the pipeline's hallucination rate).")
    print("Category columns count ungrounded values; borrowed = grounded-but-wrong values that belong to")
    print("another drug in the same note, out of all grounded-but-wrong attribute values.")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["run_id", "id", "field", "drug", "value", "category"])
        w.writeheader()
        w.writerows(rows)
    print(f"\nWrote {len(rows)} ungrounded values to {OUT} (gitignored) for hand-checking.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
