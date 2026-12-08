# ==================================================================================================
# Project: Small Local LMs for Clinical Medication Extraction (NLP final project)
# Group:   Celine Isaacs, Swaroop Nayak, Akash Deep Singh, Sebastian Thomas
#
# What it does: Scores every finished run and builds the results tables, with confidence intervals
#               and paired comparisons.
# Output: tables.md, results.csv, results.json in --out (default runs/tables/).
# Pipeline stage: 7. Evaluate (final step: results tables).
# ==================================================================================================
"""Score saved runs and write results tables (SPEC.md §10.3): Markdown, CSV, JSON.

    python scripts/make_tables.py                                   # all complete test runs under runs/
    python scripts/make_tables.py --experiment E1 E3 --dataset casi_attr
    python scripts/make_tables.py --compare runs/<run_a> runs/<run_b>   # paired bootstrap, A - B
    python scripts/make_tables.py --out docs/results/2026-11-23       # final tables to commit (aggregates only)

Writes tables.md, results.csv and results.json to --out (default runs/tables/, gitignored) and prints the headline
tables. Runs that can't be scored are listed, never silently dropped. Prints aggregates only, never note text.
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

from medext.eval.results import collect_results, compare_runs
from medext.eval.stats import DEFAULT_SEED, MIN_RESAMPLES
from medext.eval.tables import VARIANTS, render_markdown, write_csv, write_json
from medext.pipeline.run import DEFAULT_RUNS_DIR, REPO_ROOT
from medext.pipeline.runinfo import git_state
from medext.schema import SCORED_FIELDS


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    ap.add_argument("--experiment", nargs="+", help="only these experiments (E1, E3, ...)")
    ap.add_argument("--dataset", nargs="+", help="only these datasets (casi_status, casi_attr, ...)")
    ap.add_argument("--split", default="test", choices=["test", "dev"], help="dev numbers are never reported")
    ap.add_argument("--out", type=Path, default=DEFAULT_RUNS_DIR / "tables")
    ap.add_argument("--n-resamples", type=int, default=MIN_RESAMPLES)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--compare", nargs=2, action="append", type=Path, metavar=("RUN_A", "RUN_B"), default=[],
                    help="paired bootstrap of F1(A) - F1(B), relaxed match, grounding off; repeatable")
    args = ap.parse_args(argv)

    results = collect_results(args.runs_dir, experiments=args.experiment, datasets=args.dataset, split=args.split,
                              n_resamples=args.n_resamples, seed=args.seed)
    git = git_state(REPO_ROOT)
    provenance = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "tables_git_commit": git["git_commit"],
        "tables_git_dirty": git["git_dirty"],
        "split": args.split,
        "experiments": " ".join(args.experiment) if args.experiment else "all",
        "datasets": " ".join(args.dataset) if args.dataset else "all",
        "n_runs": len({r.run_id for r in results.rows}),
    }

    markdown = render_markdown(results.rows, results.problems, provenance)
    if args.compare:
        lines = ["## Paired comparisons (relaxed match, grounding off; F1(A) − F1(B))", "",
                 "| A | B | target | diff | 95% CI | B ≥ A in | significant |", "|---|---|---|---|---|---|---|"]
        for run_a, run_b in args.compare:
            for target in ("micro", *SCORED_FIELDS):
                try:
                    p = compare_runs(run_a, run_b, target=target, n_resamples=args.n_resamples, seed=args.seed)
                except ValueError:
                    continue  # field not scored on this dataset
                lines.append(f"| `{run_a.name}` | `{run_b.name}` | {target} | {p.diff:+.3f} | "
                             f"[{p.low:+.3f}, {p.high:+.3f}] | {100 * p.frac_b_ge_a:.1f}% | {'yes' if p.significant else 'no'} |")
        markdown += "\n" + "\n".join(lines) + "\n"

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "tables.md").write_text(markdown, encoding="utf-8")
    write_csv(results.rows, args.out / "results.csv")
    write_json(results.rows, results.problems, args.out / "results.json", provenance)

    headline = VARIANTS[0][2]
    print(markdown.split("## " + VARIANTS[1][2])[0] if results.rows else markdown)
    print(f"{len(results.rows)} rows from {provenance['n_runs']} runs; {len(results.problems)} runs not included.")
    print(f"Wrote {args.out}/tables.md, results.csv, results.json ({headline} first).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
