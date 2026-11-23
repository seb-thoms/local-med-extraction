"""Run E3, the rule-based baseline (SPEC.md §11), through the pipeline runner: runs/<run_id>/ like every other system.

    python scripts/run_rules.py                          # CASI test, both tasks (needs the freeze tag, see below)
    python scripts/run_rules.py --split dev --limit 3    # quick check on the dev pool (no freeze needed)

The rules and the drug lexicon are frozen before any test scoring (SPEC §7, D21, hard rule 4): on the test split this
script refuses to run unless HEAD carries the git tag `rules-v1-frozen` and the working tree is clean. Needs the
generated lexicon (`python scripts/build_rules_lexicon.py`). Datasets without a loader yet are skipped with a message.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from medext.backends.base import ExtractConfig
from medext.backends.rules import RULES_VERSION, LexiconNotFound, RulesExtractor
from medext.pipeline.run import DEFAULT_RUNS_DIR, REPO_ROOT, RunMismatch, RunSettings, run_dataset
from medext.schema import Example

FREEZE_TAG = f"{RULES_VERSION}-frozen"
DATASETS = ("casi_status", "casi_attr", "mtsamples", "perturbation")


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout.strip()


def check_frozen() -> None:
    try:
        tagged = _git("rev-list", "-n", "1", FREEZE_TAG)
    except subprocess.CalledProcessError:
        raise SystemExit(f"refusing to run on test: git tag {FREEZE_TAG!r} does not exist (freeze the rules first)")
    if tagged != _git("rev-parse", "HEAD"):
        raise SystemExit(f"refusing to run on test: HEAD is not the commit tagged {FREEZE_TAG!r}")
    if _git("status", "--porcelain"):
        raise SystemExit("refusing to run on test: working tree is not clean")


def load_examples(source: str, split: str) -> list[Example]:
    if source in ("casi_status", "casi_attr"):
        task = source.removeprefix("casi_")
        if split == "dev":
            from medext.data.dev import dev_pool

            return dev_pool(task)  # dev only, quarantine excluded
        from medext.data.casi import load_casi

        return load_casi(task, "test")
    raise LookupError(f"no loader for dataset {source!r} in this checkout yet")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--datasets", nargs="+", default=["casi_status", "casi_attr"], choices=DATASETS)
    ap.add_argument("--split", choices=["dev", "test"], default="test")
    ap.add_argument("--limit", type=int, help="first N examples only (saved under a separate run id)")
    ap.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    ap.add_argument("--force", action="store_true", help="discard existing results of these runs and start over")
    args = ap.parse_args(argv)

    if args.split == "test":
        check_frozen()
    extractor = RulesExtractor()
    try:
        extractor.describe()
    except LexiconNotFound as e:
        print(f"{e}", file=sys.stderr)
        return 2

    suffix = f"__limit{args.limit}" if args.limit else ""
    failed = 0
    for source in args.datasets:
        run_id = f"E3__rules__na__na__{source}__{args.split}{suffix}"
        try:
            examples = load_examples(source, args.split)
        except LookupError as e:
            print(f"[{run_id}] SKIPPED: {e}")
            continue
        if args.limit:
            examples = examples[: args.limit]
        settings = RunSettings(run_id=run_id, experiment="E3", config=ExtractConfig())
        try:
            run_dataset(examples, extractor, settings, runs_dir=args.runs_dir, force=args.force)
        except RunMismatch as e:
            print(f"[{run_id}] FAILED: {e}", file=sys.stderr)
            failed += 1
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
