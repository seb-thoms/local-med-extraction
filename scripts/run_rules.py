"""Run E3, the rule-based baseline (SPEC.md §11), through the pipeline runner: runs/<run_id>/ like every other system.

    python scripts/run_rules.py                          # CASI test, both tasks (needs the freeze tag, see below)
    python scripts/run_rules.py --split dev --limit 3    # quick check on the dev pool (no freeze needed)

The rules are frozen before any test scoring (SPEC §7, D21, D29, hard rule 4): on the test split this script refuses
to run unless the rule files (FROZEN_FILES) are identical to the commit tagged `rules-v1-frozen` and the working tree
is clean. HEAD may be newer than the tag, so datasets added later (MTSamples) can be run with the same rules.
Needs the generated lexicon (`python scripts/build_rules_lexicon.py`). If its sha256 differs from the frozen one, the
run goes ahead with a warning; the hash is recorded in every run's metadata (`prompt_hash`) either way.
Datasets without a loader yet are skipped with a message.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from medext.backends.base import ExtractConfig
from medext.backends.lexicon import file_sha256
from medext.backends.rules import RULES_VERSION, LexiconNotFound, RulesExtractor, lexicon_path
from medext.data.registry import load_examples  # raises LoaderUnavailable (a LookupError) for missing loaders
from medext.pipeline.run import DEFAULT_RUNS_DIR, REPO_ROOT, RunMismatch, RunSettings, run_dataset

FREEZE_TAG = f"{RULES_VERSION}-frozen"
DATASETS = ("casi_status", "casi_attr", "mtsamples", "perturbation")
# Files that define the rule system; on test they must match the freeze tag byte for byte (D29).
# normalize.py is included because the rules use normalize_drug to merge mentions of one drug.
FROZEN_FILES = ("src/medext/backends/rules.py", "src/medext/backends/lexicon.py", "src/medext/eval/normalize.py")
# sha256 of the lexicon used for the frozen rules (data/DATA.md). A mismatch is a warning only (D29).
FROZEN_LEXICON_SHA256 = "00185fed27628d95d19aa2c73d2e448cd2fe407bc6287a77d81e0b40791c65ee"


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout.strip()


def check_frozen() -> None:
    """Refuse a test run unless the rule files equal the tagged freeze and nothing is uncommitted (D29)."""
    try:
        _git("rev-parse", "--verify", "--quiet", f"{FREEZE_TAG}^{{commit}}")
    except subprocess.CalledProcessError:
        raise SystemExit(f"refusing to run on test: git tag {FREEZE_TAG!r} does not exist (freeze the rules first)")
    if _git("status", "--porcelain"):
        raise SystemExit("refusing to run on test: working tree is not clean")
    changed = _git("diff", "--name-only", FREEZE_TAG, "--", *FROZEN_FILES)
    if changed:
        files = ", ".join(changed.splitlines())
        raise SystemExit(f"refusing to run on test: rule files differ from the commit tagged {FREEZE_TAG!r}: {files}")


def lexicon_warning(path: Path) -> str | None:
    """A warning if the lexicon is not the frozen one; the run still goes ahead (D29)."""
    actual = file_sha256(path)
    if actual == FROZEN_LEXICON_SHA256:
        return None
    return (
        f"WARNING: lexicon {path.name} has sha256 {actual}, not the frozen {FROZEN_LEXICON_SHA256}. "
        "Running anyway; these E3 results may not be comparable with E3 runs made with the frozen lexicon "
        "(compare prompt_hash in the run metadata)."
    )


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
    warning = lexicon_warning(lexicon_path())
    if warning:
        print(warning, file=sys.stderr)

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
