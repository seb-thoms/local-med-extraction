# ==================================================================================================
# Project: Small Local LMs for Clinical Medication Extraction (NLP final project)
# Group:   Celine Isaacs, Swaroop Nayak, Akash Deep Singh, Sebastian Thomas
#
# What it does: Runs an experiment config: every model x prompting x stage x dataset combination it
#               lists.
# Output: One folder per run in runs/<run_id>/ (metadata.json, predictions.jsonl).
# Pipeline stage: Entry point for steps 1-6 (load, chunk, extract, parse, merge, ground, save) for
#                 the LLM systems.
# ==================================================================================================
"""Run an experiment config (SPEC.md §11): every run in its grid, saved under runs/<run_id>/.

    python scripts/run_experiment.py configs/e1_zero_shot.toml
    python scripts/run_experiment.py configs/e1_zero_shot.toml --dry-run              # list the runs, do nothing
    python scripts/run_experiment.py configs/e1_zero_shot.toml --only llama3.2-3b two_stage   # run ids containing ALL of these
    python scripts/run_experiment.py configs/e1_zero_shot.toml --split dev --limit 3  # quick check on dev data
    python scripts/run_experiment.py configs/e5_claude.toml --models claude-opus-4-6 --limit 3  # Claude, 3 notes

Safe to interrupt (Ctrl-C) and to re-run: finished examples are kept and skipped, finished runs are not repeated.
One failing run (model not pulled, server down) does not stop the others; the exit code is 1 if any run failed.
Runs that cannot start yet are SKIPPED with a reason (dataset loader not available, few-shot gold file missing).

Dataset loading lives in medext.data.registry, not in src/medext/pipeline: nothing the prompts or pipeline import can
reach test data.
Dev runs use the dev pool, which excludes the quarantined casi_attr_0004 (SPEC §2.4).
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

from medext.backends.base import BackendError
from medext.backends.cloud import DatasetNotAllowed
from medext.backends.local import HostNotAllowed
from medext.data.registry import LoaderUnavailable, load_examples  # shared with run_rules.py and the results tables
from medext.pipeline.config import ConfigError, load_config
from medext.pipeline.factory import build_extractor, settings_for
from medext.pipeline.run import DEFAULT_RUNS_DIR, RunMismatch, run_dataset
from medext.prompts.fewshot import FewShotError, FewShotUnavailable, load_fewshot


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path)
    parser.add_argument("--only", nargs="+", default=[], metavar="TEXT", help="only runs whose id contains all of TEXT")
    parser.add_argument("--models", nargs="+", metavar="MODEL", help="use these models instead of the config's list")
    parser.add_argument("--split", choices=["dev", "test"], help="override the config's split")
    parser.add_argument("--limit", type=int, help="first N examples only (saved under a separate run id)")
    parser.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    parser.add_argument("--dry-run", action="store_true", help="list the runs and exit")
    parser.add_argument("--force", action="store_true", help="discard existing results of these runs and start over")
    args = parser.parse_args(argv)

    try:
        specs = load_config(args.config).expand(args.models)
    except ConfigError as e:
        print(f"config error: {e}", file=sys.stderr)
        return 2
    if args.split:
        specs = [replace(s, split=args.split) for s in specs]
    specs = [s for s in specs if all(text in s.run_id for text in args.only)]
    if not specs:
        print("no runs match", file=sys.stderr)
        return 2

    suffix = f"__limit{args.limit}" if args.limit else ""
    if args.dry_run:
        for s in specs:
            print(s.run_id + suffix)
        print(f"{len(specs)} run(s)")
        return 0

    shots_cache: dict[int, object] = {}
    done, skipped, failed = [], [], []
    try:
        for spec in specs:
            run_id = spec.run_id + suffix
            try:
                examples = load_examples(spec.source, spec.split)
                if args.limit:
                    examples = examples[: args.limit]
                shots = None
                if spec.prompting == "few_shot":
                    if spec.n_shots not in shots_cache:
                        shots_cache[spec.n_shots] = load_fewshot(spec.n_shots)
                    shots = shots_cache[spec.n_shots]
                extractor = build_extractor(spec, shots=shots, cache_dir=args.runs_dir / "_cache")
                run_dataset(examples, extractor, settings_for(spec, run_id), runs_dir=args.runs_dir, force=args.force)
                done.append(run_id)
            except (LoaderUnavailable, FewShotUnavailable) as e:
                print(f"[{run_id}] SKIPPED: {e}")
                skipped.append(run_id)
            except (BackendError, HostNotAllowed, DatasetNotAllowed, RunMismatch, FewShotError, FileNotFoundError) as e:
                print(f"[{run_id}] FAILED: {type(e).__name__}: {e}", file=sys.stderr)
                failed.append(run_id)
    except KeyboardInterrupt:
        print("\ninterrupted: finished examples are saved; run the same command again to resume", file=sys.stderr)
        return 130

    print(f"\n{len(done)} run(s) complete, {len(skipped)} skipped, {len(failed)} failed")
    for run_id in failed:
        print(f"  failed: {run_id}", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
