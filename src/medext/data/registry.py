# ==================================================================================================
# Project: Small Local LMs for Clinical Medication Extraction (NLP final project)
# Group:   Celine Isaacs, Swaroop Nayak, Akash Deep Singh, Sebastian Thomas
#
# What it does: The single map from a dataset name and split to its examples, shared by the runners
#               and the results tables.
# Output: None (library code, imported by other modules).
# Pipeline stage: 1. Load data.
# ==================================================================================================
"""One place that maps a dataset name + split to its examples (SPEC.md §2).

Used by the experiment runners (`scripts/run_experiment.py`, `scripts/run_rules.py`) and by the results tables
(`medext.eval.results`), so a run and its scoring always see exactly the same examples. Dev requests go through
`medext.data.dev.dev_pool` (quarantine excluded, SPEC §2.4).

This module can return **test** examples. Code under `prompts/`, `pipeline/` and `backends/` must not import it;
tests/data/test_dev.py enforces that. When a new loader is merged (MTSamples, perturbation, ...), add it here.
"""

from __future__ import annotations

from medext.schema import Example

CASI_SOURCES = ("casi_status", "casi_attr")


class LoaderUnavailable(LookupError):
    """No loader for this dataset exists in this checkout yet."""


def load_examples(source: str, split: str) -> list[Example]:
    """Examples of one dataset and split, in the loader's order."""
    if split not in ("dev", "test"):
        raise ValueError(f"split must be 'dev' or 'test', got {split!r}")
    if source in CASI_SOURCES:
        task = source.removeprefix("casi_")
        if split == "dev":
            from medext.data.dev import dev_pool

            return dev_pool(task)  # dev only, quarantine excluded
        from medext.data.casi import load_casi

        return load_casi(task, "test")
    if source == "mtsamples":
        from medext.data.mtsamples import load_mtsamples

        if split == "dev":
            raise LoaderUnavailable("mtsamples has no dev split (test only, SPEC §2.1)")
        return load_mtsamples("test")
    raise LoaderUnavailable(f"no loader for dataset {source!r} in this checkout yet")
