# ==================================================================================================
# Project: Small Local LMs for Clinical Medication Extraction (NLP final project)
# Group:   Celine Isaacs, Swaroop Nayak, Akash Deep Singh, Sebastian Thomas
#
# What it does: Gives access to the CASI dev examples only (quarantined snippet excluded), for
#               prompt and rule development.
# Output: None (library code, imported by other modules).
# Pipeline stage: 1. Load data (dev split only).
# ==================================================================================================
"""Development data access: CASI dev examples only, quarantine applied (SPEC.md §2.4).

Code in prompts/, pipeline/, and backends/ (including the rule baseline) must import from this
module, never from medext.data.casi directly. tests/data/test_dev.py enforces this.
"""
import re

from medext.data.casi import TASKS, load_casi
from medext.schema import Example

# casi_attr_0004 (attr dev) has the same text as casi_status_0072 (status test).
QUARANTINE = frozenset({"casi_attr_0004"})


def dev_pool(task: str | None = None) -> list[Example]:
    """CASI dev examples usable for development: 5 status + 4 attr.
    Never returns test examples or quarantined ones."""
    tasks = TASKS if task is None else (task,)
    pool = [ex for t in tasks for ex in load_casi(t, "dev") if ex.id not in QUARANTINE]
    assert all(ex.split == "dev" for ex in pool)
    return pool


def text_key(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def dev_test_leaks(dev: list[Example], test: list[Example]) -> list[tuple[str, str]]:
    """(dev id, test id) pairs whose texts are identical after whitespace/case cleanup."""
    test_by_text: dict[str, list[str]] = {}
    for ex in test:
        test_by_text.setdefault(text_key(ex.text), []).append(ex.id)
    return [(d.id, t) for d in dev for t in test_by_text.get(text_key(d.text), [])]
