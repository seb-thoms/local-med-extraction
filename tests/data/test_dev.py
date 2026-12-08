# ==================================================================================================
# Project: Small Local LMs for Clinical Medication Extraction (NLP final project)
# Group:   Celine Isaacs, Swaroop Nayak, Akash Deep Singh, Sebastian Thomas
#
# What it does: Tests for dev-only data access and the quarantine.
# Output: Pass/fail test results only; writes nothing outside pytest's temporary folders.
# Pipeline stage: Tests (pytest).
# ==================================================================================================
from pathlib import Path

import pytest

from medext.data import casi
from medext.data.dev import QUARANTINE, dev_pool, dev_test_leaks

HAVE_DATA = (casi.raw_dir() / "medication_attr_dev.csv").exists()
needs_data = pytest.mark.skipif(not HAVE_DATA, reason="CASI files not downloaded")
SRC = Path(__file__).resolve().parents[2] / "src" / "medext"


def all_test_examples():
    return [e for t in casi.TASKS for e in casi.load_casi(t, "test")]


@needs_data
def test_dev_pool_is_dev_only_and_excludes_quarantine():
    pool = dev_pool()
    assert len(pool) == 9                     # 5 status + 4 attr (SPEC 2.4)
    assert all(e.split == "dev" for e in pool)
    assert not QUARANTINE & {e.id for e in pool}


@needs_data
def test_no_dev_example_in_use_shares_text_with_any_test_example():
    assert dev_test_leaks(dev_pool(), all_test_examples()) == []


@needs_data
def test_quarantine_is_exactly_the_known_leak():
    all_dev = [e for t in casi.TASKS for e in casi.load_casi(t, "dev")]
    assert dev_test_leaks(all_dev, all_test_examples()) == [("casi_attr_0004", "casi_status_0072")]


def test_development_code_does_not_import_test_loaders():
    """Prompt, few-shot, pipeline, and backend code (incl. backends/rules.py) may only reach data
    through medext.data.dev. Folder names follow CLAUDE.md "Repo layout"."""
    forbidden = ("medext.data.casi", "load_casi", "medext.data.registry", "load_examples")
    for folder in ("prompts", "pipeline", "backends"):
        for path in (SRC / folder).rglob("*.py") if (SRC / folder).exists() else []:
            source = path.read_text()
            hits = [name for name in forbidden if name in source]
            assert not hits, f"{path} uses test-capable loaders {hits}; use medext.data.dev.dev_pool()"
