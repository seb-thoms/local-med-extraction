# ==================================================================================================
# Project: Small Local LMs for Clinical Medication Extraction (NLP final project)
# Group:   Celine Isaacs, Swaroop Nayak, Akash Deep Singh, Sebastian Thomas
#
# What it does: Tests for the dataset registry (name + split -> examples).
# Output: Pass/fail test results only; writes nothing outside pytest's temporary folders.
# Pipeline stage: Tests (pytest).
# ==================================================================================================
import pytest

from medext.data import casi
from medext.data.dev import QUARANTINE
from medext.data.registry import LoaderUnavailable, load_examples

HAVE_DATA = (casi.raw_dir() / "medication_attr_dev.csv").exists()
needs_data = pytest.mark.skipif(not HAVE_DATA, reason="CASI files not downloaded")


def test_unknown_dataset_is_unavailable_and_a_lookup_error():
    with pytest.raises(LoaderUnavailable):
        load_examples("perturbation", "test")
    with pytest.raises(LookupError):  # scripts/run_rules.py catches LookupError
        load_examples("perturbation", "test")


def test_mtsamples_is_registered():
    exs = load_examples("mtsamples", "test")
    assert {e.source for e in exs} == {"mtsamples"} and {e.split for e in exs} == {"test"}


def test_bad_split():
    with pytest.raises(ValueError):
        load_examples("casi_attr", "train")


@needs_data
@pytest.mark.parametrize("source", ["casi_status", "casi_attr"])
def test_casi_splits(source):
    test = load_examples(source, "test")
    dev = load_examples(source, "dev")
    assert len(test) == 100 and {e.split for e in test} == {"test"} and {e.source for e in test} == {source}
    assert {e.split for e in dev} == {"dev"} and not QUARANTINE & {e.id for e in dev}
