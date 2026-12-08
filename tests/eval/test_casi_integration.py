# ==================================================================================================
# Project: Small Local LMs for Clinical Medication Extraction (NLP final project)
# Group:   Celine Isaacs, Swaroop Nayak, Akash Deep Singh, Sebastian Thomas
#
# What it does: Tests for loader -> scorer on the real public CASI files (skipped if not
#               downloaded).
# Output: Pass/fail test results only; writes nothing outside pytest's temporary folders.
# Pipeline stage: Tests (pytest).
# ==================================================================================================
"""Loader -> scorer integration on real CASI files (public). Skipped if the files aren't downloaded.

A system that outputs exactly the gold labels must score 1.0 on every field in both modes; anything less
means the loader and scorer disagree (e.g. two gold medications with the same name in one snippet, D17).
"""

import pytest

from medext.data import casi
from medext.eval.normalize import normalize_drug
from medext.eval.scorer import score_dataset
from medext.schema import Example, ExtractionOutput, Medication

HAVE_DATA = (casi.raw_dir() / "medication_attr_dev.csv").exists()
pytestmark = pytest.mark.skipif(not HAVE_DATA, reason="CASI files not downloaded")


def gold_as_prediction(ex: Example) -> ExtractionOutput:
    return ExtractionOutput(medications=[
        Medication(drug=g.names[0], dose=list(g.dose), route=list(g.route), frequency=list(g.frequency),
                   status=g.status or "active")
        for g in ex.gold.medications
    ])


@pytest.mark.parametrize("task", casi.TASKS)
@pytest.mark.parametrize("split", casi.SPLITS)
@pytest.mark.parametrize("mode", ["exact", "relaxed"])
def test_gold_as_prediction_scores_perfectly(task, split, mode):
    exs = casi.load_casi(task, split)
    ds = score_dataset(exs, {e.id: gold_as_prediction(e) for e in exs}, mode)
    for f, counts in ds.per_field.items():
        assert (counts.fp, counts.fn) == (0, 0), f"{task}/{split}/{mode} {f}: {counts}"


@pytest.mark.parametrize("task", casi.TASKS)
def test_no_two_gold_medications_share_a_name(task):
    for ex in casi.load_casi(task, "dev") + casi.load_casi(task, "test"):
        keys = [{normalize_drug(n) for n in g.names} for g in ex.gold.medications]
        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                assert not keys[i] & keys[j], f"{ex.id}: gold medications {i} and {j} share a name"
