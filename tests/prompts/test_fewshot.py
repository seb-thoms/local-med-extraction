# ==================================================================================================
# Project: Small Local LMs for Clinical Medication Extraction (NLP final project)
# Group:   Celine Isaacs, Swaroop Nayak, Akash Deep Singh, Sebastian Thomas
#
# What it does: Tests for few-shot example loading (dev only).
# Output: Pass/fail test results only; writes nothing outside pytest's temporary folders.
# Pipeline stage: Tests (pytest).
# ==================================================================================================
"""Tests for medext.prompts.fewshot (SPEC.md §5, §13): dev-only examples, completed gold, no committed note text."""

import json
from pathlib import Path

import pytest

from medext.prompts.fewshot import (
    FEWSHOT_FILE,
    FewShotError,
    FewShotUnavailable,
    load_fewshot,
    skeleton,
)
from medext.schema import Example


def _status_example(i, text):
    return Example.model_validate({
        "id": f"casi_status_{i:04d}", "source": "casi_status", "split": "dev", "text": text,
        "gold_fields": ["drug", "status"],
        "gold": {"medications": [{"names": ["Zofran"], "status": "active"}, {"names": ["Penicillin"], "status": "neither"}]},
    })


def _attr_example(i, text):
    return Example.model_validate({
        "id": f"casi_attr_{i:04d}", "source": "casi_attr", "split": "dev", "text": text,
        "gold_fields": ["drug", "dose", "route", "frequency"],
        "gold": {"medications": [{"names": ["Tylenol", "Tylenol PM"], "dose": ["500 mg"], "route": ["po"], "frequency": ["q6h"]}]},
    })


POOL = [_status_example(0, "Zofran started. Penicillin allergy."), _status_example(1, "Note B."),
        _status_example(2, "Note C."), _attr_example(1, "Tylenol 500 mg po q6h."), _attr_example(2, "Note E.")]

MED = {"drug": "Zofran", "dose": ["4 mg"], "route": ["IV"], "frequency": ["q8h"], "status": "active"}


def _write(tmp_path, ids, **overrides):
    data = {"format": 1, "examples": [{"id": i, "medications": [MED]} for i in ids], **overrides}
    path = tmp_path / "fewshot_gold.json"
    path.write_text(json.dumps(data))
    return path


IDS3 = ["casi_status_0000", "casi_attr_0001", "casi_status_0002"]


def test_missing_file_means_unavailable_not_a_crash(tmp_path):
    with pytest.raises(FewShotUnavailable, match="SPEC §13"):
        load_fewshot(path=tmp_path / "nope.json", pool=POOL)


def test_loads_examples_in_file_order_with_note_text_from_the_pool(tmp_path):
    shots = load_fewshot(path=_write(tmp_path, IDS3), pool=POOL)
    assert [s.example_id for s in shots] == IDS3
    assert shots[0].note == "Zofran started. Penicillin allergy."  # from the pool, not the file
    assert shots[1].output.medications[0].status == "active"


def test_n_shots_takes_the_first_n(tmp_path):
    path = _write(tmp_path, IDS3 + ["casi_status_0001"])
    assert [s.example_id for s in load_fewshot(3, path=path, pool=POOL)] == IDS3
    assert len(load_fewshot(4, path=path, pool=POOL)) == 4
    with pytest.raises(FewShotError, match="has 4 examples"):
        load_fewshot(5, path=path, pool=POOL)


@pytest.mark.parametrize("n", [0, 2, 6])
def test_n_shots_outside_three_to_five_rejected(tmp_path, n):
    with pytest.raises(FewShotError, match="between 3 and 5"):
        load_fewshot(n, path=_write(tmp_path, IDS3), pool=POOL)


def test_too_few_or_too_many_examples_in_file_rejected(tmp_path):
    with pytest.raises(FewShotError):
        load_fewshot(path=_write(tmp_path, IDS3[:2]), pool=POOL)


def test_ids_outside_the_dev_pool_rejected(tmp_path):
    # The pool handed to the loader is dev_pool(): a test id or the quarantined id is simply not in it.
    for bad in ("casi_status_0072", "casi_attr_0004", "casi_attr_0050"):
        with pytest.raises(FewShotError, match="not in the CASI dev pool"):
            load_fewshot(path=_write(tmp_path, IDS3[:2] + [bad]), pool=POOL)


def test_duplicate_ids_rejected(tmp_path):
    with pytest.raises(FewShotError, match="duplicate"):
        load_fewshot(path=_write(tmp_path, [IDS3[0], IDS3[1], IDS3[0]]), pool=POOL)


@pytest.mark.parametrize("bad_med", [
    {**MED, "status": None},           # status missing (attr snippets have none)
    {**MED, "dose": None},             # dose missing (status snippets have none)
    {k: v for k, v in MED.items() if k != "route"},
    {**MED, "extra": 1},
])
def test_incomplete_gold_rejected(tmp_path, bad_med):
    data = {"format": 1, "examples": [{"id": i, "medications": [MED]} for i in IDS3]}
    data["examples"][1]["medications"] = [bad_med]
    path = tmp_path / "f.json"
    path.write_text(json.dumps(data))
    with pytest.raises(FewShotError, match="all five fields"):
        load_fewshot(path=path, pool=POOL)


def test_note_text_in_the_file_is_rejected(tmp_path):
    data = {"format": 1, "examples": [{"id": i, "medications": [MED], "note": "text"} for i in IDS3]}
    path = tmp_path / "f.json"
    path.write_text(json.dumps(data))
    with pytest.raises(FewShotError, match="must not be committed"):
        load_fewshot(path=path, pool=POOL)


def test_malformed_files_rejected(tmp_path):
    path = tmp_path / "f.json"
    path.write_text("{not json")
    with pytest.raises(FewShotError, match="not valid JSON"):
        load_fewshot(path=path, pool=POOL)
    path.write_text(json.dumps({"format": 2, "examples": []}))
    with pytest.raises(FewShotError):
        load_fewshot(path=path, pool=POOL)


# --- skeleton for the human who completes the gold --------------------------------------------------

def test_skeleton_marks_missing_fields_with_null_and_cannot_be_loaded_as_is(tmp_path):
    sk = skeleton(POOL)
    status_ex, attr_ex = sk["examples"][0], sk["examples"][3]
    assert status_ex["medications"][0] == {"drug": "Zofran", "dose": None, "route": None, "frequency": None, "status": "active"}
    assert attr_ex["medications"][0] == {"drug": "Tylenol", "dose": ["500 mg"], "route": ["po"], "frequency": ["q6h"], "status": None}
    assert attr_ex["note"] == "Tylenol 500 mg po q6h."  # for the human; never committed
    path = tmp_path / "skeleton.json"
    path.write_text(json.dumps(sk))
    with pytest.raises(FewShotError):  # note text + nulls: cannot slip through
        load_fewshot(path=path, pool=POOL)


def test_a_completed_skeleton_loads(tmp_path):
    sk = skeleton(POOL[:3])
    for ex in sk["examples"]:
        del ex["note"], ex["source"]
        for med in ex["medications"]:
            med.update(dose=med["dose"] or [], route=med["route"] or [], frequency=med["frequency"] or [])
    del sk["_comment"]
    path = tmp_path / "completed.json"
    path.write_text(json.dumps(sk))
    assert len(load_fewshot(path=path, pool=POOL)) == 3


# --- the committed file (once it exists) ------------------------------------------------------------

def test_committed_fewshot_file_contains_no_note_text():
    if not FEWSHOT_FILE.exists():
        pytest.skip("fewshot_gold.json not provided yet (SPEC §13)")
    raw = json.loads(Path(FEWSHOT_FILE).read_text())
    for item in raw["examples"]:
        assert set(item) == {"id", "medications"}
