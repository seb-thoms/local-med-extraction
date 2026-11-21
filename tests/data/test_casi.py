import json

import pytest

from medext.data import casi
from medext.data.casi import parse_attr_row, parse_status_row

HAVE_DATA = (casi.raw_dir() / "medication_attr_dev.csv").exists()
needs_data = pytest.mark.skipif(not HAVE_DATA, reason="CASI files not downloaded")


def test_attr_groups_by_suffix_and_keeps_aliases():
    text = "x" * 300
    row = {"index": 0, "snippet": text, "annotations": json.dumps([
        [124, 134, "Medication0", "Tylenol PM"], [250, 255, "Dosage0", "25 gm"],
        [259, 266, "Medication0", "Tylenol"], [271, 278, "Dosage1", "1250 mg"],
        [282, 290, "Medication1", "Benadryl"], [10, 15, "Reason1", "sleep"]])}
    meds = parse_attr_row(row)
    assert [m["names"] for m in meds] == [["Tylenol PM", "Tylenol"], ["Benadryl"]]
    assert meds[0]["dose"] == ["25 gm"] and meds[0]["status"] is None
    assert meds[1]["reason"] == ["sleep"] and meds[1]["route"] == []
    assert {"start": 10, "end": 15, "field": "reason", "text": "sleep"} in meds[1]["spans"]


def test_attr_multi_value_fields_stay_lists_in_text_order():
    row = {"index": 1, "snippet": "", "annotations": json.dumps([
        [0, 8, "Medication0", "Depakote"], [30, 36, "Dosage0", "500 mg"],
        [20, 26, "Dosage0", "250 mg"]])}
    assert parse_attr_row(row)[0]["dose"] == ["250 mg", "500 mg"]


def test_attr_unknown_label_fails_loudly():
    row = {"index": 2, "snippet": "", "annotations": json.dumps([[0, 3, "Form0", "tab"]])}
    with pytest.raises(ValueError, match="unknown span label"):
        parse_attr_row(row)


def test_status_collapses_normalized_duplicates():
    row = {"index": 3, "active_medications": json.dumps(["Vancomycin", "vancomycin", "6 MP"]),
           "discontinued_medications": json.dumps(["dapsone"]),
           "neither_medications": json.dumps([])}
    meds = parse_status_row(row)
    assert meds == [{"names": ["Vancomycin", "vancomycin"], "status": "active"},
                    {"names": ["6 MP"], "status": "active"},
                    {"names": ["dapsone"], "status": "discontinued"}]


def test_status_conflict_raises():
    row = {"index": 4, "active_medications": json.dumps(["Lasix"]),
           "discontinued_medications": json.dumps(["lasix"]),
           "neither_medications": json.dumps([])}
    with pytest.raises(ValueError, match="needs a team decision"):
        parse_status_row(row)


@needs_data
@pytest.mark.parametrize("task", casi.TASKS)
def test_released_split_and_ids(task):
    dev, test = casi.load_casi(task, "dev"), casi.load_casi(task, "test")
    assert len(dev) == 5 and len(test) == 100
    assert [e.id for e in dev] == [f"casi_{task}_{i:04d}" for i in range(5)]
    assert [e.id for e in test] == [f"casi_{task}_{i:04d}" for i in range(5, 105)]
    assert all(e.gold_fields == casi.GOLD_FIELDS[task] for e in dev + test)


@needs_data
def test_quarantined_example_is_still_loaded():
    assert "casi_attr_0004" in {e.id for e in casi.load_casi("attr", "dev")}


@needs_data
def test_span_offsets_match_text():
    examples = casi.load_casi("attr", "dev") + casi.load_casi("attr", "test")
    assert casi.span_offset_mismatches(examples) == []


@needs_data
def test_loading_is_deterministic():
    assert casi.load_casi("attr", "test") == casi.load_casi("attr", "test")
