# ==================================================================================================
# Project: Small Local LMs for Clinical Medication Extraction (NLP final project)
# Group:   Celine Isaacs, Swaroop Nayak, Akash Deep Singh, Sebastian Thomas
#
# What it does: Tests for the CASI loader (split, quarantine, label mapping).
# Output: Pass/fail test results only; writes nothing outside pytest's temporary folders.
# Pipeline stage: Tests (pytest).
# ==================================================================================================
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


def test_attr_same_drug_in_two_groups_is_merged():
    # CASI attr test 29 pattern: one drug labeled as two medications with different attributes.
    row = {"index": 5, "snippet": "", "annotations": json.dumps([
        [0, 9, "Medication0", "Herceptin"], [10, 16, "Frequency0", "weekly"],
        [17, 29, "Duration0", "for 12 weeks"], [40, 49, "Medication1", "herceptin"],
        [50, 70, "Duration1", "for a total of 1 year"], [80, 87, "Medication2", "Taxol"]])}
    meds = parse_attr_row(row)
    assert [m["names"] for m in meds] == [["Herceptin", "herceptin"], ["Taxol"]]
    assert meds[0]["frequency"] == ["weekly"]
    assert meds[0]["duration"] == ["for 12 weeks", "for a total of 1 year"]
    assert [s["start"] for s in meds[0]["spans"]] == [0, 10, 17, 40, 50]


def test_attr_merge_is_transitive_through_aliases():
    # Zofran pattern: {Ondansetron, Zofran} and {Zofran} -> one medication; a third group joins via an alias.
    row = {"index": 6, "snippet": "", "annotations": json.dumps([
        [0, 11, "Medication0", "Ondansetron"], [12, 16, "Route0", "p.o."],
        [20, 26, "Medication1", "Zofran"], [27, 29, "Route1", "IV"],
        [30, 36, "Medication0", "Zofran"], [40, 51, "Medication2", "ondansetron"]])}
    meds = parse_attr_row(row)
    assert len(meds) == 1
    assert meds[0]["names"] == ["Ondansetron", "Zofran", "ondansetron"]
    assert meds[0]["route"] == ["p.o.", "IV"]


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
