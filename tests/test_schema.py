# ==================================================================================================
# Project: Small Local LMs for Clinical Medication Extraction (NLP final project)
# Group:   Celine Isaacs, Swaroop Nayak, Akash Deep Singh, Sebastian Thomas
#
# What it does: Tests for the schema models and the generated JSON Schema.
# Output: Pass/fail test results only; writes nothing outside pytest's temporary folders.
# Pipeline stage: Tests (pytest).
# ==================================================================================================
"""Tests for medext.schema (SPEC.md §3). Uses CASI-style public examples only."""

import json

import pytest
from pydantic import ValidationError

from medext.schema import (
    Example,
    ExtractionOutput,
    GoldMedication,
    Medication,
    extraction_json_schema,
)

VALID_MED = {
    "drug": "Depakote ER",
    "dose": ["250 mg", "500 mg"],
    "route": ["p.o."],
    "frequency": ["b.i.d."],
    "status": "active",
}


def _output(**overrides):
    return json.dumps({"medications": [{**VALID_MED, **overrides}]})


# --- System output ---------------------------------------------------------------------------

def test_valid_output_parses():
    out = ExtractionOutput.model_validate_json(_output())
    assert out.medications[0].dose == ["250 mg", "500 mg"]


def test_empty_medication_list_is_valid():
    assert ExtractionOutput.model_validate_json('{"medications": []}').medications == []


def test_values_are_not_modified():
    out = ExtractionOutput.model_validate_json(_output(drug="  Tylenol PM ", route=["P.O."]))
    assert out.medications[0].drug == "  Tylenol PM "
    assert out.medications[0].route == ["P.O."]


@pytest.mark.parametrize(
    "bad",
    [
        {"status": "stopped"},  # not one of the three values
        {"status": None},  # status is required in output
        {"dose": None},  # null instead of []
        {"dose": "500 mg"},  # string instead of list
        {"dose": [500]},  # no coercion of numbers to strings
        {"drug": ""},
        {"drug": "   "},
        {"duration": ["x 7 days"]},  # not part of system output (D3)
    ],
)
def test_invalid_medication_rejected(bad):
    with pytest.raises(ValidationError):
        ExtractionOutput.model_validate_json(_output(**bad))


@pytest.mark.parametrize("missing", ["drug", "dose", "route", "frequency", "status"])
def test_every_key_required(missing):
    med = {k: v for k, v in VALID_MED.items() if k != missing}
    with pytest.raises(ValidationError):
        ExtractionOutput.model_validate_json(json.dumps({"medications": [med]}))


@pytest.mark.parametrize("raw", ['{"meds": []}', "[]", "not json", '{"medications": [], "note": "x"}'])
def test_invalid_top_level_rejected(raw):
    with pytest.raises(ValidationError):
        ExtractionOutput.model_validate_json(raw)


def test_json_schema_for_constrained_decoding():
    schema = extraction_json_schema()
    med = schema["$defs"]["Medication"]
    assert schema["required"] == ["medications"]
    assert schema["additionalProperties"] is False
    assert med["additionalProperties"] is False
    assert set(med["required"]) == {"drug", "dose", "route", "frequency", "status"}
    assert med["properties"]["status"]["enum"] == ["active", "discontinued", "neither"]
    assert med["properties"]["dose"]["type"] == "array"
    json.dumps(schema)  # serializable


# --- Gold and Example ------------------------------------------------------------------------

def _example(gold_fields, meds, source="casi_attr"):
    return {
        "id": f"{source}_0001",
        "source": source,
        "split": "dev",
        "text": "9. Cellcept 500 mg p.o. q.i.d.",
        "gold_fields": gold_fields,
        "gold": {"medications": meds},
    }


ATTR_MED = {
    "names": ["Cellcept"],
    "dose": ["500 mg"],
    "route": ["p.o."],
    "frequency": ["q.i.d."],
    "spans": [{"start": 3, "end": 11, "field": "drug", "text": "Cellcept"}],
}


def test_casi_attr_example_valid():
    ex = Example.model_validate(_example(["drug", "dose", "route", "frequency"], [ATTR_MED]))
    assert ex.gold.medications[0].status is None
    assert ex.gold.medications[0].duration == []


def test_casi_status_example_valid():
    meds = [{"names": ["dapsone"], "status": "discontinued"}, {"names": ["Bactrim"], "status": "active"}]
    ex = Example.model_validate(_example(["drug", "status"], meds, source="casi_status"))
    assert [m.status for m in ex.gold.medications] == ["discontinued", "active"]


def test_gold_aliases():
    med = GoldMedication.model_validate({"names": ["Ondansetron", "Zofran"], "status": "active"})
    assert med.names == ["Ondansetron", "Zofran"]


@pytest.mark.parametrize(
    "gold_fields, med",
    [
        (["drug", "status"], {"names": ["dapsone"]}),  # status declared but missing
        (["drug", "dose"], {"names": ["dapsone"], "status": "active"}),  # status present but not declared
        (["drug", "status"], {"names": ["dapsone"], "status": "active", "dose": ["100 mg"]}),  # unlabeled dose
        (["dose"], {"names": ["dapsone"]}),  # drug must always be declared
        (["drug", "drug"], {"names": ["dapsone"]}),  # no repeats
        (["drug", "duration"], {"names": ["dapsone"]}),  # duration is never scored
        (["drug"], {"names": []}),  # at least one name
        (["drug"], {"names": [" "]}),
    ],
)
def test_inconsistent_gold_rejected(gold_fields, med):
    with pytest.raises(ValidationError):
        Example.model_validate(_example(gold_fields, [med]))


def test_unknown_source_and_split_rejected():
    with pytest.raises(ValidationError):
        Example.model_validate({**_example(["drug"], []), "source": "casi"})
    with pytest.raises(ValidationError):
        Example.model_validate({**_example(["drug"], []), "split": "val"})


def test_bad_span_rejected():
    bad = {**ATTR_MED, "spans": [{"start": 11, "end": 3, "field": "drug", "text": "Cellcept"}]}
    with pytest.raises(ValidationError):
        Example.model_validate(_example(["drug", "dose", "route", "frequency"], [bad]))


def test_medication_model_matches_constructor_use():
    # Backends (e.g. rules) build outputs in Python, not from JSON.
    m = Medication(drug="aspirin", dose=["81 mg"], route=[], frequency=["daily"], status="active")
    assert ExtractionOutput(medications=[m]).model_dump()["medications"][0]["drug"] == "aspirin"
