# ==================================================================================================
# Project: Small Local LMs for Clinical Medication Extraction (NLP final project)
# Group:   Celine Isaacs, Swaroop Nayak, Akash Deep Singh, Sebastian Thomas
#
# What it does: Tests for strict output parsing.
# Output: Pass/fail test results only; writes nothing outside pytest's temporary folders.
# Pipeline stage: Tests (pytest).
# ==================================================================================================
import json

import pytest

from medext.pipeline.parse import parse_output

MED = {"drug": "Depakote ER", "dose": ["250 mg", "500 mg"], "route": ["p.o."], "frequency": ["b.i.d."], "status": "active"}


def test_valid_output():
    result = parse_output(json.dumps({"medications": [MED]}))
    assert result.valid and result.error is None
    assert result.output.medications[0].dose == ["250 mg", "500 mg"]


def test_empty_medication_list_is_valid():
    assert parse_output('{"medications": []}').valid


@pytest.mark.parametrize("raw", [
    "", "   \n", "not json at all", '{"medications": [', "[]", '{"meds": []}',
    '{"medications": "none"}',
    json.dumps({"medications": [{**MED, "status": "stopped"}]}),
    json.dumps({"medications": [{**MED, "dose": None}]}),
    json.dumps({"medications": [{**MED, "dose": ["5"], "extra": 1}]}),
    json.dumps({"medications": [{k: v for k, v in MED.items() if k != "route"}]}),
    json.dumps({"medications": [{**MED, "drug": ""}]}),
])
def test_invalid_outputs_are_reported_not_repaired(raw):
    result = parse_output(raw)
    assert not result.valid and result.output is None and result.error


def test_code_fences_and_surrounding_prose_are_not_repaired():
    good = json.dumps({"medications": [MED]})
    assert not parse_output(f"```json\n{good}\n```").valid
    assert not parse_output(f"Here is the JSON: {good}").valid


def test_error_message_never_contains_the_model_output():
    secret = "SECRET-NOTE-TEXT-12345"
    for raw in (json.dumps({"medications": secret}), "{broken " + secret):
        assert secret not in parse_output(raw).error
    assert len(parse_output(json.dumps({"medications": [{}] * 10})).error) < 400
