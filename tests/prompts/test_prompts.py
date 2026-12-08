# ==================================================================================================
# Project: Small Local LMs for Clinical Medication Extraction (NLP final project)
# Group:   Celine Isaacs, Swaroop Nayak, Akash Deep Singh, Sebastian Thomas
#
# What it does: Tests for prompt templates and message construction.
# Output: Pass/fail test results only; writes nothing outside pytest's temporary folders.
# Pipeline stage: Tests (pytest).
# ==================================================================================================
"""Tests for medext.prompts (SPEC.md §5): templates, rendering, message construction."""

import json
from pathlib import Path

import pytest

from medext.prompts import (
    DEFAULT_VERSION,
    TEMPLATE_NAMES,
    PromptSet,
    load_prompt_set,
    render,
    render_freetext,
    render_json,
)
from medext.prompts.fewshot import FewShot
from medext.schema import ExtractionOutput, extraction_json_schema

NOTE = "Pt takes Lisinopril 10 mg po daily. Aspirin stopped last week."
SRC = Path(__file__).resolve().parents[2] / "src" / "medext"


def _out(*meds):
    return ExtractionOutput.model_validate({"medications": list(meds)})


LISINOPRIL = {"drug": "Lisinopril", "dose": ["10 mg"], "route": ["po"], "frequency": ["daily"], "status": "active"}
ASPIRIN = {"drug": "Aspirin", "dose": [], "route": [], "frequency": [], "status": "discontinued"}
SHOT = FewShot("casi_status_0001", "Zofran 4 mg IV q8h prn nausea.", _out(
    {"drug": "Zofran", "dose": ["4 mg"], "route": ["IV"], "frequency": ["q8h prn"], "status": "active"}))


def P():
    return load_prompt_set()


# --- rendering --------------------------------------------------------------------------------------

def test_render_is_single_pass():
    # A note that contains a placeholder must come out literally, not be substituted.
    assert render("a {{X}} b {{Y}}", X="{{Y}}", Y="done") == "a {{Y}} b done"


def test_render_rejects_mismatched_placeholders():
    with pytest.raises(KeyError):
        render("{{A}}", A="1", B="2")
    with pytest.raises(KeyError):
        render("{{A}} {{B}}", A="1")


def test_all_templates_exist_and_every_placeholder_is_filled():
    p = P()
    assert set(p.templates) == set(TEMPLATE_NAMES)
    rendered = (
        p.single_stage_messages(NOTE) + p.stage1_messages(NOTE) + p.stage2_messages("- x")
    )
    for message in rendered:
        assert "{{" not in message["content"], message["content"][:80]


def test_unknown_version_raises():
    with pytest.raises(FileNotFoundError):
        load_prompt_set("v999")


def test_version_and_hash():
    p = P()
    assert p.version == DEFAULT_VERSION == "v1"
    assert p.sha256 == load_prompt_set().sha256  # stable
    changed = PromptSet(p.version, {**p.templates, "rules": p.templates["rules"] + " "})
    assert changed.sha256 != p.sha256  # any template edit changes the fingerprint


# --- single stage -----------------------------------------------------------------------------------

def test_zero_shot_single_stage_messages():
    msgs = P().single_stage_messages(NOTE)
    assert [m["role"] for m in msgs] == ["system", "user"]
    assert NOTE in msgs[1]["content"]
    # The schema shown to the model is the generated one (D8), not a hand-written copy.
    assert json.dumps(extraction_json_schema(), indent=2) in msgs[0]["content"]


def test_few_shot_single_stage_messages_roundtrip():
    msgs = P().single_stage_messages(NOTE, [SHOT])
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user"]
    assert SHOT.note in msgs[1]["content"] and NOTE in msgs[3]["content"]
    # The example answer is valid schema output and equals the gold it was built from.
    assert ExtractionOutput.model_validate_json(msgs[2]["content"]) == SHOT.output


def test_render_json_keeps_schema_key_order_and_unicode():
    out = _out({**LISINOPRIL, "drug": "Zestril\u00ae"})
    text = render_json(out)
    assert list(json.loads(text)["medications"][0]) == ["drug", "dose", "route", "frequency", "status"]
    assert "\u00ae" in text


# --- two stage --------------------------------------------------------------------------------------

def test_stage1_is_free_text_without_schema():
    msgs = P().stage1_messages(NOTE)
    assert [m["role"] for m in msgs] == ["system", "user"]
    assert "JSON" not in msgs[0]["content"] and '"medications"' not in msgs[0]["content"]
    assert NOTE in msgs[1]["content"]


def test_stage1_few_shot_uses_free_text_examples():
    msgs = P().stage1_messages(NOTE, [SHOT])
    assert msgs[2]["role"] == "assistant"
    assert msgs[2]["content"] == render_freetext(SHOT.output)
    assert "{" not in msgs[2]["content"]


def test_stage2_sees_only_the_answer_not_the_note():
    answer = "- Lisinopril | dose: 10 mg | route: po | frequency: daily | status: active"
    msgs = P().stage2_messages(answer)
    assert [m["role"] for m in msgs] == ["system", "user"]
    assert answer in msgs[1]["content"]
    assert NOTE not in msgs[0]["content"] + msgs[1]["content"]
    assert json.dumps(extraction_json_schema(), indent=2) in msgs[0]["content"]


def test_freetext_format():
    assert render_freetext(_out()) == "No medications mentioned."
    text = render_freetext(_out(LISINOPRIL, ASPIRIN, {**LISINOPRIL, "drug": "Depakote", "dose": ["250 mg", "500 mg"]}))
    lines = text.split("\n")
    assert lines[0] == "- Lisinopril | dose: 10 mg | route: po | frequency: daily | status: active"
    assert lines[1] == "- Aspirin | dose: not stated | route: not stated | frequency: not stated | status: discontinued"
    assert "dose: 250 mg; 500 mg" in lines[2]


# --- content the team agreed on ---------------------------------------------------------------------

def test_both_modes_share_identical_rules():
    p = P()
    rules = p.templates["rules"]
    assert rules in p.single_stage_messages(NOTE)[0]["content"]
    assert rules in p.stage1_messages(NOTE)[0]["content"]  # RQ3 compares the output procedure, not the rules


def test_rules_ask_for_values_as_written_including_prn_and_status_definitions():
    rules = P().templates["rules"].lower()
    for needle in ("exactly as written", "p.r.n.", "as needed", "do not expand abbreviations", "never guess"):
        assert needle in rules, needle  # WORKLOG 2026-11-21 (D12-D13): drug names and frequencies as written
    for status in ("active", "discontinued", "neither", "temporarily on hold", "allergy"):
        assert status in rules, status  # CASI status definitions (SPEC §3.1)


# --- hard rule 4: development code never reaches test loaders ---------------------------------------

def test_inference_code_does_not_reference_test_capable_loaders():
    for folder in ("prompts", "backends"):
        for path in (SRC / folder).rglob("*.py"):
            source = path.read_text()
            assert "medext.data.casi" not in source and "load_casi" not in source, path
