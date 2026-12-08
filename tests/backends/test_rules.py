# ==================================================================================================
# Project: Small Local LMs for Clinical Medication Extraction (NLP final project)
# Group:   Celine Isaacs, Swaroop Nayak, Akash Deep Singh, Sebastian Thomas
#
# What it does: Tests for the rule-based baseline, on hand-written snippets.
# Output: Pass/fail test results only; writes nothing outside pytest's temporary folders.
# Pipeline stage: Tests (pytest).
# ==================================================================================================
"""Tests for the rule-based baseline. Snippets are hand-written, not taken from any dataset."""

import pytest

from medext.backends import rules
from medext.backends.base import ExtractConfig
from medext.schema import ExtractionOutput

# A tiny hand-made lexicon for these tests; the real one is generated from FDA data (backends/lexicon.py).
TEST_LEXICON = """# test lexicon
metformin
lisinopril
furosemide
heparin
aspirin
warfarin
acetaminophen
diphenhydramine
morphine
percocet
oxycontin
bactrim
dapsone
atovaquone
vancomycin
ceftriaxone
penicillin
lasix
"""


@pytest.fixture(autouse=True)
def lexicon(tmp_path, monkeypatch):
    path = tmp_path / "lexicon.txt"
    path.write_text(TEST_LEXICON, encoding="utf-8")
    monkeypatch.setenv(rules.LEXICON_ENV, str(path))
    rules._lexicon.cache_clear()
    rules._nlp.cache_clear()
    yield path
    monkeypatch.undo()
    rules._lexicon.cache_clear()
    rules._nlp.cache_clear()


def meds(text: str) -> dict[str, dict]:
    return {m.drug: m.model_dump() for m in rules.extract_medications(text)}


def test_extractor_returns_valid_result_and_describes_itself(lexicon):
    ex = rules.RulesExtractor()
    res = ex.extract("Start metformin 500 mg p.o. b.i.d.", ExtractConfig())
    assert res.valid and res.error is None and res.latency_s >= 0
    assert isinstance(res.output, ExtractionOutput)
    assert ExtractionOutput.model_validate_json(res.raw) == res.output
    info = ex.describe()
    assert info["system"] == "rules" and info["prompt_version"] == rules.RULES_VERSION
    assert len(info["prompt_hash"]) == 64 and info["lexicon_path"] == lexicon.name


def test_missing_lexicon_fails_with_build_instructions(monkeypatch, tmp_path):
    monkeypatch.setenv(rules.LEXICON_ENV, str(tmp_path / "nope.txt"))
    rules._lexicon.cache_clear()
    rules._nlp.cache_clear()
    with pytest.raises(rules.LexiconNotFound, match="build_rules_lexicon"):
        rules.RulesExtractor().describe()


def test_no_drugs_gives_empty_list():
    assert rules.extract_medications("The patient is afebrile and in no distress.") == []


def test_basic_attributes_in_numbered_list():
    out = meds("1. Lisinopril 10 mg p.o. q.d. 2. Furosemide 40 mg IV b.i.d. 3. Heparin 5000 units subcutaneously q.8 h.")
    assert out["Lisinopril"]["dose"] == ["10 mg"]
    assert out["Lisinopril"]["route"] == ["p.o."]
    assert out["Lisinopril"]["frequency"] == ["q.d."]
    assert out["Furosemide"]["route"] == ["IV"]
    assert out["Heparin"]["dose"] == ["5000 units"]
    assert out["Heparin"]["frequency"] == ["q.8 h."]


def test_attributes_do_not_leak_to_next_drug():
    out = meds("Aspirin 81 mg daily and warfarin 5 mg by mouth nightly.")
    assert out["Aspirin"]["dose"] == ["81 mg"] and out["Aspirin"]["route"] == []
    assert out["warfarin"]["dose"] == ["5 mg"] and out["warfarin"]["route"] == ["by mouth"]


def test_dose_before_drug_with_of_belongs_to_that_drug():
    out = meds("She took 25 gm of acetaminophen and 1250 mg of diphenhydramine.")
    assert out["acetaminophen"]["dose"] == ["25 gm"]
    assert out["diphenhydramine"]["dose"] == ["1250 mg"]


def test_prn_stays_with_frequency():
    out = meds("Morphine 2 mg IV every 4 hours p.r.n. pain.")
    assert out["Morphine"]["frequency"] == ["every 4 hours p.r.n."]


def test_strength_and_tablets_kept_together():
    assert meds("Percocet 300 mg 2 tablets p.o. q.6h.")["Percocet"]["dose"] == ["300 mg 2 tablets"]


def test_release_form_suffix_is_part_of_the_name():
    assert "OxyContin IR" in meds("Switched to OxyContin IR for pain.")
    assert "Bactrim SS" in meds("Bactrim SS 1 tablet p.o. q.d.")


@pytest.mark.parametrize(
    "text, drug, status",
    [
        ("He is on lisinopril daily.", "lisinopril", "active"),
        ("Vancomycin was discontinued on day 3.", "Vancomycin", "discontinued"),
        ("Aspirin was held prior to surgery.", "Aspirin", "discontinued"),
        ("The patient is allergic to penicillin.", "penicillin", "neither"),
    ],
)
def test_status_cues(text, drug, status):
    assert meds(text)[drug]["status"] == status


def test_switched_from_marks_only_the_old_drug():
    out = meds("He was switched from dapsone to atovaquone.")
    assert out["dapsone"]["status"] == "discontinued"
    assert out["atovaquone"]["status"] == "active"


def test_this_was_discontinued_refers_to_previous_sentence():
    out = meds("She received a course of ceftriaxone. This was discontinued. Vancomycin was continued.")
    assert out["ceftriaxone"]["status"] == "discontinued"
    assert out["Vancomycin"]["status"] == "active"


def test_repeated_mentions_are_merged_and_discontinued_wins():
    out = rules.extract_medications("Heparin 5000 units daily. Heparin was discontinued.")
    assert len(out) == 1
    assert out[0].status == "discontinued"
    assert out[0].dose == ["5000 units"]


def test_values_are_written_as_in_the_note():
    out = meds("Lasix 40 MG PO BID")
    assert out["Lasix"]["dose"] == ["40 MG"] and out["Lasix"]["route"] == ["PO"] and out["Lasix"]["frequency"] == ["BID"]


def test_rules_run_through_the_pipeline_runner(tmp_path):
    from medext.pipeline.run import RunSettings, load_metadata, load_predictions, run_dataset
    from medext.schema import Example

    examples = [
        Example.model_validate({
            "id": f"casi_attr_{i:04d}", "source": "casi_attr", "split": "dev", "text": text,
            "gold_fields": ["drug", "dose", "route", "frequency"],
            "gold": {"medications": [{"names": ["metformin"], "dose": ["500 mg"], "route": ["p.o."],
                                      "frequency": ["b.i.d."]}]},
        })
        for i, text in enumerate(["Metformin 500 mg p.o. b.i.d.", "Nothing to report."])
    ]
    env = {"git_commit": "test", "git_dirty": False, "hardware": {}}
    run_dir = run_dataset(examples, rules.RulesExtractor(), RunSettings(run_id="t", experiment="E3"),
                          runs_dir=tmp_path, env=env, log=lambda _m: None)
    meta = load_metadata(run_dir)
    assert meta["system"] == "rules" and meta["summary"]["valid_output_rate"] == 1.0
    preds = load_predictions(run_dir)
    assert [m.drug for m in preds["casi_attr_0000"].medications] == ["Metformin"]
    assert preds["casi_attr_0001"].medications == []
