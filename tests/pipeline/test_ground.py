# ==================================================================================================
# Project: Small Local LMs for Clinical Medication Extraction (NLP final project)
# Group:   Celine Isaacs, Swaroop Nayak, Akash Deep Singh, Sebastian Thomas
#
# What it does: Tests for the grounding check.
# Output: Pass/fail test results only; writes nothing outside pytest's temporary folders.
# Pipeline stage: Tests (pytest).
# ==================================================================================================
import pytest

from medext.eval.normalize import normalize_drug
from medext.pipeline.ground import _compact, ground_output, is_grounded
from medext.schema import ExtractionOutput

NOTE = "Pt on Depakote ER 250mg PO BID. Zofran 4 mg IV q8h prn. Lisinopril 25 mg daily, no aspirin."


def out(*meds):
    return ExtractionOutput.model_validate({"medications": [
        {"drug": d, "dose": dose, "route": route, "frequency": freq, "status": "active"}
        for d, dose, route, freq in meds]})


@pytest.mark.parametrize("text", ["Neutra-Phos", "6 MP", "p.o.", "ÄÖ ß", "  a\tb\nc ", "", "---", "İstanbul", "Q6H prn!"])
def test_compaction_agrees_with_the_scorers_drug_normalizer(text):
    assert _compact(text).text == normalize_drug(text)


@pytest.mark.parametrize("value", [
    "Depakote ER", "depakote er", "DEPAKOTE-ER", "250 mg", "250mg", "p.o.", "po", "b.i.d.", "BID", "Zofran",
    "4 mg", "IV", "q8h", "q 8 h", "q8h prn", "25 mg", "5 mg",  # "5 mg" occurs after "25 mg": second hit is on a token border
])
def test_grounded_values(value):
    note = NOTE + " Later 5 mg given."
    assert is_grounded(note, value)


@pytest.mark.parametrize("value", [
    "twice daily", "by mouth", "intravenous", "Ondansetron", "500 mg", "tablets", "Depakote DR", "Lisino", "pril", "dail",
    "", "---", "...",
])
def test_ungrounded_values(value):
    assert not is_grounded(NOTE, value)


def test_partial_token_matches_are_not_grounded():
    assert not is_grounded("Give 25 mg now", "5 mg")      # inside a number
    assert not is_grounded("He had a pop", "po")          # inside a word
    assert not is_grounded("Tylenol3", "Tylenol")         # letters run into a digit: not a token border
    assert is_grounded("Tylenol #3", "Tylenol")


def test_ground_output_removes_only_ungrounded_values():
    pred = out(("Zofran", ["4 mg", "40 mg"], ["IV"], ["q8h prn", "twice daily"]))
    result = ground_output(NOTE, pred)
    m = result.output.medications[0]
    assert (m.dose, m.route, m.frequency) == (["4 mg"], ["IV"], ["q8h prn"])
    assert [(u.field, u.value) for u in result.ungrounded] == [("dose", "40 mg"), ("frequency", "twice daily")]
    assert result.n_values == 6 and result.n_ungrounded == 2
    assert result.hallucination_rate == pytest.approx(2 / 6)


def test_ungrounded_drug_removes_the_whole_medication():
    pred = out(("Ondansetron", ["4 mg"], ["IV"], ["q8h"]), ("Zofran", [], [], []))
    result = ground_output(NOTE, pred)
    assert [m.drug for m in result.output.medications] == ["Zofran"]
    assert [u.field for u in result.ungrounded] == ["drug"]
    assert result.n_values == 5  # the removed drug's own values were checked and counted too


def test_status_is_kept_and_never_checked():
    pred = ExtractionOutput.model_validate({"medications": [
        {"drug": "Zofran", "dose": [], "route": [], "frequency": [], "status": "discontinued"}]})
    result = ground_output("Zofran", pred)
    assert result.output.medications[0].status == "discontinued" and result.n_values == 1


def test_empty_output_and_input_are_not_modified():
    assert ground_output(NOTE, out()).hallucination_rate == 0.0
    pred = out(("Zofran", ["99 mg"], [], []))
    ground_output(NOTE, pred)
    assert pred.medications[0].dose == ["99 mg"]
