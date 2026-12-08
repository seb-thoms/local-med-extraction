# ==================================================================================================
# Project: Small Local LMs for Clinical Medication Extraction (NLP final project)
# Group:   Celine Isaacs, Swaroop Nayak, Akash Deep Singh, Sebastian Thomas
#
# What it does: Tests for the grounding error categories.
# Output: Pass/fail test results only; writes nothing outside pytest's temporary folders.
# Pipeline stage: Tests (pytest).
# ==================================================================================================
import json
from types import SimpleNamespace as NS

from medext.eval.grounding_analysis import analyze_run, categorize

NOTE = ("Lisinopril 10 mg p.o. b.i.d. Metoprolol 25 mg daily. Started ARBs. Aspirin 81 mg. "
        "Culture was positive. Ketoprofen 10% gel.")
ATTR_FIELDS = ["drug", "dose", "route", "frequency"]
STATUS_FIELDS = ["drug", "status"]
EXAMPLES = {"300mg2tablets", "500mg", "po", "iv", "bid"}


def gm(names, dose=(), route=(), freq=()):
    return NS(names=list(names), dose=list(dose), route=list(route), frequency=list(freq))


GOLD = [gm(["Lisinopril"], ["10 mg"], ["p.o."], ["b.i.d."]), gm(["Metoprolol"], ["25 mg"], [], ["daily"]),
        gm(["ARB"]), gm(["Ketoprofen"], ["10%"])]


def cat(field, value, drug="Lisinopril", fields=ATTR_FIELDS, gold=GOLD):
    return categorize(field, value, drug, NOTE, gold, fields, EXAMPLES)


def test_reworded_value_is_correct_in_meaning():
    assert cat("frequency", "twice daily") == "reworded"


def test_whole_line_drug_name_still_matches_its_gold_drug():
    assert cat("frequency", "twice daily", drug="Lisinopril 10 mg p.o. b.i.d.") == "reworded"


def test_gold_value_that_itself_fails_grounding():
    assert cat("drug", "ARB", drug="ARB") == "gold_quirk"


def test_near_miss_needs_four_characters():
    assert cat("drug", "ARB", drug="ARB", gold=[]) == "unsupported_dose_drug"   # 3 chars: not a near miss
    assert cat("dose", "Metoprolo", drug="x", gold=[]) == "near_miss"
    assert cat("route", "IV", drug="Ketoprofen") == "schema_example"             # "iv" in "positive" ignored


def test_placeholders_including_empty_values():
    assert cat("frequency", "not stated", drug="Metoprolol") == "placeholder"
    assert cat("dose", "", drug="x") == "placeholder"
    assert cat("route", "N/A", drug="x") == "placeholder"


def test_values_in_the_wrong_field():
    assert cat("dose", "q 24 h", drug="Metoprolol") == "wrong_field"
    assert cat("dose", "400 mg 2 times a day", drug="Ibuprofen") == "wrong_field"
    assert cat("route", "p.r.n.", drug="Percocet") == "wrong_field"
    assert cat("frequency", "active", drug="Percocet") == "wrong_field"
    assert cat("route", "frequency: daily; status: active", drug="x") == "wrong_field"


def test_schema_examples_need_an_exact_match():
    assert cat("dose", "300 mg 2 tablets", drug="Adderall") == "schema_example"
    assert cat("dose", "250 mg 2 tablets", drug="Levaquin") == "unsupported_dose_drug"


def test_unsupported_values_split_by_field():
    assert cat("route", "oral", drug="Ketoprofen") == "unsupported_route_frequency"
    assert cat("frequency", "once daily", drug="Levothyroxine", fields=STATUS_FIELDS) == "unsupported_route_frequency"
    assert cat("dose", "100mg", drug="Toprol XL") == "unsupported_dose_drug"
    assert cat("drug", "Ceftriaxone", drug="Ceftriaxone") == "unsupported_dose_drug"


def test_unlabeled_fields_are_judged_only_against_the_note():
    assert cat("frequency", "twice daily", fields=STATUS_FIELDS) == "unsupported_route_frequency"


def test_run_breakdown_and_borrowed_values(tmp_path):
    rec = {"id": "n1", "source": "casi_attr", "split": "test", "valid": True, "n_values": 6,
           "parsed": {"medications": []},
           "grounded": {"medications": [
               {"drug": "Lisinopril", "dose": ["25 mg"], "route": ["p.o."], "frequency": [], "status": "active"}]},
           "ungrounded": [{"med_index": 0, "drug": "Lisinopril", "field": "frequency", "value": "twice daily"},
                          {"med_index": 0, "drug": "Lisinopril", "field": "dose", "value": "40 mg"}]}
    run = tmp_path / "E1__m__zero_shot__two_stage__casi_attr__test"
    run.mkdir()
    (run / "predictions.jsonl").write_text(json.dumps(rec) + "\n")
    ex = NS(id="n1", text=NOTE, gold=NS(medications=GOLD), gold_fields=ATTR_FIELDS)
    r = analyze_run(run, lambda source, split: [ex], EXAMPLES)
    assert (r.n_values, r.n_ungrounded, r.stage) == (6, 2, "two_stage")
    assert r.by_category["reworded"] == 1 and r.by_category["unsupported_dose_drug"] == 1
    assert (r.borrowed, r.wrong_grounded) == (1, 1)    # "25 mg" is Metoprolol's dose
    assert all("text" not in row for row in r.rows)
