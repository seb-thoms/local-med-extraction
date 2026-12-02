import json
from types import SimpleNamespace as NS

from medext.eval.grounding_analysis import analyze_run, categorize

NOTE = "Lisinopril 10 mg p.o. b.i.d. Metoprolol 25 mg daily. Started ARBs. Aspirin 81 mg."
ATTR_FIELDS = ["drug", "dose", "route", "frequency"]


def gm(names, dose=(), route=(), freq=()):
    return NS(names=list(names), dose=list(dose), route=list(route), frequency=list(freq))


GOLD = [gm(["Lisinopril"], ["10 mg"], ["p.o."], ["b.i.d."]), gm(["Metoprolol"], ["25 mg"], [], ["daily"]),
        gm(["ARB"])]


def test_reworded_value_is_correct_in_meaning():
    assert categorize("frequency", "twice daily", "Lisinopril", NOTE, GOLD, ATTR_FIELDS) == "reworded"


def test_gold_value_that_itself_fails_grounding():
    assert categorize("drug", "ARB", "ARB", NOTE, GOLD, ATTR_FIELDS) == "gold_quirk"


def test_near_miss_and_invented():
    assert categorize("drug", "ARB", "ARB", NOTE, [], ATTR_FIELDS) == "near_miss"
    assert categorize("dose", "40 mg", "Lisinopril", NOTE, GOLD, ATTR_FIELDS) == "not_in_note"


def test_unlabeled_field_is_judged_only_against_the_note():
    # status-task datasets don't label dose: no gold to compare, so only near_miss / not_in_note
    assert categorize("frequency", "twice daily", "Lisinopril", NOTE, GOLD, ["drug", "status"]) == "not_in_note"


def test_run_breakdown_and_borrowed_values(tmp_path):
    rec = {"id": "n1", "source": "casi_attr", "split": "test", "valid": True, "n_values": 6,
           "parsed": {"medications": []},
           "grounded": {"medications": [
               {"drug": "Lisinopril", "dose": ["25 mg"], "route": ["p.o."], "frequency": [], "status": "active"}]},
           "ungrounded": [{"med_index": 0, "drug": "Lisinopril", "field": "frequency", "value": "twice daily"},
                          {"med_index": 0, "drug": "Lisinopril", "field": "dose", "value": "40 mg"}]}
    (tmp_path / "predictions.jsonl").write_text(json.dumps(rec) + "\n")
    ex = NS(id="n1", text=NOTE, gold=NS(medications=GOLD), gold_fields=ATTR_FIELDS)
    r = analyze_run(tmp_path, lambda source, split: [ex])
    assert (r.n_values, r.n_ungrounded) == (6, 2)
    assert r.by_category["reworded"] == 1 and r.by_category["not_in_note"] == 1
    assert (r.borrowed, r.wrong_grounded) == (1, 1)    # "25 mg" is Metoprolol's dose
    assert all("text" not in row for row in r.rows)
