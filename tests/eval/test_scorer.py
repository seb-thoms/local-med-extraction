# ==================================================================================================
# Project: Small Local LMs for Clinical Medication Extraction (NLP final project)
# Group:   Celine Isaacs, Swaroop Nayak, Akash Deep Singh, Sebastian Thomas
#
# What it does: Tests for the scorer, including a hand-worked example.
# Output: Pass/fail test results only; writes nothing outside pytest's temporary folders.
# Pipeline stage: Tests (pytest).
# ==================================================================================================
"""Tests for medext.eval.scorer (SPEC.md §10.1, §10.4). Snippets are CASI dev (public) or made up."""

import pytest

from medext.eval.scorer import Counts, score_dataset, score_example
from medext.schema import Example, ExtractionOutput

ATTR_FIELDS = ["drug", "dose", "route", "frequency"]
STATUS_FIELDS = ["drug", "status"]


def ex(meds, gold_fields=ATTR_FIELDS, source="casi_attr", id_="casi_attr_0001", text="note"):
    return Example.model_validate({
        "id": id_, "source": source, "split": "dev", "text": text,
        "gold_fields": gold_fields, "gold": {"medications": meds},
    })


def gmed(names, dose=(), route=(), frequency=(), status=None):
    return {"names": list(names), "dose": list(dose), "route": list(route),
            "frequency": list(frequency), "status": status}


def pred(*meds):
    return ExtractionOutput.model_validate({"medications": list(meds)})


def pmed(drug, dose=(), route=(), frequency=(), status="active"):
    return {"drug": drug, "dose": list(dose), "route": list(route), "frequency": list(frequency), "status": status}


def c(counts):
    return (counts.tp, counts.fp, counts.fn)


# --- Hand-worked example (SPEC §10.4) -------------------------------------------------------------
# Gold (CASI attr dev snippet 1, three of its medications):
#   Cellcept  500 mg | p.o. | q.i.d.
#   Nystatin  10 ml  | p.o. | q.i.d.
#   Valcyte   450 mg | p.o. | q.o.d.
# Prediction:
#   cellcept  500mg  | by mouth | four times daily        -> matched; all three equal only in relaxed mode
#   Nystatin  10 ml  | p.o.     | q.i.d., swish and swallow -> matched; one extra frequency value
#   Bactrim   1 tablet | p.o.   | q.d.                     -> not in gold: drug FP, every value FP
#   (Valcyte missed)                                        -> drug FN, every gold value FN
#
# Relaxed:          TP FP FN
#   drug             2  1  1   Cellcept, Nystatin | Bactrim | Valcyte
#   dose             2  1  1
#   route            2  1  1
#   frequency        2  2  1   + "swish and swallow"
#   micro            8  5  4   P = 8/13, R = 8/12, F1 = 16/25 = 0.64
# Exact (values only trimmed; drug matching unchanged):
#   drug             2  1  1
#   dose             1  2  2   "500mg" != "500 mg"
#   route            1  2  2   "by mouth" != "p.o."
#   frequency        1  3  2   "four times daily" != "q.i.d."
#   micro            5  8  7   F1 = 10/25 = 0.4

HAND_GOLD = [
    gmed(["Cellcept"], ["500 mg"], ["p.o."], ["q.i.d."]),
    gmed(["Nystatin"], ["10 ml"], ["p.o."], ["q.i.d."]),
    gmed(["Valcyte"], ["450 mg"], ["p.o."], ["q.o.d."]),
]
HAND_PRED = pred(
    pmed("cellcept", ["500mg"], ["by mouth"], ["four times daily"]),
    pmed("Nystatin", ["10 ml"], ["p.o."], ["q.i.d.", "swish and swallow"]),
    pmed("Bactrim", ["1 tablet"], ["p.o."], ["q.d."]),
)


def test_hand_worked_relaxed():
    ds = score_dataset([ex(HAND_GOLD)], {"casi_attr_0001": HAND_PRED}, "relaxed")
    assert {f: c(v) for f, v in ds.per_field.items()} == {
        "drug": (2, 1, 1), "dose": (2, 1, 1), "route": (2, 1, 1), "frequency": (2, 2, 1),
    }
    assert c(ds.micro) == (8, 5, 4)
    assert ds.micro.precision == pytest.approx(8 / 13)
    assert ds.micro.recall == pytest.approx(8 / 12)
    assert ds.micro.f1 == pytest.approx(0.64)
    assert ds.examples[0].missed_gold == ["Valcyte"]
    assert ds.examples[0].extra_pred == ["Bactrim"]


def test_hand_worked_exact():
    ds = score_dataset([ex(HAND_GOLD)], {"casi_attr_0001": HAND_PRED}, "exact")
    assert {f: c(v) for f, v in ds.per_field.items()} == {
        "drug": (2, 1, 1), "dose": (1, 2, 2), "route": (1, 2, 2), "frequency": (1, 3, 2),
    }
    assert c(ds.micro) == (5, 8, 7)
    assert ds.micro.f1 == pytest.approx(0.4)


# --- Status (CASI status dev snippet 0) ----------------------------------------------------------

def test_status_task():
    gold = ex(
        [gmed(["6 MP"], status="active"), gmed(["Bactrim"], status="active"),
         gmed(["dapsone"], status="discontinued")],
        gold_fields=STATUS_FIELDS, source="casi_status", id_="casi_status_0000",
    )
    p = pred(
        pmed("6-MP"),  # matches "6 MP"
        pmed("Bactrim", dose=["1 tablet"]),  # dose ignored: not in gold_fields
        pmed("dapsone", status="active"),  # wrong status
        pmed("Percocet", status="neither"),  # not in gold
    )
    s = score_example(gold, p, "relaxed")
    assert set(s.counts) == {"drug", "status"}
    assert c(s.counts["drug"]) == (3, 1, 0)
    assert c(s.counts["status"]) == (2, 2, 1)  # 6 MP, Bactrim | dapsone FP+FN, Percocet FP


# --- Matching and merging (D4) -------------------------------------------------------------------

def test_aliases_merge_into_one_gold():
    gold = ex([gmed(["Ondansetron", "Zofran"], dose=["4 mg"])])
    s = score_example(gold, pred(pmed("Zofran", ["4 mg"]), pmed("Ondansetron", ["8 mg"])), "relaxed")
    assert c(s.counts["drug"]) == (1, 0, 0)
    assert c(s.counts["dose"]) == (1, 1, 0)


def test_merged_status_conflict_is_wrong():
    gold = ex([gmed(["Ondansetron", "Zofran"], status="active")], gold_fields=STATUS_FIELDS, source="casi_status")
    p = pred(pmed("Zofran", status="active"), pmed("Ondansetron", status="discontinued"))
    assert c(score_example(gold, p, "relaxed").counts["status"]) == (0, 1, 1)


def test_duplicate_predictions_count_once():
    gold = ex([gmed(["aspirin"], dose=["81 mg"])])
    p = pred(pmed("Aspirin", ["81 mg"]), pmed("aspirin", ["81mg"]), pmed("Foo"), pmed("foo"))
    s = score_example(gold, p, "relaxed")
    assert c(s.counts["drug"]) == (1, 1, 0)  # aspirin once; foo once
    assert c(s.counts["dose"]) == (1, 0, 0)


def test_duplicate_gold_values_count_once():
    gold = ex([gmed(["Depakote ER", "Depakote EC"], dose=["250 mg", "500 mg", "250 mg", "500 mg"])])
    s = score_example(gold, pred(pmed("Depakote ER", ["250 mg", "500 mg"])), "relaxed")
    assert c(s.counts["dose"]) == (2, 0, 0)


def test_prefers_unmatched_gold():
    gold = ex([gmed(["Zofran", "Ondansetron"]), gmed(["Ondansetron"])])
    s = score_example(gold, pred(pmed("Zofran"), pmed("Ondansetron")), "relaxed")
    assert c(s.counts["drug"]) == (2, 0, 0)


def test_drug_must_be_specific():
    gold = ex([gmed(["Lantus insulin"], dose=["6 units"])])
    s = score_example(gold, pred(pmed("Lantus", ["6 units"])), "relaxed")
    assert c(s.counts["drug"]) == (0, 1, 1)
    assert c(s.counts["dose"]) == (0, 1, 1)  # values of a missed drug are lost too


def test_prn_required():
    gold = ex([gmed(["Percocet"], frequency=["every 6 hours p.r.n."])])
    miss = score_example(gold, pred(pmed("Percocet", frequency=["every 6 hours"])), "relaxed")
    hit = score_example(gold, pred(pmed("Percocet", frequency=["q6h prn"])), "relaxed")
    assert c(miss.counts["frequency"]) == (0, 1, 1)
    assert c(hit.counts["frequency"]) == (1, 0, 0)


# --- Empty and invalid outputs ---------------------------------------------------------------------

def test_invalid_output_scored_as_empty():
    gold = ex([gmed(["aspirin"], dose=["81 mg"], route=["po"])])
    s = score_example(gold, None, "relaxed")
    assert not s.valid
    assert c(s.counts["drug"]) == (0, 0, 1)
    assert c(s.counts["dose"]) == (0, 0, 1)
    assert c(s.counts["frequency"]) == (0, 0, 0)


def test_empty_output_is_valid():
    s = score_example(ex([gmed(["aspirin"])]), pred(), "relaxed")
    assert s.valid and c(s.counts["drug"]) == (0, 0, 1)


def test_empty_gold_and_prediction():
    s = score_example(ex([]), pred(), "relaxed")
    assert all(c(v) == (0, 0, 0) for v in s.counts.values())


def test_counts_metrics_undefined_are_zero():
    assert (Counts().precision, Counts().recall, Counts().f1) == (0.0, 0.0, 0.0)
    assert Counts(tp=1, fp=1, fn=0).precision == 0.5


# --- Dataset level ---------------------------------------------------------------------------------

def test_dataset_sums_examples_and_valid_rate():
    e1 = ex([gmed(["aspirin"])], id_="casi_attr_0001")
    e2 = ex([gmed(["heparin"])], id_="casi_attr_0002")
    ds = score_dataset([e1, e2], {"casi_attr_0001": pred(pmed("aspirin")), "casi_attr_0002": None}, "relaxed")
    assert c(ds.per_field["drug"]) == (1, 0, 1)
    assert ds.n_examples == 2 and ds.n_valid == 1 and ds.valid_output_rate == 0.5
    assert ds.fields == ATTR_FIELDS


def test_dataset_rejects_mixed_sources():
    e1 = ex([], id_="casi_attr_0001")
    e2 = ex([], gold_fields=STATUS_FIELDS, source="casi_status", id_="casi_status_0001")
    with pytest.raises(ValueError, match="sources"):
        score_dataset([e1, e2], {"casi_attr_0001": pred(), "casi_status_0001": pred()}, "relaxed")


def test_dataset_rejects_missing_or_extra_predictions():
    e1 = ex([], id_="casi_attr_0001")
    with pytest.raises(ValueError, match="missing"):
        score_dataset([e1], {}, "relaxed")
    with pytest.raises(ValueError, match="extra"):
        score_dataset([e1], {"casi_attr_0001": pred(), "casi_attr_0099": pred()}, "relaxed")
