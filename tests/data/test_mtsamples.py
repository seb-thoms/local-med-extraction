# ==================================================================================================
# Project: Small Local LMs for Clinical Medication Extraction (NLP final project)
# Group:   Celine Isaacs, Swaroop Nayak, Akash Deep Singh, Sebastian Thomas
#
# What it does: Tests for the MTSamples loader.
# Output: Pass/fail test results only; writes nothing outside pytest's temporary folders.
# Pipeline stage: Tests (pytest).
# ==================================================================================================
"""Tests for medext.data.mtsamples: synthetic files in tmp_path + the committed files (D24)."""

import pandas as pd
import pytest

from medext.data import mtsamples as m
from medext.data.registry import LoaderUnavailable, load_examples
from medext.eval.scorer import score_dataset
from medext.pipeline.ground import is_grounded
from medext.schema import ExtractionOutput, Medication

LABEL_COLS = ["note_id", "annotator", "drug", "dose", "route", "frequency", "status", "comment", "source_file",
              "auto_check"]


def write(tmp_path, notes, labels):
    pd.DataFrame([{"note_id": n, "position": p, "assignment": "annotator_1", "medical_specialty": "X",
                   "n_chars": len(t), "transcription": t} for n, p, t in notes]).to_csv(tmp_path / m.NOTES_FILE,
                                                                                     index=False)
    rows = [dict(zip(["note_id", "drug", "dose", "route", "frequency", "status"], r)) for r in labels]
    pd.DataFrame(rows, columns=LABEL_COLS).fillna("").to_csv(tmp_path / m.LABELS_FILE, index=False)
    m._load.cache_clear()
    return tmp_path


def test_mapping(tmp_path):
    d = write(tmp_path, [("mtsamples_0002", "10", "Zofran (ondansetron) 4 mg IV. Lasix."), ("mtsamples_0001", "7", "None.")],
              [("mtsamples_0002", "Zofran | ondansetron", "4 mg | 4 mg", "IV", "", "active"),
               ("mtsamples_0002", "Lasix", "", "", "", "discontinued"),
               ("mtsamples_0002", "lasix", "40 mg", "", "", "discontinued"),   # same drug -> merged
               ("mtsamples_0001", "NONE", "", "", "", "")])
    exs = m.load_mtsamples(data_dir=d)
    assert [e.id for e in exs] == ["mtsamples_0001", "mtsamples_0002"]  # position order (numeric)
    assert all(e.source == "mtsamples" and e.split == "test" and e.gold_fields == m.GOLD_FIELDS for e in exs)
    assert exs[0].gold.medications == [] and exs[0].text == "None."
    zofran, lasix = exs[1].gold.medications
    assert zofran.names == ["Zofran", "ondansetron"] and zofran.dose == ["4 mg"] and zofran.route == ["IV"]
    assert zofran.frequency == [] and zofran.status == "active"
    assert lasix.names == ["Lasix", "lasix"] and lasix.dose == ["40 mg"] and lasix.status == "discontinued"


@pytest.mark.parametrize("labels, msg", [
    ([("mtsamples_0001", "Lasix", "", "", "", "")], "status"),
    ([("mtsamples_0001", "Lasix", "", "", "", "activ")], "status"),
    ([("mtsamples_0001", " | ", "", "", "", "active")], "empty drug"),
    ([("mtsamples_0001", "NONE", "", "", "", ""), ("mtsamples_0001", "Lasix", "", "", "", "active")], "NONE"),
    ([("mtsamples_0001", "Lasix", "", "", "", "active"), ("mtsamples_0001", "LASIX", "", "", "", "neither")],
     "two statuses"),
    ([("mtsamples_0001", "Lasix", "", "", "", "active"), ("mtsamples_0009", "Lasix", "", "", "", "active")],
     "unknown"),
    ([], "without labels"),
])
def test_inconsistent_files_fail_loudly(tmp_path, labels, msg):
    d = write(tmp_path, [("mtsamples_0001", "1", "Lasix")], labels)
    with pytest.raises(m.MTSamplesError, match=msg):
        m.load_mtsamples(data_dir=d)


def test_test_only(tmp_path):
    with pytest.raises(ValueError, match="test only"):
        m.load_mtsamples("dev")
    with pytest.raises(LoaderUnavailable):
        load_examples("mtsamples", "dev")


def test_missing_files(tmp_path):
    m._load.cache_clear()
    with pytest.raises(m.MTSamplesError, match="not found"):
        m.load_mtsamples(data_dir=tmp_path)


# --- the committed files -------------------------------------------------------------------

KNOWN_UNGROUNDED_GOLD = {("mtsamples_1981", "1% 20 mL")}  # Gemini joined two spans (auto_check flag, D23)


def test_committed_files():
    m._load.cache_clear()
    exs = load_examples("mtsamples", "test")
    assert len(exs) == m.N_NOTES and len({e.id for e in exs}) == m.N_NOTES
    assert sum(len(e.gold.medications) for e in exs) == 505
    assert sum(1 for e in exs if not e.gold.medications) == 1
    ungrounded = {(e.id, v) for e in exs for g in e.gold.medications
                  for v in [*g.names[:1], *g.dose, *g.route, *g.frequency] if not is_grounded(e.text, v)}
    assert ungrounded == KNOWN_UNGROUNDED_GOLD


@pytest.mark.parametrize("mode", ["exact", "relaxed"])
def test_committed_gold_as_prediction_scores_perfectly(mode):
    exs = load_examples("mtsamples", "test")
    preds = {e.id: ExtractionOutput(medications=[
        Medication(drug=g.names[0], dose=g.dose, route=g.route, frequency=g.frequency, status=g.status)
        for g in e.gold.medications]) for e in exs}
    for f, c in score_dataset(exs, preds, mode).per_field.items():
        assert (c.fp, c.fn) == (0, 0), f"{mode} {f}: {c}"
