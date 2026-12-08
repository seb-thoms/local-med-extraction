# ==================================================================================================
# Project: Small Local LMs for Clinical Medication Extraction (NLP final project)
# Group:   Celine Isaacs, Swaroop Nayak, Akash Deep Singh, Sebastian Thomas
#
# What it does: Tests for the MTSamples note selection rules.
# Output: Pass/fail test results only; writes nothing outside pytest's temporary folders.
# Pipeline stage: Tests (pytest).
# ==================================================================================================
"""Tests for medext.data.mtsamples_select (synthetic notes; real file checked only if present)."""

import pandas as pd
import pytest

from medext.data import mtsamples_select as m


def raw(texts):
    return pd.DataFrame({"row_id": range(len(texts)), "transcription": texts,
                         "medical_specialty": "X", "sample_name": "s", "description": "d"})


@pytest.mark.parametrize("text", [
    "Lasix 40 mg daily", "aspirin 81mg", "insulin 10 units", "Zofran 0.5 MG", "MEDICATIONS: aspirin",
    "Medication : none", "DISCHARGE MEDICATIONS\n1. x", "current medications include", "5 ml",
])
def test_signal_positive(text):
    assert m.has_medication_signal(text)


@pytest.mark.parametrize("text", ["takes aspirin daily", "1% lidocaine", "40-mg", "No meds.", "dose 40mgs", "room 10 g7"])
def test_signal_negative(text):
    assert not m.has_medication_signal(text)


def test_steps_and_counts():
    df = raw([
        "Lasix 40 mg",            # 0 kept
        "",                       # 1 empty
        None,                     # 2 missing
        "Lasix  40 mg\n",         # 3 duplicate of 0 after collapsing whitespace -> dropped
        "no drugs here",          # 4 no signal
        "MEDICATIONS: " + "x" * (m.MAX_CHARS - 13),   # 5 exactly MAX_CHARS -> kept
        "MEDICATIONS: " + "x" * (m.MAX_CHARS - 12),   # 6 one over -> dropped
    ])
    eligible, counts = m.select_eligible(df)
    assert list(eligible["row_id"]) == [0, 5]
    assert [n for _, n in counts] == [7, 5, 4, 3, 2]


def test_duplicate_keeps_lowest_row_id():
    df = raw(["Lasix 40 mg", "Lasix 40 mg"]).iloc[::-1]  # input order must not matter
    eligible, _ = m.select_eligible(df)
    assert list(eligible["row_id"]) == [0]


def _eligible(n):
    return raw([f"drug{i} {i} mg" for i in range(n)])


def test_assignment_sizes_order_and_determinism():
    sel = m.build_selection(_eligible(200))
    a = sel.eligible["assignment"]
    assert list(a[:m.N_CALIBRATION]) == [m.CALIBRATION] * m.N_CALIBRATION
    for name in m.ANNOTATORS:
        assert (a == name).sum() == m.N_PER_ANNOTATOR
    assert (a == m.UNASSIGNED).sum() == 200 - m.N_CALIBRATION - m.N_PER_ANNOTATOR * len(m.ANNOTATORS)
    assert list(sel.eligible["position"]) == list(range(1, 201))
    assert sel.eligible["row_id"].is_unique
    again = m.build_selection(_eligible(200).sample(frac=1, random_state=3))  # shuffled input
    assert list(again.eligible["row_id"]) == list(sel.eligible["row_id"])
    other = m.build_selection(_eligible(200), seed=1)
    assert list(other.eligible["row_id"]) != list(sel.eligible["row_id"])


def test_too_few_notes():
    with pytest.raises(ValueError, match="needed"):
        m.build_selection(_eligible(50))


def test_outputs():
    sel = m.build_selection(_eligible(200))
    filtered = m.filtered_table(sel)
    assert list(filtered.columns) == m.FILTERED_COLUMNS
    assert filtered["note_id"].str.match(r"^mtsamples_\d{4}$").all()
    sheet = m.annotation_sheet(sel)
    assert list(sheet.columns) == m.SHEET_COLUMNS
    per = sheet["annotator"].value_counts()
    assert set(per) == {m.N_CALIBRATION + m.N_PER_ANNOTATOR}  # every annotator: 5 calibration + 30 own
    cal_ids = set(filtered.loc[filtered["assignment"] == m.CALIBRATION, "note_id"])
    assert all(set(sheet.loc[sheet["note_id"] == i, "annotator"]) == set(m.ANNOTATORS) for i in cal_ids)
    assert sheet["note_id"].nunique() == m.N_CALIBRATION + m.N_PER_ANNOTATOR * len(m.ANNOTATORS)


def test_gemini_batches_cover_own_notes_only():
    sel = m.build_selection(_eligible(200))
    batches = m.gemini_batches(sel, batch_size=10)
    filtered = m.filtered_table(sel)
    for name in m.ANNOTATORS:
        own = [b for stem, b in batches.items() if stem.startswith(name + "_batch")]
        assert all(len(b) <= 10 and list(b.columns) == m.GEMINI_COLUMNS for b in own)
        ids = [i for b in own for i in b["note_id"]]
        assert ids == list(filtered.loc[filtered["assignment"] == name, "note_id"])  # all, in order
    cal_ids = list(filtered.loc[filtered["assignment"] == m.CALIBRATION, "note_id"])
    assert list(batches.pop("calibration_check")["note_id"]) == cal_ids  # separate file, uploaded last
    assert not set(cal_ids) & {i for b in batches.values() for i in b["note_id"]}


@pytest.mark.skipif(not m.RAW_CSV.exists(), reason="MTSamples not downloaded")
def test_real_file_has_enough_eligible_notes():
    sel = m.build_selection(m.read_raw())
    assert sel.counts[0][1] == 4999
    assert len(sel.eligible) >= m.N_CALIBRATION + m.N_PER_ANNOTATOR * len(m.ANNOTATORS)
