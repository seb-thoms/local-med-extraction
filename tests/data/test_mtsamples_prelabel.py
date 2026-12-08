# ==================================================================================================
# Project: Small Local LMs for Clinical Medication Extraction (NLP final project)
# Group:   Celine Isaacs, Swaroop Nayak, Akash Deep Singh, Sebastian Thomas
#
# What it does: Tests for combining and checking the Gemini pre-labels.
# Output: Pass/fail test results only; writes nothing outside pytest's temporary folders.
# Pipeline stage: Tests (pytest).
# ==================================================================================================
"""Tests for medext.data.mtsamples_prelabel (synthetic notes and Gemini files in tmp_path)."""

import pandas as pd
import pytest

from medext.data import mtsamples_prelabel as p

HEADER = "\t".join(p.TSV_COLUMNS)


def filtered():
    return pd.DataFrame({
        "note_id": ["mtsamples_0001", "mtsamples_0002", "mtsamples_0003", "mtsamples_0009"],
        "position": [2, 1, 3, 4],
        "assignment": ["annotator_1", "annotator_1", "annotator_2", "calibration"],
        "medical_specialty": "X", "n_chars": 10,
        "transcription": ["Lasix  40 MG p.o. daily; Zofran (ondansetron)", "No meds.", "Aspirin 81 mg", "x"],
    })


def setup(tmp_path, files):
    (tmp_path / "gemini").mkdir()
    (tmp_path / "gemini_raw").mkdir()
    for stem, (ids, tsv_rows) in files.items():
        pd.DataFrame({"note_id": ids, "transcription": "t"}).to_csv(tmp_path / "gemini" / f"{stem}.csv", index=False)
        if tsv_rows is not None:
            (tmp_path / "gemini_raw" / f"{stem}.tsv").write_text("\n".join([HEADER, *tsv_rows]) + "\n")
    return p.combine(filtered(), tmp_path / "gemini_raw", tmp_path / "gemini")


def test_checks_and_order(tmp_path):
    res = setup(tmp_path, {"annotator_1_batch01": (["mtsamples_0001", "mtsamples_0002"], [
        "mtsamples_0001\tLasix\t40 mg\tp.o.\tdaily\tactive\t",            # ok: case + whitespace insensitive
        "mtsamples_0001\tZofran | ondansetron\t\t\t\tactive\tCHECK: x",  # ok: each alias found
        "mtsamples_0001\tLasix\t80 mg\tIV\t\tactiv\t",                    # two values not in note + bad status
        "mtsamples_0002\tNONE\t\t\t\t\t",                                 # NONE: no checks
        "mtsamples_0002\t\t\t\t\t\t",                                     # empty drug + empty status
        "mtsamples_0003\tAspirin\t81 mg\t\t\tactive\t",                   # real note, but another file's
        "mtsamples_7777\tFoo\t\t\t\tactive\t",                            # invented id
    ])})
    s = res.sheet
    assert set(s["annotator"]) == {"annotator_1"} and set(s["source_file"]) == {"annotator_1_batch01.tsv"}
    assert s.loc[(s["drug"] == "") & (s["note_id"] == "mtsamples_0002"), "auto_check"].item() == \
        "empty drug; bad status: (empty)"
    s = s[s["drug"] != ""].reset_index(drop=True)
    assert list(s["note_id"]) == ["mtsamples_0002", "mtsamples_0001", "mtsamples_0001", "mtsamples_0001",
                                  "mtsamples_0003", "mtsamples_7777"]  # by position; unknown last
    checks = dict(zip(zip(s["note_id"], s["dose"]), s["auto_check"]))
    assert checks[("mtsamples_0001", "40 mg")] == ""
    assert checks[("mtsamples_0001", "80 mg")] == "bad status: activ; not in note: dose=80 mg; not in note: route=IV"
    assert checks[("mtsamples_0002", "")] == ""
    assert checks[("mtsamples_0003", "81 mg")] == "note_id not in this file"
    assert checks[("mtsamples_7777", "")] == "unknown note_id"
    assert s.loc[s["drug"] == "Zofran | ondansetron", "auto_check"].item() == ""
    assert res.missing == [] and res.problems == []


def test_missing_note_and_missing_file(tmp_path):
    res = setup(tmp_path, {
        "annotator_1_batch01": (["mtsamples_0001", "mtsamples_0002"], ["mtsamples_0001\tLasix\t\t\t\tactive\t"]),
        "annotator_2_batch01": (["mtsamples_0003"], None),
    })
    assert res.missing == [("annotator_1_batch01.tsv", "mtsamples_0002")]
    assert res.sheet.loc[res.sheet["note_id"] == "mtsamples_0002", "auto_check"].item() == p.MISSING_NOTE
    assert res.problems == ["no Gemini output for annotator_2_batch01.csv"]


@pytest.mark.parametrize("content, msg", [
    ("note_id\tdrug\n", "header"),
    (HEADER + "\nmtsamples_0001\tLasix\t\n", "columns"),
])
def test_bad_tsv(tmp_path, content, msg):
    f = tmp_path / "x.tsv"
    f.write_text(content)
    with pytest.raises(ValueError, match=msg):
        p.read_tsv(f)


def test_notes_to_label_keeps_annotator_notes_in_position_order():
    df = pd.concat([filtered(), filtered().iloc[[0]].assign(note_id="mtsamples_0010", assignment="unassigned")])
    out = p.notes_to_label(df)  # calibration (0009) and unassigned (0010) dropped
    assert list(out["note_id"]) == ["mtsamples_0002", "mtsamples_0001", "mtsamples_0003"]
    assert list(out.columns) == p.NOTES_COLUMNS
