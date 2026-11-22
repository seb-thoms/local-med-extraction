import pytest

from medext.data import maccrobat
from medext.data.brat import parse_ann
from medext.data.maccrobat import medications

TEXT = "He took aspirin 81 mg orally daily. Palpitations occurred 2-3 times per week. Aspirin was continued."
ANN = "\n".join([
    "T1\tMedication 8 15\taspirin",
    "T2\tDosage 16 21\t81 mg",
    "T3\tAdministration 22 28\torally",
    "T4\tFrequency 29 34\tdaily",
    "T5\tSign_symptom 36 48\tPalpitations",
    "T6\tFrequency 58 76\t2-3 times per week",
    "T7\tMedication 78 85\tAspirin",
    "E1\tMedication:T1",
    "E2\tSign_symptom:T5",
    "E3\tMedication:T7",
    "R1\tMODIFY Arg1:T2 Arg2:E1",
    "R2\tMODIFY Arg1:T3 Arg2:E1",
    "R3\tMODIFY Arg1:T4 Arg2:E1",
    "R4\tMODIFY Arg1:T6 Arg2:E2",
])


def test_links_attributes_and_ignores_symptom_frequency():
    meds, dropped = medications(parse_ann("1", TEXT, ANN))
    assert len(meds) == 1                       # "aspirin" and "Aspirin" merged
    med = meds[0]
    assert med["names"] == ["aspirin", "Aspirin"]
    assert med["dose"] == ["81 mg"] and med["route"] == ["orally"]
    assert med["frequency"] == ["daily"]        # the symptom's frequency is excluded
    assert med["status"] is None
    assert dropped == {"Frequency": 1}          # linked to a symptom, not a drug


def test_unlinked_attribute_is_dropped_and_counted():
    ann = "T1\tMedication 8 15\taspirin\nT2\tDosage 16 21\t81 mg"
    meds, dropped = medications(parse_ann("2", TEXT, ann))
    assert meds[0]["dose"] == [] and dropped == {"Dosage": 1}


def test_mock_offsets_are_consistent():
    doc = parse_ann("1", TEXT, ANN)
    assert all(TEXT[s.start:s.end] == s.text for s in doc.spans.values())


def test_discontinuous_span_uses_outer_bounds():
    doc = parse_ann("3", TEXT, "T1\tDosage 16 18;19 21\t81 mg")
    assert (doc.spans["T1"].start, doc.spans["T1"].end) == (16, 21)


def test_discontinuous_span_keeps_each_fragment():
    text = "Rituximab 1500 mg given weekly."
    ann = "\n".join([
        "T1\tMedication 0 9\tRituximab", "T2\tDosage 10 17;24 30\t1500 mg weekly",
        "E1\tMedication:T1", "R1\tMODIFY Arg1:T2 Arg2:E1"])
    meds, _ = medications(parse_ann("7", text, ann))
    assert meds[0]["dose"] == ["1500 mg weekly"]
    assert {"start": 10, "end": 17, "field": "dose", "text": "1500 mg"} in meds[0]["spans"]
    assert {"start": 24, "end": 30, "field": "dose", "text": "weekly"} in meds[0]["spans"]
    assert all(text[s["start"]:s["end"]] == s["text"] for s in meds[0]["spans"])


def test_values_come_from_the_note_not_the_ann_file():
    text = "Aspirin 81\u2005mg daily."
    ann = "T1\tMedication 0 7\tAspirin\nT2\tDosage 8 13\t81 mg\nE1\tMedication:T1\nR1\tMODIFY Arg1:T2 Arg2:E1"
    doc = parse_ann("8", text, ann)
    assert doc.spans["T2"].text == "81\u2005mg" and doc.spans["T2"].ann_text == "81 mg"
    assert medications(doc)[0][0]["dose"] == ["81\u2005mg"]


def test_identical_medications_become_one_with_both_names():
    text = "MTX was started. Methotrexate 15 mg weekly."
    ann = "\n".join([
        "T1\tMedication 0 3\tMTX", "T2\tMedication 17 29\tMethotrexate",
        "T3\tDosage 30 35\t15 mg", "T4\tFrequency 36 42\tweekly",
        "E1\tMedication:T1", "E2\tMedication:T2",
        "R1\tIDENTICAL Arg1:E1 Arg2:E2",
        "R2\tMODIFY Arg1:T3 Arg2:E2", "R3\tMODIFY Arg1:T4 Arg2:E2"])
    meds, _ = medications(parse_ann("4", text, ann))
    assert len(meds) == 1
    assert meds[0]["names"] == ["MTX", "Methotrexate"]
    assert meds[0]["dose"] == ["15 mg"] and meds[0]["frequency"] == ["weekly"]


def test_attributes_on_coreference_go_to_its_medication():
    text = "Prednisone was given; it was taken twice daily."
    ann = "\n".join([
        "T1\tMedication 0 10\tPrednisone", "T2\tCoreference 22 24\tit",
        "T3\tFrequency 35 46\ttwice daily", "E1\tMedication:T1",
        "R1\tIDENTICAL Arg1:T2 Arg2:E1", "R2\tMODIFY Arg1:T3 Arg2:T2"])
    meds, dropped = medications(parse_ann("5", text, ann))
    assert meds[0]["frequency"] == ["twice daily"] and dropped == {}
    assert meds[0]["names"] == ["Prednisone"]       # "it" is not a drug name


def test_attribute_of_an_attribute_follows_the_chain():
    text = "Heparin 5000 units for 3 days."
    ann = "\n".join([
        "T1\tMedication 0 7\tHeparin", "T2\tDosage 8 18\t5000 units",
        "T3\tDuration 23 29\t3 days", "E1\tMedication:T1",
        "R1\tMODIFY Arg1:T3 Arg2:T2", "R2\tMODIFY Arg1:T2 Arg2:E1"])
    meds, dropped = medications(parse_ann("6", text, ann))
    assert meds[0]["dose"] == ["5000 units"] and meds[0]["duration"] == ["3 days"]
    assert dropped == {}


def test_only_the_2020_release_is_read(tmp_path, monkeypatch):
    for version in ("MACCROBAT2018", "MACCROBAT2020"):
        folder = tmp_path / version
        folder.mkdir()
        (folder / "1.txt").write_text(TEXT)
        (folder / "1.ann").write_text(ANN)
    monkeypatch.setenv("MEDEXT_MACCROBAT_DIR", str(tmp_path))
    assert maccrobat.data_dir() == tmp_path / "MACCROBAT2020"
    assert len(maccrobat.read_docs()) == 1


def test_duplicate_documents_are_rejected(tmp_path, monkeypatch):
    for sub in ("a", "b"):
        folder = tmp_path / sub
        folder.mkdir()
        (folder / "1.txt").write_text(TEXT)
        (folder / "1.ann").write_text(ANN)
    monkeypatch.setenv("MEDEXT_MACCROBAT_DIR", str(tmp_path))
    with pytest.raises(ValueError, match="more than once"):
        maccrobat.read_docs()


HAVE_DATA = maccrobat.raw_dir().exists() and any(maccrobat.raw_dir().rglob("*.ann"))


@pytest.mark.skipif(not HAVE_DATA, reason="MACCROBAT not downloaded")
def test_real_data_loads_200_docs_with_matching_offsets():
    exs = maccrobat.load_maccrobat()
    assert len(exs) == 200 and all(e.split == "test" for e in exs)
    bad = [s for e in exs for m in e.gold.medications for s in m.spans
           if e.text[s.start:s.end] != s.text]
    assert bad == []
    assert all(e.gold_fields == ["drug", "dose", "route", "frequency"] for e in exs)
    assert all(m.status is None for e in exs for m in e.gold.medications)


def test_name_spans_use_the_schema_field_name():
    meds, _ = medications(parse_ann("1", TEXT, ANN))
    fields = {s["field"] for s in meds[0]["spans"]}
    assert fields == {"drug", "dose", "route", "frequency"}
