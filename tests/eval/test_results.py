# ==================================================================================================
# Project: Small Local LMs for Clinical Medication Extraction (NLP final project)
# Group:   Celine Isaacs, Swaroop Nayak, Akash Deep Singh, Sebastian Thomas
#
# What it does: Tests for scoring saved runs and building the results tables.
# Output: Pass/fail test results only; writes nothing outside pytest's temporary folders.
# Pipeline stage: Tests (pytest).
# ==================================================================================================
"""Tests for medext.eval.results / eval.tables, using real run folders written by medext.pipeline.run."""

import csv
import json

import pytest

from medext.backends.base import ExtractResult
from medext.data import casi
from medext.data.registry import LoaderUnavailable, load_examples
from medext.eval.results import collect_results, compare_runs, find_runs, score_run
from medext.eval.tables import markdown_table, render_markdown, write_csv, write_json
from medext.backends.base import ExtractConfig
from medext.pipeline.run import RunSettings, run_dataset
from medext.schema import Example, ExtractionOutput, Medication

ENV = {"git_commit": "abc123", "git_dirty": False, "hardware": {"cpu": "test"}}


def ex(i, text, meds, source="casi_attr"):
    fields = ["drug", "dose", "route", "frequency"] if source == "casi_attr" else ["drug", "status"]
    return Example.model_validate({"id": f"{source}_{i:04d}", "source": source, "split": "test", "text": text,
                                   "gold_fields": fields, "gold": {"medications": meds}})


def gmed(name, dose=(), route=(), frequency=(), status=None):
    return {"names": [name], "dose": list(dose), "route": list(route), "frequency": list(frequency), "status": status}


def pmed(drug, dose=(), route=(), frequency=(), status="active"):
    return Medication(drug=drug, dose=list(dose), route=list(route), frequency=list(frequency), status=status)


EXAMPLES = [
    ex(1, "aspirin 81 mg po daily", [gmed("aspirin", ["81 mg"], ["po"], ["daily"])]),
    ex(2, "heparin 5000 units subq", [gmed("heparin", ["5000 units"], ["subq"])]),
    ex(3, "lasix 40 mg", [gmed("lasix", ["40 mg"])]),
]
# ex1 perfect; ex2 wrong route "IV" (not in the note -> ungrounded); ex3 invalid output.
ANSWERS = {
    EXAMPLES[0].text: ExtractionOutput(medications=[pmed("aspirin", ["81 mg"], ["po"], ["daily"])]),
    EXAMPLES[1].text: ExtractionOutput(medications=[pmed("heparin", ["5000 units"], ["IV"])]),
    EXAMPLES[2].text: None,
}


class FakeExtractor:
    def __init__(self, answers, system="fake", model="fake:3b", setting=("zero_shot", "single_stage")):
        self.answers = answers
        self.info = {"system": system, "model": model, "quantization": "Q4_K_M", "prompt_version": "v1",
                     "prompt_hash": "h", "prompting": setting[0], "stage": setting[1]}

    def describe(self):
        return dict(self.info)

    def extract(self, text, config):
        out = self.answers[text]
        return ExtractResult(output=out, raw="" if out is None else out.model_dump_json(), latency_s=0.5,
                             error=None if out else "bad json", load_duration_s=0.2)


def make_run(tmp_path, run_id, examples=EXAMPLES, answers=ANSWERS, experiment="E1", **kw):
    settings = RunSettings(run_id=run_id, experiment=experiment, config=ExtractConfig(seed=7))
    return run_dataset(examples, FakeExtractor(answers, **kw), settings, runs_dir=tmp_path, env=ENV,
                       log=lambda _: None)


def loader(source, split):
    if source == "casi_attr" and split == "test":
        return list(EXAMPLES)
    raise LoaderUnavailable(f"no loader for {source}")


def pick(rows, mode, grounding):
    (row,) = [r for r in rows if r.mode == mode and r.grounding == grounding]
    return row


def c(cell):
    return (cell.tp, cell.fp, cell.fn)


# --- hand-worked run ---------------------------------------------------------------------------------
# Grounding off, relaxed:   TP FP FN
#   drug                     2  0  1   aspirin, heparin | lasix (invalid output)
#   dose                     2  0  1
#   route                    1  1  1   po | IV | subq
#   frequency                1  0  0
#   micro                    6  1  3   F1 = 12/16 = 0.75
# Grounding on: "IV" is not in the note, so it is removed -> route 1/0/1, micro 6/0/3, F1 = 12/15 = 0.8.
# Hallucination: values checked = (1 drug + 3) + (1 drug + 2) = 7; ungrounded = 1 ("IV") -> 1/7.
# Seconds per note: each example 0.5 s latency - 0.2 s model load = 0.3.

def test_hand_worked_run(tmp_path):
    rows = score_run(make_run(tmp_path, "E1__fake__zs__ss__casi_attr__test"), loader=loader)
    assert {(r.mode, r.grounding) for r in rows} == {("relaxed", "off"), ("exact", "off"), ("relaxed", "on"),
                                                      ("exact", "on")}
    off = pick(rows, "relaxed", "off")
    assert {f: c(v) for f, v in off.fields.items()} == {
        "drug": (2, 0, 1), "dose": (2, 0, 1), "route": (1, 1, 1), "frequency": (1, 0, 0), "micro": (6, 1, 3)}
    assert off.fields["drug"].f1 == pytest.approx(0.8)
    assert off.fields["micro"].f1 == pytest.approx(0.75)
    assert off.valid_output_rate == pytest.approx(2 / 3)
    assert off.hallucination_rate == pytest.approx(1 / 7)
    assert (off.n_values, off.n_ungrounded) == (7, 1)
    assert off.sec_per_note == pytest.approx(0.3)
    for cell in off.fields.values():
        assert cell.low <= cell.f1 <= cell.high

    on = pick(rows, "relaxed", "on")
    assert c(on.fields["route"]) == (1, 0, 1)
    assert on.fields["micro"].f1 == pytest.approx(0.8)
    assert on.hallucination_rate == off.hallucination_rate  # property of the raw output

    assert (off.model, off.setting, off.run_seed, off.git_commit, off.ci_seed, off.n_resamples) == (
        "fake:3b", "zero_shot/single_stage", 7, "abc123", 6120, 1000)


def test_exact_mode_differs_on_spelling(tmp_path):
    answers = {**ANSWERS, EXAMPLES[0].text: ExtractionOutput(medications=[pmed("aspirin", ["81mg"], ["PO"], ["daily"])])}
    rows = score_run(make_run(tmp_path, "E1__x__casi_attr__test", answers=answers), loader=loader)
    assert c(pick(rows, "relaxed", "off").fields["dose"]) == (2, 0, 1)
    assert c(pick(rows, "exact", "off").fields["dose"]) == (1, 1, 2)


# --- collecting runs ---------------------------------------------------------------------------------

def test_collect_reports_unscorable_runs(tmp_path):
    make_run(tmp_path, "E1__good__casi_attr__test")
    make_run(tmp_path, "E1__partial__casi_attr__test__limit2", examples=EXAMPLES[:2])
    incomplete = make_run(tmp_path, "E1__incomplete__casi_attr__test")
    meta = json.loads((incomplete / "metadata.json").read_text())
    meta["ended_at"] = None
    (incomplete / "metadata.json").write_text(json.dumps(meta))
    status_ex = [ex(9, "dapsone stopped", [gmed("dapsone", status="discontinued")], source="casi_status")]
    make_run(tmp_path, "E1__noloader__casi_status__test", examples=status_ex,
             answers={status_ex[0].text: ExtractionOutput(medications=[pmed("dapsone", status="discontinued")])})

    res = collect_results(tmp_path, loader=loader)
    assert {r.run_id for r in res.rows} == {"E1__good__casi_attr__test"}
    reasons = {p.run_id: p.reason for p in res.problems}
    assert set(reasons) == {"E1__partial__casi_attr__test__limit2", "E1__incomplete__casi_attr__test",
                            "E1__noloader__casi_status__test"}
    assert "covers 2 of 3" in reasons["E1__partial__casi_attr__test__limit2"]
    assert "incomplete" in reasons["E1__incomplete__casi_attr__test"]


def test_find_runs_filters(tmp_path):
    make_run(tmp_path, "E1__a__casi_attr__test")
    make_run(tmp_path, "E3__rules__casi_attr__test", experiment="E3")
    (tmp_path / "tables").mkdir()  # output folder without metadata is ignored
    assert [p.name for p in find_runs(tmp_path)] == ["E1__a__casi_attr__test", "E3__rules__casi_attr__test"]
    assert [p.name for p in find_runs(tmp_path, experiments=["E3"])] == ["E3__rules__casi_attr__test"]
    assert find_runs(tmp_path, datasets=["casi_status"]) == []
    assert find_runs(tmp_path, split="dev") == []


def test_compare_runs(tmp_path):
    perfect = {e.text: ExtractionOutput(medications=[
        pmed(g.names[0], g.dose, g.route, g.frequency) for g in e.gold.medications]) for e in EXAMPLES}
    a = make_run(tmp_path, "E1__perfect__casi_attr__test", answers=perfect)
    b = make_run(tmp_path, "E1__worse__casi_attr__test")
    p = compare_runs(a, b, loader=loader)
    assert p.diff == pytest.approx(1.0 - 0.75)
    assert p.low <= p.diff <= p.high


# --- tables ------------------------------------------------------------------------------------------

def test_markdown_and_files(tmp_path):
    make_run(tmp_path / "runs", "E1__fake__casi_attr__test")
    make_run(tmp_path / "runs", "E3__rules__casi_attr__test", experiment="E3", system="rules", model=None,
             setting=(None, None))
    make_run(tmp_path / "runs", "E1__partial__casi_attr__test__limit2", examples=EXAMPLES[:2])
    res = collect_results(tmp_path / "runs", loader=loader)

    md = render_markdown(res.rows, res.problems, {"tables_git_commit": "abc"})
    headline = md.split("## Exact match")[0]
    assert "## Headline: relaxed match, grounding off" in headline
    assert "### casi_attr (test, n=3)" in headline
    assert "| Exp | System | Setting | drug F1 | dose F1 | route F1 | frequency F1 | micro F1 |" in headline
    assert "status F1" not in headline  # casi_attr has no status gold
    assert "| E1 | fake:3b | zero_shot · single_stage | 0.800 [" in headline
    assert "| E3 | rules (v1) | — |" in headline
    assert "66.7% | 14.3% | 0.30 |" in headline
    assert "E1__partial__casi_attr__test__limit2" in md.split("## Runs not included")[1]

    with pytest.raises(ValueError):
        markdown_table(res.rows)  # mixes modes and groundings

    write_csv(res.rows, tmp_path / "out" / "results.csv")
    write_json(res.rows, res.problems, tmp_path / "out" / "results.json", {"tables_git_commit": "abc"})
    lines = list(csv.DictReader((tmp_path / "out" / "results.csv").open()))
    assert len(lines) == 8  # 2 runs x 2 modes x 2 groundings
    assert {"drug_f1", "micro_low", "frequency_fn"} <= set(lines[0])
    doc = json.loads((tmp_path / "out" / "results.json").read_text())
    assert doc["provenance"] == {"tables_git_commit": "abc"}
    assert len(doc["rows"]) == 8 and doc["rows"][0]["ci_seed"] == 6120
    assert doc["problems"][0]["run_id"] == "E1__partial__casi_attr__test__limit2"


# --- real CASI (public): a perfect system scores 1.0 everywhere, with and without grounding ---------------

HAVE_DATA = (casi.raw_dir() / "medication_attr_dev.csv").exists()

# Gold values that a perfect system copies but the grounding check (D20 c) can't find in the note.
# casi_status_0019: gold "ARB", note says "ARBs" (token borders), so copying gold is "ungrounded".
KNOWN_UNGROUNDED_GOLD = {"casi_status": {("casi_status_0019", "ARB")}, "casi_attr": set()}


@pytest.mark.skipif(not HAVE_DATA, reason="CASI files not downloaded")
@pytest.mark.parametrize("source", ["casi_status", "casi_attr"])
def test_perfect_system_on_casi(tmp_path, source):
    from medext.pipeline.ground import is_grounded

    examples = load_examples(source, "test")
    ungrounded_gold = {(e.id, v) for e in examples for g in e.gold.medications
                       for v in [*g.names[:1], *g.dose, *g.route, *g.frequency] if not is_grounded(e.text, v)}
    assert ungrounded_gold == KNOWN_UNGROUNDED_GOLD[source]

    answers = {e.text: ExtractionOutput(medications=[
        pmed(g.names[0], g.dose, g.route, g.frequency, g.status or "active") for g in e.gold.medications])
        for e in examples}
    assert len(answers) == len(examples)  # texts are unique within a task
    run = make_run(tmp_path, f"E0__perfect__{source}__test", examples=examples, answers=answers)
    for row in score_run(run, n_resamples=1000):
        assert row.valid_output_rate == 1.0
        lost = len(ungrounded_gold) if row.grounding == "on" else 0  # an ungrounded drug drops its medication
        for f, cell in row.fields.items():
            if f in ("drug", "status"):
                assert (cell.fp, cell.fn) == (0, lost), f"{row.mode}/{row.grounding} {f}: {cell}"
            elif f == "micro":
                assert (cell.fp, cell.fn) == (0, lost * len([x for x in row.fields if x in ("drug", "status")]))
            else:
                assert (cell.fp, cell.fn) == (0, 0), f"{row.mode}/{row.grounding} {f}: {cell}"
            if not lost:
                assert cell.low == cell.high == 1.0
