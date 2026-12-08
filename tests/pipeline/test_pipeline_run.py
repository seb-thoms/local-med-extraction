# ==================================================================================================
# Project: Small Local LMs for Clinical Medication Extraction (NLP final project)
# Group:   Celine Isaacs, Swaroop Nayak, Akash Deep Singh, Sebastian Thomas
#
# What it does: Tests for running and resuming a run, and loading predictions.
# Output: Pass/fail test results only; writes nothing outside pytest's temporary folders.
# Pipeline stage: Tests (pytest).
# ==================================================================================================
import json

import pytest

from medext.backends.base import BackendError, ExtractConfig, ExtractResult
from medext.eval.scorer import score_dataset
from medext.pipeline.run import (
    RunMismatch,
    RunSettings,
    load_metadata,
    load_predictions,
    load_records,
    run_dataset,
    run_example,
)
from medext.schema import Example, ExtractionOutput

ENV = {"git_commit": "abc123", "git_dirty": False, "hardware": {"cpu": "test"}}
ZOFRAN = {"drug": "Zofran", "dose": ["4 mg"], "route": ["IV"], "frequency": ["q8h"], "status": "active"}
ASPIRIN = {"drug": "Aspirin", "dose": [], "route": [], "frequency": [], "status": "discontinued"}


def example(i, text, meds, source="casi_attr", split="test"):
    fields = ["drug", "dose", "route", "frequency", "status"]
    return Example.model_validate({
        "id": f"{source}_{i:04d}", "source": source, "split": split, "text": text, "gold_fields": fields,
        "gold": {"medications": [{"names": [m["drug"]], **{k: m[k] for k in ("dose", "route", "frequency", "status")}} for m in meds]},
    })


def output(*meds):
    return ExtractionOutput.model_validate({"medications": list(meds)})


class FakeExtractor:
    """Answers from a dict {note text: ExtractionOutput | None (invalid) | Exception}."""

    def __init__(self, answers, info=None):
        self.answers, self.calls, self.configs = answers, [], []
        self.info = info or {"system": "fake", "model": "fake:1b", "quantization": "Q4_K_M", "prompt_version": "v1",
                             "prompt_hash": "h", "prompting": "zero_shot", "stage": "single_stage", "n_shots": 0,
                             "shot_ids": [], "max_retries": 0}

    def describe(self):
        return dict(self.info)

    def extract(self, text, config):
        self.calls.append(text)
        self.configs.append(config)
        answer = self.answers[text]
        if isinstance(answer, Exception):
            raise answer
        raw = "" if answer is None else json.dumps(answer.model_dump())
        return ExtractResult(output=answer, raw=raw if answer else "garbage", latency_s=0.5,
                             error=None if answer else "bad json", prompt_tokens=10, completion_tokens=5)


def settings(run_id="E1__fake__zero_shot__single_stage__casi_attr__test", **kw):
    return RunSettings(run_id=run_id, experiment="E1", config=ExtractConfig(seed=1, num_ctx=2048, max_tokens=300), **kw)


QUIET = lambda line: None  # noqa: E731


# --- run_example ------------------------------------------------------------------------------------

def test_valid_example_record():
    text = "Zofran 4 mg IV q8h given."
    ex = example(1, text, [ZOFRAN])
    ext = FakeExtractor({text: output({**ZOFRAN, "route": ["intravenous"]})})
    rec = run_example(ex, ext, settings())
    assert rec.valid and rec.parsed["medications"][0]["route"] == ["intravenous"]
    assert rec.grounded["medications"][0]["route"] == []          # "intravenous" is not in the note
    assert [(u["field"], u["value"]) for u in rec.ungrounded] == [("route", "intravenous")]
    assert rec.n_values == 4 and rec.n_chunks == 1 and rec.chunks_invalid == 0
    assert rec.chunks[0]["start"] == 0 and rec.chunks[0]["end"] == len(text)
    assert "load_duration_s" in rec.chunks[0]
    assert (rec.prompt_tokens, rec.completion_tokens, rec.latency_s) == (10, 5, 0.5)
    assert type(rec).from_json(rec.to_json()) == rec


def test_extractor_receives_the_dataset_name_per_example():
    # The Claude backend's allowlist relies on this: the dataset comes from the example, not from the config.
    ex = example(1, "Zofran.", [ZOFRAN], source="mtsamples")
    ext = FakeExtractor({"Zofran.": output(ZOFRAN)})
    run_example(ex, ext, settings())
    assert ext.configs[0].dataset == "mtsamples" and ext.configs[0].seed == 1 and ext.configs[0].num_ctx == 2048


def test_multi_chunk_example_is_merged_and_grounded_on_the_whole_note():
    l1, l2 = "Zofran 4 mg IV q8h was started.\n", "Aspirin was stopped.\n"
    text = l1 + l2
    ex = example(1, text, [ZOFRAN, ASPIRIN])
    # chunk 2 also lists Zofran (without values): it is merged into chunk 1's entry, and "Zofran" is grounded
    # because grounding looks at the whole note, not at the chunk.
    ext = FakeExtractor({
        l1: output(ZOFRAN),
        l2: output(ASPIRIN, {**ZOFRAN, "dose": [], "route": [], "frequency": []}),
    })
    rec = run_example(ex, ext, settings(chunk_max_chars=len(l1), chunk_overlap_chars=0))
    assert rec.valid and rec.n_chunks == 2
    assert [m["drug"] for m in rec.parsed["medications"]] == ["Zofran", "Aspirin"]
    assert rec.parsed["medications"][0]["dose"] == ["4 mg"]       # merged across chunks, no duplicate Zofran
    assert rec.ungrounded == []
    assert [(c["start"], c["end"]) for c in rec.chunks] == [(0, len(l1)), (len(l1), len(text))]


def test_one_invalid_chunk_makes_the_example_invalid_but_keeps_the_evidence():
    s1, s2 = "Zofran 4 mg IV q8h was started. ", "Aspirin was stopped."
    ex = example(1, s1 + s2, [ZOFRAN, ASPIRIN])
    ext = FakeExtractor({s1: output(ZOFRAN), s2: None})
    rec = run_example(ex, ext, settings(chunk_max_chars=len(s1), chunk_overlap_chars=0))
    assert not rec.valid and rec.parsed is None and rec.grounded is None
    assert rec.chunks_invalid == 1 and rec.chunks[1]["raw"] == "garbage" and rec.chunks[1]["error"] == "bad json"


# --- run_dataset, scoring hand-off ------------------------------------------------------------------

def three_examples():
    texts = ["Zofran 4 mg IV q8h.", "Aspirin was stopped.", "No drugs here."]
    return texts, [example(0, texts[0], [ZOFRAN]), example(1, texts[1], [ASPIRIN]), example(2, texts[2], [])]


def test_run_writes_spec_section_9_files_and_feeds_the_scorer(tmp_path):
    texts, exs = three_examples()
    ext = FakeExtractor({texts[0]: output(ZOFRAN), texts[1]: output({**ASPIRIN, "dose": ["81 mg"]}), texts[2]: None})
    run_dir = run_dataset(exs, ext, settings(), runs_dir=tmp_path, env=ENV, log=QUIET)

    meta = load_metadata(run_dir)
    for key in ("run_id", "system", "model", "quantization", "prompt_version", "setting", "dataset", "split", "seed",
                "git_commit", "hardware", "started_at", "ended_at"):  # SPEC §9
        assert meta[key] is not None, key
    assert (meta["setting"], meta["dataset"], meta["split"], meta["n_examples"], meta["n_done"]) == (
        "zero_shot/single_stage", "casi_attr", "test", 3, 3)
    assert meta["summary"]["n_valid"] == 2 and meta["summary"]["valid_output_rate"] == pytest.approx(2 / 3)
    assert meta["summary"]["n_ungrounded"] == 1  # "81 mg" is not in the note

    assert [r.id for r in load_records(run_dir)] == [e.id for e in exs]

    raw = score_dataset(exs, load_predictions(run_dir), "relaxed")
    grounded = score_dataset(exs, load_predictions(run_dir, grounded=True), "relaxed")
    assert raw.n_valid == 2 and raw.valid_output_rate == pytest.approx(2 / 3)
    assert raw.per_field["dose"].fp == 1 and grounded.per_field["dose"].fp == 0   # grounding on/off differ as intended
    assert load_predictions(run_dir)[exs[2].id] is None                            # invalid -> None for the scorer


def test_no_note_text_is_stored(tmp_path):
    secret = "UNIQUE-NOTE-TOKEN-98765"
    ex = example(0, f"Zofran 4 mg IV q8h. {secret}", [ZOFRAN])
    ext = FakeExtractor({ex.text: output(ZOFRAN)})
    run_dir = run_dataset([ex], ext, settings(), runs_dir=tmp_path, env=ENV, log=QUIET)
    for file in run_dir.iterdir():
        assert secret not in file.read_text()


def test_progress_lines_contain_ids_not_text(tmp_path):
    texts, exs = three_examples()
    lines = []
    ext = FakeExtractor({texts[0]: output(ZOFRAN), texts[1]: output(ASPIRIN), texts[2]: output()})
    run_dataset(exs, ext, settings(), runs_dir=tmp_path, env=ENV, log=lines.append)
    assert len(lines) == 3 and all(e.id in l for e, l in zip(exs, lines))
    assert not any("Zofran" in l or "Aspirin" in l for l in lines)


# --- resume -----------------------------------------------------------------------------------------

def test_interrupted_run_resumes_without_redoing_or_duplicating(tmp_path):
    texts, exs = three_examples()
    answers = {texts[0]: output(ZOFRAN), texts[1]: BackendError("ollama died"), texts[2]: output()}
    ext = FakeExtractor(answers)
    with pytest.raises(BackendError):
        run_dataset(exs, ext, settings(), runs_dir=tmp_path, env=ENV, log=QUIET)
    run_dir = tmp_path / settings().run_id
    assert [r.id for r in load_records(run_dir)] == [exs[0].id]
    assert load_metadata(run_dir)["ended_at"] is None
    with pytest.raises(RunMismatch, match="incomplete"):
        load_predictions(run_dir)

    answers[texts[1]] = output(ASPIRIN)  # server is back
    ext2 = FakeExtractor(answers)
    run_dataset(exs, ext2, settings(), runs_dir=tmp_path, env={**ENV, "git_commit": "def456"}, log=QUIET)
    assert ext2.calls == [texts[1], texts[2]]                                   # the finished example was not redone
    assert [r.id for r in load_records(run_dir)] == [e.id for e in exs]
    meta = load_metadata(run_dir)
    assert meta["ended_at"] is not None and meta["resumed"][0]["git_commit"] == "def456"
    assert len(load_predictions(run_dir)) == 3


def test_half_written_last_line_is_dropped_on_resume(tmp_path):
    texts, exs = three_examples()
    answers = {texts[0]: output(ZOFRAN), texts[1]: BackendError("x"), texts[2]: output()}
    with pytest.raises(BackendError):
        run_dataset(exs, FakeExtractor(answers), settings(), runs_dir=tmp_path, env=ENV, log=QUIET)
    pred = tmp_path / settings().run_id / "predictions.jsonl"
    pred.write_text(pred.read_text() + '{"id": "casi_attr_0001", "sou')       # crash mid-write
    answers[texts[1]] = output(ASPIRIN)
    run_dataset(exs, FakeExtractor(answers), settings(), runs_dir=tmp_path, env=ENV, log=QUIET)
    assert [r.id for r in load_records(tmp_path / settings().run_id)] == [e.id for e in exs]


def test_completed_run_is_not_rerun(tmp_path):
    texts, exs = three_examples()
    answers = {texts[0]: output(ZOFRAN), texts[1]: output(ASPIRIN), texts[2]: output()}
    run_dataset(exs, FakeExtractor(answers), settings(), runs_dir=tmp_path, env=ENV, log=QUIET)
    again = FakeExtractor(answers)
    lines = []
    run_dataset(exs, again, settings(), runs_dir=tmp_path, env=ENV, log=lines.append)
    assert again.calls == [] and "already complete" in lines[0]


def test_different_setup_is_refused_and_force_starts_over(tmp_path):
    texts, exs = three_examples()
    answers = {texts[0]: output(ZOFRAN), texts[1]: output(ASPIRIN), texts[2]: output()}
    run_dataset(exs, FakeExtractor(answers), settings(), runs_dir=tmp_path, env=ENV, log=QUIET)
    other_model = FakeExtractor(answers, info={**FakeExtractor({}).info, "model": "fake:3b"})
    with pytest.raises(RunMismatch, match="different setup"):
        run_dataset(exs, other_model, settings(), runs_dir=tmp_path, env=ENV, log=QUIET)
    with pytest.raises(RunMismatch):
        run_dataset(exs[:2], FakeExtractor(answers), settings(), runs_dir=tmp_path, env=ENV, log=QUIET)
    with pytest.raises(RunMismatch):
        run_dataset(exs, FakeExtractor(answers), settings(chunk_max_chars=500), runs_dir=tmp_path, env=ENV, log=QUIET)
    run_dataset(exs, other_model, settings(), runs_dir=tmp_path, env=ENV, log=QUIET, force=True)
    assert load_metadata(tmp_path / settings().run_id)["model"] == "fake:3b"


def test_damage_in_the_middle_of_the_file_is_an_error(tmp_path):
    texts, exs = three_examples()
    answers = {texts[0]: output(ZOFRAN), texts[1]: BackendError("x"), texts[2]: output()}
    with pytest.raises(BackendError):
        run_dataset(exs, FakeExtractor(answers), settings(), runs_dir=tmp_path, env=ENV, log=QUIET)
    pred = tmp_path / settings().run_id / "predictions.jsonl"
    pred.write_text("garbage\n" + pred.read_text())
    answers[texts[1]] = output(ASPIRIN)
    with pytest.raises(RunMismatch, match="damaged"):
        run_dataset(exs, FakeExtractor(answers), settings(), runs_dir=tmp_path, env=ENV, log=QUIET)


# --- input checks -----------------------------------------------------------------------------------

def test_input_validation(tmp_path):
    texts, exs = three_examples()
    ext = FakeExtractor({})
    with pytest.raises(ValueError):
        run_dataset([], ext, settings(), runs_dir=tmp_path, env=ENV, log=QUIET)
    mixed = [exs[0], example(1, "x", [], source="mtsamples")]
    with pytest.raises(ValueError, match="one dataset"):
        run_dataset(mixed, ext, settings(), runs_dir=tmp_path, env=ENV, log=QUIET)
    with pytest.raises(ValueError, match="duplicate"):
        run_dataset([exs[0], exs[0]], ext, settings(), runs_dir=tmp_path, env=ENV, log=QUIET)
    for bad in ("../escape", "a/b", "with space", ""):
        with pytest.raises(ValueError):
            RunSettings(run_id=bad, experiment="E1")


# --- credits are never lost or paid twice ---------------------------------------------------------------------

def test_force_moves_the_old_results_aside_instead_of_deleting_them(tmp_path):
    texts, exs = three_examples()
    answers = {texts[0]: output(ZOFRAN), texts[1]: output(ASPIRIN), texts[2]: output()}
    run_dataset(exs, FakeExtractor(answers), settings(), runs_dir=tmp_path, env=ENV, log=QUIET)
    before = (tmp_path / settings().run_id / "predictions.jsonl").read_text()
    lines = []
    run_dataset(exs, FakeExtractor(answers), settings(), runs_dir=tmp_path, env=ENV, log=lines.append, force=True)
    (archived,) = list((tmp_path / "_discarded").iterdir())
    assert archived.name.startswith(settings().run_id + "__")
    assert (archived / "predictions.jsonl").read_text() == before and (archived / "metadata.json").exists()
    assert any("previous results kept in" in line for line in lines)
    assert len(load_records(tmp_path / settings().run_id)) == 3                    # and the new run is complete


def test_the_table_builder_never_mistakes_archives_or_cache_for_runs(tmp_path):
    from medext.eval.results import find_runs

    texts, exs = three_examples()
    answers = {texts[0]: output(ZOFRAN), texts[1]: output(ASPIRIN), texts[2]: output()}
    run_dataset(exs, FakeExtractor(answers), settings(), runs_dir=tmp_path, env=ENV, log=QUIET)
    run_dataset(exs, FakeExtractor(answers), settings(), runs_dir=tmp_path, env=ENV, log=QUIET, force=True)
    (tmp_path / "_cache" / "claude").mkdir(parents=True)
    (tmp_path / "_cache" / "claude" / "abc.json").write_text("{}")
    assert [d.name for d in find_runs(tmp_path)] == [settings().run_id]


class PaidBackend:
    """A stand-in for a paid API: answers by the note in the prompt and counts every call (every call costs credits)."""

    name = "claude"

    def __init__(self):
        self.calls = 0

    def describe(self):
        return {"system": "claude", "model": "paid-model", "quantization": None}

    def generate(self, messages, *, json_schema, config):
        from medext.backends.base import GenerationResult

        self.calls += 1
        note = messages[-1]["content"]
        meds = [ZOFRAN] if "Zofran" in note else [ASPIRIN] if "Aspirin" in note else []
        return GenerationResult(text=json.dumps({"medications": meds}), latency_s=0.1, prompt_tokens=50, completion_tokens=10)


def test_a_small_test_run_then_the_full_run_pays_only_for_the_new_notes(tmp_path):
    from medext.backends.cache import CachedBackend
    from medext.pipeline.extract import PromptedExtractor
    from medext.prompts import load_prompt_set

    texts, exs = three_examples()
    paid = PaidBackend()

    def extractor():
        return PromptedExtractor(CachedBackend(paid, tmp_path / "_cache"), load_prompt_set(), prompting="zero_shot",
                                 stage="single_stage")

    run_dataset(exs[:1], extractor(), settings("T__limit1"), runs_dir=tmp_path, env=ENV, log=QUIET)   # the 1-note test
    assert paid.calls == 1
    run_dataset(exs, extractor(), settings("T__full"), runs_dir=tmp_path, env=ENV, log=QUIET)         # the full run
    assert paid.calls == 3                                                    # only the 2 new notes were paid for
    full = {r.id: r for r in load_records(tmp_path / "T__full")}
    assert "cached" in full[exs[0].id].warnings and "cached" not in full[exs[1].id].warnings
    # re-running everything from scratch (force) costs nothing at all, and gives the same answers
    before = {r.id: r.parsed for r in load_records(tmp_path / "T__full")}
    run_dataset(exs, extractor(), settings("T__full"), runs_dir=tmp_path, env=ENV, log=QUIET, force=True)
    assert paid.calls == 3
    assert {r.id: r.parsed for r in load_records(tmp_path / "T__full")} == before
