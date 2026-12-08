# ==================================================================================================
# Project: Small Local LMs for Clinical Medication Extraction (NLP final project)
# Group:   Celine Isaacs, Swaroop Nayak, Akash Deep Singh, Sebastian Thomas
#
# What it does: Tests for prompted extraction (zero/few-shot, single/two-stage).
# Output: Pass/fail test results only; writes nothing outside pytest's temporary folders.
# Pipeline stage: Tests (pytest).
# ==================================================================================================
import json

import pytest

from medext.backends.base import BackendError, ExtractConfig, GenerationResult
from medext.pipeline.extract import PromptedExtractor
from medext.prompts import load_prompt_set, render_freetext
from medext.prompts.fewshot import FewShot
from medext.schema import ExtractionOutput, extraction_json_schema

CONFIG = ExtractConfig(dataset="casi_attr", seed=10, max_tokens=500, num_ctx=2048)
GOOD = json.dumps({"medications": [{"drug": "Zofran", "dose": ["4 mg"], "route": [], "frequency": [], "status": "active"}]})
NOTE = "Zofran 4 mg given."
SHOT = FewShot("casi_status_0001", "Aspirin stopped.", ExtractionOutput.model_validate({"medications": [
    {"drug": "Aspirin", "dose": [], "route": [], "frequency": [], "status": "discontinued"}]}))


def gen(text, **kw):
    return GenerationResult(text=text, latency_s=kw.pop("latency_s", 1.0), prompt_tokens=kw.pop("prompt_tokens", 100),
                            completion_tokens=kw.pop("completion_tokens", 10), meta=kw.pop("meta", {}), **kw)


class FakeBackend:
    name = "fake"

    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls = []

    def generate(self, messages, *, json_schema, config):
        self.calls.append({"messages": messages, "json_schema": json_schema, "config": config})
        r = self.responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r

    def describe(self):
        return {"system": "fake", "model": "fake:1b", "quantization": "Q4_K_M"}


def extractor(backend, prompting="zero_shot", stage="single_stage", shots=(), **kw):
    return PromptedExtractor(backend, load_prompt_set(), prompting=prompting, stage=stage, shots=shots, **kw)


# --- single stage -----------------------------------------------------------------------------------

def test_single_stage_makes_one_constrained_call():
    backend = FakeBackend(gen(GOOD))
    result = extractor(backend).extract(NOTE, CONFIG)
    assert len(backend.calls) == 1
    call = backend.calls[0]
    assert call["json_schema"] == extraction_json_schema()
    assert call["config"] == CONFIG
    assert call["messages"] == load_prompt_set().single_stage_messages(NOTE)
    assert result.valid and result.output.medications[0].drug == "Zofran"
    assert result.raw == GOOD and result.stage1 is None and result.error is None and result.retries == 0
    assert (result.latency_s, result.prompt_tokens, result.completion_tokens) == (1.0, 100, 10)


def test_few_shot_single_stage_includes_examples():
    backend = FakeBackend(gen(GOOD))
    extractor(backend, "few_shot", shots=[SHOT]).extract(NOTE, CONFIG)
    roles = [m["role"] for m in backend.calls[0]["messages"]]
    assert roles == ["system", "user", "assistant", "user"]


# --- two stage --------------------------------------------------------------------------------------

def test_two_stage_calls_freetext_then_constrained_mapping():
    stage1 = "- Zofran | dose: 4 mg | route: not stated | frequency: not stated | status: active"
    backend = FakeBackend(gen(stage1, latency_s=2.0, prompt_tokens=80, completion_tokens=20), gen(GOOD, latency_s=0.5))
    result = extractor(backend, stage="two_stage").extract(NOTE, CONFIG)
    first, second = backend.calls
    assert first["json_schema"] is None and second["json_schema"] == extraction_json_schema()
    assert first["messages"] == load_prompt_set().stage1_messages(NOTE)
    assert second["messages"] == load_prompt_set().stage2_messages(stage1)  # the answer, not the note
    assert result.stage1 == stage1 and result.raw == GOOD and result.valid
    assert result.latency_s == pytest.approx(2.5)
    assert (result.prompt_tokens, result.completion_tokens) == (180, 30)


def test_two_stage_few_shot_shows_examples_to_stage_one_only():
    backend = FakeBackend(gen("- x"), gen(GOOD))
    extractor(backend, "few_shot", "two_stage", shots=[SHOT]).extract(NOTE, CONFIG)
    first, second = backend.calls
    assert first["messages"][2] == {"role": "assistant", "content": render_freetext(SHOT.output)}
    assert len(second["messages"]) == 2


def test_prompting_and_shots_must_agree():
    with pytest.raises(ValueError):
        extractor(FakeBackend(), "few_shot")
    with pytest.raises(ValueError):
        extractor(FakeBackend(), "zero_shot", shots=[SHOT])
    with pytest.raises(ValueError):
        PromptedExtractor(FakeBackend(), load_prompt_set(), prompting="many_shot", stage="single_stage")
    with pytest.raises(ValueError):
        extractor(FakeBackend(), max_retries=2)


# --- invalid output, retries, errors ----------------------------------------------------------------

def test_invalid_output_is_reported_not_repaired():
    fenced = "```json\n" + GOOD + "\n```"
    result = extractor(FakeBackend(gen(fenced))).extract(NOTE, CONFIG)
    assert result.output is None and not result.valid and result.error and result.raw == fenced


def test_retry_uses_next_seed_and_is_logged():
    backend = FakeBackend(gen("garbage", latency_s=1.0), gen(GOOD, latency_s=3.0))
    result = extractor(backend, max_retries=1).extract(NOTE, CONFIG)
    assert result.valid and result.retries == 1 and "retried" in result.warnings
    assert [c["config"].seed for c in backend.calls] == [10, 11]
    assert result.latency_s == pytest.approx(4.0) and result.prompt_tokens == 200


def test_retry_is_attempted_once_only():
    backend = FakeBackend(gen("bad 1"), gen("bad 2"))
    result = extractor(backend, max_retries=1).extract(NOTE, CONFIG)
    assert not result.valid and result.retries == 1 and result.raw == "bad 2" and len(backend.calls) == 2


def test_no_retry_by_default():
    backend = FakeBackend(gen("bad"))
    assert extractor(backend).extract(NOTE, CONFIG).retries == 0 and len(backend.calls) == 1


def test_backend_errors_propagate_and_are_not_scored_as_invalid_output():
    with pytest.raises(BackendError):
        extractor(FakeBackend(BackendError("server down"))).extract(NOTE, CONFIG)


# --- warnings ---------------------------------------------------------------------------------------

def test_truncated_output_is_flagged():
    result = extractor(FakeBackend(gen('{"medications": [', truncated=True))).extract(NOTE, CONFIG)
    assert not result.valid and "truncated" in result.warnings


def test_context_full_is_flagged():
    result = extractor(FakeBackend(gen(GOOD, prompt_tokens=2040, meta={"context_limit": 2048}))).extract(NOTE, CONFIG)
    assert "context_full" in result.warnings
    ok = extractor(FakeBackend(gen(GOOD, prompt_tokens=500, meta={"context_limit": 2048}))).extract(NOTE, CONFIG)
    assert "context_full" not in ok.warnings


def test_cached_answers_are_flagged_so_free_calls_are_visible():
    assert "cached" in extractor(FakeBackend(gen(GOOD, meta={"cached": True}))).extract(NOTE, CONFIG).warnings
    assert "cached" not in extractor(FakeBackend(gen(GOOD))).extract(NOTE, CONFIG).warnings


def test_refusal_is_flagged_and_counts_as_invalid():
    result = extractor(FakeBackend(gen("", meta={"stop_reason": "refusal"}))).extract(NOTE, CONFIG)
    assert not result.valid and "refusal" in result.warnings
    assert "refusal" not in extractor(FakeBackend(gen(GOOD, meta={"stop_reason": "end_turn"}))).extract(NOTE, CONFIG).warnings


def test_empty_stage1_is_flagged():
    result = extractor(FakeBackend(gen("  "), gen(GOOD)), stage="two_stage").extract(NOTE, CONFIG)
    assert "stage1_empty" in result.warnings


def test_model_load_time_is_summed_so_speed_profiling_can_subtract_it():
    backend = FakeBackend(gen("- x", meta={"load_duration_s": 2.0}), gen(GOOD, meta={"load_duration_s": 0.0}))
    result = extractor(backend, stage="two_stage").extract(NOTE, CONFIG)
    assert result.load_duration_s == 2.0
    assert extractor(FakeBackend(gen(GOOD))).extract(NOTE, CONFIG).load_duration_s is None


def test_missing_token_counts_stay_none():
    backend = FakeBackend(GenerationResult(text=GOOD, latency_s=1.0))
    result = extractor(backend).extract(NOTE, CONFIG)
    assert result.prompt_tokens is None and result.completion_tokens is None


# --- metadata ---------------------------------------------------------------------------------------

def test_describe_records_prompt_and_setting():
    info = extractor(FakeBackend(), "few_shot", "two_stage", shots=[SHOT], max_retries=1).describe()
    assert info["system"] == "fake" and info["model"] == "fake:1b" and info["quantization"] == "Q4_K_M"
    assert info["prompt_version"] == "v1" and info["prompt_hash"] == load_prompt_set().sha256
    assert (info["prompting"], info["stage"], info["n_shots"], info["shot_ids"]) == ("few_shot", "two_stage", 1, ["casi_status_0001"])
    assert info["max_retries"] == 1
