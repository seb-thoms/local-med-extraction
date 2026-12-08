# ==================================================================================================
# Project: Small Local LMs for Clinical Medication Extraction (NLP final project)
# Group:   Celine Isaacs, Swaroop Nayak, Akash Deep Singh, Sebastian Thomas
#
# What it does: Tests for the cloud answer cache (answers saved and replayed, never paid twice).
# Output: Pass/fail test results only; writes nothing outside pytest's temporary folders.
# Pipeline stage: Tests (pytest).
# ==================================================================================================
"""Tests for medext.backends.cache: paid answers are saved at once and replayed instead of paid for again."""

import json

import pytest

from medext.backends.base import BackendError, ExtractConfig, GenerationResult
from medext.backends.cache import CachedBackend
from medext.backends.cloud import DatasetNotAllowed

MESSAGES = [{"role": "system", "content": "rules"}, {"role": "user", "content": "SECRET-NOTE-TEXT Zofran 4 mg"}]
SCHEMA = {"type": "object", "properties": {"medications": {"type": "array"}}}


def cfg(dataset="casi_attr", seed=42, max_tokens=500):
    return ExtractConfig(dataset=dataset, seed=seed, max_tokens=max_tokens)


class Inner:
    name = "claude"

    def __init__(self, model="m1"):
        self.model, self.calls = model, 0
        self.fail = False

    def describe(self):
        return {"system": "claude", "model": self.model, "temperature": 0}

    def generate(self, messages, *, json_schema, config):
        self.calls += 1
        if self.fail:
            raise BackendError("API down")
        return GenerationResult(text=f'{{"call": {self.calls}}}', latency_s=1.5, prompt_tokens=100, completion_tokens=20,
                                truncated=False, meta={"stop_reason": "end_turn"})


def test_second_identical_request_is_free_and_identical(tmp_path):
    inner = Inner()
    backend = CachedBackend(inner, tmp_path)
    first = backend.generate(MESSAGES, json_schema=SCHEMA, config=cfg())
    second = backend.generate(MESSAGES, json_schema=SCHEMA, config=cfg())
    third = backend.generate(MESSAGES, json_schema=SCHEMA, config=cfg())
    assert inner.calls == 1
    assert "cached" not in first.meta and second.meta["cached"] is True and third.meta["cached"] is True
    assert second.text == first.text == '{"call": 1}'
    assert (second.latency_s, second.prompt_tokens, second.completion_tokens) == (1.5, 100, 20)
    assert second.meta["stop_reason"] == "end_turn" and second.truncated is False


def test_the_cache_survives_a_new_process(tmp_path):
    CachedBackend(Inner(), tmp_path).generate(MESSAGES, json_schema=SCHEMA, config=cfg())
    again = Inner()
    result = CachedBackend(again, tmp_path).generate(MESSAGES, json_schema=SCHEMA, config=cfg())
    assert again.calls == 0 and result.meta["cached"] is True


@pytest.mark.parametrize("change", [
    {"messages": [MESSAGES[0], {"role": "user", "content": "a different note"}]},
    {"json_schema": {"type": "object"}},
    {"json_schema": None},
    {"config": cfg(max_tokens=501)},
    {"config": cfg(seed=43)},          # a retry (seed + 1) must really ask again
    {"inner": Inner(model="m2")},      # another model is another answer
])
def test_anything_that_changes_the_request_is_a_new_question(tmp_path, change):
    inner = Inner()
    CachedBackend(inner, tmp_path).generate(MESSAGES, json_schema=SCHEMA, config=cfg())
    other = change.get("inner", inner)
    backend = CachedBackend(other, tmp_path)
    backend.generate(change.get("messages", MESSAGES), json_schema=change["json_schema"] if "json_schema" in change else SCHEMA,
                     config=change.get("config", cfg()))
    assert other.calls == (2 if other is inner else 1)


def test_the_dataset_name_is_not_part_of_the_question(tmp_path):
    inner = Inner()
    backend = CachedBackend(inner, tmp_path)
    backend.generate(MESSAGES, json_schema=SCHEMA, config=cfg("casi_attr"))
    backend.generate(MESSAGES, json_schema=SCHEMA, config=cfg("mtsamples"))
    assert inner.calls == 1


@pytest.mark.parametrize("dataset", ["n2c2", "maccrobat", None])
def test_hard_rule_2_is_checked_before_the_cache_is_read(tmp_path, dataset):
    inner = Inner()
    backend = CachedBackend(inner, tmp_path)
    backend.generate(MESSAGES, json_schema=SCHEMA, config=cfg("casi_attr"))   # the answer is now on disk
    with pytest.raises(DatasetNotAllowed):
        backend.generate(MESSAGES, json_schema=SCHEMA, config=cfg(dataset))   # identical request, disallowed dataset
    assert inner.calls == 1


def test_errors_are_never_cached(tmp_path):
    inner = Inner()
    inner.fail = True
    backend = CachedBackend(inner, tmp_path)
    with pytest.raises(BackendError):
        backend.generate(MESSAGES, json_schema=SCHEMA, config=cfg())
    assert not list(tmp_path.rglob("*.json"))
    inner.fail = False
    assert backend.generate(MESSAGES, json_schema=SCHEMA, config=cfg()).text == '{"call": 2}'


def test_a_damaged_cache_file_is_ignored_and_repaired(tmp_path):
    inner = Inner()
    backend = CachedBackend(inner, tmp_path)
    backend.generate(MESSAGES, json_schema=SCHEMA, config=cfg())
    (path,) = list(tmp_path.rglob("*.json"))
    for damage in ("", "{not json", '{"text": "x"}'):
        path.write_text(damage)
        result = backend.generate(MESSAGES, json_schema=SCHEMA, config=cfg())
        assert "cached" not in result.meta
        assert json.loads(path.read_text())["text"] == result.text   # rewritten, valid again
    assert inner.calls == 4


def test_the_cache_never_stores_the_prompt_or_leaves_temp_files(tmp_path):
    CachedBackend(Inner(), tmp_path).generate(MESSAGES, json_schema=SCHEMA, config=cfg())
    files = [p for p in tmp_path.rglob("*") if p.is_file()]
    assert len(files) == 1 and files[0].suffix == ".json"
    assert "SECRET-NOTE-TEXT" not in files[0].read_text() and "rules" not in files[0].read_text()
    assert files[0].parent.name == "claude"


def test_describe_is_the_inner_describe_unchanged(tmp_path):
    inner = Inner()
    backend = CachedBackend(inner, tmp_path)
    assert backend.describe() == inner.describe() and backend.name == "claude"   # a run's fingerprint does not change
