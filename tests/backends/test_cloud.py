# ==================================================================================================
# Project: Small Local LMs for Clinical Medication Extraction (NLP final project)
# Group:   Celine Isaacs, Swaroop Nayak, Akash Deep Singh, Sebastian Thomas
#
# What it does: Tests for the Claude API backend, with a fake client (no network).
# Output: Pass/fail test results only; writes nothing outside pytest's temporary folders.
# Pipeline stage: Tests (pytest).
# ==================================================================================================
"""Tests for medext.backends.cloud (a fake client stands in for the Anthropic SDK; no network)."""

import json
from types import SimpleNamespace

import pytest

from medext.backends.base import BackendError, ExtractConfig
from medext.backends.cloud import (
    CLOUD_ALLOWED_SOURCES,
    ClaudeBackend,
    DatasetNotAllowed,
    check_dataset,
    rejects_sampling,
    to_api_schema,
)
from medext.schema import extraction_json_schema

MESSAGES = [
    {"role": "system", "content": "sys A"},
    {"role": "user", "content": "note 1"},
    {"role": "assistant", "content": "answer 1"},
    {"role": "user", "content": "note 2"},
]
ANSWER = {"medications": [{"drug": "Zofran", "dose": [], "route": [], "frequency": [], "status": "active"}]}


class FakeClient:
    """Mimics `client.messages.create(**request)`; records every request."""

    def __init__(self, content, stop_reason="end_turn", usage=(50, 8)):
        self.requests = []
        self._response = SimpleNamespace(
            content=content, stop_reason=stop_reason, usage=SimpleNamespace(input_tokens=usage[0], output_tokens=usage[1])
        )
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **request):
        self.requests.append(request)
        return self._response


def text_block(text):
    return SimpleNamespace(type="text", text=text)


def thinking_block():
    return SimpleNamespace(type="thinking", thinking="", signature="sig")


def cfg(dataset="casi_attr"):
    return ExtractConfig(dataset=dataset, max_tokens=500)


def call(backend_kwargs=None, model="claude-sonnet-4-6", schema=True, content=None, **client_kwargs):
    client = FakeClient(content or [text_block(json.dumps(ANSWER))], **client_kwargs)
    backend = ClaudeBackend(model, client=client, **(backend_kwargs or {}))
    result = backend.generate(MESSAGES, json_schema=extraction_json_schema() if schema else None, config=cfg())
    return client.requests[0], result


# --- hard rule 2: dataset allowlist -----------------------------------------------------------------

@pytest.mark.parametrize("source", ["casi_status", "casi_attr", "mtsamples", "perturbation"])
def test_public_sources_allowed(source):
    assert check_dataset(source) in {"casi", "mtsamples", "perturbation"}


@pytest.mark.parametrize("source", ["n2c2", "maccrobat", "asclepius", "casi", "CASI_ATTR", "", "n2c2_train", None])
def test_everything_else_refused(source):
    with pytest.raises(DatasetNotAllowed):
        check_dataset(source)


def test_allowlist_matches_spec_families():
    assert set(CLOUD_ALLOWED_SOURCES.values()) == {"casi", "mtsamples", "perturbation"}


@pytest.mark.parametrize("dataset", ["n2c2", "maccrobat", None])
@pytest.mark.parametrize("schema", [None, extraction_json_schema()])
def test_disallowed_dataset_never_reaches_the_client(dataset, schema):
    client = FakeClient([text_block("x")])
    backend = ClaudeBackend("some-model", client=client)
    with pytest.raises(DatasetNotAllowed):
        backend.generate(MESSAGES, json_schema=schema, config=cfg(dataset))
    assert client.requests == []


def test_disallowed_dataset_refused_before_client_or_key_is_touched(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(DatasetNotAllowed):  # not BackendError about the missing key
        ClaudeBackend("some-model").generate(MESSAGES, json_schema=None, config=cfg("n2c2"))


# --- structured output (D26): output_config.format, no forced tool use ------------------------------

def test_structured_call_uses_output_config_format_and_no_tools():
    request, result = call(schema=True)
    assert "tools" not in request and "tool_choice" not in request  # forced tool use is a 400 on Opus/Sonnet 5.5
    fmt = request["extra_body"]["output_config"]["format"]
    assert fmt == {"type": "json_schema", "schema": to_api_schema(extraction_json_schema())}
    assert request["model"] == "claude-sonnet-4-6" and request["max_tokens"] == 500
    assert request["system"] == "sys A"
    assert [m["role"] for m in request["messages"]] == ["user", "assistant", "user"]
    assert json.loads(result.text) == ANSWER
    assert (result.prompt_tokens, result.completion_tokens) == (50, 8) and result.truncated is False


def test_free_text_call_sends_no_format_and_no_extra_body():
    request, result = call(schema=False, content=[text_block("- Lisinopril "), text_block("| dose: 10 mg")])
    assert "extra_body" not in request
    assert result.text == "- Lisinopril | dose: 10 mg"


def test_no_system_message_means_no_system_field():
    client = FakeClient([text_block("ok")])
    ClaudeBackend("m", client=client).generate([{"role": "user", "content": "hi"}], json_schema=None, config=cfg())
    assert "system" not in client.requests[0]


def test_thinking_blocks_in_the_response_are_skipped_by_type():
    request, result = call(content=[thinking_block(), text_block(json.dumps(ANSWER)), thinking_block()])
    assert json.loads(result.text) == ANSWER


def test_refusal_and_truncation_are_reported_not_raised():
    _, refused = call(content=[text_block("")], stop_reason="refusal")
    assert refused.text == "" and refused.meta["stop_reason"] == "refusal" and refused.truncated is False
    _, cut = call(content=[thinking_block()], stop_reason="max_tokens")  # thinking used the whole budget
    assert cut.text == "" and cut.truncated is True


# --- the schema sent to the API ---------------------------------------------------------------------

def _walk(node):
    yield node
    if isinstance(node, dict):
        for v in node.values():
            yield from _walk(v)
    elif isinstance(node, list):
        for v in node:
            yield from _walk(v)


def test_generated_schema_is_sent_self_contained_and_without_unsupported_keywords():
    sent = to_api_schema(extraction_json_schema())
    text = json.dumps(sent)
    assert "$ref" not in text and "$defs" not in text and "minLength" not in text
    med = sent["properties"]["medications"]["items"]
    assert set(med["required"]) == {"drug", "dose", "route", "frequency", "status"}
    assert med["properties"]["status"]["enum"] == ["active", "discontinued", "neither"]
    assert extraction_json_schema() == extraction_json_schema()  # the generated schema itself was not modified


def test_conversion_touches_keywords_only_never_property_names():
    schema = {"type": "object", "properties": {"minLength": {"type": "string", "minLength": 2}, "n": {"type": "integer", "minimum": 0}},
              "required": ["minLength"], "additionalProperties": False}
    assert to_api_schema(schema) == {"type": "object", "properties": {"minLength": {"type": "string"}, "n": {"type": "integer"}},
                                     "required": ["minLength"], "additionalProperties": False}


def test_refs_with_siblings_are_inlined_and_bad_refs_rejected():
    schema = {"$defs": {"A": {"type": "string", "minLength": 1}}, "type": "object",
              "properties": {"x": {"$ref": "#/$defs/A", "description": "d"}}}
    assert to_api_schema(schema)["properties"]["x"] == {"type": "string", "description": "d"}
    with pytest.raises(ValueError):
        to_api_schema({"type": "object", "properties": {"x": {"$ref": "#/$defs/Missing"}}})
    with pytest.raises(ValueError):  # recursive
        to_api_schema({"$defs": {"A": {"type": "object", "properties": {"a": {"$ref": "#/$defs/A"}}}}, "$ref": "#/$defs/A"})


# --- decoding controls differ by model, and are recorded (hard rule 6, D26) ----------------------------

@pytest.mark.parametrize("model, sends", [
    ("claude-opus-5-5", False), ("claude-sonnet-5-5", False), ("claude-haiku-5-5", False), ("claude-fable-5-2", False),
    ("claude-mythos-5-2", False), ("claude-opus-4-8", False), ("claude-opus-4-7", False),
    ("claude-opus-4-6", True), ("claude-sonnet-4-6", True), ("claude-haiku-4-5-20251001", True), ("some-future-model", True),
])
def test_temperature_zero_only_where_the_model_accepts_it(model, sends):
    assert rejects_sampling(model) is (not sends)
    request, _ = call(model=model)
    assert ("temperature" in request) is sends
    if sends:
        assert request["temperature"] == 0
    info = ClaudeBackend(model).describe()
    assert info["temperature"] == (0 if sends else "api default (not controllable on this model)")


def test_temperature_can_be_overridden_either_way():
    assert call(model="claude-opus-5-5", backend_kwargs={"temperature": "zero"})[0]["temperature"] == 0
    assert "temperature" not in call(model="claude-sonnet-4-6", backend_kwargs={"temperature": "omit"})[0]


def test_thinking_default_sends_nothing_and_disabled_goes_in_extra_body():
    request, _ = call(schema=False)
    assert "thinking" not in request and "extra_body" not in request
    request, _ = call(schema=False, backend_kwargs={"thinking": "disabled"})
    assert request["extra_body"] == {"thinking": {"type": "disabled"}}
    assert "thinking" not in request  # not a top-level kwarg: old SDK versions would reject it


def test_effort_goes_into_output_config_next_to_the_format():
    request, _ = call(backend_kwargs={"effort": "low"})
    assert request["extra_body"]["output_config"]["effort"] == "low"
    assert request["extra_body"]["output_config"]["format"]["type"] == "json_schema"
    request, _ = call(schema=False, backend_kwargs={"effort": "high"})
    assert request["extra_body"] == {"output_config": {"effort": "high"}}


def test_describe_records_what_was_used():
    info = ClaudeBackend("claude-opus-5-5", thinking="default", effort="medium").describe()
    assert info["system"] == "claude" and info["model"] == "claude-opus-5-5" and info["quantization"] is None
    assert (info["thinking"], info["effort"]) == ("model default", "medium")
    assert ClaudeBackend("claude-haiku-5-5", thinking="disabled").describe()["thinking"] == "disabled"
    assert ClaudeBackend("claude-sonnet-4-6").describe()["effort"] == "model default"


# --- errors -----------------------------------------------------------------------------------------

@pytest.mark.parametrize("message, hint", [
    ("temperature: non-default values are not supported", 'temperature = "omit"'),
    ('"thinking.type.disabled" is not supported for this model', 'thinking = "default"'),
    ('tool_choice: type "tool" and "any" are not supported', "structured outputs"),
])
def test_sdk_errors_are_wrapped_with_the_fix(message, hint):
    client = FakeClient([])
    client.messages.create = lambda **kw: (_ for _ in ()).throw(RuntimeError(message))
    with pytest.raises(BackendError, match="Claude API call failed") as e:
        ClaudeBackend("m", client=client).generate(MESSAGES, json_schema=None, config=cfg())
    assert hint in str(e.value)


def test_unrelated_sdk_errors_have_no_hint():
    client = FakeClient([])
    client.messages.create = lambda **kw: (_ for _ in ()).throw(RuntimeError("rate limited"))
    with pytest.raises(BackendError, match="rate limited") as e:
        ClaudeBackend("m", client=client).generate(MESSAGES, json_schema=None, config=cfg())
    assert "set `" not in str(e.value)


@pytest.mark.parametrize("model", ["", "   "])
def test_model_is_required(model):
    with pytest.raises(ValueError, match="SPEC §13"):
        ClaudeBackend(model)


@pytest.mark.parametrize("kwargs", [{"temperature": "0"}, {"thinking": "off"}, {"effort": "extreme"}])
def test_invalid_options_rejected(kwargs):
    with pytest.raises(ValueError):
        ClaudeBackend("m", **kwargs)


def test_missing_api_key_is_a_clear_error(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(BackendError, match="ANTHROPIC_API_KEY"):
        ClaudeBackend("m").generate(MESSAGES, json_schema=None, config=cfg())
