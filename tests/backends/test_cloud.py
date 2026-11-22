"""Tests for medext.backends.cloud (a fake client stands in for the Anthropic SDK; no network)."""

from types import SimpleNamespace

import pytest

from medext.backends.base import BackendError, ExtractConfig
from medext.backends.cloud import CLOUD_ALLOWED_SOURCES, TOOL_NAME, ClaudeBackend, DatasetNotAllowed, check_dataset
from medext.schema import extraction_json_schema

MESSAGES = [
    {"role": "system", "content": "sys A"},
    {"role": "user", "content": "note 1"},
    {"role": "assistant", "content": "answer 1"},
    {"role": "user", "content": "note 2"},
]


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


def _tool_block(data):
    return SimpleNamespace(type="tool_use", name=TOOL_NAME, input=data)


def _text_block(text):
    return SimpleNamespace(type="text", text=text)


def cfg(dataset="casi_attr"):
    return ExtractConfig(dataset=dataset, max_tokens=500)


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
    client = FakeClient([_text_block("x")])
    backend = ClaudeBackend("some-model", client=client)
    with pytest.raises(DatasetNotAllowed):
        backend.generate(MESSAGES, json_schema=schema, config=cfg(dataset))
    assert client.requests == []


def test_disallowed_dataset_refused_before_client_or_key_is_touched(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(DatasetNotAllowed):  # not BackendError about the missing key
        ClaudeBackend("some-model").generate(MESSAGES, json_schema=None, config=cfg("n2c2"))


# --- requests and responses -------------------------------------------------------------------------

def test_structured_call_forces_the_tool_and_returns_its_json():
    answer = {"medications": [{"drug": "Zofran", "dose": [], "route": [], "frequency": [], "status": "active"}]}
    client = FakeClient([_tool_block(answer)], usage=(321, 17))
    schema = extraction_json_schema()
    result = ClaudeBackend("some-model", client=client).generate(MESSAGES, json_schema=schema, config=cfg())

    (request,) = client.requests
    assert request["model"] == "some-model"
    assert request["temperature"] == 0
    assert request["max_tokens"] == 500
    assert request["system"] == "sys A"
    assert [m["role"] for m in request["messages"]] == ["user", "assistant", "user"]
    assert request["tools"] == [{"name": TOOL_NAME, "description": request["tools"][0]["description"], "input_schema": schema}]
    assert request["tool_choice"] == {"type": "tool", "name": TOOL_NAME}
    assert "thinking" not in request
    assert result.text == '{"medications": [{"drug": "Zofran", "dose": [], "route": [], "frequency": [], "status": "active"}]}'
    assert (result.prompt_tokens, result.completion_tokens) == (321, 17)
    assert result.truncated is False


def test_free_text_call_sends_no_tools():
    client = FakeClient([_text_block("- Lisinopril "), _text_block("| dose: 10 mg")])
    result = ClaudeBackend("m", client=client).generate(MESSAGES, json_schema=None, config=cfg("mtsamples"))
    assert "tools" not in client.requests[0] and "tool_choice" not in client.requests[0]
    assert result.text == "- Lisinopril | dose: 10 mg"


def test_no_system_message_means_no_system_field():
    client = FakeClient([_text_block("ok")])
    ClaudeBackend("m", client=client).generate([{"role": "user", "content": "hi"}], json_schema=None, config=cfg())
    assert "system" not in client.requests[0]


def test_max_tokens_stop_is_flagged_as_truncated():
    client = FakeClient([_text_block("cut off")], stop_reason="max_tokens")
    assert ClaudeBackend("m", client=client).generate(MESSAGES, json_schema=None, config=cfg()).truncated is True


def test_missing_tool_call_is_an_error():
    client = FakeClient([_text_block("I refuse to use tools")])
    with pytest.raises(BackendError, match="forced tool"):
        ClaudeBackend("m", client=client).generate(MESSAGES, json_schema=extraction_json_schema(), config=cfg())


def test_sdk_errors_are_wrapped():
    client = FakeClient([])
    client.messages.create = lambda **kw: (_ for _ in ()).throw(RuntimeError("rate limited"))
    with pytest.raises(BackendError, match="rate limited"):
        ClaudeBackend("m", client=client).generate(MESSAGES, json_schema=None, config=cfg())


# --- configuration ----------------------------------------------------------------------------------

@pytest.mark.parametrize("model", ["", "   "])
def test_model_is_required(model):
    with pytest.raises(ValueError, match="SPEC §13"):
        ClaudeBackend(model)


def test_missing_api_key_is_a_clear_error(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(BackendError, match="ANTHROPIC_API_KEY"):
        ClaudeBackend("m").generate(MESSAGES, json_schema=None, config=cfg())


def test_describe():
    info = ClaudeBackend("some-model").describe()
    assert info["system"] == "claude" and info["model"] == "some-model" and info["quantization"] is None
