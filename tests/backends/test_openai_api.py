# ==================================================================================================
# Project: Small Local LMs for Clinical Medication Extraction (NLP final project)
# Group:   Celine Isaacs, Swaroop Nayak, Akash Deep Singh, Sebastian Thomas
#
# What it does: Tests for the OpenAI API backend, with a fake transport and a loopback server (no
#               real API).
# Output: Pass/fail test results only; writes nothing outside pytest's temporary folders.
# Pipeline stage: Tests (pytest).
# ==================================================================================================
"""Tests for medext.backends.openai_api (a fake transport, plus real HTTP against a loopback server; no real API)."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from medext.backends.base import BackendError, ExtractConfig
from medext.backends.cache import CachedBackend
from medext.backends.cloud import DatasetNotAllowed
from medext.backends.openai_api import (
    OPENAI_BASE_URL,
    ApiHttpError,
    ApiNetworkError,
    OpenAIBackend,
    rejects_sampling,
)
from medext.schema import extraction_json_schema

MESSAGES = [{"role": "system", "content": "rules"}, {"role": "user", "content": "note 1"}]
ANSWER = {"medications": [{"drug": "Zofran", "dose": [], "route": [], "frequency": [], "status": "active"}]}


def cfg(dataset="casi_attr", max_tokens=500):
    return ExtractConfig(dataset=dataset, max_tokens=max_tokens)


def reply(content=None, finish="stop", refusal=None, usage=(120, 30)):
    message = {"role": "assistant", "content": json.dumps(ANSWER) if content is None else content}
    if refusal:
        message["refusal"] = refusal
    return {"choices": [{"message": message, "finish_reason": finish}],
            "usage": {"prompt_tokens": usage[0], "completion_tokens": usage[1]}}


class FakeTransport:
    """Plays a script of replies or exceptions, recording every request."""

    def __init__(self, *script):
        self.script, self.requests = list(script), []

    def __call__(self, url, headers, payload, timeout_s):
        self.requests.append((url, headers, payload, timeout_s))
        item = self.script.pop(0) if len(self.script) > 1 else self.script[0]
        if isinstance(item, Exception):
            raise item
        return item


def backend(*script, model="gpt-5.1", sleeps=None, **kw):
    transport = FakeTransport(*(script or (reply(),)))
    sleeps = sleeps if sleeps is not None else []
    return OpenAIBackend(model, transport=transport, sleep=sleeps.append, **kw), transport, sleeps


def call(b, schema=True, dataset="casi_attr"):
    return b.generate(MESSAGES, json_schema=extraction_json_schema() if schema else None, config=cfg(dataset))


# --- hard rule 2 ------------------------------------------------------------------------------------

@pytest.mark.parametrize("dataset", ["n2c2", "maccrobat", None])
def test_disallowed_dataset_is_refused_before_the_key_or_the_network_is_touched(monkeypatch, dataset):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    b, transport, _ = backend()
    with pytest.raises(DatasetNotAllowed):  # not BackendError about the missing key
        call(b, dataset=dataset)
    assert transport.requests == []


def test_missing_api_key_is_a_clear_error_and_sends_nothing(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    b, transport, _ = backend()
    with pytest.raises(BackendError, match="OPENAI_API_KEY"):
        call(b)
    assert transport.requests == []


# --- request shape ----------------------------------------------------------------------------------

def test_structured_request(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    b, transport, _ = backend(model="gpt-5.1")
    result = call(b)
    (url, headers, body, _), = transport.requests
    assert url == f"{OPENAI_BASE_URL}/chat/completions"
    assert headers["Authorization"] == "Bearer test-key" and headers["Content-Type"] == "application/json"
    assert body["model"] == "gpt-5.1" and body["messages"] == MESSAGES
    assert body["max_completion_tokens"] == 500 and "max_tokens" not in body       # gpt-5.x rejects max_tokens
    assert "seed" not in body and "reasoning_effort" not in body
    fmt = body["response_format"]
    assert fmt["type"] == "json_schema" and fmt["json_schema"]["strict"] is True and fmt["json_schema"]["name"] == "medications"
    text = json.dumps(fmt["json_schema"]["schema"])
    assert "$ref" not in text and "$defs" not in text and "minLength" not in text
    assert json.loads(result.text) == ANSWER and (result.prompt_tokens, result.completion_tokens) == (120, 30)


def test_free_text_request_has_no_response_format(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    b, transport, _ = backend(reply("- Lisinopril | dose: 10 mg"))
    assert call(b, schema=False).text == "- Lisinopril | dose: 10 mg"
    assert "response_format" not in transport.requests[0][2]


@pytest.mark.parametrize("model, sends", [
    ("gpt-5", False), ("gpt-5-mini", False), ("gpt-5.5", False), ("gpt-5.6", False), ("gpt-5.6-luna", False),
    ("gpt-6-astra", False), ("o3", False), ("o4-mini", False),
    ("gpt-5.1", True), ("gpt-5.4", True), ("gpt-4o", True), ("gpt-4.1", True), ("some-future-model", True),
])
def test_temperature_zero_only_where_the_model_accepts_it(monkeypatch, model, sends):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    assert rejects_sampling(model) is (not sends)
    b, transport, _ = backend(model=model)
    call(b)
    body = transport.requests[0][2]
    assert ("temperature" in body) is sends and (body.get("temperature") == 0 if sends else True)
    assert b.describe()["temperature"] == (0 if sends else "api default (not controllable on this model)")


def test_overrides_and_reasoning_effort(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    b, transport, _ = backend(model="gpt-5.6", temperature="zero", reasoning_effort="low")
    call(b)
    body = transport.requests[0][2]
    assert body["temperature"] == 0 and body["reasoning_effort"] == "low"
    b, transport, _ = backend(model="gpt-5.1", temperature="omit")
    call(b)
    assert "temperature" not in transport.requests[0][2]


def test_describe_records_what_was_used():
    info = OpenAIBackend("gpt-5.6", reasoning_effort="medium").describe()
    assert info["system"] == "openai" and info["model"] == "gpt-5.6" and info["quantization"] is None
    assert (info["reasoning_effort"], info["seed"], info["host"]) == ("medium", "not sent", "api.openai.com")
    assert OpenAIBackend("gpt-5.1").describe()["reasoning_effort"] == "model default"


# --- responses --------------------------------------------------------------------------------------

def test_refusal_and_truncation_are_reported_not_raised(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    refused = call(backend(reply(content="", refusal="no"))[0])
    assert refused.text == "" and refused.meta["stop_reason"] == "refusal" and refused.truncated is False
    cut = call(backend(reply(content="", finish="length"))[0])
    assert cut.text == "" and cut.truncated is True and cut.meta["finish_reason"] == "length"


def test_null_content_becomes_empty_text(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    data = {"choices": [{"message": {"role": "assistant", "content": None}, "finish_reason": "length"}], "usage": {}}
    result = call(backend(data)[0])
    assert result.text == "" and result.prompt_tokens is None


def test_malformed_response_is_a_backend_error(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    with pytest.raises(BackendError, match="no choices"):
        call(backend({"oops": 1})[0])


# --- retries and errors -----------------------------------------------------------------------------

def test_transient_errors_are_retried_with_backoff_then_succeed(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    b, transport, sleeps = backend(ApiHttpError(503, None), ApiHttpError(429, {"error": {"code": "rate_limit_exceeded"}}, 7.0),
                                   ApiNetworkError("timed out"), reply())
    assert json.loads(call(b).text) == ANSWER
    assert len(transport.requests) == 4 and sleeps == [2.0, 7.0, 8.0]     # Retry-After is honoured


def test_gives_up_after_the_last_attempt(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    b, transport, sleeps = backend(ApiHttpError(500, {"error": {"message": "server error"}}), max_attempts=3)
    with pytest.raises(BackendError, match="HTTP 500"):
        call(b)
    assert len(transport.requests) == 3 and len(sleeps) == 2
    b, transport, _ = backend(ApiNetworkError("dns failure"), max_attempts=2)
    with pytest.raises(BackendError, match="cannot reach the OpenAI API after 2 attempts"):
        call(b)


def test_an_empty_balance_is_never_retried_and_says_so(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    error = ApiHttpError(429, {"error": {"code": "insufficient_quota", "message": "You exceeded your current quota"}})
    b, transport, sleeps = backend(error)
    with pytest.raises(BackendError, match="balance is empty") as e:
        call(b)
    assert len(transport.requests) == 1 and sleeps == [] and "platform.openai.com" in str(e.value)


@pytest.mark.parametrize("status, code, message, hint", [
    (400, "unsupported_value", "'temperature' does not support 0 with this model", 'temperature = "omit"'),
    (400, "invalid_value", "Invalid reasoning_effort", "reasoning_effort"),
    (401, "invalid_api_key", "Incorrect API key provided", "OPENAI_API_KEY"),
    (404, "model_not_found", "The model `x` does not exist", "model id"),
])
def test_client_errors_are_not_retried_and_carry_the_fix(monkeypatch, status, code, message, hint):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    b, transport, sleeps = backend(ApiHttpError(status, {"error": {"code": code, "message": message}}))
    with pytest.raises(BackendError) as e:
        call(b)
    assert hint in str(e.value) and message in str(e.value)
    assert len(transport.requests) == 1 and sleeps == []


# --- options ----------------------------------------------------------------------------------------

@pytest.mark.parametrize("model", ["", "  "])
def test_model_is_required(model):
    with pytest.raises(ValueError):
        OpenAIBackend(model)


@pytest.mark.parametrize("kwargs", [{"temperature": "0"}, {"reasoning_effort": " "}])
def test_invalid_options_rejected(kwargs):
    with pytest.raises(ValueError):
        OpenAIBackend("gpt-5.1", **kwargs)


@pytest.mark.parametrize("url", ["https://api.example.com/v1", "https://openrouter.ai/api/v1", "http://10.0.0.5:8000/v1"])
def test_data_can_only_go_to_openai_or_loopback(url):
    with pytest.raises(ValueError, match="base_url"):
        OpenAIBackend("gpt-5.1", base_url=url)
    OpenAIBackend("gpt-5.1", base_url="http://127.0.0.1:8000/v1")
    OpenAIBackend("gpt-5.1", base_url=OPENAI_BASE_URL + "/")


def test_cache_wraps_it_like_any_cloud_backend(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    inner, transport, _ = backend()
    cached = CachedBackend(inner, tmp_path)
    cached.generate(MESSAGES, json_schema=extraction_json_schema(), config=cfg())
    again = cached.generate(MESSAGES, json_schema=extraction_json_schema(), config=cfg())
    assert len(transport.requests) == 1 and again.meta["cached"] is True
    assert (tmp_path / "openai").is_dir()


# --- real HTTP against a loopback server ------------------------------------------------------------

class _Handler(BaseHTTPRequestHandler):
    seen = []
    fail_once = True

    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _Handler.seen.append((self.path, self.headers.get("Authorization"), body))
        if body["model"] == "broke":
            code, payload = 400, {"error": {"code": "unsupported_value", "message": "temperature is not supported"}}
        elif _Handler.fail_once and body["model"] == "flaky":
            _Handler.fail_once = False
            code, payload = 503, {"error": {"message": "overloaded"}}
        else:
            code, payload = 200, reply()
        data = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def test_real_http_roundtrip_retry_and_error_body(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    server = HTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}/v1"
    _Handler.seen, _Handler.fail_once = [], True
    try:
        ok = OpenAIBackend("gpt-5.1", base_url=base, sleep=lambda s: None)
        assert json.loads(call(ok).text) == ANSWER
        assert _Handler.seen[0][:2] == ("/v1/chat/completions", "Bearer test-key")
        flaky = OpenAIBackend("flaky", base_url=base, sleep=lambda s: None)
        assert json.loads(call(flaky).text) == ANSWER                      # 503, then 200
        broke = OpenAIBackend("broke", base_url=base, sleep=lambda s: None)
        with pytest.raises(BackendError, match="temperature is not supported"):
            call(broke)
    finally:
        server.shutdown()


def test_unreachable_server_is_a_backend_error_after_retries(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    b = OpenAIBackend("gpt-5.1", base_url="http://127.0.0.1:9/v1", timeout_s=2.0, max_attempts=2, sleep=lambda s: None)
    with pytest.raises(BackendError, match="cannot reach"):
        call(b)
