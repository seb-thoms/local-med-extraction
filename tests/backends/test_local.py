# ==================================================================================================
# Project: Small Local LMs for Clinical Medication Extraction (NLP final project)
# Group:   Celine Isaacs, Swaroop Nayak, Akash Deep Singh, Sebastian Thomas
#
# What it does: Tests for the Ollama backend, with a fake server on localhost.
# Output: Pass/fail test results only; writes nothing outside pytest's temporary folders.
# Pipeline stage: Tests (pytest).
# ==================================================================================================
"""Tests for medext.backends.local (no real Ollama needed: fake transport and a fake HTTP server on localhost)."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from medext.backends.base import BackendError, ExtractConfig
from medext.backends.local import HostNotAllowed, OllamaBackend, check_host
from medext.schema import extraction_json_schema

MESSAGES = [{"role": "system", "content": "be brief"}, {"role": "user", "content": "note text"}]
CONFIG = ExtractConfig(dataset="casi_attr", seed=7, max_tokens=300, num_ctx=2048)


class FakeTransport:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def __call__(self, url, payload, timeout_s):
        self.calls.append((url, payload, timeout_s))
        return self.responses.pop(0)


def _chat_response(text='{"medications": []}', **extra):
    return {"message": {"role": "assistant", "content": text}, "done_reason": "stop",
            "prompt_eval_count": 120, "eval_count": 9, "load_duration": 2_500_000_000, **extra}


# --- host allowlist ---------------------------------------------------------------------------------

@pytest.mark.parametrize("url", ["http://localhost:11434", "http://127.0.0.1:11434", "http://[::1]:11434"])
def test_local_hosts_allowed(url):
    assert check_host(url, ["localhost", "127.0.0.1", "::1"])


@pytest.mark.parametrize("url", ["http://example.com", "http://10.0.0.5:11434", "https://api.anthropic.com", "ftp://localhost", "localhost"])
def test_other_hosts_rejected(url):
    with pytest.raises(HostNotAllowed):
        check_host(url, ["localhost", "127.0.0.1"])


def test_backend_rejects_disallowed_host_at_construction():
    with pytest.raises(HostNotAllowed):
        OllamaBackend("llama3.2:3b", host="http://example.com:11434")


def test_cluster_host_allowed_only_when_configured():
    OllamaBackend("m", host="http://gpu-node-3:8000", allowed_hosts=["gpu-node-3"])
    with pytest.raises(HostNotAllowed):
        OllamaBackend("m", host="http://gpu-node-3:8000")


# --- request / response -----------------------------------------------------------------------------

def test_request_payload_is_deterministic_and_constrained():
    t = FakeTransport([_chat_response()])
    backend = OllamaBackend("llama3.2:3b", transport=t)
    schema = extraction_json_schema()
    backend.generate(MESSAGES, json_schema=schema, config=CONFIG)

    url, payload, _ = t.calls[0]
    assert url == "http://localhost:11434/api/chat"
    assert payload["model"] == "llama3.2:3b"
    assert payload["stream"] is False
    assert payload["messages"] == MESSAGES
    assert payload["format"] == schema  # generated schema passed through untouched (D8)
    assert payload["options"] == {"temperature": 0, "seed": 7, "num_ctx": 2048, "num_predict": 300}
    assert "think" not in payload


def test_free_text_call_sends_no_format():
    t = FakeTransport([_chat_response("- Lisinopril | dose: 10 mg")])
    OllamaBackend("m", transport=t).generate(MESSAGES, json_schema=None, config=CONFIG)
    assert "format" not in t.calls[0][1]


def test_think_flag_only_sent_when_set():
    t = FakeTransport([_chat_response()])
    OllamaBackend("m", think=False, transport=t).generate(MESSAGES, json_schema=None, config=CONFIG)
    assert t.calls[0][1]["think"] is False


def test_response_fields_are_mapped():
    t = FakeTransport([_chat_response('{"medications": []}')])
    result = OllamaBackend("m", transport=t).generate(MESSAGES, json_schema=None, config=CONFIG)
    assert result.text == '{"medications": []}'
    assert (result.prompt_tokens, result.completion_tokens) == (120, 9)
    assert result.truncated is False
    assert result.meta["load_duration_s"] == pytest.approx(2.5)
    assert result.meta["context_limit"] == 2048
    assert result.latency_s >= 0


def test_length_stop_is_flagged_as_truncated():
    t = FakeTransport([_chat_response("{\"medications\": [", done_reason="length")])
    result = OllamaBackend("m", transport=t).generate(MESSAGES, json_schema=None, config=CONFIG)
    assert result.truncated is True


def test_malformed_response_raises_backend_error():
    t = FakeTransport([{"unexpected": 1}])
    with pytest.raises(BackendError):
        OllamaBackend("m", transport=t).generate(MESSAGES, json_schema=None, config=CONFIG)


def test_describe_reports_quantization_and_asks_server_once():
    show = {"details": {"quantization_level": "Q4_K_M", "parameter_size": "3.2B", "family": "llama"}}
    t = FakeTransport([show])
    backend = OllamaBackend("llama3.2:3b", transport=t)
    info = backend.describe()
    assert info["quantization"] == "Q4_K_M" and info["parameter_size"] == "3.2B"
    assert info["system"] == "ollama" and info["model"] == "llama3.2:3b"
    backend.describe()
    assert len(t.calls) == 1 and t.calls[0][0].endswith("/api/show")


# --- real HTTP against a fake server on localhost ---------------------------------------------------

class _Handler(BaseHTTPRequestHandler):
    seen = []

    def log_message(self, *args):  # silence
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _Handler.seen.append((self.path, body))
        if self.path == "/api/chat" and body["model"] == "missing":
            payload, code = {"error": "model 'missing' not found, try pulling it first"}, 404
        elif self.path == "/redirect":
            self.send_response(302)
            self.send_header("Location", "http://example.com/steal")
            self.end_headers()
            return
        else:
            payload, code = _chat_response('{"medications": []}'), 200
        data = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def _serve():
    server = HTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}"


def test_real_http_roundtrip_and_error_body():
    server, host = _serve()
    try:
        ok = OllamaBackend("llama3.2:3b", host=host).generate(MESSAGES, json_schema=None, config=CONFIG)
        assert ok.text == '{"medications": []}'
        assert _Handler.seen[-1][1]["options"]["temperature"] == 0
        with pytest.raises(BackendError, match="not found"):
            OllamaBackend("missing", host=host).generate(MESSAGES, json_schema=None, config=CONFIG)
    finally:
        server.shutdown()


def test_real_http_redirects_are_not_followed():
    from medext.backends.local import _http_post_json

    server, host = _serve()
    try:
        with pytest.raises(BackendError, match="302"):
            _http_post_json(f"{host}/redirect", {}, 5.0)
    finally:
        server.shutdown()


def test_unreachable_server_gives_actionable_error():
    backend = OllamaBackend("m", host="http://127.0.0.1:9", timeout_s=2.0)  # port 9: nothing listens
    with pytest.raises(BackendError, match="ollama serve"):
        backend.generate(MESSAGES, json_schema=None, config=CONFIG)
