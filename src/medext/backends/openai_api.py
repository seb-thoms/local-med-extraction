# ==================================================================================================
# Project: Small Local LMs for Clinical Medication Extraction (NLP final project)
# Group:   Celine Isaacs, Swaroop Nayak, Akash Deep Singh, Sebastian Thomas
#
# What it does: Calls the OpenAI API, refusing any dataset other than the public CASI and MTSamples.
# Output: None (library code, imported by other modules).
# Pipeline stage: 3. Extract (model backends) (cloud upper bound, E5: GPT-6 Luna).
# ==================================================================================================
"""Alternative cloud upper bound: the OpenAI API (SPEC.md D28; same rules as `cloud.py`, hard rule 2).

One of only three modules that touch a network (`local.py`: localhost, `cloud.py`: Claude, this one: OpenAI). Same dataset
allowlist as the Claude backend, checked first, before the key is read or anything is sent. Standard library only (no new
package to install or pin): plain HTTPS to `api.openai.com`, with retries for transient errors.

Request shape (Chat Completions, per OpenAI's structured-outputs guide, Dec 2026):
- structured output: `response_format = {type: json_schema, json_schema: {name, strict: true, schema}}`, with the schema
  generated from `medext.schema`, sent self-contained and without the keywords strict mode may reject (`to_api_schema`);
  our strict parser still enforces every constraint on the answer. Free-text calls (stage 1 of two-stage) send no format.
- `max_completion_tokens` (the older `max_tokens` is rejected by gpt-5.x and o-series models). Reasoning tokens count toward
  it, so give runs a larger budget (the E5 GPT config uses 8192).
- `temperature`: the gpt-5 (5.0), gpt-5.5, gpt-5.6 and o-series models reject any value but the default, so it is omitted for
  them and the run records "api default (not controllable on this model)"; models that accept it (e.g. gpt-5.1 to 5.4,
  gpt-4.x) get `temperature=0`. Unknown models get 0 (hard rule 6) and fail loudly with the fix if rejected.
  `temperature="zero"` / `"omit"` overrides the automatic choice.
- `reasoning_effort`: optional pass-through, omitted unless set.
- No `seed` is sent (best effort only, and not accepted by every model); the run records "seed: not sent".

Refusals come back as `message.refusal` (we report them as `stop_reason: "refusal"`, which counts as invalid output).
A balance that ran out (`insufficient_quota`) is never retried and says so in plain words. The model is a required
argument (no default). The key is read from `OPENAI_API_KEY` and never stored. `base_url` exists for tests and must then
be a loopback address, so a config can never send data to another external host.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Sequence
from typing import Any

from medext.backends.base import BackendError, ExtractConfig, GenerationResult, Message
from medext.backends.cloud import check_dataset, to_api_schema

OPENAI_BASE_URL = "https://api.openai.com/v1"
API_KEY_ENV = "OPENAI_API_KEY"
SCHEMA_NAME = "medications"
_RETRY_STATUS = (429, 500, 502, 503, 504)
_LOOPBACK = ("127.0.0.1", "localhost", "::1")

# Models whose API rejects any `temperature` but the default (sources: OpenAI/third-party changelogs, Dec 2026).
_REJECTS_SAMPLING_PREFIXES = ("gpt-5.5", "gpt-5.6", "gpt-6", "o1", "o3", "o4")


class ApiHttpError(Exception):
    def __init__(self, status: int, body: dict[str, Any] | None, retry_after: float | None = None) -> None:
        super().__init__(f"HTTP {status}")
        self.status, self.body, self.retry_after = status, body, retry_after


class ApiNetworkError(Exception):
    """The request never got an answer (DNS, connection, timeout)."""


Transport = Callable[[str, dict[str, str], dict[str, Any], float], dict[str, Any]]  # (url, headers, payload, timeout_s)


def rejects_sampling(model: str) -> bool:
    m = model.lower()
    return m.startswith(_REJECTS_SAMPLING_PREFIXES) or m == "gpt-5" or m.startswith("gpt-5-")


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):  # noqa: D102 - never forward the key to another host
        return None


def _post_json(url: str, headers: dict[str, str], payload: dict[str, Any], timeout_s: float) -> dict[str, Any]:
    request = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
    try:
        with urllib.request.build_opener(_NoRedirect()).open(request, timeout=timeout_s) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        try:
            body = json.loads(e.read().decode("utf-8"))
        except Exception:  # noqa: BLE001
            body = None
        retry_after = e.headers.get("Retry-After") if e.headers else None
        raise ApiHttpError(e.code, body if isinstance(body, dict) else None,
                           float(retry_after) if retry_after and retry_after.replace(".", "", 1).isdigit() else None) from e
    except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
        raise ApiNetworkError(str(getattr(e, "reason", e))) from e


def _error_text(error: ApiHttpError) -> tuple[str, str]:
    """(code, message) from OpenAI's error body, best effort."""
    detail = (error.body or {}).get("error") or {}
    return str(detail.get("code") or detail.get("type") or ""), str(detail.get("message") or "")


def _hint(status: int, code: str, message: str) -> str:
    text = f"{code} {message}".lower()
    if code == "insufficient_quota":
        return " (your OpenAI balance is empty or the account has no credits: add credits at platform.openai.com, Billing)"
    if status == 401:
        return " (the API key was rejected: check OPENAI_API_KEY)"
    if "temperature" in text:
        return ' (this model rejects temperature: set `temperature = "omit"` under [backend] in the config)'
    if "reasoning_effort" in text:
        return " (this model does not accept that reasoning_effort: change or remove it under [backend])"
    if status == 404 or "model_not_found" in text or "does not exist" in text:
        return " (check the model id against the models your OpenAI account can use)"
    return ""


class OpenAIBackend:
    name = "openai"

    def __init__(
        self,
        model: str,
        *,
        temperature: str | None = None,
        reasoning_effort: str | None = None,
        base_url: str = OPENAI_BASE_URL,
        timeout_s: float = 120.0,
        max_attempts: int = 4,
        sleep: Callable[[float], None] = time.sleep,
        transport: Transport | None = None,
    ) -> None:
        if not model or not model.strip():
            raise ValueError("the OpenAI model must be set explicitly (see the model list of your OpenAI account)")
        if temperature not in (None, "zero", "omit"):
            raise ValueError(f'temperature must be "zero", "omit" or None (automatic), got {temperature!r}')
        if reasoning_effort is not None and not reasoning_effort.strip():
            raise ValueError("reasoning_effort must not be blank")
        if base_url.rstrip("/") != OPENAI_BASE_URL:
            host = urllib.parse.urlparse(base_url).hostname or ""
            if host not in _LOOPBACK:
                raise ValueError(f"base_url may only be {OPENAI_BASE_URL} (or a loopback address, for tests), got {base_url!r}")
        self.model, self.reasoning_effort = model, reasoning_effort
        self.base_url = base_url.rstrip("/")
        self.timeout_s, self.max_attempts, self._sleep = timeout_s, max(1, max_attempts), sleep
        self._transport: Transport = transport or _post_json
        self.sends_temperature = (not rejects_sampling(model)) if temperature is None else temperature == "zero"

    def _body(self, messages: Sequence[Message], json_schema: dict[str, Any] | None, config: ExtractConfig) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": m["role"], "content": m["content"]} for m in messages],
            "max_completion_tokens": config.max_tokens,
        }
        if self.sends_temperature:
            body["temperature"] = 0
        if json_schema is not None:
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": SCHEMA_NAME, "strict": True, "schema": to_api_schema(json_schema)},
            }
        if self.reasoning_effort:
            body["reasoning_effort"] = self.reasoning_effort
        return body

    def generate(
        self,
        messages: Sequence[Message],
        *,
        json_schema: dict[str, Any] | None,
        config: ExtractConfig,
    ) -> GenerationResult:
        check_dataset(config.dataset)  # first: nothing below runs for a disallowed dataset
        key = os.environ.get(API_KEY_ENV)
        if not key:
            raise BackendError(f"{API_KEY_ENV} is not set (keys come from the environment, never from files)")

        url = f"{self.base_url}/chat/completions"
        headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
        body = self._body(messages, json_schema, config)

        start = time.perf_counter()
        for attempt in range(1, self.max_attempts + 1):
            try:
                data = self._transport(url, headers, body, self.timeout_s)
                break
            except ApiHttpError as e:
                code, message = _error_text(e)
                transient = e.status in _RETRY_STATUS and code != "insufficient_quota"
                if transient and attempt < self.max_attempts:
                    self._sleep(e.retry_after if e.retry_after is not None else min(2.0 ** attempt, 30.0))
                    continue
                raise BackendError(f"OpenAI API error (HTTP {e.status} {code}): {message}{_hint(e.status, code, message)}") from e
            except ApiNetworkError as e:
                if attempt < self.max_attempts:
                    self._sleep(min(2.0 ** attempt, 30.0))
                    continue
                raise BackendError(f"cannot reach the OpenAI API after {attempt} attempts: {e}") from e
        latency_s = time.perf_counter() - start

        try:
            choice = data["choices"][0]
            message = choice["message"]
        except (KeyError, IndexError, TypeError) as e:
            raise BackendError(f"unexpected response from the OpenAI API (no choices): keys={list(data)}") from e
        refusal = message.get("refusal")
        finish = choice.get("finish_reason")
        usage = data.get("usage") or {}
        return GenerationResult(
            text=message.get("content") or "",
            latency_s=latency_s,
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),  # includes reasoning tokens
            truncated=finish == "length",
            meta={"stop_reason": "refusal" if refusal else finish, "finish_reason": finish, "context_limit": None},
        )

    def describe(self) -> dict[str, Any]:
        return {
            "system": self.name,
            "model": self.model,
            "quantization": None,
            "parameter_size": None,
            "family": "gpt",
            "host": "api.openai.com",
            "temperature": 0 if self.sends_temperature else "api default (not controllable on this model)",
            "reasoning_effort": self.reasoning_effort or "model default",
            "seed": "not sent",
            "structured_output": "response_format json_schema strict",
        }
