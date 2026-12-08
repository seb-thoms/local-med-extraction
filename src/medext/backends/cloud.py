# ==================================================================================================
# Project: Small Local LMs for Clinical Medication Extraction (NLP final project)
# Group:   Celine Isaacs, Swaroop Nayak, Akash Deep Singh, Sebastian Thomas
#
# What it does: Calls the Claude API, refusing any dataset other than the public CASI and MTSamples.
# Output: None (library code, imported by other modules).
# Pipeline stage: 3. Extract (model backends) (cloud upper bound, E5 alternative).
# ==================================================================================================
"""Cloud upper bound: Claude API (SPEC.md §4, hard rule 2).

The ONLY module in the project that talks to an external network, and it refuses to run on anything except public,
Claude-permitted data: CASI (both tasks), MTSamples, and the perturbation set. The dataset check happens first in
`generate`, before any request is built, and is a module constant, not a config option. n2c2 and every other source
(including MACCROBAT, until the team decides, D19) raise `DatasetNotAllowed`.

Structured output (D26): the JSON Schema generated from `medext.schema` is sent as `output_config.format`
(`json_schema`), and the answer comes back as JSON in the text block. The earlier approach (forcing a tool call) is
rejected with HTTP 400 by Claude Opus 5.5 and Sonnet 5.5. The schema is sent without the keywords the API does not
support (e.g. `minLength`) and with `$ref`s inlined; our strict parser (`ExtractionOutput`) still enforces every
constraint on what comes back. Free-text calls (stage 1 of two-stage) send no format.

Decoding controls differ by model, and they are recorded per run (`describe()`), because hard rule 6 (temperature 0,
thinking off) cannot be met on every current model:
- `temperature`: Opus 4.7 and later, and every Claude 5.x model, reject any `temperature`, even 0 (HTTP 400). For those the
  backend omits it (`api default, not controllable`). Models that accept it (e.g. `claude-opus-4-6`, `claude-sonnet-4-6`)
  get `temperature=0`. `temperature="zero"` / `"omit"` overrides the automatic choice.
- thinking: Opus 5.5 always thinks, and Sonnet 5.5 rejects `thinking: disabled`. `thinking="disabled"` sends it for
  models that accept it (older models, Haiku 5.5 at effort high or below); the default sends nothing.
  Thinking tokens count toward `max_tokens`, so give Claude runs a larger `max_tokens` (the E5 config uses 8192).
- `effort` (optional): `output_config.effort`; omitted unless set (each model has its own default).

The new request fields go through the SDK's `extra_body`, so they work with any SDK version (the SDK is pinned in
environment.yml). The model is a required constructor argument: it is an open team decision (SPEC.md §13), so there is
no default. The API key is read from the `ANTHROPIC_API_KEY` environment variable and never stored anywhere.
"""

from __future__ import annotations

import os
import time
from collections.abc import Sequence
from typing import Any

from medext.backends.base import BackendError, ExtractConfig, GenerationResult, Message

# Example.source -> dataset family named in SPEC §4. Anything not listed here is refused.
CLOUD_ALLOWED_SOURCES: dict[str, str] = {
    "casi_status": "casi",
    "casi_attr": "casi",
    "mtsamples": "mtsamples",
    "perturbation": "perturbation",
}

API_KEY_ENV = "ANTHROPIC_API_KEY"
EFFORT_LEVELS: tuple[str, ...] = ("low", "medium", "high", "xhigh", "max")

# Model ids (prefixes) whose API rejects `temperature`/`top_p`/`top_k` with HTTP 400, even `temperature=0`.
# Source: Anthropic model deprecations and migration pages, Dec 2026. Unknown models are NOT listed on purpose: they get
# `temperature=0` (hard rule 6), and a rejection fails loudly with the fix spelled out in the error.
_REJECTS_SAMPLING: tuple[str, ...] = (
    "claude-opus-5", "claude-sonnet-5", "claude-haiku-5", "claude-fable", "claude-mythos",
    "claude-opus-4-7", "claude-opus-4-8",
)

# JSON Schema keywords the structured-output API does not accept (it documents minLength/maxLength/minimum/maximum
# among them). They are dropped from the schema sent; the strict parser still enforces them on the answer.
_UNSUPPORTED_KEYWORDS = frozenset({
    "minLength", "maxLength", "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf",
    "minItems", "maxItems", "uniqueItems",
})
_SCHEMA_MAPS = ("properties", "$defs", "definitions")  # keys here are names, not keywords


class DatasetNotAllowed(PermissionError):
    """The Claude API may not be used on this dataset (hard rule 2)."""


def check_dataset(dataset: str | None) -> str:
    """Return the dataset family if the Claude API may be used on it; raise `DatasetNotAllowed` otherwise."""
    if dataset is None:
        raise DatasetNotAllowed(
            "ExtractConfig.dataset is not set: the Claude API only runs when the dataset is known and allowed"
        )
    try:
        return CLOUD_ALLOWED_SOURCES[dataset]
    except KeyError:
        raise DatasetNotAllowed(
            f"the Claude API must not be used on dataset {dataset!r}; "
            f"allowed: {sorted(CLOUD_ALLOWED_SOURCES)} (SPEC §2.1, §4)"
        ) from None


def rejects_sampling(model: str) -> bool:
    """True if this model's API rejects any `temperature` value (so it must be omitted)."""
    return model.startswith(_REJECTS_SAMPLING)


def to_api_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """The generated schema in the form the structured-output API accepts: `$ref`s inlined, unsupported keywords dropped.

    Property names are never touched, only schema keywords. Recursive schemas are not supported (ours has none).
    """
    defs = {**schema.get("definitions", {}), **schema.get("$defs", {})}

    def resolve(node: Any, seen: tuple[str, ...]) -> Any:
        if isinstance(node, list):
            return [resolve(item, seen) for item in node]
        if not isinstance(node, dict):
            return node
        if "$ref" in node:
            name = node["$ref"].rsplit("/", 1)[-1]
            if name in seen or name not in defs:
                raise ValueError(f"cannot inline schema reference {node['$ref']!r} (recursive or unknown)")
            extra = {k: v for k, v in node.items() if k != "$ref"}
            return {**resolve(defs[name], seen + (name,)), **resolve(extra, seen)}
        out: dict[str, Any] = {}
        for key, value in node.items():
            if key in _UNSUPPORTED_KEYWORDS or key in ("$defs", "definitions"):
                continue
            if key in _SCHEMA_MAPS and isinstance(value, dict):
                out[key] = {name: resolve(sub, seen) for name, sub in value.items()}
            else:
                out[key] = resolve(value, seen)
        return out

    return resolve(schema, ())


def _hint(error: Exception) -> str:
    text = str(error).lower()
    if "temperature" in text:
        return ' (this model rejects temperature: set `temperature = "omit"` under [backend] in the config)'
    if "thinking" in text:
        return ' (this model does not accept the thinking setting: set `thinking = "default"` under [backend])'
    if "tool_choice" in text:
        return " (forced tool use is not supported by this model; this backend uses structured outputs instead)"
    return ""


class ClaudeBackend:
    name = "claude"

    def __init__(
        self,
        model: str,
        *,
        temperature: str | None = None,
        thinking: str = "default",
        effort: str | None = None,
        client: Any | None = None,
        timeout_s: float = 120.0,
    ) -> None:
        if not model or not model.strip():
            raise ValueError("the Claude model is an open team decision (SPEC §13): set it explicitly in the config")
        if temperature not in (None, "zero", "omit"):
            raise ValueError(f'temperature must be "zero", "omit" or None (automatic), got {temperature!r}')
        if thinking not in ("default", "disabled"):
            raise ValueError(f'thinking must be "default" or "disabled", got {thinking!r}')
        if effort is not None and effort not in EFFORT_LEVELS:
            raise ValueError(f"effort must be one of {EFFORT_LEVELS}, got {effort!r}")
        self.model = model
        self.thinking = thinking
        self.effort = effort
        self.timeout_s = timeout_s
        self._client = client
        # Decide once, and record it: hard rule 6 wants temperature 0, but some models reject any temperature.
        self.sends_temperature = (not rejects_sampling(model)) if temperature is None else temperature == "zero"

    def _get_client(self) -> Any:
        if self._client is None:
            if not os.environ.get(API_KEY_ENV):
                raise BackendError(f"{API_KEY_ENV} is not set (keys come from the environment, never from files)")
            try:
                import anthropic
            except ImportError as e:  # pragma: no cover - depends on the environment
                raise BackendError("the `anthropic` package is not installed (see environment.yml)") from e
            self._client = anthropic.Anthropic(timeout=self.timeout_s)
        return self._client

    def _request(self, messages: Sequence[Message], json_schema: dict[str, Any] | None, config: ExtractConfig) -> dict[str, Any]:
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        request: dict[str, Any] = {
            "model": self.model,
            "max_tokens": config.max_tokens,
            "messages": [{"role": m["role"], "content": m["content"]} for m in messages if m["role"] != "system"],
        }
        if system:
            request["system"] = system
        if self.sends_temperature:
            request["temperature"] = 0
        output_config: dict[str, Any] = {}
        if json_schema is not None:
            output_config["format"] = {"type": "json_schema", "schema": to_api_schema(json_schema)}
        if self.effort is not None:
            output_config["effort"] = self.effort
        extra_body: dict[str, Any] = {}
        if output_config:
            extra_body["output_config"] = output_config
        if self.thinking == "disabled":
            extra_body["thinking"] = {"type": "disabled"}
        if extra_body:
            request["extra_body"] = extra_body
        return request

    def generate(
        self,
        messages: Sequence[Message],
        *,
        json_schema: dict[str, Any] | None,
        config: ExtractConfig,
    ) -> GenerationResult:
        check_dataset(config.dataset)  # first: nothing below runs for a disallowed dataset

        request = self._request(messages, json_schema, config)
        client = self._get_client()
        start = time.perf_counter()
        try:
            response = client.messages.create(**request)
        except Exception as e:  # noqa: BLE001 - SDK raises several error types; report them uniformly
            raise BackendError(f"Claude API call failed: {type(e).__name__}: {e}{_hint(e)}") from e
        latency_s = time.perf_counter() - start

        # Responses can start with thinking blocks (empty text at the default display): select blocks by type.
        text = "".join(getattr(b, "text", "") for b in response.content if getattr(b, "type", None) == "text")
        usage = getattr(response, "usage", None)
        stop_reason = getattr(response, "stop_reason", None)
        return GenerationResult(
            text=text,
            latency_s=latency_s,
            prompt_tokens=getattr(usage, "input_tokens", None),
            completion_tokens=getattr(usage, "output_tokens", None),  # includes thinking tokens
            truncated=stop_reason == "max_tokens",
            meta={"stop_reason": stop_reason, "context_limit": None},
        )

    def describe(self) -> dict[str, Any]:
        return {
            "system": self.name,
            "model": self.model,
            "quantization": None,
            "parameter_size": None,
            "family": "claude",
            "host": "api.anthropic.com",
            "temperature": 0 if self.sends_temperature else "api default (not controllable on this model)",
            "thinking": "disabled" if self.thinking == "disabled" else "model default",
            "effort": self.effort or "model default",
            "structured_output": "output_config.format json_schema",
        }
