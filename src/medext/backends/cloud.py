"""Cloud upper bound: Claude API (SPEC.md §4, hard rule 2).

The ONLY module in the project that talks to an external network, and it refuses to run on anything except public,
Claude-permitted data: CASI (both tasks), MTSamples, and the perturbation set. The dataset check happens first in
`generate`, before any request is built, and is a module constant, not a config option. n2c2 and every other source
(including MACCROBAT, until the team decides, D19) raise `DatasetNotAllowed`.

Structured output: the JSON Schema generated from `medext.schema` is given to the model as the input schema of a
single tool that the model is forced to call, so the answer arrives as validated-by-the-API JSON. Free-text calls
(stage 1 of two-stage) send no tools. `temperature=0`; extended thinking is never enabled.

The model is a required constructor argument: it is an open team decision (SPEC.md §13), so there is no default.
The API key is read from the `ANTHROPIC_API_KEY` environment variable and never stored anywhere.
"""

from __future__ import annotations

import json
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

TOOL_NAME = "record_medications"
API_KEY_ENV = "ANTHROPIC_API_KEY"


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


class ClaudeBackend:
    name = "claude"

    def __init__(self, model: str, *, client: Any | None = None, timeout_s: float = 120.0) -> None:
        if not model or not model.strip():
            raise ValueError("the Claude model is an open team decision (SPEC §13): set it explicitly in the config")
        self.model = model
        self.timeout_s = timeout_s
        self._client = client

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

    def generate(
        self,
        messages: Sequence[Message],
        *,
        json_schema: dict[str, Any] | None,
        config: ExtractConfig,
    ) -> GenerationResult:
        check_dataset(config.dataset)  # first: nothing below runs for a disallowed dataset

        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        chat = [{"role": m["role"], "content": m["content"]} for m in messages if m["role"] != "system"]
        request: dict[str, Any] = {
            "model": self.model,
            "max_tokens": config.max_tokens,
            "temperature": 0,
            "messages": chat,
        }
        if system:
            request["system"] = system
        if json_schema is not None:
            request["tools"] = [
                {
                    "name": TOOL_NAME,
                    "description": "Record every medication found in the clinical note.",
                    "input_schema": json_schema,
                }
            ]
            request["tool_choice"] = {"type": "tool", "name": TOOL_NAME}

        client = self._get_client()
        start = time.perf_counter()
        try:
            response = client.messages.create(**request)
        except Exception as e:  # noqa: BLE001 - SDK raises several error types; report them uniformly
            raise BackendError(f"Claude API call failed: {type(e).__name__}: {e}") from e
        latency_s = time.perf_counter() - start

        tool_inputs = [b.input for b in response.content if getattr(b, "type", None) == "tool_use"]
        if json_schema is not None:
            if not tool_inputs:
                raise BackendError("Claude did not call the forced tool; no structured output returned")
            text = json.dumps(tool_inputs[0], ensure_ascii=False)
        else:
            text = "".join(getattr(b, "text", "") for b in response.content if getattr(b, "type", None) == "text")

        usage = getattr(response, "usage", None)
        stop_reason = getattr(response, "stop_reason", None)
        return GenerationResult(
            text=text,
            latency_s=latency_s,
            prompt_tokens=getattr(usage, "input_tokens", None),
            completion_tokens=getattr(usage, "output_tokens", None),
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
            "think": False,
        }
