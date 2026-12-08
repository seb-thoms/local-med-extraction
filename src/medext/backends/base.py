# ==================================================================================================
# Project: Small Local LMs for Clinical Medication Extraction (NLP final project)
# Group:   Celine Isaacs, Swaroop Nayak, Akash Deep Singh, Sebastian Thomas
#
# What it does: Defines the interfaces and settings every extraction system implements.
# Output: None (library code, imported by other modules).
# Pipeline stage: 3. Extract (model backends).
# ==================================================================================================
"""Interfaces shared by every system (SPEC.md §4).

Two levels, so that LLM plumbing and the extraction logic stay separate:

- `LLMBackend.generate(messages, json_schema=..., config)` -> `GenerationResult`
  One model call: Ollama (`local.py`), Claude API (`cloud.py`), and later a cluster server.
  Knows nothing about notes, prompts, or the schema beyond "constrain the output to this JSON Schema".
- `Extractor.extract(text, config)` -> `ExtractResult`
  The SPEC §4 interface every *system* implements: prompted LLMs (`pipeline/extract.py`, which wraps an
  `LLMBackend`) and the rule-based baseline (`backends/rules.py`, which calls no model at all).
  `output is None` means the output was invalid (it is never repaired); `raw` is what was parsed.

Decoding is always `temperature=0` (hard rule 6): backends hard-code it, it is not a config field.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from medext.schema import ExtractionOutput

Message = dict[str, str]  # {"role": "system" | "user" | "assistant", "content": "..."}


class BackendError(RuntimeError):
    """The backend could not produce a response (server down, model missing, HTTP error, ...)."""


@dataclass(frozen=True)
class ExtractConfig:
    """Per-call settings. Must stay constant within one run (Ollama reloads the model if `num_ctx` changes)."""

    dataset: str | None = None  # Example.source of the note; the cloud backend checks it against its allowlist
    seed: int = 42
    max_tokens: int = 1024  # cap on generated tokens per call
    num_ctx: int = 4096  # context window requested from local servers (ignored by the cloud backend)


@dataclass
class GenerationResult:
    text: str
    latency_s: float  # wall clock for the call, including model load if it happened (see meta)
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    truncated: bool = False  # generation stopped because it hit `max_tokens`
    meta: dict[str, Any] = field(default_factory=dict)  # backend-specific: done_reason, load_duration_s, ...


class LLMBackend(Protocol):
    name: str  # "ollama" | "claude"

    def generate(
        self,
        messages: Sequence[Message],
        *,
        json_schema: dict[str, Any] | None,
        config: ExtractConfig,
    ) -> GenerationResult:
        """One model call. `json_schema` set -> constrain the output to it; None -> free text."""
        ...

    def describe(self) -> dict[str, Any]:
        """Facts for the run metadata (SPEC §9): system, model tag, quantization, host, ..."""
        ...


@dataclass
class ExtractResult:
    output: ExtractionOutput | None  # None = invalid output (not repaired)
    raw: str  # the raw model output that was parsed ("" for systems without one)
    latency_s: float
    error: str | None = None  # why the output is invalid
    stage1: str | None = None  # two-stage: the free-text answer of call 1
    prompt_tokens: int | None = None  # summed over all calls made for this text
    completion_tokens: int | None = None
    load_duration_s: float | None = None  # model load time inside `latency_s` (local servers), for speed profiling
    retries: int = 0  # logged whenever a retry happened (SPEC §6 step 3)
    warnings: list[str] = field(default_factory=list)

    @property
    def valid(self) -> bool:
        return self.output is not None


class Extractor(Protocol):
    def extract(self, text: str, config: ExtractConfig) -> ExtractResult: ...

    def describe(self) -> dict[str, Any]: ...
