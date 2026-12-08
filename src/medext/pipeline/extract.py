# ==================================================================================================
# Project: Small Local LMs for Clinical Medication Extraction (NLP final project)
# Group:   Celine Isaacs, Swaroop Nayak, Akash Deep Singh, Sebastian Thomas
#
# What it does: Builds the prompts (zero/few-shot) and calls the model once (single-stage) or twice
#               (two-stage).
# Output: None (library code, imported by other modules).
# Pipeline stage: 3. Extract.
# ==================================================================================================
"""Prompted extraction (SPEC.md §5): zero/few-shot x single/two-stage on top of any `LLMBackend`.

- `single_stage`: one call, output constrained to the schema.
- `two_stage`: call 1 answers in free text (no constrained decoding); call 2 maps ONLY that answer to the schema
  with constrained decoding. Few-shot examples are shown to call 1 (in the free-text form of the same gold); call 2
  is the same schema-mapping prompt in every setting.
- Output is parsed strictly (`parse.py`). Invalid output is returned as `output=None`, never repaired. If
  `max_retries=1`, one retry (with `seed + 1`) is made and logged in `ExtractResult.retries`.
- A `BackendError` (server down, model missing, ...) is NOT invalid output; it propagates so the run stops and can
  be resumed, instead of being scored as a model failure.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Literal

from medext.backends.base import ExtractConfig, ExtractResult, GenerationResult, LLMBackend
from medext.pipeline.parse import parse_output
from medext.prompts import PromptSet
from medext.prompts.fewshot import FewShot
from medext.schema import ExtractionOutput, extraction_json_schema

Prompting = Literal["zero_shot", "few_shot"]
Stage = Literal["single_stage", "two_stage"]
PROMPTING: tuple[str, ...] = ("zero_shot", "few_shot")
STAGES: tuple[str, ...] = ("single_stage", "two_stage")

_CONTEXT_MARGIN = 16  # tokens


@dataclass
class _Attempt:
    output: ExtractionOutput | None
    raw: str
    error: str | None
    stage1: str | None
    latency_s: float
    prompt_tokens: int | None
    completion_tokens: int | None
    load_duration_s: float | None = None
    warnings: list[str] = field(default_factory=list)


def _add(a, b):
    return b if a is None else a if b is None else a + b


class PromptedExtractor:
    def __init__(
        self,
        backend: LLMBackend,
        prompts: PromptSet,
        *,
        prompting: Prompting,
        stage: Stage,
        shots: Sequence[FewShot] = (),
        max_retries: int = 0,
    ) -> None:
        if prompting not in PROMPTING or stage not in STAGES:
            raise ValueError(f"prompting must be one of {PROMPTING} and stage one of {STAGES}")
        if prompting == "few_shot" and not shots:
            raise ValueError("few_shot needs examples (see medext.prompts.fewshot.load_fewshot)")
        if prompting == "zero_shot" and shots:
            raise ValueError("zero_shot must not be given examples")
        if max_retries not in (0, 1):
            raise ValueError("SPEC §6 allows at most one retry")
        self.backend, self.prompts = backend, prompts
        self.prompting, self.stage = prompting, stage
        self.shots, self.max_retries = tuple(shots), max_retries
        self._schema = extraction_json_schema()

    def describe(self) -> dict[str, Any]:
        return {
            **self.backend.describe(),
            "prompt_version": self.prompts.version,
            "prompt_hash": self.prompts.sha256,
            "prompting": self.prompting,
            "stage": self.stage,
            "n_shots": len(self.shots),
            "shot_ids": [s.example_id for s in self.shots],
            "max_retries": self.max_retries,
        }

    def extract(self, text: str, config: ExtractConfig) -> ExtractResult:
        latency_s, prompt_tokens, completion_tokens, load_duration_s = 0.0, None, None, None
        warnings: list[str] = []
        retries = 0
        while True:
            attempt = self._attempt(text, config if retries == 0 else replace(config, seed=config.seed + retries))
            latency_s += attempt.latency_s
            prompt_tokens = _add(prompt_tokens, attempt.prompt_tokens)
            completion_tokens = _add(completion_tokens, attempt.completion_tokens)
            load_duration_s = _add(load_duration_s, attempt.load_duration_s)
            warnings += attempt.warnings
            if attempt.output is not None or retries >= self.max_retries:
                break
            retries += 1
            warnings.append("retried")
        return ExtractResult(
            output=attempt.output,
            raw=attempt.raw,
            latency_s=latency_s,
            error=attempt.error,
            stage1=attempt.stage1,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            load_duration_s=load_duration_s,
            retries=retries,
            warnings=warnings,
        )

    # -- one attempt ----------------------------------------------------------------------------------

    def _attempt(self, text: str, config: ExtractConfig) -> _Attempt:
        calls: list[GenerationResult] = []
        stage1: str | None = None
        if self.stage == "single_stage":
            calls.append(
                self.backend.generate(
                    self.prompts.single_stage_messages(text, self.shots), json_schema=self._schema, config=config
                )
            )
        else:
            first = self.backend.generate(
                self.prompts.stage1_messages(text, self.shots), json_schema=None, config=config
            )
            calls.append(first)
            stage1 = first.text
            calls.append(
                self.backend.generate(self.prompts.stage2_messages(first.text), json_schema=self._schema, config=config)
            )
        final = calls[-1]

        warnings: list[str] = []
        if stage1 is not None and not stage1.strip():
            warnings.append("stage1_empty")
        for call in calls:
            limit = call.meta.get("context_limit")
            if limit and call.prompt_tokens is not None and call.prompt_tokens >= limit - _CONTEXT_MARGIN:
                warnings.append("context_full")  # the server may have cut the prompt: treat results with care
                break
        if any(call.truncated for call in calls):
            warnings.append("truncated")
        if any(call.meta.get("cached") for call in calls):
            warnings.append("cached")  # answered from the local cache: no credits spent
        if any(call.meta.get("stop_reason") == "refusal" for call in calls):
            warnings.append("refusal")  # Claude declined: the output is not schema-valid and counts as invalid

        parsed = parse_output(final.text)
        return _Attempt(
            output=parsed.output,
            raw=final.text,
            error=parsed.error,
            stage1=stage1,
            latency_s=sum(c.latency_s for c in calls),
            prompt_tokens=_sum_tokens(c.prompt_tokens for c in calls),
            completion_tokens=_sum_tokens(c.completion_tokens for c in calls),
            load_duration_s=_sum_tokens(c.meta.get("load_duration_s") for c in calls),
            warnings=warnings,
        )


def _sum_tokens(values):
    total = None
    for v in values:
        total = _add(total, v)
    return total
