# ==================================================================================================
# Project: Small Local LMs for Clinical Medication Extraction (NLP final project)
# Group:   Celine Isaacs, Swaroop Nayak, Akash Deep Singh, Sebastian Thomas
#
# What it does: Creates the backend, extractor and settings for one run from its config.
# Output: None (library code, imported by other modules).
# Pipeline stage: 2-6. Extraction pipeline (setup).
# ==================================================================================================
"""Build the objects for one run from its `RunSpec` (config -> backend, extractor, settings)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from medext.backends.base import ExtractConfig, LLMBackend
from medext.backends.cache import CachedBackend
from medext.pipeline.config import RunSpec
from medext.pipeline.extract import PromptedExtractor
from medext.pipeline.run import DEFAULT_RUNS_DIR, RunSettings
from medext.prompts import load_prompt_set
from medext.prompts.fewshot import FewShot, load_fewshot


def build_backend(spec: RunSpec) -> LLMBackend:
    if spec.backend == "ollama":
        from medext.backends.local import OllamaBackend

        return OllamaBackend(spec.model, host=spec.host, allowed_hosts=spec.allowed_hosts, think=spec.think)
    if spec.backend == "claude":
        from medext.backends.cloud import ClaudeBackend

        return ClaudeBackend(
            spec.model, temperature=spec.cloud_temperature, thinking=spec.cloud_thinking, effort=spec.cloud_effort
        )
    if spec.backend == "openai":
        from medext.backends.openai_api import OpenAIBackend

        return OpenAIBackend(spec.model, temperature=spec.cloud_temperature, reasoning_effort=spec.cloud_reasoning_effort)
    raise ValueError(f"unknown backend {spec.backend!r}")


def build_extractor(
    spec: RunSpec,
    *,
    backend: LLMBackend | None = None,
    shots: Sequence[FewShot] | None = None,
    cache_dir: Path | None = None,
) -> PromptedExtractor:
    """`shots` default: loaded from the few-shot gold file for few_shot runs (raises `FewShotUnavailable` if absent).

    Cloud backends are wrapped in the response cache (`backends/cache.py`) unless the config turns it off; `cache_dir`
    defaults to `runs/_cache`. A `backend` passed in (tests) is used as is.
    """
    if shots is None:
        shots = load_fewshot(spec.n_shots) if spec.prompting == "few_shot" else ()
    if backend is None:
        backend = build_backend(spec)
        if spec.cache:
            backend = CachedBackend(backend, cache_dir or DEFAULT_RUNS_DIR / "_cache")
    return PromptedExtractor(
        backend,
        load_prompt_set(spec.prompt_version),
        prompting=spec.prompting,
        stage=spec.stage,
        shots=shots,
        max_retries=spec.max_retries,
    )


def settings_for(spec: RunSpec, run_id: str | None = None) -> RunSettings:
    return RunSettings(
        run_id=run_id or spec.run_id,
        experiment=spec.experiment,
        config=ExtractConfig(seed=spec.seed, max_tokens=spec.max_tokens, num_ctx=spec.num_ctx),
        chunk_max_chars=spec.chunk_max_chars,
        chunk_overlap_chars=spec.chunk_overlap_chars,
    )
