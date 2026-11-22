"""Experiment configs (SPEC.md §11): one TOML file per experiment in `configs/`, expanded into a grid of runs.

    models x prompting x stages x datasets  ->  one `RunSpec` per run (one model, one setting, one dataset)

Validation is strict: unknown keys are errors. `n2c2` is not a valid dataset (D16). For the Claude backend the
datasets must be the ones the Claude API may be used on (SPEC §4); the backend enforces this again per call.
Runs are ordered model by model so a local server keeps one model loaded for as long as possible.
"""

from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, get_args

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from medext.backends.cloud import CLOUD_ALLOWED_SOURCES
from medext.backends.local import DEFAULT_ALLOWED_HOSTS, DEFAULT_HOST
from medext.schema import Source

DATASETS: tuple[str, ...] = tuple(s for s in get_args(Source) if s != "n2c2")  # n2c2: not approved (D16)


class ConfigError(ValueError):
    """The config file is invalid or incomplete."""


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class ExperimentSection(_Section):
    id: str = Field(min_length=1)
    description: str = ""
    seed: int = 42


class BackendSection(_Section):
    kind: Literal["ollama", "claude"]
    host: str = DEFAULT_HOST
    allowed_hosts: list[str] = Field(default_factory=lambda: list(DEFAULT_ALLOWED_HOSTS))
    num_ctx: int = Field(default=4096, ge=512)
    max_tokens: int = Field(default=1024, ge=16)
    think: bool | None = None  # omit for the non-reasoning models in scope


class GridSection(_Section):
    models: list[str] = Field(default_factory=list)  # may be empty only while a model is undecided (SPEC §13)
    prompting: list[Literal["zero_shot", "few_shot"]] = Field(min_length=1)
    stages: list[Literal["single_stage", "two_stage"]] = Field(min_length=1)
    datasets: list[str] = Field(min_length=1)
    split: Literal["dev", "test"] = "test"

    @field_validator("datasets")
    @classmethod
    def _known_datasets(cls, v: list[str]) -> list[str]:
        bad = [d for d in v if d not in DATASETS]
        if bad:
            raise ValueError(f"unknown datasets {bad}; valid: {list(DATASETS)} (n2c2 was not approved, D16)")
        return v


class PromptsSection(_Section):
    version: str = "v1"
    n_shots: int = Field(default=3, ge=3, le=5)  # SPEC §5: 3-5 examples; used by few_shot only


class PipelineSection(_Section):
    chunk_max_chars: int = Field(default=3000, ge=200)
    chunk_overlap_chars: int = Field(default=300, ge=0)
    max_retries: int = Field(default=0, ge=0, le=1)  # SPEC §6: at most one logged retry

    @model_validator(mode="after")
    def _overlap_smaller(self) -> PipelineSection:
        if self.chunk_overlap_chars >= self.chunk_max_chars:
            raise ValueError("chunk_overlap_chars must be smaller than chunk_max_chars")
        return self


@dataclass(frozen=True)
class RunSpec:
    """Everything needed for one run."""

    experiment: str
    backend: str
    host: str
    allowed_hosts: tuple[str, ...]
    model: str
    prompting: str
    stage: str
    source: str
    split: str
    seed: int
    num_ctx: int
    max_tokens: int
    think: bool | None
    prompt_version: str
    n_shots: int
    chunk_max_chars: int
    chunk_overlap_chars: int
    max_retries: int

    @property
    def run_id(self) -> str:
        model = re.sub(r"[^A-Za-z0-9._-]+", "-", self.model).strip("-")
        return f"{self.experiment}__{model}__{self.prompting}__{self.stage}__{self.source}__{self.split}"


class ExperimentConfig(_Section):
    experiment: ExperimentSection
    backend: BackendSection
    grid: GridSection
    prompts: PromptsSection = Field(default_factory=PromptsSection)
    pipeline: PipelineSection = Field(default_factory=PipelineSection)

    @model_validator(mode="after")
    def _claude_only_on_allowed_datasets(self) -> ExperimentConfig:
        if self.backend.kind == "claude":
            bad = [d for d in self.grid.datasets if d not in CLOUD_ALLOWED_SOURCES]
            if bad:
                raise ValueError(f"the Claude API must not be used on {bad}; allowed: {sorted(CLOUD_ALLOWED_SOURCES)}")
        return self

    def expand(self) -> list[RunSpec]:
        models = [m for m in self.grid.models]
        if not models or any(not m.strip() for m in models):
            raise ConfigError(
                f"experiment {self.experiment.id}: grid.models is empty or has a blank entry. "
                "For the Claude backend the model is an open team decision (SPEC §13): set it explicitly."
            )
        return [
            RunSpec(
                experiment=self.experiment.id,
                backend=self.backend.kind,
                host=self.backend.host,
                allowed_hosts=tuple(self.backend.allowed_hosts),
                model=model,
                prompting=prompting,
                stage=stage,
                source=source,
                split=self.grid.split,
                seed=self.experiment.seed,
                num_ctx=self.backend.num_ctx,
                max_tokens=self.backend.max_tokens,
                think=self.backend.think,
                prompt_version=self.prompts.version,
                n_shots=self.prompts.n_shots,
                chunk_max_chars=self.pipeline.chunk_max_chars,
                chunk_overlap_chars=self.pipeline.chunk_overlap_chars,
                max_retries=self.pipeline.max_retries,
            )
            for model in models
            for prompting in self.grid.prompting
            for stage in self.grid.stages
            for source in self.grid.datasets
        ]


def load_config(path: str | Path) -> ExperimentConfig:
    path = Path(path)
    try:
        with path.open("rb") as f:
            data = tomllib.load(f)
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f"{path}: not valid TOML: {e}") from e
    try:
        return ExperimentConfig.model_validate(data)
    except ValidationError as e:
        problems = "; ".join(f"{'.'.join(map(str, err['loc']))}: {err['msg']}" for err in e.errors())
        raise ConfigError(f"{path}: {problems}") from e
