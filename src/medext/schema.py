# ==================================================================================================
# Project: Small Local LMs for Clinical Medication Extraction (NLP final project)
# Group:   Celine Isaacs, Swaroop Nayak, Akash Deep Singh, Sebastian Thomas
#
# What it does: Defines the medication schema (system output, gold labels, unified example) and
#               generates its JSON Schema.
# Output: None (library code, imported by other modules).
# Pipeline stage: Shared by every stage: data loading, prompting, constrained decoding and scoring.
# ==================================================================================================
"""The single definition of the extraction schema (SPEC.md §3, decisions D3–D8).

Everything — prompts, constrained decoding, loaders, backends, fine-tuning targets, and the scorer —
imports from here. Do not redefine these fields anywhere else.

Three groups of models:
- System output:  `Medication`, `ExtractionOutput`   (what every system must return)
- Gold labels:    `GoldMedication`, `GoldAnnotation`  (what loaders produce)
- Dataset record: `Example`                           (unified format, SPEC.md §2.3)

Validation of system output is strict on purpose: output that fails is counted as invalid
(valid-output rate) and is never repaired.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

# --- Vocabularies -------------------------------------------------------------------------

Status = Literal["active", "discontinued", "neither"]
STATUS_VALUES: tuple[str, ...] = ("active", "discontinued", "neither")

# Fields that can be scored. A dataset declares the subset it has gold for (`gold_fields`).
ScoredField = Literal["drug", "dose", "route", "frequency", "status"]
SCORED_FIELDS: tuple[str, ...] = ("drug", "dose", "route", "frequency", "status")

# List-valued attribute fields shared by system output and gold.
ATTRIBUTE_FIELDS: tuple[str, ...] = ("dose", "route", "frequency")

# Field names used in gold character spans.
SpanField = Literal["drug", "dose", "route", "frequency", "duration", "reason"]

Source = Literal["casi_status", "casi_attr", "mtsamples", "perturbation", "n2c2"]
Split = Literal["train", "validation", "dev", "test"]


# --- System output ------------------------------------------------------------------------

class _StrictModel(BaseModel):
    # extra="forbid": unknown keys are invalid. strict=True: no type coercion (e.g. 5 -> "5").
    model_config = ConfigDict(extra="forbid", strict=True)


class Medication(_StrictModel):
    """One medication as output by a system. All five keys are required; `[]` = not stated."""

    drug: str = Field(min_length=1, description="Medication name as written in the note")
    dose: list[str] = Field(description="Amounts as written, e.g. '500 mg', '300 mg 2 tablets'")
    route: list[str] = Field(description="Routes as written, e.g. 'p.o.', 'IV'")
    frequency: list[str] = Field(description="Frequencies as written, e.g. 'b.i.d.', 'every 6 hours p.r.n.'")
    status: Status = Field(
        description="active; discontinued (includes temporarily on hold); "
        "neither (all others, e.g. allergies, potential medications)"
    )

    @field_validator("drug")
    @classmethod
    def _drug_not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("drug must not be blank")
        return v  # never modified: normalization happens in the scorer


class ExtractionOutput(_StrictModel):
    """Top-level system output for one note: `{"medications": [...]}`."""

    medications: list[Medication]


def extraction_json_schema() -> dict[str, Any]:
    """JSON Schema for constrained decoding (Ollama / llama.cpp / Claude). Generated, never hand-written (D8)."""
    return ExtractionOutput.model_json_schema()


# --- Gold labels --------------------------------------------------------------------------

class Span(_StrictModel):
    """Character span in the note text: `text == note[start:end]`."""

    start: int = Field(ge=0)
    end: int = Field(ge=0)
    field: SpanField
    text: str

    @model_validator(mode="after")
    def _ordered(self) -> Span:
        if self.end < self.start:
            raise ValueError("span end must be >= start")
        return self


class GoldMedication(_StrictModel):
    """One gold medication. `names` holds aliases CASI groups as one medication (D4)."""

    names: list[str] = Field(min_length=1)
    dose: list[str] = Field(default_factory=list)
    route: list[str] = Field(default_factory=list)
    frequency: list[str] = Field(default_factory=list)
    status: Status | None = None  # None when the dataset doesn't label status
    duration: list[str] = Field(default_factory=list)  # kept for error analysis, never scored
    reason: list[str] = Field(default_factory=list)  # kept for error analysis, never scored
    spans: list[Span] = Field(default_factory=list)

    @field_validator("names")
    @classmethod
    def _names_not_blank(cls, v: list[str]) -> list[str]:
        if any(not n.strip() for n in v):
            raise ValueError("gold names must not be blank")
        return v


class GoldAnnotation(_StrictModel):
    medications: list[GoldMedication]


# --- Unified dataset record ---------------------------------------------------------------

class Example(_StrictModel):
    """One note/snippet in the unified format (SPEC.md §2.3). Produced only by `medext.data` loaders."""

    id: str = Field(min_length=1)
    source: Source
    split: Split
    text: str
    gold_fields: list[ScoredField] = Field(min_length=1)
    gold: GoldAnnotation

    @model_validator(mode="after")
    def _gold_matches_gold_fields(self) -> Example:
        fields = self.gold_fields
        if "drug" not in fields:
            raise ValueError("gold_fields must include 'drug'")
        if len(set(fields)) != len(fields):
            raise ValueError("gold_fields must not repeat")
        has_status = "status" in fields
        for med in self.gold.medications:
            # Status is labeled iff the dataset declares it.
            if has_status and med.status is None:
                raise ValueError(f"{self.id}: status is in gold_fields but a medication has status=None")
            if not has_status and med.status is not None:
                raise ValueError(f"{self.id}: status is not in gold_fields but a medication has a status")
            # Attribute fields without gold must be empty, so the scorer never sees unlabeled values.
            for f in ATTRIBUTE_FIELDS:
                if f not in fields and getattr(med, f):
                    raise ValueError(f"{self.id}: '{f}' is not in gold_fields but has values")
        return self
