"""Extraction schema v11

- OutputMedication / ExtractionOutput: what every system returns 
- GoldMedication / Gold: gold labels, with aliases and unscored extras 
- Example: the unified internal format every loader produces .

The JSON Schema for constrained decoding is generated with output_json_schema();.
"""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

Status = Literal["active", "discontinued", "neither"]
FieldName = Literal["drug", "dose", "route", "frequency", "status"]
Source = Literal["casi_status", "casi_attr", "mtsamples", "perturbation", "n2c2"]
Split = Literal["train", "validation", "dev", "test"]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class OutputMedication(_Strict):
    drug: str = Field(min_length=1)
    dose: list[str]
    route: list[str]
    frequency: list[str]
    status: Status

    @field_validator("drug")
    @classmethod
    def _drug_not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("drug must be a non-empty string")
        return v


class ExtractionOutput(_Strict):
    medications: list[OutputMedication]


class GoldMedication(_Strict):
    names: list[str] = Field(min_length=1)
    dose: list[str] = []
    route: list[str] = []
    frequency: list[str] = []
    status: Status | None = None
    duration: list[str] = []          # kept for error analysis, never scored
    reason: list[str] = []            # kept for error analysis, never scored
    spans: list[tuple[int, int, str, str]] = []  # [start, end, field, text]; never scored


class Gold(_Strict):
    medications: list[GoldMedication]


class Example(_Strict):
    id: str
    source: Source
    split: Split
    text: str
    gold_fields: list[FieldName]
    gold: Gold


def output_json_schema() -> dict:
    """JSON Schema for constrained decoding (Ollama, llama.cpp, Claude structured output)."""
    return ExtractionOutput.model_json_schema()
