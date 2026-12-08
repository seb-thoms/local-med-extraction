# ==================================================================================================
# Project: Small Local LMs for Clinical Medication Extraction (NLP final project)
# Group:   Celine Isaacs, Swaroop Nayak, Akash Deep Singh, Sebastian Thomas
#
# What it does: Validates model output strictly against the schema; invalid output is recorded,
#               never repaired.
# Output: None (library code, imported by other modules).
# Pipeline stage: 3. Extract (parse/validate step).
# ==================================================================================================
"""Strict output parsing (SPEC.md §6 step 3).

Validation is exactly `ExtractionOutput` (all five keys, lists are lists, status one of three, no extra keys).
Output that fails is invalid: it is recorded as such and counted in the valid-output rate, never repaired. In
particular nothing is stripped, trimmed, or re-extracted from surrounding prose or code fences.
"""

from __future__ import annotations

from dataclasses import dataclass

from pydantic import ValidationError

from medext.schema import ExtractionOutput


@dataclass(frozen=True)
class ParseResult:
    output: ExtractionOutput | None
    error: str | None  # short reason; never contains the model output itself

    @property
    def valid(self) -> bool:
        return self.output is not None


def _summarize(e: ValidationError) -> str:
    try:
        parts = [f"{'.'.join(str(p) for p in err['loc']) or '<root>'}: {err['msg']}" for err in e.errors()[:3]]
        more = len(e.errors()) - 3
        return "; ".join(parts) + (f" (+{more} more)" if more > 0 else "")
    except Exception:  # noqa: BLE001
        return "output does not match the schema"


def parse_output(raw: str) -> ParseResult:
    if not raw or not raw.strip():
        return ParseResult(None, "empty output")
    try:
        return ParseResult(ExtractionOutput.model_validate_json(raw), None)
    except ValidationError as e:
        return ParseResult(None, _summarize(e))
