# ==================================================================================================
# Project: Small Local LMs for Clinical Medication Extraction (NLP final project)
# Group:   Celine Isaacs, Swaroop Nayak, Akash Deep Singh, Sebastian Thomas
#
# What it does: Combines the outputs of all chunks of a note, one entry per medication (deduplicated
#               by drug name).
# Output: None (library code, imported by other modules).
# Pipeline stage: 4. Merge.
# ==================================================================================================
"""Merge chunk outputs (SPEC.md §6 step 4): one entry per medication, deduplicated by normalized drug name.

Policy (proposed as D20):
- Medications are keyed by `normalize_drug` (the scorer's own function, so the two never disagree about identity).
  Order is the order of first appearance.
- `dose`/`route`/`frequency` are unioned in order of appearance; identical strings (after trimming) are listed once.
  No semantic merging: "po" and "p.o." both stay, the scorer's relaxed mode treats them as equal.
- `status`: the first occurrence wins. If a later occurrence disagrees, it is counted in `status_conflicts` so the
  run shows how often this happens (single-chunk CASI notes are expected to have none).
- A drug whose normalized name is empty (e.g. "---") cannot be matched with anything; it is kept as its own entry.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from medext.eval.normalize import normalize_drug
from medext.schema import ATTRIBUTE_FIELDS, ExtractionOutput, Medication


@dataclass
class MergeResult:
    output: ExtractionOutput
    status_conflicts: int


def merge_outputs(outputs: Sequence[ExtractionOutput]) -> MergeResult:
    merged: dict[str, dict] = {}
    conflicts = 0
    for output in outputs:
        for med in output.medications:
            key = normalize_drug(med.drug) or f"\x00{len(merged)}"
            entry = merged.get(key)
            if entry is None:
                entry = merged[key] = {"drug": med.drug, "status": med.status, **{f: [] for f in ATTRIBUTE_FIELDS}}
            elif med.status != entry["status"]:
                conflicts += 1
            for f in ATTRIBUTE_FIELDS:
                seen = {v.strip() for v in entry[f]}
                for value in getattr(med, f):
                    if value.strip() not in seen:
                        entry[f].append(value)
                        seen.add(value.strip())
    return MergeResult(
        output=ExtractionOutput(medications=[Medication(**entry) for entry in merged.values()]),
        status_conflicts=conflicts,
    )
