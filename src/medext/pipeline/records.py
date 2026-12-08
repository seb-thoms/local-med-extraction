# ==================================================================================================
# Project: Small Local LMs for Clinical Medication Extraction (NLP final project)
# Group:   Celine Isaacs, Swaroop Nayak, Akash Deep Singh, Sebastian Thomas
#
# What it does: Defines the per-example prediction record saved for every note.
# Output: Lines of runs/<run_id>/predictions.jsonl, when written by pipeline/run.py.
# Pipeline stage: 6. Save.
# ==================================================================================================
"""Per-example prediction records (SPEC.md §9). One JSON object per line in `runs/<run_id>/predictions.jsonl`.

`parsed` is the merged, schema-valid output (None if any chunk was invalid); `grounded` is the same with
ungrounded values removed. Both are `{"medications": [...]}` dicts that load straight into `ExtractionOutput`, so
the scorer can be fed with either (`run.load_predictions(run_dir, grounded=...)`). Note text is never stored here.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class PredictionRecord:
    id: str
    source: str
    split: str
    valid: bool  # every chunk produced schema-valid output
    parsed: dict[str, Any] | None
    grounded: dict[str, Any] | None
    n_values: int  # drug + dose/route/frequency values checked by the grounding step
    ungrounded: list[dict[str, Any]]
    latency_s: float  # summed over chunks, stages, and retries
    prompt_tokens: int | None
    completion_tokens: int | None
    status_conflicts: int
    warnings: list[str] = field(default_factory=list)
    chunks: list[dict[str, Any]] = field(default_factory=list)  # index,start,end,valid,error,raw,stage1,...

    @property
    def n_chunks(self) -> int:
        return len(self.chunks)

    @property
    def chunks_invalid(self) -> int:
        return sum(not c["valid"] for c in self.chunks)

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)

    @classmethod
    def from_json(cls, line: str) -> PredictionRecord:
        return cls(**json.loads(line))
