"""Breakdown of the grounding check for E7 (SPEC.md §6 step 5, §10.3, RQ5).

The pipeline's "hallucination rate" counts every value whose text is not found in the note. That mixes
different things, so this module sorts each ungrounded value into one of:

  gold_quirk  the value equals a gold value, and the gold value itself is not found in the note
              (e.g. gold "ARB" vs note "ARBs"): grounding removes a correct answer
  reworded    same meaning as a gold value under the relaxed scorer, but not copied as written
              ("twice daily" for "b.i.d."): correct in relaxed mode, removed by grounding
  near_miss   the value's characters are in the note, but not on word borders ("ARB" inside "ARBs")
  not_in_note none of the above: the value is not in the note at all (an invented value)

`reworded` and `gold_quirk` need a gold value to compare with, so they are only assigned for fields the
dataset labels (its gold_fields); unlabeled fields can still be near_miss or not_in_note.

It also measures the check's blind spot: a grounded attribute value that is wrong for its drug but
correct for another drug in the same note ("borrowed"). Grounding cannot catch these.

Reads runs/<run_id>/predictions.jsonl and the gold examples; writes nothing itself (see
scripts/grounding_analysis.py). Note text is never written out.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from medext.eval.normalize import normalize_drug, normalize_value

CATEGORIES = ("gold_quirk", "reworded", "near_miss", "not_in_note")
ATTRS = ("dose", "route", "frequency")


def _relaxed(field_name: str, value: str) -> str:
    return normalize_value(field_name, value, "relaxed")


def _gold_med_for(drug: str, gold_meds) -> object | None:
    key = normalize_drug(drug)
    return next((m for m in gold_meds if key in {normalize_drug(n) for n in m.names}), None)


def categorize(field_name: str, value: str, drug: str, note: str, gold_meds, gold_fields) -> str:
    """Category of one ungrounded value (see module docstring)."""
    labeled = field_name in gold_fields
    if labeled:
        if field_name == "drug":
            gold_values = [n for m in gold_meds for n in m.names]
            same = [g for g in gold_values if normalize_drug(g) == normalize_drug(value)]
            if same:
                return "gold_quirk"
        else:
            gm = _gold_med_for(drug, gold_meds)
            gold_values = list(getattr(gm, field_name)) if gm is not None else []
            if any(normalize_drug(g) == normalize_drug(value) for g in gold_values):
                return "gold_quirk"
            if any(_relaxed(field_name, g) == _relaxed(field_name, value) for g in gold_values):
                return "reworded"
    key = normalize_drug(value)
    if key and key in normalize_drug(note):
        return "near_miss"
    return "not_in_note"


@dataclass
class RunBreakdown:
    run_id: str
    source: str
    n_examples: int = 0
    n_values: int = 0
    n_ungrounded: int = 0
    by_category: Counter = field(default_factory=Counter)
    by_field: Counter = field(default_factory=Counter)          # (field, category) -> count
    borrowed: int = 0                                          # grounded but belongs to another drug
    wrong_grounded: int = 0                                    # grounded attribute values not in gold
    rows: list[dict] = field(default_factory=list)             # one per ungrounded value (no note text)

    @property
    def hallucination_rate(self) -> float:
        return self.n_ungrounded / self.n_values if self.n_values else 0.0

    def rate(self, category: str) -> float:
        return self.by_category[category] / self.n_values if self.n_values else 0.0


def _borrowed(pred_meds, gold_meds, gold_fields) -> tuple[int, int]:
    """(borrowed, wrong) among grounded attribute values of predictions that match a gold medication."""
    borrowed = wrong = 0
    for pm in pred_meds:
        gm = _gold_med_for(pm["drug"], gold_meds)
        if gm is None:
            continue
        others = [m for m in gold_meds if m is not gm]
        for f in ATTRS:
            if f not in gold_fields:
                continue
            own = {_relaxed(f, g) for g in getattr(gm, f)}
            elsewhere = {_relaxed(f, g) for m in others for g in getattr(m, f)}
            for v in pm[f]:
                rv = _relaxed(f, v)
                if rv not in own:
                    wrong += 1
                    if rv in elsewhere:
                        borrowed += 1
    return borrowed, wrong


def analyze_run(run_dir: Path, load_examples: Callable) -> RunBreakdown:
    lines = (Path(run_dir) / "predictions.jsonl").read_text().splitlines()
    records = [json.loads(l) for l in lines if l.strip()]
    if not records:
        raise ValueError(f"{run_dir}: no predictions")
    source, split = records[0]["source"], records[0]["split"]
    gold = {e.id: e for e in load_examples(source, split)}
    out = RunBreakdown(run_id=Path(run_dir).name, source=source)
    for rec in records:
        if rec.get("parsed") is None:      # invalid output: nothing was grounded
            continue
        ex = gold[rec["id"]]
        out.n_examples += 1
        out.n_values += rec["n_values"]
        for u in rec["ungrounded"]:
            cat = categorize(u["field"], u["value"], u["drug"], ex.text, ex.gold.medications, ex.gold_fields)
            out.n_ungrounded += 1
            out.by_category[cat] += 1
            out.by_field[(u["field"], cat)] += 1
            out.rows.append({"run_id": out.run_id, "id": rec["id"], "field": u["field"],
                             "drug": u["drug"], "value": u["value"], "category": cat})
        b, w = _borrowed(rec["grounded"]["medications"], ex.gold.medications, ex.gold_fields)
        out.borrowed += b
        out.wrong_grounded += w
    return out
