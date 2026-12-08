# ==================================================================================================
# Project: Small Local LMs for Clinical Medication Extraction (NLP final project)
# Group:   Celine Isaacs, Swaroop Nayak, Akash Deep Singh, Sebastian Thomas
#
# What it does: Sorts ungrounded values (not found in the note) into categories such as unstated
#               route or copied example.
# Output: None (library code, imported by other modules).
# Pipeline stage: 7. Evaluate (grounding error analysis, E7).
# ==================================================================================================
"""Breakdown of the grounding check for E7 (SPEC.md §6 step 5, §10.3, RQ5).

The pipeline's "hallucination rate" counts every value whose text is not found in the note. That mixes
very different things, so this module sorts each ungrounded value into one category:

Compared with gold (only for fields the dataset labels, its gold_fields):
  gold_quirk   equals a gold value that itself is not found in the note (gold "ARB" vs note "ARBs")
  reworded     same meaning as a gold value under the relaxed scorer, not copied as written
               ("daily" for "per day"): the only category where grounding removes a correct answer
Compared with the note:
  near_miss    the value's characters are in the note but not on word borders (4+ characters only;
               shorter values like "IV" occur inside other words by chance)
Not in the note at all, by pattern:
  placeholder  text standing in for "not stated" ("not stated", "none", empty) instead of []
  wrong_field  a value of another field: a frequency as a dose ("q 24 h"), "p.r.n." as a route,
               a status word as a frequency, or several fields in one value
  schema_example  exactly one of the example values in the schema's field descriptions or the prompt
               templates ("300 mg 2 tablets"); common forms such as "p.o." are also examples, so this
               count is an upper bound on copying
  unsupported_route_frequency  any other route or frequency the note does not state (mostly typical
               defaults such as "oral" or "as needed")
  unsupported_dose_drug        any other dose or drug name the note does not contain

It also measures a blind spot of the check: a grounded attribute value that is wrong for its drug but
correct for another drug in the same note ("borrowed"). Grounding cannot catch these. (Non-medications
extracted as drugs, e.g. a section header, are another blind spot; they need a human to spot.)

Reads runs/<run_id>/predictions.jsonl and the gold examples. Note text is never written out.
"""

from __future__ import annotations

import glob
import json
import re
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path

from medext.eval.normalize import normalize_drug, normalize_value

CATEGORIES = ("gold_quirk", "reworded", "near_miss", "placeholder", "wrong_field", "schema_example",
              "unsupported_route_frequency", "unsupported_dose_drug")
ATTRS = ("dose", "route", "frequency")
MIN_NEAR_MISS_CHARS = 4

PLACEHOLDERS = {"notstated", "notmentioned", "notspecified", "notgiven", "notavailable", "none", "na",
                "nil", "null", "unknown", "nomedication", "nomedications", "nomedicationsmentioned",
                "notapplicable"}
STATUS_WORDS = {"active", "discontinued", "neither"}
_FREQ_LIKE = re.compile(r"\bq\.?\s?\d|\bq\.?\s?(?:d|h|am|pm|hs|i\.?d|o\.?d)\b|\b(?:b|t|q)\.?i\.?d\b|daily"
                        r"|\bper day\b|times? (?:a|per) day|every \d|\bweekly\b|\bnightly\b", re.I)
_PRN = {"prn", "asneeded"}
_DOSE_LIKE = re.compile(r"\d\s*(?:mg|mcg|g|gm|ml|units?|tablets?|tabs?|caps?(?:ules?)?|puffs?|meq)\b", re.I)


def _relaxed(field_name: str, value: str) -> str:
    return normalize_value(field_name, value, "relaxed")


def _gold_med_for(drug: str, gold_meds) -> object | None:
    """The gold medication a predicted drug name refers to: an exact normalized match, or else a gold
    name the prediction starts with (models sometimes return a whole line, "Lisinopril 10 mg p.o.")."""
    key = normalize_drug(drug)
    exact = next((m for m in gold_meds if key in {normalize_drug(n) for n in m.names}), None)
    if exact is not None or not key:
        return exact
    return next((m for m in gold_meds
                 if any(len(g) >= MIN_NEAR_MISS_CHARS and key.startswith(g)
                        for g in (normalize_drug(n) for n in m.names))), None)


def schema_examples() -> set[str]:
    """Normalized example values quoted in the schema's field descriptions and in the prompt templates."""
    from medext.schema import extraction_json_schema  # imported here so tests can run without it
    texts = [json.dumps(extraction_json_schema())]
    root = Path(__file__).resolve().parents[1] / "prompts"
    texts += [Path(p).read_text() for p in glob.glob(str(root / "v*" / "*.txt"))]
    found = set()
    for t in texts:
        found |= {normalize_drug(m) for m in re.findall(r"'([^'\n]{1,40})'", t)}
        found |= {normalize_drug(m) for m in re.findall(r'"([^"\n]{1,40})"', t)
                  if re.search(r"\d|\.", m)}       # double-quoted strings only if value-like
    return {f for f in found if f}


def _wrong_field(field_name: str, value: str) -> bool:
    v = normalize_drug(value)
    if ":" in value or ";" in value or v in STATUS_WORDS:
        return True
    if field_name == "dose":
        return bool(_FREQ_LIKE.search(value)) or v in _PRN
    if field_name == "route":
        return v in _PRN or bool(_FREQ_LIKE.search(value)) or bool(_DOSE_LIKE.search(value))
    if field_name == "frequency":
        return bool(_DOSE_LIKE.search(value))
    return False


def categorize(field_name: str, value: str, drug: str, note: str, gold_meds, gold_fields,
               examples: Iterable[str] = ()) -> str:
    """Category of one ungrounded value (see module docstring)."""
    if field_name in gold_fields:
        if field_name == "drug":
            if any(normalize_drug(g) == normalize_drug(value) for m in gold_meds for g in m.names):
                return "gold_quirk"
        else:
            gm = _gold_med_for(drug, gold_meds)
            gold_values = list(getattr(gm, field_name)) if gm is not None else []
            if any(normalize_drug(g) == normalize_drug(value) for g in gold_values):
                return "gold_quirk"
            if any(_relaxed(field_name, g) == _relaxed(field_name, value) for g in gold_values):
                return "reworded"
    key = normalize_drug(value)
    if len(key) >= MIN_NEAR_MISS_CHARS and key in normalize_drug(note):
        return "near_miss"
    if not key or key in PLACEHOLDERS:
        return "placeholder"
    if field_name != "drug" and _wrong_field(field_name, value):
        return "wrong_field"
    if key in set(examples):
        return "schema_example"
    if field_name in ("route", "frequency"):
        return "unsupported_route_frequency"
    return "unsupported_dose_drug"


@dataclass
class RunBreakdown:
    run_id: str
    source: str
    stage: str = ""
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


def analyze_run(run_dir: Path, load_examples: Callable, examples: Iterable[str] = ()) -> RunBreakdown:
    lines = (Path(run_dir) / "predictions.jsonl").read_text().splitlines()
    records = [json.loads(l) for l in lines if l.strip()]
    if not records:
        raise ValueError(f"{run_dir}: no predictions")
    source, split = records[0]["source"], records[0]["split"]
    gold = {e.id: e for e in load_examples(source, split)}
    vocab = set(examples)
    stage = next((s for s in ("single_stage", "two_stage") if s in Path(run_dir).name), "")
    out = RunBreakdown(run_id=Path(run_dir).name, source=source, stage=stage)
    for rec in records:
        if rec.get("parsed") is None:      # invalid output: nothing was grounded
            continue
        ex = gold[rec["id"]]
        out.n_examples += 1
        out.n_values += rec["n_values"]
        for u in rec["ungrounded"]:
            cat = categorize(u["field"], u["value"], u["drug"], ex.text, ex.gold.medications,
                             ex.gold_fields, vocab)
            out.n_ungrounded += 1
            out.by_category[cat] += 1
            out.by_field[(u["field"], cat)] += 1
            out.rows.append({"run_id": out.run_id, "id": rec["id"], "field": u["field"],
                             "drug": u["drug"], "value": u["value"], "category": cat})
        b, w = _borrowed(rec["grounded"]["medications"], ex.gold.medications, ex.gold_fields)
        out.borrowed += b
        out.wrong_grounded += w
    return out
