# ==================================================================================================
# Project: Small Local LMs for Clinical Medication Extraction (NLP final project)
# Group:   Celine Isaacs, Swaroop Nayak, Akash Deep Singh, Sebastian Thomas
#
# What it does: Loads the two CASI medication tasks into the unified example format (released split,
#               quarantine applied).
# Output: None (library code, imported by other modules).
# Pipeline stage: 1. Load data (CASI, the main test set).
# ==================================================================================================
"""CASI medication tasks.

Implements SPEC.md §2.3–2.4 (unified format, released split) and §3.4 (mapping to the gold schema).
Format notes: docs/CASI_FORMAT.md.

Raw files are read from $MEDEXT_CASI_DIR, or data/raw/casi/ in the repo by default (see data/DATA.md).
"""
import json
import os
import re
from functools import lru_cache
from pathlib import Path

import pandas as pd

from medext.eval.normalize import normalize_drug
from medext.schema import Example

REPO_ROOT = Path(__file__).resolve().parents[3]
TASKS = ("status", "attr")
SPLITS = ("dev", "test")
GOLD_FIELDS = {
    "status": ["drug", "status"],
    "attr": ["drug", "dose", "route", "frequency"],
}
STATUS_COLUMNS = {
    "active": "active_medications",
    "discontinued": "discontinued_medications",
    "neither": "neither_medications",
}
# CASI attribute span type -> gold field (SPEC 3.4)
SPAN_FIELDS = {
    "Medication": "names",
    "Dosage": "dose",
    "Route": "route",
    "Frequency": "frequency",
    "Duration": "duration",
    "Reason": "reason",
}
_SPAN_LABEL = re.compile(r"^([A-Za-z]+?)(\d+)$")


def raw_dir() -> Path:
    return Path(os.environ.get("MEDEXT_CASI_DIR", REPO_ROOT / "data" / "raw" / "casi"))


def parse_status_row(row: dict) -> list[dict]:
    meds: dict[str, dict] = {}
    for status, column in STATUS_COLUMNS.items():
        for name in json.loads(row[column]):
            key = normalize_drug(name)  # the scorer's rule (SPEC 10.1, D12): one place
            if key in meds:
                if meds[key]["status"] != status:
                    raise ValueError(
                        f"index {row['index']}: '{name}' is labeled both "
                        f"{meds[key]['status']} and {status}; needs a team decision (SPEC 3.4)")
                if name not in meds[key]["names"]:
                    meds[key]["names"].append(name)
            else:
                meds[key] = {"names": [name], "status": status}
    return list(meds.values())


def parse_attr_row(row: dict) -> list[dict]:
    text = row["snippet"]
    groups: dict[int, list] = {}
    for start, end, label, span_text in json.loads(row["annotations"]):
        m = _SPAN_LABEL.match(label)
        if not m or m.group(1) not in SPAN_FIELDS:
            raise ValueError(f"index {row['index']}: unknown span label '{label}'")
        groups.setdefault(int(m.group(2)), []).append(
            (int(start), int(end), SPAN_FIELDS[m.group(1)], span_text))

    meds = []
    for k, spans in groups.items():
        spans.sort(key=lambda s: (s[0], s[1]))
        if not any(field == "names" for _, _, field, _ in spans):
            raise ValueError(f"index {row['index']}: Medication{k} has attributes but no name")
        med = {"names": [], "dose": [], "route": [], "frequency": [],
               "duration": [], "reason": [], "status": None, "spans": []}
        for start, end, field, span_text in spans:
            if field == "names":
                if span_text not in med["names"]:
                    med["names"].append(span_text)
            else:
                med[field].append(span_text)
            # gold spans use the schema's field names: a medication-name span is "drug"
            med["spans"].append({"start": start, "end": end,
                                 "field": "drug" if field == "names" else field, "text": span_text})
        meds.append(med)
    meds = merge_same_name(meds)
    # one entry per medication, ordered by the first mention of its name in the text
    meds.sort(key=lambda med: min(s["start"] for s in med["spans"] if s["field"] == "drug"))
    return meds


_LIST_FIELDS = ("dose", "route", "frequency", "duration", "reason")


def merge_same_name(meds: list[dict]) -> list[dict]:
    """Merge gold medications in one snippet that share a normalized drug name (SPEC 3.4, D17).

    CASI sometimes labels one drug as two medications (e.g. Herceptin "weekly for 12 weeks" and
    Herceptin "for a total of 1 year"). Systems output one entry per drug and the pipeline and scorer
    merge by normalized name, so gold is merged the same way: names and spans are combined and every
    list field is concatenated. Merging is transitive through shared aliases.
    """
    merged: list[dict] = []
    for med in meds:
        keys = {normalize_drug(n) for n in med["names"]}
        hits = [m for m in merged if keys & {normalize_drug(n) for n in m["names"]}]
        if not hits:
            merged.append({**med, **{f: list(med[f]) for f in (*_LIST_FIELDS, "names", "spans")}})
            continue
        target = hits[0]
        for other in [*hits[1:], med]:
            for name in other["names"]:
                if name not in target["names"]:
                    target["names"].append(name)
            for f in _LIST_FIELDS:
                target[f].extend(other[f])
            target["spans"].extend(other["spans"])
            if other is not med:
                merged.remove(other)
    for m in merged:
        m["spans"].sort(key=lambda s: (s["start"], s["end"]))
    return merged


def build_record(task: str, split: str, row: dict) -> dict:
    parse = parse_status_row if task == "status" else parse_attr_row
    return {
        "id": f"casi_{task}_{int(row['index']):04d}",
        "source": f"casi_{task}",
        "split": split,
        "text": row["snippet"],
        "gold_fields": GOLD_FIELDS[task],
        "gold": {"medications": parse(row)},
    }


@lru_cache(maxsize=None)
def _load(task: str, split: str) -> tuple[Example, ...]:
    if task not in TASKS or split not in SPLITS:
        raise ValueError(f"task must be one of {TASKS}, split one of {SPLITS}")
    path = raw_dir() / f"medication_{task}_{split}.csv"
    rows = pd.read_csv(path).to_dict("records")
    return tuple(Example.model_validate(build_record(task, split, row)) for row in rows)


def load_casi(task: str, split: str) -> list[Example]:
    """All examples of one task and split, quarantined ones included.

    For evaluation and data checks only. Prompt-building and few-shot code must use
    medext.data.dev.dev_pool() instead (SPEC 2.4)."""
    return [ex.model_copy(deep=True) for ex in _load(task, split)]


def span_offset_mismatches(examples: list[Example]) -> list[str]:
    """Spans whose offsets don't reproduce their text (data sanity check)."""
    bad = []
    for ex in examples:
        for med in ex.gold.medications:
            for sp in med.spans:
                if ex.text[sp.start:sp.end] != sp.text:
                    bad.append(f"{ex.id} {sp.field} [{sp.start}:{sp.end}] "
                               f"expected {sp.text!r}, got {ex.text[sp.start:sp.end]!r}")
    return bad


def shared_snippets() -> list[tuple[str, str]]:
    """(status id, attr id) pairs with identical text across the two tasks."""
    from medext.data.dev import text_key
    by_text = {}
    for split in SPLITS:
        for ex in load_casi("status", split):
            by_text.setdefault(text_key(ex.text), []).append(ex.id)
    return [(sid, ex.id) for split in SPLITS for ex in load_casi("attr", split)
            for sid in by_text.get(text_key(ex.text), [])]


if __name__ == "__main__":
    from collections import Counter
    for task in TASKS:
        for split in SPLITS:
            exs = load_casi(task, split)
            meds = [m for e in exs for m in e.gold.medications]
            line = f"{task:<6} {split:<4} {len(exs):>3} snippets, {len(meds):>3} medications"
            if task == "status":
                line += f"  {dict(Counter(m.status for m in meds))}"
            else:
                filled = {f: sum(bool(getattr(m, f)) for m in meds) for f in ("dose", "route", "frequency")}
                line += f"  with values: {filled}"
            print(line)
    pairs = shared_snippets()
    print(f"\nSnippets shared by both tasks: {len(pairs)}")
    for sid, aid in pairs:
        print(f"  {sid} <-> {aid}")
    bad = span_offset_mismatches(load_casi("attr", "dev") + load_casi("attr", "test"))
    print(f"Span offset mismatches: {len(bad)}")
