"""CASI medication tasks.

Implements SPEC.md section.

Raw files are read from $MEDEXT_CASI_DIR, or data/raw/casi/ in the repo by default (see data/DATA.md).
"""
import json
import os
import re
from functools import lru_cache
from pathlib import Path

import pandas as pd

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


def name_key(name: str) -> str:
    """Key for collapsing duplicate drug names within a snippet: lowercase, no
    punctuation or whitespace (SPEC 10.1 step 1).
    TODO: import the scorer's drug-name normalizer instead once eval/ has it, so the
    rule lives in one place."""
    return re.sub(r"[\W_]+", "", name.lower())


def parse_status_row(row: dict) -> list[dict]:
    meds: dict[str, dict] = {}
    for status, column in STATUS_COLUMNS.items():
        for name in json.loads(row[column]):
            key = name_key(name)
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
    # one entry per medication, ordered by the first mention of its name in the text
    meds.sort(key=lambda med: min(s["start"] for s in med["spans"] if s["field"] == "drug"))
    return meds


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
