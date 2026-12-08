# ==================================================================================================
# Project: Small Local LMs for Clinical Medication Extraction (NLP final project)
# Group:   Celine Isaacs, Swaroop Nayak, Akash Deep Singh, Sebastian Thomas
#
# What it does: Logic for combining and automatically checking the Gemini pre-labels (used by
#               scripts/combine_gemini.py).
# Output: None (library code, imported by other modules).
# Pipeline stage: Data preparation (one-off): MTSamples test labels.
# ==================================================================================================
"""MTSamples: combine Gemini pre-labels into one review sheet, with automatic checks (proposed D23).

Inputs (all under data/processed/mtsamples/, gitignored):
- `gemini/<stem>.csv`: the files given to Gemini (`note_id`, `transcription`), written by select_mtsamples.py;
- `gemini_raw/<stem>.tsv`: Gemini's replies, saved unchanged (never edited; they are the record of what it said).

The raw replies are only read. The combined sheet has the shared-sheet columns (`annotator` comes from the file
name) plus `source_file` and `auto_check`, a list of problems for the reviewer:
- `unknown note_id` / `note_id not in this file`: Gemini invented or moved an id;
- `bad status`: not active / discontinued / neither;
- `not in note: <field>=<value>`: the value does not appear in the note text (compared case-insensitively, with
  whitespace collapsed; each ` | `-separated value on its own). Copied values should always appear.
Notes in a file that got no row at all are reported separately (and get a placeholder row so they aren't missed).
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from medext.data.mtsamples_select import ANNOTATORS, OUT_DIR, SHEET_COLUMNS, collapse_whitespace

RAW_DIR = OUT_DIR / "gemini_raw"
INPUT_DIR = OUT_DIR / "gemini"
TSV_COLUMNS = ["note_id", "drug", "dose", "route", "frequency", "status", "comment"]
COMBINED_COLUMNS = SHEET_COLUMNS + ["source_file", "auto_check"]
STATUSES = {"active", "discontinued", "neither"}
VALUE_FIELDS = ("drug", "dose", "route", "frequency")
SEP = "|"
NONE_DRUG = "NONE"
MISSING_NOTE = "MISSING NOTE: Gemini gave no row for this note; label it from scratch"


@dataclass
class Combined:
    sheet: pd.DataFrame
    missing: list[tuple[str, str]] = field(default_factory=list)  # (source_file, note_id) with no row
    problems: list[str] = field(default_factory=list)  # file-level problems (bad header, missing files)


def split_values(cell: str) -> list[str]:
    return [v.strip() for v in str(cell).split(SEP) if v.strip()]


def _key(text: str) -> str:
    return collapse_whitespace(str(text)).casefold()


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f, delimiter="\t"))
    if not rows or [c.strip() for c in rows[0]] != TSV_COLUMNS:
        raise ValueError(f"{path.name}: header must be {TSV_COLUMNS}")
    out = []
    for i, r in enumerate(rows[1:], 2):
        if not any(c.strip() for c in r):
            continue
        if len(r) != len(TSV_COLUMNS):
            raise ValueError(f"{path.name} line {i}: {len(r)} columns, expected {len(TSV_COLUMNS)}")
        out.append({c: v.strip() for c, v in zip(TSV_COLUMNS, r)})
    return out


def check_row(row: dict[str, str], note_text: str | None, file_ids: set[str]) -> list[str]:
    if note_text is None:
        return ["unknown note_id"]
    flags = [] if row["note_id"] in file_ids else ["note_id not in this file"]
    if row["drug"] == NONE_DRUG:
        return flags
    if not row["drug"]:
        flags.append("empty drug")
    if row["status"] not in STATUSES:  # includes an empty status
        flags.append(f"bad status: {row['status'] or '(empty)'}")
    text = _key(note_text)
    for f in VALUE_FIELDS:
        flags += [f"not in note: {f}={v}" for v in split_values(row[f]) if _key(v) not in text]
    return flags


def combine(filtered: pd.DataFrame, raw_dir: Path = RAW_DIR, input_dir: Path = INPUT_DIR) -> Combined:
    """Read every `<annotator>_batchNN.tsv` that has an input file; return the combined, checked sheet."""
    texts = dict(zip(filtered["note_id"], filtered["transcription"].astype(str)))
    position = dict(zip(filtered["note_id"], filtered["position"]))
    rows, missing, problems = [], [], []
    for inp in sorted(input_dir.glob("annotator_*_batch*.csv")):
        annotator = inp.stem.rsplit("_batch", 1)[0]
        if annotator not in ANNOTATORS:
            continue
        tsv = raw_dir / f"{inp.stem}.tsv"
        if not tsv.exists():
            problems.append(f"no Gemini output for {inp.name}")
            continue
        file_ids = list(pd.read_csv(inp)["note_id"])
        seen = set()
        for r in read_tsv(tsv):
            flags = check_row(r, texts.get(r["note_id"]), set(file_ids))
            seen.add(r["note_id"])
            rows.append({**r, "annotator": annotator, "source_file": tsv.name, "auto_check": "; ".join(flags)})
        for nid in file_ids:
            if nid not in seen:
                missing.append((tsv.name, nid))
                rows.append({c: "" for c in TSV_COLUMNS} | {"note_id": nid, "annotator": annotator,
                            "source_file": tsv.name, "auto_check": MISSING_NOTE})
    sheet = pd.DataFrame(rows, columns=COMBINED_COLUMNS)
    if not sheet.empty:  # review order: annotator, then note position, then Gemini's row order
        sheet["_pos"] = sheet["note_id"].map(position).fillna(10**9)
        sheet = sheet.sort_values(["annotator", "_pos"], kind="stable").drop(columns="_pos").reset_index(drop=True)
    return Combined(sheet=sheet, missing=missing, problems=problems)


NOTES_COLUMNS = ["note_id", "position", "assignment", "medical_specialty", "n_chars", "transcription"]


def notes_to_label(filtered: pd.DataFrame) -> pd.DataFrame:
    """The labeled notes (annotator assignments; calibration was dropped, D23) in position order."""
    keep = filtered["assignment"].isin(ANNOTATORS)
    return filtered.loc[keep, NOTES_COLUMNS].sort_values("position").reset_index(drop=True)
