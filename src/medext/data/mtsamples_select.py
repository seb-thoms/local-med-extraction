# ==================================================================================================
# Project: Small Local LMs for Clinical Medication Extraction (NLP final project)
# Group:   Celine Isaacs, Swaroop Nayak, Akash Deep Singh, Sebastian Thomas
#
# What it does: Rules and seed for choosing and assigning the MTSamples notes (used by
#               scripts/select_mtsamples.py).
# Output: None (library code, imported by other modules).
# Pipeline stage: Data preparation (one-off): MTSamples test labels.
# ==================================================================================================
"""MTSamples: choose the notes we annotate by hand (test only, SPEC.md §2.1, proposed D23).

MTSamples has no medication labels, so we label a sample ourselves. Which notes get labeled is decided here, by
fixed rules and a fixed seed, never by hand (hand-picking favors easy notes). Steps, each printed with its count:

1. drop rows whose `transcription` is empty;
2. drop duplicate notes (the same text is often listed under several specialties): texts are compared after
   collapsing whitespace, and the first row (lowest row id) is kept;
3. keep notes with a medication signal: a dose-like number + unit ("40 mg", "0.5mg", "10 units") or a medication
   section header ("MEDICATIONS:", "DISCHARGE MEDICATIONS", "CURRENT MEDICATIONS"); case-insensitive;
4. keep notes of at most `MAX_CHARS` characters (labeling time; notes above the 3000-character chunk size are
   still included, so chunking and merging are tested).

The eligible notes are shuffled with `SEED` and assigned in order: the first `N_CALIBRATION` are labeled by every
annotator (calibration + inter-annotator agreement), the next `N_PER_ANNOTATOR` go to annotator_1, the next to
annotator_2, and so on. Each annotator labels every note on their list, in order (no swapping or skipping).

The rules never look at model outputs or scores. Raw files are read, never modified (data/DATA.md).
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
RAW_CSV = REPO_ROOT / "data" / "raw" / "MTSamples" / "mtsamples.csv"
OUT_DIR = REPO_ROOT / "data" / "processed" / "mtsamples"

DOSE_RE = re.compile(r"\b\d+(?:\.\d+)?\s?(?:mg|mcg|g|ml|units?)\b", re.IGNORECASE)
SECTION_RE = re.compile(r"MEDICATIONS?\s*:|DISCHARGE MEDICATIONS|CURRENT MEDICATIONS", re.IGNORECASE)
MAX_CHARS = 4000
SEED = 20261124
N_CALIBRATION = 5
N_PER_ANNOTATOR = 24  # 5 + 4 x 24 = 101 labeled notes
GEMINI_BATCH_SIZE = 8  # 3 files per annotator; notes per file uploaded for pre-annotation (small batches: fewer skipped notes)
ANNOTATORS = ("annotator_1", "annotator_2", "annotator_3", "annotator_4")
CALIBRATION = "calibration"
UNASSIGNED = "unassigned"


def note_id(row_id: int) -> str:
    """Example id used everywhere else (unified format, SPEC §2.3): the CSV's original row number."""
    return f"mtsamples_{int(row_id):04d}"


def collapse_whitespace(text: str) -> str:
    return " ".join(text.split())


def has_medication_signal(text: str) -> bool:
    return bool(DOSE_RE.search(text) or SECTION_RE.search(text))


@dataclass
class Selection:
    eligible: pd.DataFrame  # one row per eligible note, in assignment order, with `position` and `assignment`
    counts: list[tuple[str, int]] = field(default_factory=list)  # (step, notes left)


def read_raw(path: Path = RAW_CSV) -> pd.DataFrame:
    df = pd.read_csv(path)
    row_ids = df["Unnamed: 0"] if "Unnamed: 0" in df.columns else pd.Series(range(len(df)))
    if not row_ids.is_unique:
        raise ValueError(f"{path}: row ids are not unique")
    return df.assign(row_id=row_ids.astype(int))


def select_eligible(df: pd.DataFrame) -> tuple[pd.DataFrame, list[tuple[str, int]]]:
    """Steps 1-4. Returns eligible notes sorted by row id, and the count after each step."""
    counts = [("all rows", len(df))]
    df = df.sort_values("row_id")
    text = df["transcription"].fillna("").astype(str)
    df = df[text.str.strip() != ""]
    counts.append(("1. non-empty transcription", len(df)))

    key = df["transcription"].astype(str).map(collapse_whitespace)
    df = df[~key.duplicated(keep="first")]
    counts.append(("2. distinct notes (whitespace-insensitive)", len(df)))

    df = df[df["transcription"].astype(str).map(has_medication_signal)]
    counts.append(("3. medication signal (dose pattern or med section)", len(df)))

    df = df[df["transcription"].astype(str).str.len() <= MAX_CHARS]
    counts.append((f"4. at most {MAX_CHARS} characters", len(df)))
    return df, counts


def assign(
    eligible: pd.DataFrame,
    *,
    seed: int = SEED,
    n_calibration: int = N_CALIBRATION,
    n_per_annotator: int = N_PER_ANNOTATOR,
    annotators: tuple[str, ...] = ANNOTATORS,
) -> pd.DataFrame:
    """Shuffle eligible notes with `seed` (order-independent of the input) and label each with its assignment."""
    needed = n_calibration + n_per_annotator * len(annotators)
    if len(eligible) < needed:
        raise ValueError(f"only {len(eligible)} eligible notes; {needed} needed")
    row_ids = sorted(int(r) for r in eligible["row_id"])
    random.Random(seed).shuffle(row_ids)
    labels = [CALIBRATION] * n_calibration
    for name in annotators:
        labels += [name] * n_per_annotator
    labels += [UNASSIGNED] * (len(row_ids) - len(labels))
    order = pd.DataFrame({"row_id": row_ids, "position": range(1, len(row_ids) + 1), "assignment": labels})
    return order.merge(eligible, on="row_id", how="left")


def build_selection(df: pd.DataFrame, **assign_kwargs) -> Selection:
    eligible, counts = select_eligible(df)
    return Selection(eligible=assign(eligible, **assign_kwargs), counts=counts)


FILTERED_COLUMNS = ["note_id", "position", "assignment", "row_id", "medical_specialty", "sample_name",
                    "description", "n_chars", "transcription"]
SHEET_COLUMNS = ["note_id", "annotator", "drug", "dose", "route", "frequency", "status", "comment"]


def filtered_table(sel: Selection) -> pd.DataFrame:
    out = sel.eligible.copy()
    out["note_id"] = out["row_id"].map(note_id)
    out["n_chars"] = out["transcription"].astype(str).str.len()
    return out[FILTERED_COLUMNS]


def annotation_sheet(sel: Selection, annotators: tuple[str, ...] = ANNOTATORS) -> pd.DataFrame:
    """Template for the shared sheet: one starter row per (note, annotator); add rows for more medications."""
    rows = []
    for _, r in sel.eligible.iterrows():
        if r["assignment"] == UNASSIGNED:
            continue
        who = annotators if r["assignment"] == CALIBRATION else (r["assignment"],)
        for name in who:
            rows.append({"note_id": note_id(r["row_id"]), "annotator": name, "drug": "", "dose": "", "route": "",
                         "frequency": "", "status": "", "comment": ""})
    return pd.DataFrame(rows, columns=SHEET_COLUMNS)


GEMINI_COLUMNS = ["note_id", "transcription"]


def gemini_batches(sel: Selection, batch_size: int = GEMINI_BATCH_SIZE) -> dict[str, pd.DataFrame]:
    """Upload files for pre-annotation of each annotator's own notes: {file stem: note_id + text only}.

    Calibration notes are labeled by hand, independently, and never pre-annotated. They get their own file
    (`calibration_check`), uploaded only after everyone's calibration labels are in, to measure how accurate the
    pre-labels are. Own-note files follow assignment order, `batch_size` notes each (`annotator_1_batch01`, ...).
    """
    table = filtered_table(sel)
    cal = table[table["assignment"] == CALIBRATION][GEMINI_COLUMNS].reset_index(drop=True)
    out: dict[str, pd.DataFrame] = {"calibration_check": cal}
    for name in ANNOTATORS:
        notes = table[table["assignment"] == name][GEMINI_COLUMNS]
        for i, start in enumerate(range(0, len(notes), batch_size), 1):
            out[f"{name}_batch{i:02d}"] = notes.iloc[start:start + batch_size].reset_index(drop=True)
    return out
