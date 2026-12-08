# ==================================================================================================
# Project: Small Local LMs for Clinical Medication Extraction (NLP final project)
# Group:   Celine Isaacs, Swaroop Nayak, Akash Deep Singh, Sebastian Thomas
#
# What it does: Loads the 96 committed MTSamples notes and their Gemini silver labels into the
#               unified example format.
# Output: None (library code, imported by other modules).
# Pipeline stage: 1. Load data (MTSamples, the out-of-distribution test set).
# ==================================================================================================
"""MTSamples loader: the 96 committed notes + Gemini silver labels → unified `Example`s (SPEC.md §2, D23, D24).

Reads the two committed files in `data/processed/mtsamples/` (how they were made: docs/MTSAMPLES_ANNOTATION.md):
- `notes_to_label.csv`: one row per note (`note_id`, ..., `transcription`);
- `prelabels_combined.csv`: one row per medication (`note_id`, `drug`, `dose`, `route`, `frequency`, `status`, ...).

Mapping (all five fields have gold):
- `drug` split on ` | ` → `names` (aliases, D4); `dose` / `route` / `frequency` split on ` | ` → lists; empty → [];
- a row with drug `NONE` means the note has no medications (gold = []);
- rows of one note that share a normalized drug name are merged like CASI (D17); the current files have none.

MTSamples is a test set only: there is no dev split, so nothing here can be used for prompt development.
Files are read, never modified. The loader fails loudly on any inconsistency (unknown note, bad status, ...).
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import pandas as pd

from medext.data.casi import merge_same_name
from medext.data.mtsamples_select import OUT_DIR
from medext.eval.normalize import normalize_drug
from medext.schema import SCORED_FIELDS, Example

DATA_DIR = OUT_DIR
NOTES_FILE = "notes_to_label.csv"
LABELS_FILE = "prelabels_combined.csv"
SEP = "|"
NONE_DRUG = "NONE"
STATUSES = ("active", "discontinued", "neither")
GOLD_FIELDS = list(SCORED_FIELDS)  # drug, dose, route, frequency, status
N_NOTES = 96  # D23; a different count means the files changed


class MTSamplesError(ValueError):
    """The MTSamples files are missing or inconsistent."""


def split_values(cell: str) -> list[str]:
    """` | `-separated cell → list of stripped values, duplicates dropped (order kept)."""
    out: list[str] = []
    for v in str(cell).split(SEP):
        v = v.strip()
        if v and v not in out:
            out.append(v)
    return out


def _read(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise MTSamplesError(f"{path} not found (committed with D24; pull main)")
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def build_medications(rows: pd.DataFrame, note_id: str) -> list[dict]:
    """Label rows of one note → gold medication dicts (`GoldMedication` fields)."""
    if (rows["drug"].str.strip() == NONE_DRUG).any():
        if len(rows) > 1:
            raise MTSamplesError(f"{note_id}: a NONE row must be the note's only row")
        return []
    meds = []
    for r in rows.to_dict("records"):
        names = split_values(r["drug"])
        if not names:
            raise MTSamplesError(f"{note_id}: row with an empty drug")
        status = r["status"].strip()
        if status not in STATUSES:
            raise MTSamplesError(f"{note_id}: drug {names[0]!r} has status {status!r}, expected one of {STATUSES}")
        meds.append({"names": names, "dose": split_values(r["dose"]), "route": split_values(r["route"]),
                     "frequency": split_values(r["frequency"]), "status": status,
                     "duration": [], "reason": [], "spans": []})
    def keys(m: dict) -> set[str]:
        return {normalize_drug(n) for n in m["names"]}

    merged = merge_same_name(meds)
    for m in merged:
        if len({x["status"] for x in meds if keys(x) & keys(m)}) > 1:  # merge would silently keep the first
            raise MTSamplesError(f"{note_id}: drug {m['names'][0]!r} has two statuses")
        for f in ("dose", "route", "frequency"):  # merging concatenates lists; keep each value once
            m[f] = list(dict.fromkeys(m[f]))
    return merged


@lru_cache(maxsize=None)
def _load(data_dir: str) -> tuple[Example, ...]:
    d = Path(data_dir)
    notes, labels = _read(d / NOTES_FILE), _read(d / LABELS_FILE)
    if not notes["note_id"].is_unique:
        raise MTSamplesError(f"{NOTES_FILE}: duplicate note_id")
    unknown = set(labels["note_id"]) - set(notes["note_id"])
    unlabeled = set(notes["note_id"]) - set(labels["note_id"])
    if unknown or unlabeled:
        raise MTSamplesError(f"labels for unknown notes {sorted(unknown)[:5]}; notes without labels {sorted(unlabeled)[:5]}")
    by_note = dict(tuple(labels.groupby("note_id", sort=False)))
    order = notes.sort_values("position", key=lambda s: s.astype(int))
    return tuple(
        Example.model_validate({
            "id": nid, "source": "mtsamples", "split": "test", "text": text, "gold_fields": GOLD_FIELDS,
            "gold": {"medications": build_medications(by_note[nid], nid)},
        })
        for nid, text in zip(order["note_id"], order["transcription"])
    )


def load_mtsamples(split: str = "test", *, data_dir: Path | None = None) -> list[Example]:
    """All MTSamples test examples, in position order. There is no dev split (test only, SPEC §2.1)."""
    if split != "test":
        raise ValueError(f"MTSamples is test only (SPEC §2.1); got split={split!r}")
    examples = _load(str(DATA_DIR if data_dir is None else data_dir))
    if data_dir is None and len(examples) != N_NOTES:
        raise MTSamplesError(f"expected {N_NOTES} notes (D23), found {len(examples)}")
    return [ex.model_copy(deep=True) for ex in examples]
