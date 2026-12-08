# ==================================================================================================
# Project: Small Local LMs for Clinical Medication Extraction (NLP final project)
# Group:   Celine Isaacs, Swaroop Nayak, Akash Deep Singh, Sebastian Thomas
#
# What it does: Combines and checks the Gemini pre-labels for the MTSamples notes into one review
#               sheet.
# Output: data/processed/mtsamples/prelabels_combined.csv and notes_to_label.csv.
# Pipeline stage: Data preparation (one-off): MTSamples test labels (step 2, after
#                 select_mtsamples.py).
# ==================================================================================================
"""Combine Gemini pre-labels into one checked review sheet (logic: src/medext/data/mtsamples_prelabel.py).

    python scripts/combine_gemini.py

Reads data/processed/mtsamples/MTSamples_filtered.csv, gemini/*.csv (inputs) and gemini_raw/*.tsv (Gemini's replies,
never modified). Writes, in data/processed/mtsamples/ (gitignored):
  prelabels_combined.csv   one row per medication, shared-sheet columns + source_file + auto_check
  notes_to_label.csv       the 96 labeled notes with their text, in position order (calibration dropped)
Safe to rerun (outputs are derived). Prints counts only.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from medext.data.mtsamples_prelabel import INPUT_DIR, MISSING_NOTE, RAW_DIR, combine, notes_to_label
from medext.data.mtsamples_select import OUT_DIR


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dir", type=Path, default=OUT_DIR)
    args = ap.parse_args(argv)
    raw_dir = RAW_DIR if args.dir == OUT_DIR else args.dir / "gemini_raw"
    input_dir = INPUT_DIR if args.dir == OUT_DIR else args.dir / "gemini"
    filtered_path = args.dir / "MTSamples_filtered.csv"
    if not filtered_path.exists():
        print(f"{filtered_path} not found; run scripts/select_mtsamples.py first", file=sys.stderr)
        return 2
    filtered = pd.read_csv(filtered_path)

    result = combine(filtered, raw_dir, input_dir)
    for p in result.problems:
        print("PROBLEM:", p, file=sys.stderr)
    sheet = result.sheet
    sheet.to_csv(args.dir / "prelabels_combined.csv", index=False)
    notes = notes_to_label(filtered)
    notes.to_csv(args.dir / "notes_to_label.csv", index=False)

    real = sheet[sheet["auto_check"] != MISSING_NOTE]
    flagged = real[real["auto_check"] != ""]
    print(f"{sheet['source_file'].nunique()} Gemini files, {len(real)} rows, {real['note_id'].nunique()} notes "
          f"({(real['drug'] == 'NONE').sum()} NONE rows)")
    print("rows per annotator: " + ", ".join(f"{a} {n}" for a, n in real["annotator"].value_counts().sort_index().items()))
    print(f"rows with auto_check flags: {len(flagged)}; rows with CHECK comments: "
          f"{real['comment'].str.contains('CHECK', na=False).sum()}")
    kinds = flagged["auto_check"].str.split("; ").explode().str.split(":").str[0].value_counts()
    for k, n in kinds.items():
        print(f"  {k:<28} {n}")
    print(f"notes with no Gemini row: {len(result.missing)}" + (f" {[n for _, n in result.missing]}" if result.missing else ""))
    print(f"wrote {args.dir / 'prelabels_combined.csv'} ({len(sheet)} rows) and "
          f"{args.dir / 'notes_to_label.csv'} ({len(notes)} notes)")
    return 1 if result.problems else 0


if __name__ == "__main__":
    sys.exit(main())
