# ==================================================================================================
# Project: Small Local LMs for Clinical Medication Extraction (NLP final project)
# Group:   Celine Isaacs, Swaroop Nayak, Akash Deep Singh, Sebastian Thomas
#
# What it does: Chooses which MTSamples notes are labeled (fixed rules + seed) and splits them into
#               labeling batches.
# Output: Files in data/processed/mtsamples/ (selection, annotation sheet, Gemini upload batches).
# Pipeline stage: Data preparation (one-off): MTSamples test labels (step 1).
# ==================================================================================================
"""Select and assign the MTSamples notes we annotate (rules: src/medext/data/mtsamples_select.py, proposed D23).

    python scripts/select_mtsamples.py                 # writes data/processed/mtsamples/ (gitignored)
    python scripts/select_mtsamples.py --raw path/to/mtsamples.csv --out some/dir

Writes:
  MTSamples_filtered.csv     every eligible note, in assignment order (position, assignment, note text)
  annotation_sheet.csv       template for the shared sheet: one starter row per (note, annotator)
  gemini/<annotator>_batchNN.csv   upload files for pre-annotation (note_id + text, own notes only)
  gemini/calibration_check.csv     calibration notes, uploaded only after everyone labeled them by hand

Refuses to overwrite existing outputs (the assignment is made once, like the CASI split) unless --force.
Prints counts only, never note text.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

from medext.data.mtsamples_select import (
    ANNOTATORS, CALIBRATION, MAX_CHARS, N_CALIBRATION, N_PER_ANNOTATOR, OUT_DIR, RAW_CSV, SEED,
    annotation_sheet, build_selection, filtered_table, gemini_batches, read_raw,
)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--raw", type=Path, default=RAW_CSV)
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    ap.add_argument("--force", action="store_true", help="overwrite an existing selection")
    args = ap.parse_args(argv)

    filtered_path, sheet_path = args.out / "MTSamples_filtered.csv", args.out / "annotation_sheet.csv"
    if not args.force and (filtered_path.exists() or sheet_path.exists()):
        print(f"{args.out} already has a selection; it is made once. Use --force only if the team agrees.",
              file=sys.stderr)
        return 2
    if not args.raw.exists():
        print(f"raw file not found: {args.raw} (see data/DATA.md)", file=sys.stderr)
        return 2

    sha = hashlib.sha256(args.raw.read_bytes()).hexdigest()
    sel = build_selection(read_raw(args.raw))
    args.out.mkdir(parents=True, exist_ok=True)
    filtered = filtered_table(sel)
    filtered.to_csv(filtered_path, index=False)
    sheet = annotation_sheet(sel)
    sheet.to_csv(sheet_path, index=False)
    batches = gemini_batches(sel)
    gemini_dir = args.out / "gemini"
    gemini_dir.mkdir(exist_ok=True)
    for old in gemini_dir.glob("*.csv"):  # only reached on a first run or with --force
        old.unlink()
    for stem, notes in batches.items():
        notes.to_csv(gemini_dir / f"{stem}.csv", index=False)

    print(f"raw: {args.raw}  sha256 {sha}")
    for step, n in sel.counts:
        print(f"  {step:<52} {n:>5}")
    counts = filtered["assignment"].value_counts()
    print(f"seed {SEED}; calibration {counts.get(CALIBRATION, 0)} (all annotators), "
          + ", ".join(f"{a} {counts.get(a, 0)}" for a in ANNOTATORS)
          + f", unassigned {counts.get('unassigned', 0)}")
    per = N_CALIBRATION + N_PER_ANNOTATOR
    print(f"each annotator: {per} notes ({N_CALIBRATION} calibration + {N_PER_ANNOTATOR} own); "
          f"distinct labeled notes: {N_CALIBRATION + N_PER_ANNOTATOR * len(ANNOTATORS)}; max {MAX_CHARS} chars")
    print(f"wrote {filtered_path} ({len(filtered)} notes) and {sheet_path} ({len(sheet)} starter rows)")
    print(f"wrote {len(batches)} Gemini upload files to {gemini_dir} "
          f"({len(batches) - 1} own-note batches + calibration_check.csv)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
