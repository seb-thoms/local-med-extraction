# Results tables

This folder holds the **final, committed results tables**: aggregate numbers only (D22). It is the source of truth
for numbers in the report (PLAN.md working agreements).

- **What goes here:** `tables.md`, `results.csv`, `results.json` produced by `scripts/make_tables.py`, in a dated
  subfolder (e.g. `docs/results/2026-11-29/`).
- **What never goes here:** per-example predictions, raw model output, note text, or anything derived from restricted
  data except aggregate metrics (hard rules 1 and 3). Run folders stay in `runs/` (gitignored).

## Producing a table

```bash
# 1. complete runs must be in runs/ (produced locally or copied from a teammate; never via Git)
# 2. score them; working copies go to runs/tables/ (gitignored)
python scripts/make_tables.py
python scripts/make_tables.py --experiment E1 E3 --compare runs/<run_a> runs/<run_b>
# 3. when the numbers are final, write them here and commit them in a PR
python scripts/make_tables.py --out docs/results/2026-11-29
```

## Sharing results across the team

`make_tables.py` only scores the runs in your own `runs/`, and paired comparisons need both runs' predictions on
one machine. So:

1. **After you finish runs (everyone):**
   - Commit your own table so everyone (and their agents) can see the numbers:
     `python scripts/make_tables.py --experiment <E..> --out docs/results/<YYYY-MM-DD>-<name>`; commit that folder
     in a PR, with a WORKLOG entry saying which systems/datasets it covers and where the table is.
   - Zip your complete `runs/<run_id>/` folders and put them in the team's shared drive (never Git). Only public
     data (CASI, MTSamples) is allowed there.
2. **Combined final table (Sebastian):** copies everyone's run folders into one `runs/`, builds one table with all
   systems plus the paired comparisons (`--compare`), and commits it as `docs/results/<YYYY-MM-DD>/`. **That
   folder is the one the report cites**; the per-person folders are working snapshots.

Only full runs are scored (a `--limit` run is listed as "not included"). Runs are comparable only if made from the
same configs and prompt version; `results.json` records each run's commit and settings, so check it before mixing.

## How to read the tables

- **Headline:** relaxed match, grounding off. Secondary: exact match, and grounding on (ungrounded values removed, E7).
- One table per dataset; datasets are never pooled (D5). Only fields the dataset has gold for are shown.
- Cells are `F1 [low, high]`: a 95% bootstrap CI over examples (≥1000 resamples, fixed seed shown in the file).
- `valid` = valid-output rate; `halluc.` = ungrounded values / all extracted values; `s/note` = mean seconds per
  example without model load time (comparable only between runs on the same machine: see each run's metadata).
- `results.json` records every run id, git commit, run seed, CI seed and resample count (hard rule 6).
