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

## How to read the tables

- **Headline:** relaxed match, grounding off. Secondary: exact match, and grounding on (ungrounded values removed, E7).
- One table per dataset; datasets are never pooled (D5). Only fields the dataset has gold for are shown.
- Cells are `F1 [low, high]`: a 95% bootstrap CI over examples (≥1000 resamples, fixed seed shown in the file).
- `valid` = valid-output rate; `halluc.` = ungrounded values / all extracted values; `s/note` = mean seconds per
  example without model load time (comparable only between runs on the same machine: see each run's metadata).
- `results.json` records every run id, git commit, run seed, CI seed and resample count (hard rule 6).
