# MTSamples: labeling guide

We label MTSamples notes by hand to get an out-of-distribution test set with all five fields (drug, dose, route,
frequency, status). The notes to label are chosen by a script, not by hand (proposed D23):

```bash
python scripts/select_mtsamples.py   # data/processed/mtsamples/ (gitignored)
```

- `MTSamples_filtered.csv`: every eligible note in assignment order (`position`, `assignment`, note text).
- `annotation_sheet.csv`: template for the shared sheet, one starter row per note and annotator.

## Who labels what

| Assignment | Notes | Labeled by |
|---|---|---|
| `calibration` | positions 1–5 | **all four** annotators, first |
| `annotator_1` … `annotator_4` | 30 each, positions 6–125 | one annotator each |

Each person labels **35 notes** (5 calibration + 30 own); 125 distinct notes in total. Agree who is annotator_1–4
before starting. Label **every** note on your list, in order: don't skip or swap notes you find hard. A note with no
medications gets one row with drug `NONE` (it still tests whether systems invent medications).

## Order of work

1. **Calibration (all four):** everyone labels the 5 calibration notes alone, without discussing them.
2. **Compare:** Sebastian scores each pair of annotators with our scorer (one as gold, one as prediction) and lists
   disagreements. Meet, agree on each disagreement, and settle the open questions below. Update this guide.
3. **Own notes:** each annotator labels their 30 notes, following the updated guide.
4. **Final gold:** calibration notes get one agreed version; agreement (pairwise F1 on the independent calibration
   labels) is reported in the paper.

## The shared sheet

Import `annotation_sheet.csv` into one shared sheet (MTSamples is public). **One row per medication:**

| note_id | annotator | drug | dose | route | frequency | status | comment |
|---|---|---|---|---|---|---|---|
| mtsamples_4179 | annotator_1 | Lasix | 40 mg | p.o. | daily | active | |
| mtsamples_4179 | annotator_1 | aspirin | 81 mg | | | active | |
| mtsamples_1159 | annotator_1 | NONE | | | | | no medications |

- Add a row for every further medication in a note (copy the `note_id` and your annotator name).
- Several values in one cell: separate with ` | ` (e.g. dose `250 mg | 500 mg`). Leave a cell empty if not stated.
- `comment` is for doubts; flag anything you're unsure of instead of guessing.

## Rules (same as the prompts and CASI, so scores are comparable)

1. **One row per distinct medication** in a note; combine repeated mentions.
2. **drug:** the name exactly as written (spelling, capitalization). Don't change brand to generic or back.
   If the same drug appears under two names in the note ("Zofran (ondansetron)"), put both in `drug`, separated by ` | `.
3. **dose, route, frequency:** copy exactly as written. Don't expand abbreviations (b.i.d. stays b.i.d.), convert
   units, or rewrite numbers. A dose can combine strength and count ("300 mg 2 tablets"). Keep p.r.n./as needed in
   the frequency.
4. Fill a value **only if the note states it for that medication.** Never infer.
5. **status:** `active` (taking, started, continued), `discontinued` (stopped, or temporarily on hold), `neither`
   (allergies, considered or recommended only, not taking).
6. **Drug classes** ("antibiotics", "ACE inhibitors"): leave out when a specific drug of that class is named.
7. **No AI tools** while labeling (Claude is one of the evaluated systems; AI help would bias the gold labels).

## Open questions: settle at calibration

- Do **IV fluids** (normal saline, lactated Ringer's), **electrolytes** (potassium chloride), **oxygen**, and
  **anesthesia** (general endotracheal anesthesia; but lidocaine 1% is a drug) count as medications? Many of the
  notes are operative reports, so this matters.
- **Discharge vs. home medications** listed twice with different doses: one row with both doses, or keep the
  discharge list only?
- Akash designs the prompts. If prompts are not frozen yet, he should label only the calibration notes, so that
  reading test notes cannot shape the prompts (indirect tuning on test, hard rule 4).
