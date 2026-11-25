# MTSamples: how the labels were made

MTSamples gives us an out-of-distribution test set with all five fields (drug, dose, route, frequency, status).
It has no medication labels of its own, so ours come from **Gemini, unreviewed** (D23): they are **silver labels**.
A score on MTSamples measures agreement with Gemini, not correctness. Report it separately from CASI, never pooled,
and say so in the paper.

## The two files

In `data/processed/mtsamples/`, **committed to git** (D24, the only data in the repo):

- **`notes_to_label.csv`**: the 96 notes (`note_id`, `position`, `assignment`, `medical_specialty`, `n_chars`,
  `transcription`).
- **`prelabels_combined.csv`**: Gemini's labels, one row per medication (506 rows, all 96 notes): `note_id`,
  `annotator`, `drug`, `dose`, `route`, `frequency`, `status`, `comment`, `source_file`, `auto_check`. These are
  the final labels. **Never edit them** (no partial fixes: changing some rows without reviewing all of them adds
  its own bias).
  - `drug`…`status` and `comment` are Gemini's. Several values in one cell are separated by ` | `. `NONE` means the
    note has no medications (1 note).
  - `annotator` and `source_file` only record which upload file the row came from (the notes were first split
    into 4 × 24 for review, which was then dropped).
  - `auto_check` lists problems our script found (1 row: a dose not copied exactly from the note).
  - `comment` holds Gemini's own doubts (`CHECK: …`, 202 rows), mostly fluids/oxygen/anesthesia and class-only
    mentions. They are kept as labels.

## How they were made (Nov 24)

1. **Selection** (`scripts/select_mtsamples.py`, rules + seed in `src/medext/data/mtsamples_select.py`): 4,999 rows →
   4,966 non-empty → 2,357 distinct → 1,190 with a medication signal → 823 of at most 4,000 characters, shuffled
   with seed 20261124. Positions 1–5 were planned as calibration notes; calibration was dropped and those 5 notes
   are not used. Positions 6–101 (96 notes) were labeled.
2. **Gemini** (web app, no temperature control, so not reproducible) labeled 12 files of 8 notes each, one file at
   a time, with the prompt below.
3. **Combine** (`scripts/combine_gemini.py`, `src/medext/data/mtsamples_prelabel.py`): replies merged unchanged and
   checked (no unknown or moved note ids, no bad statuses, every note covered). The combined file was checked to
   hold every raw reply row exactly; the intermediate files were then deleted.

Gemini is not one of the evaluated systems. Known limitations for the paper: no human check, so the label error
rate is unknown (some routes were inferred, e.g. "suggests IV"); labels may favor systems that behave like an LLM
(likely helps the cloud model and hurts the rule baseline); fluids, anesthesia and drug classes are included as
Gemini chose; ~40% of the notes are surgery notes; notes over 4,000 characters are not covered.

## Gemini prompt (as used)

```text
You are helping annotate medications in clinical notes for a research test set. The attached CSV has two columns,
note_id and transcription; each row is one note.

For EVERY note in the file, list each distinct medication mentioned. Output ONLY a tab-separated table (no markdown,
no code block, no explanations) with this header line:
note_id	drug	dose	route	frequency	status	comment

Rules:
1. One row per distinct medication per note. Combine repeated mentions of the same drug into one row.
2. drug: the name exactly as written. If the note gives two names for the same drug ("Zofran (ondansetron)"), put
   both, separated by " | ".
3. dose, route, frequency: copy exactly as written in the note, character for character. Do not expand
   abbreviations (b.i.d. stays b.i.d.), convert units, or rewrite numbers. A dose can combine strength and count
   ("300 mg 2 tablets"). Keep "p.r.n." / "as needed" in the frequency. Several different values for one drug:
   separate them with " | ".
4. Fill a value only if the note states it for that medication. Never infer or use typical values. Leave the cell
   empty if it is not stated.
5. status: "active" (taking, started, continued), "discontinued" (stopped, or temporarily on hold), "neither"
   (allergies, considered or recommended only, not taking).
6. Drug classes ("antibiotics", "pain medications"): include only if no specific drug of that class is named in the
   note, with comment "CHECK: class only".
7. IV fluids, electrolytes, oxygen, and anesthesia types (e.g. "general endotracheal anesthesia"): include them,
   with comment "CHECK: fluid/electrolyte/oxygen/anesthesia". Local anesthetics such as lidocaine are drugs.
8. Do not include procedures, devices, lab tests, or medication lists that are only referred to ("see list").
9. A note with no medications: one row with drug NONE and the other cells empty.
10. Use each note_id exactly as in the file; every note_id in the file must appear at least once. Do not copy the
    note text into the output.
11. If you are unsure about a row, still give it, and explain in comment starting with "CHECK:".
12. Same drug with different statuses in one note: one row; status = the drug's status at the end of the note
    (stopped then restarted → active), with comment "CHECK: status changed".
13. Fluids or anesthesia with a stated amount: put the amount in dose exactly as written ("1 liter"), with the CHECK
    comment.
```

Rules 12–13 were given as answers to Gemini's questions during the run.

## Loader

`medext.data.mtsamples.load_mtsamples()` (also `registry.load_examples("mtsamples", "test")`) turns the two files into `Example`s: `source="mtsamples"`, `split="test"`, all five gold fields.
Group `prelabels_combined.csv` rows by `note_id`; `drug` split on ` | ` → `names`; other fields split on ` | `; a
`NONE` row → no medications. It fails loudly on any inconsistency. Prompts, few-shot examples and rules must never be
tuned on these notes (hard rule 4).
