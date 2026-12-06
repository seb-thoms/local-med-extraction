# Data

Data files are not committed to Git.

## CASI (medication annotations)

Re-annotated CASI clinical snippets from Agrawal et al. (2022), "Large Language Models are Few-Shot Clinical Information Extractors" (EMNLP). We use the medication status and medication attribute tasks.

Source: https://huggingface.co/datasets/mitclinicalml/clinical-ie

```bash
git clone https://huggingface.co/datasets/mitclinicalml/clinical-ie data/raw/casi
```

Keep `data/raw/casi/` unchanged; write any processed files to `data/processed/`.

## openFDA NDC directory (rule-baseline drug lexicon)

Public US drug product names (brand, generic, active ingredients). Used only to build the rule baseline's drug
lexicon (`SPEC.md` §7, D21). Download it by hand (no scripts, no API calls) from
https://download.open.fda.gov/drug/ndc/drug-ndc-0001-of-0001.json.zip, unzip `drug-ndc-0001-of-0001.json` into
`data/fda_ndc/`, then build the lexicon:

```bash
python scripts/build_rules_lexicon.py     # writes data/lexicons/rules_lexicon.txt (gitignored)
```

Record the file's `last_updated` date (printed in the lexicon header) when reporting results.

Notes on the download:

- The same file is listed on https://open.fda.gov/data/downloads/ under **Human NDC Directory**.
- Frozen copy (D30): `drug-ndc-0001-of-0001.json`, 246,927,221 bytes, 138,829 products, `meta.last_updated`
  2026-12-04. Lexicon built from it: 6,544 FDA + 12 dev-supplement names, sha256
  `5af42190ed1aee8ad5cd4dec48dce6cd91e79bcded97b938dc13340ac389488d`. The directory is updated daily, so a later
  download gives a different lexicon: compare your lexicon's sha256 with this one (or `prompt_hash` in the E3 run
  metadata) before comparing numbers.
- Superseded (Nov 22, first freeze): NDC data 2026-11-20 (247,365,930 bytes, 138,569 products), 6,532 FDA + 12
  dev-supplement names, sha256 `00185fed27628d95d19aa2c73d2e448cd2fe407bc6287a77d81e0b40791c65ee`. Not reported.
- The FDA's own NDC directory zip (`ndctext.zip` on fda.gov) has the same product names in a different layout;
  the lexicon builder reads only the openFDA JSON.

## MTSamples (out-of-distribution test; 96 notes with Gemini silver labels, D23)

Public transcribed clinical notes, no medication labels. Download by hand from
https://www.kaggle.com/datasets/tboyle10/medicaltranscriptions (Kaggle account needed; check the license and terms
on the page) and put the CSV, unchanged, at `data/raw/MTSamples/mtsamples.csv`.

- Our copy (Nov 24): `mtsamples.csv`, 17,007,236 bytes, 4,999 rows, sha256
  `a92cb78569f460606661ee7da50c92305b60d0fac2be4b06c8d2de0f234612d4`. Compare the sha256 before reusing a selection.
- Columns: row id (`Unnamed: 0`), `description`, `medical_specialty`, `sample_name`, `transcription`, `keywords`.
  Many notes appear twice under different specialties (2,357 distinct notes).
- Choosing and assigning the notes we label (test only, never dev):

```bash
python scripts/select_mtsamples.py   # writes data/processed/mtsamples/: MTSamples_filtered.csv, annotation_sheet.csv, gemini/
python scripts/combine_gemini.py     # Gemini replies (gemini_raw/) -> prelabels_combined.csv + notes_to_label.csv
```

  Kept (Nov 25): only `notes_to_label.csv` (96 notes) and `prelabels_combined.csv` (Gemini's 506 rows, unedited,
  final); the intermediate files and the 5 calibration notes were dropped.
  **These two files are committed** (D24, the only data in git); everything else under `data/` stays gitignored.

  Rules and seed: `src/medext/data/mtsamples_select.py`; how the labels were made: `docs/MTSAMPLES_ANNOTATION.md`.
