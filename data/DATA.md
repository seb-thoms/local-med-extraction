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

- The same file is listed on https://open.fda.gov/data/downloads/ under **Human NDC Directory**. That page renders its
  links with JavaScript; if the direct link above ever breaks, open openFDA's manifest https://api.fda.gov/download.json
  in a browser (see https://open.fda.gov/apis/downloads/) to find the current file. Do not script the download.
- Our copy (Nov 22): `drug-ndc-0001-of-0001.json`, 247,365,930 bytes, 138,569 products, `meta.last_updated`
  2026-11-20. The directory is updated daily, so a later download gives a different lexicon: compare the lexicon's
  sha256 with the one in `WORKLOG.md` (frozen rules: `00185fed27628d95d19aa2c73d2e448cd2fe407bc6287a77d81e0b40791c65ee`)
  before comparing numbers.
- The FDA's own NDC directory zip (`ndctext.zip` on fda.gov) has the same product names in a different layout;
  the lexicon builder reads only the openFDA JSON.
