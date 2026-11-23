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
lexicon (`SPEC.md` §7, D21). Download by hand (no scripts, no API calls) from https://open.fda.gov/data/downloads/
(Human NDC Directory) and unzip `drug-ndc-0001-of-0001.json` into `data/fda_ndc/`. Then build the lexicon:

```bash
python scripts/build_rules_lexicon.py     # writes data/lexicons/rules_lexicon.txt (gitignored)
```

Record the file's `last_updated` date (printed in the lexicon header) when reporting results.
