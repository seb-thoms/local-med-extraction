# CASI Medication Data: Format

Source: `mitclinicalml/clinical-ie` on Hugging Face (Agrawal et al., 2022). Gated: each
member must log in and accept the dataset conditions. Annotations are MIT-licensed; the
underlying CASI text has its own license.

We use two of the repository's tasks. The others (coreference, sense disambiguation)
are out of scope.

## Files

| File | Rows | Columns |

| `medication_status_dev.csv` | 5 | index, snippet, active_medications, discontinued_medications, neither_medications |
| `medication_status_test.csv` | 100 | same |
| `medication_attr_dev.csv` | 5 | index, snippet, annotations |
| `medication_attr_test.csv` | 100 | same |

- `index` runs 0–4 in dev and 5–104 in test. Our IDs are built from it:
  `casi_status_0000` … `casi_status_0104` and `casi_attr_0000` … `casi_attr_0104`.
- `snippet` is the note text. Names and dates are de-identified with placeholders such
  as `_%#NAME#%_` and `_%#MMDD2006#%_`.

## Medication status task

Each status column is a JSON list of drug names, as written in the snippet:

```
active_medications:       ["6 MP", "Bactrim"]
discontinued_medications: ["dapsone"]
neither_medications:      []
```

Labeling rules, from the dataset card:

- "Discontinued" includes medications temporarily on hold.
- "Neither" covers everything else, such as allergies and potential medications.
- Electrolytes, IV fluids, route, and dosage are not labeled.
- Drug classes (e.g. "ACE-inhibitor") are excluded when a specific drug is named.

**There are no dose, route, or frequency labels in this task.** We use it only to score
`drug` and `status`.

## Medication attribute task

`annotations` is a JSON list of spans, each `[start, end, label, text]`, with
character offsets into `snippet`:

```
[[124, 134, "Medication0", "Tylenol PM"],
 [250, 255, "Dosage0",     "25 gm"],
 [259, 266, "Medication0", "Tylenol"],
 [271, 278, "Dosage1",     "1250 mg"],
 [282, 290, "Medication1", "Benadryl"]]
```

- The number in each label links attributes to a drug: `Dosage1` belongs to
  `Medication1`.
- One drug can have several mentions with the same number ("Tylenol PM" and "Tylenol"
  are both `Medication0`).
- Guidelines follow the 2009 i2b2 medication challenge, with attributes allowed to have
  multiple spans.

Span types in the data (dev + test, all 105 snippets):

| Type | Spans | Used as |
|---|---|---|
| Medication | 313 | `drug` (includes repeat mentions of the same drug) |
| Dosage | 147 | `dose` |
| Frequency | 144 | `frequency` |
| Route | 103 | `route` |
| Reason | 105 | not used |
| Duration | 34 | not used |

**There are no status labels in this task.** We use it to score `drug`, `dose`, `route`,
and `frequency`.

## Conversion to our schema

Implemented in `casi_loader.py`.

| CASI | Our schema |
|---|---|
| `snippet` | `text` |
| status column a drug appears in | `status` (`active` / `discontinued` / `neither`) |
| `Medication<k>` (first mention in the text) | `drug` |
| all `Medication<k>` mentions | `drug_aliases` (record-level, for matching) |
| `Dosage<k>` | `dose` |
| `Route<k>` | `route` |
| `Frequency<k>` | `frequency` |
| `Duration<k>`, `Reason<k>` | not used |
| span offsets | `spans` (record-level, for the grounding check) |

When a field has several spans for one drug, they are joined with `"; "`, ordered by
position in the text.

## Label counts after loading

From `python casi_loader.py`, with `casi_attr_0004` excluded:

**Status task** (105 snippets: 5 dev, 100 test): 354 medications, of which 201 active,
119 discontinued, and 34 neither.

**Attribute task** (104 snippets: 4 dev, 100 test): 290 distinct medications, with
dose filled for 140, frequency for 140, and route for 93. About half of medications have
no dose or frequency in the text, so a correct system must often output `null`.

Implications for evaluation:

- "Neither" has only 34 examples, so its per-class scores will have wide confidence
  intervals. Report them, but don't draw strong conclusions from them alone.
- Route has the fewest labels (93), so route F1 is the least precise of the attributes.
- Scoring must reward correct `null`s and penalize invented values, since roughly half
  of dose and frequency fields are empty in the gold labels.

## Splits and quarantine

- We use the released split: 5 dev and 100 test snippets per task.
- `casi_attr_0004` (the last attribute dev example) is excluded from all splits; see
  SPEC.md §2.4. The attribute dev set therefore has 4 examples.
- With so little dev data, all dev examples go to few-shot prompts and prompt
  development. Nothing is ever tuned on test.

## Open decisions for the team

1. When a drug has several mentions, should the scorer accept any alias as a match?
   The loader stores aliases so this is possible.
2. Should `duration` and `reason` be added to the schema, given CASI labels them?
3. CLAUDE.md says the CASI split is ~25 dev / ~80 test. It should be updated to the
   released 5 / 100.
