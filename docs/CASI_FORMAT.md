# CASI Medication Data: Format

Source: `mitclinicalml/clinical-ie` on Hugging Face (Agrawal et al., 2022). Gated: each
member must log in and accept the dataset conditions. Annotations are MIT-licensed; the
underlying CASI text has its own license.

We use two of the repository's tasks. The others (coreference, sense disambiguation)
are out of scope.

## Files

| File | Rows | Columns |
|---|---|---|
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

Implemented in `src/medext/data/casi.py`; produces `Example` objects from `medext.schema`
(gold format: SPEC.md §3.2, mapping: §3.4).

| CASI | Gold field |
|---|---|
| `snippet` | `text` |
| status column a drug appears in | `status` (`active` / `discontinued` / `neither`); `null` in the attribute task |
| all `Medication<k>` mentions | `names` (aliases, in text order) |
| `Dosage<k>` | `dose` (list) |
| `Route<k>` | `route` (list) |
| `Frequency<k>` | `frequency` (list) |
| `Duration<k>`, `Reason<k>` | `duration`, `reason` (lists; kept for error analysis, never scored) |
| span offsets | `spans` (`Span` objects; the name field is `"drug"`) |

- Several spans of one type become several list items, in text order. `[]` means no label.
- **Same drug twice in one snippet:** status-task names that normalize to the same drug
  ("Vancomycin", "vancomycin") are one medication. In the attribute task, groups whose names
  share a normalized drug name are merged into one medication, with their lists concatenated
  (D17). This affects 3 test snippets: `casi_attr_0029` (Herceptin), `casi_attr_0032`
  (gentamicin), and `casi_attr_0083` (Ondansetron/Zofran).

## Label counts after loading

From `python -m medext.data.casi` (all snippets, quarantined one included):

**Status task** (5 dev, 100 test): 350 medications after collapsing 4 case duplicates —
200 active, 116 discontinued, 34 neither.

**Attribute task** (5 dev, 100 test): 289 medications (14 dev, 275 test). In test, dose is
filled for 128, frequency for 132, and route for 83. Many medications have no dose, route,
or frequency in the text, so a correct system must often output `[]`.

Implications for evaluation:

- "Neither" has only 34 examples, so its per-class scores will have wide confidence
  intervals. Report them, but don't draw strong conclusions from them alone.
- Route has the fewest labels, so route F1 is the least precise of the attributes.
- Correct empty lists cost nothing and invented values are false positives, so the scorer
  rewards not inventing attributes.

## Splits and quarantine

- We use the released split: 5 dev and 100 test snippets per task.
- `casi_attr_0004` is quarantined: it is still loaded by `load_casi` (for data checks) but
  `medext.data.dev.dev_pool()` never returns it, because its text is also
  `casi_status_0072` (status test); see SPEC.md §2.4. Usable dev: 5 status + 4 attribute.
- With so little dev data, all usable dev examples go to few-shot prompts and prompt
  development. Nothing is ever tuned on test.

## Resolved decisions

The questions this doc originally raised are settled in SPEC.md §14: aliases count as matches
(D4); `duration` and `reason` stay out of system output (D3); the released 5/100 split is used
(D7); same-name gold medications in one snippet are merged (D17).
