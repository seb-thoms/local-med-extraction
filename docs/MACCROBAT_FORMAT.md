# MACCROBAT: Format

Source: Caufield, J. H. (2019/2020), MACCROBAT, figshare,
https://doi.org/10.6084/m9.figshare.9764942 (CC BY 4.0). We use **MACCROBAT2020**
(figshare Version 2), whose annotation consistency was improved over MACCROBAT2018.

Loader: `src/medext/data/maccrobat.py` (brat reader: `src/medext/data/brat.py`).

## What it is

200 clinical case reports from PubMed Central, edited to keep only the case details,
with manual annotations in brat standoff format. These are published case reports, not
clinical notes: they are written for publication and rarely list routine dosing.

**Test only.** No dev split; never used for prompts, few-shot examples, or rules.
`source = "maccrobat"`, `split = "test"`, `gold_fields = [drug, dose, route, frequency]`.
No status labels (`status` is null).

## Files

The figshare download contains both releases. The loader reads only the
`MACCROBAT2020/` folder and stops with an error if any document id appears twice.

- `<PMID>.txt`: case text, one sentence per line
- `<PMID>.ann`: brat annotations
- IDs: `maccrobat_<PMID>`

## Annotation format

Each medication is an event (`E` line) with a text span (`T` line). Attributes are
separate spans linked to what they describe by relations (`R` lines):

    T1   Medication 8 15        aspirin
    E1   Medication:T1
    T2   Dosage 16 21           81 mg
    R1   MODIFY Arg1:T2 Arg2:E1     (the dose modifies the medication)

Label mapping: `Medication` -> `names` (span field `drug`), `Dosage` -> `dose`,
`Administration` -> `route`, `Frequency` -> `frequency`, `Duration` -> `duration`
(kept, never scored).

## Linking rules

Confirmed against the relation patterns in the data (`--inspect`, Nov 20):

1. **MODIFY** attaches an attribute to a medication. Attributes point to the drug
   (`Dosage -> Medication`).
2. **Attributes are kept only when linked to a medication.** `Frequency` and
   `Duration` also describe symptoms and procedures ("2-3 times per week"), so
   unlinked ones are dropped, not guessed.
3. **IDENTICAL** between two medications marks aliases (e.g. "MTX" and
   "Methotrexate"); they become one medication with both names.
4. **Coreference:** attributes on a reference like "it" that is IDENTICAL to a
   medication belong to that medication. The reference is not added as a name.
5. **Chains:** an attribute that modifies a medication's attribute
   (`Duration -> Dosage`) belongs to the same medication.
6. Medications with the same normalized name in one document are merged, using the
   scorer's `normalize_drug` (SPEC 10.1, D12), as the CASI loader does (D17).
7. `SUB_PROCEDURE` (e.g. drugs within a regimen) does not merge medications.

## Text handling

- **Discontinuous spans** (e.g. a dose "1500 mg ... weekly") keep each fragment as
  its own `Span`. The value is the fragments joined by a space.
- **Values are taken from the note's text**, not the `.ann` file (SPEC 3.1). In
  MACCROBAT2020 the two agree for every label once spacing is ignored.
- All span offsets reproduce their text (checked by a test).

## Counts (MACCROBAT2020, from `python -m medext.data.maccrobat`, Nov 21)

| | Count |
|---|---|
| Documents | 200 |
| Medications (after merging aliases and repeats) | 843 |
| With dose | 263 (31%) |
| With route | 138 (16%) |
| With frequency | 19 (2%) |
| With duration | 21 |

Attribute labels not linked to any medication (dropped): Duration 259, Frequency 54,
Dosage 15, Administration 6.

## Implications for evaluation

- **Frequency is very sparse** (19 medications), so frequency F1 on MACCROBAT has
  wide confidence intervals. Report it, but don't draw conclusions from it alone.
- Most medications have no dose or route, so systems must often output `[]`, and
  invented values count as false positives.
- Like the CASI attribute task, MACCROBAT labels drug classes (e.g. "diuretics"), so
  drug F1 is reported per dataset and never pooled.
- Case-report language differs from clinical notes, which makes MACCROBAT an
  out-of-distribution test alongside MTSamples.

## Decision and open question

Added as a test-only dataset under D19 (SPEC section 14). Open: whether the Claude API
baseline may run on MACCROBAT (SPEC section 4 allowlist). It is public, so it can.
