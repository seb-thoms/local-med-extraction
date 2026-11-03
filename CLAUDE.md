# CLAUDE.md — Small Local LMs for Clinical Medication Extraction

NLP final project (team of 4, 4 weeks: Nov 2 – Nov 29, 2026).
This file describes what the project is and the rules that must be followed. Repo structure,
tooling, and conventions are decided as we go.

---

## 1. Project summary

We build a **fully local pipeline** that reads a clinical note and outputs a structured medication record
(drug, dose, route, frequency). We use it to measure how **small quantized open models (1–4B params)**
running on **CPU-only hardware** compare with a larger local model (8B), a cloud upper bound (public data only),
and a **rule-based baseline**. If n2c2 access is approved, we also test whether **QLoRA fine-tuning** of one
3B model closes the gap.

**One-sentence goal:** find out how much accuracy small local models lose, which types of information fail
first (dose vs. frequency, discontinued/negated medications), and whether light fine-tuning fixes it.

### Research questions
1. How close do 1–4B quantized models get to an 8B local model, a cloud model, and rules? (field-level F1)
2. Which fields and phenomena fail first as models shrink? (per-field F1, perturbation set)
3. Does single-stage constrained JSON hurt accuracy vs. two-stage (free text, then structure)?
4. Does QLoRA on 50–303 notes close the gap, and does the gain survive 4-bit quantization and cross-domain transfer?
5. How often do models hallucinate values, does a grounding check catch them, and what are CPU speed/memory costs?

---

## 2. HARD RULES

1. **Never send restricted data anywhere, including to Claude Code itself.** n2c2 data is under a data use
   agreement. Do NOT open, print, summarize, or paste n2c2 note text. Write code that processes it without
   displaying contents, and debug with CASI, MTSamples, or Asclepius instead. Only aggregate metrics from
   restricted data may be shown.
2. **No network calls in the extraction pipeline.** It must run fully offline against a local model server.
   The only network code allowed is the cloud upper-bound baseline, which must refuse to run on anything
   other than CASI or MTSamples.
3. **Never commit data** (raw, processed, or per-example predictions on restricted data).
4. **Never tune on the test split.** Prompts, few-shot examples, and regex rules are developed on the dev split only.
5. **Same test sets for every system**, scored with the same scorer.
6. **Reproducibility:** fixed seeds, `temperature=0` for extraction, and log model, quantization, prompt version,
   and git commit with every result.
7. **Don't invent results or citations.** If something fails, report it.

---

## 3. Datasets

| Name | Source | Access | Labels | Role |
|---|---|---|---|---|
| CASI medication tasks | `huggingface.co/datasets/mitclinicalml/clinical-ie` | Public | Gold (status + attributes) | **Main test set** |
| n2c2 2018 Track 2 | `n2c2.dbmi.hms.harvard.edu/data-sets` (DBMI portal) | DUA, per member | Gold, 303 train / 202 test | Fine-tuning + BERT; 2nd test set |
| MTSamples | `kaggle.com/datasets/tboyle10/medicaltranscriptions` | Public | We label ~50 notes | Out-of-distribution test |
| Perturbation set | Built from CASI test | Ours | We label ~100 items | Negation/status + memorization check |
| Asclepius | `huggingface.co/datasets/starmpcc/Asclepius-Synthetic-Clinical-Notes` | Public, non-commercial | None | Prototyping only, never reported |

- **CASI format is not yet confirmed.** Inspect the medication status and attribute files and document the
  format before writing loaders.
- **Splits:** CASI gets a fixed dev (~25) / test (~80) split, created once with a saved seed. n2c2 uses its official
  train/test split, with 10% of train held out for validation. MTSamples and the perturbation set are test only.

---

## 4. Extraction schema

Each note maps to a list of medications:

```json
{"medications": [{"drug": "aspirin", "dose": "81 mg", "route": "PO", "frequency": "daily", "status": "active"}]}
```

- `drug` is required; other fields may be null. `status` is one of `active`, `discontinued`, `neither`.
- Field names must match the CASI labels once their format is confirmed.
- **Schema mapping:** n2c2 separates `Strength` ("81 mg") from `Dosage` ("1 tablet"). Define one mapping,
  document it, and apply it consistently to every dataset.

---

## 5. Pipeline

1. **Load** note locally.
2. **Chunk** long notes to fit model context (sentence-aware, with overlap; keep character offsets).
3. **Extract** using one of:
   - `zero_shot`: schema + instructions
   - `few_shot`: 3–5 examples from the dev split only
   - `single_stage`: constrained JSON output
   - `two_stage`: free-text answer first, then a second call maps it to the schema with constrained decoding
4. **Merge** chunk outputs; deduplicate medications by normalized drug name.
5. **Ground:** flag extracted values that don't appear in the note; report results with and without dropping them.
6. **Save** predictions with run metadata.

---

## 6. Models and baselines

- **Small models (4-bit, run locally):** Llama 3.2 1B and 3B Instruct, Qwen2.5 1.5B and 3B Instruct, Phi-3.5-mini-instruct
- **Local reference:** Llama 3.1 8B Instruct (optional: Llama 2 7B as a link to Wiest et al., 2024)
- **Cloud upper bound:** one API model, CASI and MTSamples only
- **Rule-based baseline:** medSpaCy drug detection + regex for dose/route/frequency, built on the dev split only
- **Stretch:** Bio_ClinicalBERT token classifier trained on n2c2

**Experiment matrix:** {5 small models + 8B} × {zero-shot, few-shot} × {single-stage, two-stage} × {grounding on/off},
on CASI test, MTSamples, perturbation set, and n2c2 test (if available); plus rules, cloud, and fine-tuned runs.

---

## 7. Fine-tuning (conditional on n2c2 — decision gate Fri Nov 13)

- Base: the best-performing 3B model from the prompting experiments.
- Method: QLoRA (4-bit frozen base) on n2c2 train, as instruction pairs (instruction + note chunk -> gold JSON).
- Starting hyperparameters: LoRA r=16, alpha=32, lr=2e-4, 2–3 epochs, max sequence length ~2048.
- Learning curve: adapters trained on 50 / 100 / 200 / 303 notes.
- Export: merge adapter, convert to GGUF, quantize to 4-bit (Q4_K_M), run locally.
- **Evaluate the quantized model**, not only the full-precision adapter.
- Training runs on the research computing cluster; n2c2 data must not go to any service its DUA doesn't permit.
- If n2c2 isn't approved by Nov 13, skip fine-tuning and the BERT baseline.

---

## 8. Evaluation

- **Matching:** pair predicted and gold medications by normalized drug name, then score each attribute.
- **Exact and relaxed match** (relaxed = normalize case, whitespace, punctuation, units, common abbreviations
  like "po" = "by mouth", "bid" = "twice daily"). Keep normalization rules in one place, with tests.
- **Metrics:** precision, recall, F1 per field and micro-averaged; hallucination rate; valid-output rate;
  seconds per note; peak RAM on CPU-only hardware.
- **Statistics:** bootstrap 95% CIs; paired bootstrap for system-vs-system comparisons.
- **Fine-tuned model:** compare against the same base model zero/few-shot, other small models, rules, BERT,
  8B, and cloud; report in-domain (n2c2) and cross-domain (CASI, MTSamples) separately.
- Test the scorer and normalization before running large experiments.

---

## 9. Manual work (humans)

- Schema and annotation guidelines
- ~50 MTSamples notes labeled; ~20% double-labeled, with Cohen's kappa
- ~100 perturbation items labeled (e.g., "continue aspirin" -> "stopped aspirin")
- Error analysis: ~200 errors sorted into missed item / wrong value / hallucinated value / format error / negation-status error

Claude Code can help build label templates, a perturbation candidate generator, and the agreement calculation.

---

## 10. Team ownership

- **A:** Data and annotation
- **B:** Baselines and fine-tuning
- **C:** Pipeline and inference
- **D:** Evaluation and analysis

---

## 11. Milestones

- **Week 1 (Nov 2–8):** CASI downloaded and format documented; dev/test split fixed; schema agreed; one CASI snippet -> JSON end to end; scorer with tests; rule baseline started.
- **Week 2 (Nov 9–15):** all prompting runs on CASI test; rule baseline done; cloud upper bound; MTSamples labels and perturbation set; **Nov 13 n2c2 decision gate**.
- **Week 3 (Nov 16–22):** grounding check; chunk merging; MTSamples + perturbation evaluation; profiling; QLoRA learning curve if approved; **feature freeze Sun Nov 22**.
- **Week 4 (Nov 23–29):** error analysis, figures, report writing, code cleanup.
