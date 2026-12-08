# SPEC.md — Technical Specification

Companion to `CLAUDE.md` (project context and hard rules) and `PLAN.md` (who does what, when).
This file defines **what each component must do and how we know it's done**. Repo layout and
tooling choices are left to the team and Claude Code, as long as they meet this spec.

Final deadline: **Tue Dec 8, 2026**. Items marked **TBD** are open decisions; don't guess them, ask.

---

## 1. Goal

A fully local pipeline that takes a clinical note and returns a structured list of medications
(drug, dose, route, frequency, status), plus an evaluation harness that scores any system's
output against gold labels with one shared scorer.

### In scope
- Prompted extraction with five small 4-bit local models: Llama 3.2 1B and 3B Instruct, Qwen2.5 1.5B and 3B
  Instruct, Phi-3.5-mini-instruct
- Reference systems: Llama 3.1 8B Instruct (local, 4-bit; optional Llama 2 7B as a link to Wiest et al., 2024),
  cloud API (public data only; GPT-6 Luna, D32), rule-based baseline
- QLoRA fine-tuning of the best-performing 3B small model on n2c2 (only if n2c2 access is approved by Fri Nov 20)
- Grounding check, CPU speed/memory profiling (the perturbation set was cut, D31)

### Out of scope
- MIMIC data, training models from scratch, full fine-tuning, any user interface,
  downstream ML experiments, formal privacy guarantees

---

## 2. Data

### 2.1 Sources and allowed use

| Dataset | Labels | Allowed systems | Splits |
|---|---|---|---|
| CASI medication tasks (`mitclinicalml/clinical-ie`) | Gold | All, including Claude API | released split: dev 5 / test 100 per task (§2.4) |
| n2c2 2018 Track 2 | Gold | Local and cluster only — **never Claude API, never displayed** | official train 303 / test 202; 10% of train held out as validation |
| MTSamples | 96 notes, Gemini silver labels (D23) | All, including Claude API | test only |
| Perturbation set | **cut (D31)**: never built | — | — |
| Asclepius | None | Debugging only | not scored |

### 2.2 First task: document the CASI format
Before any loader is written, inspect the CASI medication status and medication attribute files and
write a short format description (file names, fields, value conventions, how multiple mentions and
missing values are represented, whether the two tasks share snippets). The team reviews it before the
schema is finalized.

### 2.3 Unified internal format
Every dataset is converted into one format so downstream code never needs dataset-specific logic:

```json
{
  "id": "casi_attr_0001",
  "source": "casi_attr",
  "split": "test",
  "text": "note or snippet text",
  "gold_fields": ["drug", "dose", "route", "frequency"],
  "gold": {"medications": [ {"names": ["..."], "dose": ["..."], "route": ["..."], "frequency": ["..."], "status": null, ...} ]}
}
```

The gold medication format and `gold_fields` are defined in §3. The two CASI tasks are separate sources
(`casi_status`, `casi_attr`) because they label different snippets with different fields.

Requirements:
- Loaders are deterministic and never modify raw files.
- n2c2 is read from a path given by an environment variable, outside the repo.
- n2c2 → schema mapping (e.g., `Strength` vs. `Dosage`) lives in one place, is documented, and has tests.

### 2.4 Splits
- **CASI uses the released split, unchanged:** each task's `*_dev.csv` is dev (5 snippets), `*_test.csv` is
  test (100 snippets). No resampling, no seed. Our test sets are therefore identical to Agrawal et al. (2022).
- **Example ids:** `casi_status_NNNN` and `casi_attr_NNNN`, where `NNNN` is the released `index` column,
  zero-padded to 4 digits (dev = 0–4, test = 5–104).
- **Cross-task leak (quarantine):** 6 snippets appear in both tasks. Five are in test for both tasks (fine).
  One is not: `casi_attr_0004` (attr **dev**) has the same text as `casi_status_0072` (status **test**).
  `casi_attr_0004` is therefore **quarantined**: it stays in the data but must never be used for prompt
  development, few-shot examples, or rule development. Usable CASI dev = 5 status + 4 attr snippets.
  The quarantine list lives in one place in code, with a test that no dev example used anywhere shares text
  with any test example (across both tasks).
- Test ids must be inaccessible to prompt-building and few-shot selection code (enforce by API, not convention).

---

## 3. Extraction schema (v1, agreed Nov 12)

### 3.1 System output
Every system (prompted models, fine-tuned model, cloud, rules) returns:

```json
{
  "medications": [
    {"drug": "Depakote ER",
     "dose": ["250 mg", "500 mg"],
     "route": ["p.o."],
     "frequency": ["b.i.d."],
     "status": "active"}
  ]
}
```

| Field | Type | Meaning |
|---|---|---|
| `drug` | string, required | Medication name as written in the note |
| `dose` | list of strings | Amount as written: strength and/or count (e.g. "500 mg", "300 mg 2 tablets"); `[]` if not stated |
| `route` | list of strings | e.g. "p.o.", "IV"; `[]` if not stated |
| `frequency` | list of strings | e.g. "b.i.d.", "every 6 hours p.r.n."; `[]` if not stated |
| `status` | `active` \| `discontinued` \| `neither`, required | CASI definitions: `discontinued` includes medications temporarily on hold; `neither` covers all remaining medications (e.g. allergies, potential medications) |

- Fields are lists because CASI has real multi-value cases (Depakote "250 mg" and "500 mg"; route "IV" and "IA").
- Values are copied as written in the note. Normalization happens in the scorer, not in the system.
- One entry per medication. Repeated mentions are merged by the pipeline (§6 step 4).
- `duration` and `reason` are **not** part of the system output (fewer fields for 1–4B models; not in the
  research questions). Gold keeps them for error analysis.
- The same schema is used for prompting, constrained decoding, fine-tuning targets, and scoring.
- **Schema is defined once, as Pydantic v2 models, and imported everywhere.** At minimum: an output medication
  model, the output wrapper (`medications: list[...]`), a gold medication model, and the example model (§2.3).
- The JSON Schema used for constrained decoding (Ollama / llama.cpp / Claude structured output) is **generated**
  from the output model with `model_json_schema()`. Never hand-write or copy a separate JSON Schema.
- Output validation is strict: all five keys must be present; `drug` must be a non-empty string; list fields must be lists (`null` is invalid);
  `status` must be one of the three values; unknown keys are rejected (`extra="forbid"`). Output that fails
  validation is recorded as invalid (§6 step 3), never silently repaired.

### 3.2 Gold format
Gold medications use the same fields, plus:

```json
{"names": ["Ondansetron", "Zofran"],
 "dose": [], "route": [], "frequency": [],
 "status": "active | discontinued | neither | null",
 "duration": [], "reason": [],
 "spans": [[start, end, "field", "text"], ...]}
```

- `names` replaces `drug` so a medication can have aliases (CASI groups e.g. "Tylenol PM"/"Tylenol",
  "Ondansetron"/"Zofran" as one medication).
- `status` is `null` when the dataset doesn't label it. `spans` (character offsets) are kept when the source has them.
- `duration`, `reason`, `spans` are never scored.

### 3.3 Gold fields per dataset
Each example carries `gold_fields`. The scorer only scores fields listed there (§10). Every system still
outputs the full schema on every dataset.

| Dataset | `gold_fields` |
|---|---|
| CASI status (`casi_status`) | drug, status |
| CASI attributes (`casi_attr`) | drug, dose, route, frequency |
| MTSamples (Gemini silver labels, D23) | drug, dose, route, frequency, status |
| n2c2 2018 | drug, dose, route, frequency |

### 3.4 Mapping from source labels
Mappings live in one place, with tests.

- **CASI attributes:** spans are grouped by their numeric suffix (`Medication0`, `Dosage0`, … → one medication).
  `Medication` → `names`; `Dosage` → `dose`; `Route` → `route`; `Frequency` → `frequency`; `Duration` → `duration`;
  `Reason` → `reason`. Several spans of one type become several list items. `status` = `null`.
  Groups in one snippet whose names share a normalized drug name (via any alias) are merged into one medication,
  lists concatenated (D17).
- **CASI status:** each string in `active_medications` / `discontinued_medications` / `neither_medications`
  becomes a medication with that status. Strings that normalize to the same name within a snippet collapse into
  one medication (e.g. "Vancomycin" and "vancomycin"). Attribute lists are empty and not scored.
- **n2c2 2018:** `Drug` → `names`. `Strength` and `Dosage` linked to the same drug mention are joined, in text
  order with a single space, into **one** `dose` value (e.g. "81 mg 1 tablet"); if only one exists it is used
  alone. This mirrors CASI, whose dosage spans already mix both ("300 mg 2 tablets"). `Route` → `route`,
  `Frequency` → `frequency`, `Duration` → `duration`, `Reason` → `reason`. `Form` and `ADE` are not mapped.
  `status` = `null`.
- **MTSamples:** Gemini silver labels, one row per medication, all five fields (D23, `docs/MTSAMPLES_ANNOTATION.md`).
- **Perturbation set:** cut (D31); never built.

---

## 4. Model backends

All systems implement one interface: `extract(text, config) -> {medications: [...]}` plus raw output and timing.

| Backend | Used for | Network |
|---|---|---|
| Local (Ollama or llama.cpp on `localhost`) | Small models, Llama 3.1 8B, fine-tuned model | localhost only |
| Cluster (llama.cpp server or vLLM) | Full-precision fine-tuned adapter (secondary results, §8) | cluster-internal host only |
| Claude API (Anthropic SDK) | Cloud upper bound | external |
| OpenAI API (standard library HTTPS) | Alternative cloud upper bound (D28) | external |
| Rule-based (medSpaCy + regex) | Baseline | none |

Requirements:
- Allowed hosts come from config. The local and cluster backends must reject any other host.
- The Claude API backend **must check the dataset name against an allowlist** (`casi`, `mtsamples`, `perturbation`)
  and raise an error otherwise. API keys come from environment variables, never committed.
- Decoding: `temperature=0`; "thinking"/reasoning modes disabled unless an experiment explicitly enables them. Local
  backends always do. The Claude API cannot on every model (D26): the settings actually used are recorded per run.
- Quantization level, model tag/version, and context length are recorded per run.

---

## 5. Prompting strategies

| Setting | Description |
|---|---|
| `zero_shot` | Schema + instructions only |
| `few_shot` | Schema + instructions + 3–5 examples drawn from **CASI dev only**, fixed per run |
| `single_stage` | One call; output constrained to the schema (JSON schema / grammar) |
| `two_stage` | Call 1: free-text answer. Call 2: map that answer to the schema with constrained decoding |

- Prompts are versioned text templates, not hard-coded strings. Every run records the prompt version.
- Zero/few-shot × single/two-stage gives four prompted configurations per model.

---

## 6. Pipeline

1. **Chunk:** split notes that exceed the model's context, sentence-aware with overlap; keep character offsets.
   CASI snippets will usually be a single chunk.
2. **Extract:** run the selected backend and prompting setting on each chunk.
3. **Parse:** validate against the schema. Invalid output is recorded as invalid (not silently repaired) and
   counted in the valid-output rate. One optional retry is allowed only if logged.
4. **Merge:** combine chunk outputs; deduplicate by normalized drug name.
5. **Ground:** for each extracted value, check that its normalized form appears in the source text; mark
   ungrounded values. Store both raw and grounded (ungrounded values removed) outputs.
6. **Save:** per-example predictions plus run metadata (§9).

Policies the steps above leave open (merge conflicts, invalid chunks, what grounding counts, two-stage prompts): D20.

---

## 7. Rule-based baseline

- medSpaCy for drug detection; regex patterns for dose, route, and frequency; ConText-style rules for status.
- Developed on CASI dev only. Rules are frozen before scoring on any test set.
- Same output schema and interface as every other system.
- **Drug lexicon (D21).** Drug names are matched against a generated lexicon file, built offline by
  `scripts/build_rules_lexicon.py` (`backends/lexicon.py`) and never committed (it lives under `data/`):
  1. **openFDA NDC directory** (download by hand, `data/fda_ndc/`): human *prescription* products only; names from
     `brand_name_base`, `generic_name` and `active_ingredients`, with salt/form words removed (e.g. "Sulfate"),
     names over 3 words, under 4 characters or containing digits/punctuation dropped, and a short stoplist of
     ordinary words ("oral", "pain", ...). OTC products are excluded: they added false positives on dev.
  2. **CASI dev supplement:** gold drug names from the usable dev snippets (`dev_pool()`) that the FDA names do
     not cover (retired brands such as Timentin, abbreviations such as "6 MP"). Dev only (hard rule 4).
  The lexicon file's SHA-256 is recorded in the run metadata (`prompt_hash`), so a lexicon change changes the run.
- **Why not RxNorm or DrugBank.** RxNorm access was not granted in time, so we moved to a different source.
  DrugBank's open vocabulary (`drugbank.csv`, `names.csv`) was evaluated and dropped: it has generic and chemical
  names but almost no brand names (7 of 27 dev gold names found) and adds lab/physiologic compounds
  ("creatinine", "hemoglobin") that cause false positives.
- **Known limits (report these).** The NDC directory lists currently marketed US products, so retired brands are
  missing, and OTC brands (Tylenol, Benadryl) are covered only if they occur in the dev gold. The stoplist is short
  and hand-made. FDA-only coverage on dev was 9/14 (status) and 6/12 (attr) gold drugs; **dev scores with the
  supplement are not evidence of quality** (the supplement is built from the dev gold) and must not be reported
  as performance. Only CASI test and MTSamples (scored once, after the freeze) count; the perturbation set was cut (D31).
- The lexicon (file hash, NDC data date `ndc_last_updated`, filter version `lex-v1`) is frozen together with the
  rules before the first test scoring; any change after that needs a new rules version and a new run.
  **Frozen lexicon (D30):** `lex-v1` built from NDC data dated 2026-12-04, sha256 `5af42190…` (full hash and file
  details in `data/DATA.md`). It replaces the Nov 22 build (NDC 2026-11-20, `00185fed…`); every E3 run is redone with it.
- **Freeze check (D29).** On the test split `scripts/run_rules.py` runs only if `backends/rules.py`,
  `backends/lexicon.py` and `eval/normalize.py` are identical to the commit tagged `rules-v1-frozen` and the working
  tree is clean (ignoring only the course-required header block at the top of each file, D33); HEAD may be newer than the tag (so MTSamples, whose loader came later, runs with the same rules).
  The lexicon file itself is not checked; the hash recorded in each run's metadata (`prompt_hash`) shows which
  lexicon was used.

---

## 8. Fine-tuning (conditional — gate Fri Nov 20)

> **Not happening: n2c2 access was not approved (D16).** This section is kept as the plan for future work only.

- **Method:** QLoRA supervised fine-tuning; base model frozen in 4-bit; trainable LoRA adapter.
- **Base:** the best-performing 3B small model from E1/E2 (full-precision weights from Hugging Face).
- **Data:** n2c2 train converted to instruction pairs: `instruction + note chunk → gold JSON` (same schema, same instructions as zero-shot).
- **Never train on CASI, MTSamples, or the perturbation set.**
- **Starting hyperparameters:** LoRA r=16, alpha=32, lr=2e-4, 2–3 epochs, max sequence length ~2048; validation on the 10% held-out split.
- **Learning curve:** adapters trained on 50 / 100 / 200 / 303 notes (fixed nested subsets, fixed seed).
- **Export:** merge adapter → GGUF → 4-bit (Q4_K_M) → run through the **local** backend.
- **Evaluation:** the quantized model is the headline result; full-precision results are secondary.
- Runs on the research cluster. n2c2 data never leaves approved machines.

---

## 9. Run metadata and outputs

Every run writes:
- One record per example: id, raw model output, parsed output, valid flag, grounded output, latency
- One metadata record: run id, system, model tag, quantization, prompt version, setting, dataset, split,
  seed, git commit hash, hardware description, start/end time

Per-example predictions on n2c2 are never committed and never printed. Aggregate metrics may be shown.

---

## 10. Scorer

### 10.1 Matching
1. Normalize drug names (lowercase, strip punctuation/whitespace). **No synonym list:** brand and generic names
   are different strings ("Zofran" ≠ "ondansetron"); only aliases listed in the gold `names` count.
2. A predicted medication matches a gold medication if its normalized `drug` equals the normalized form of
   **any** of the gold `names`. Predictions with the same normalized drug name are first grouped into one
   (values unioned). Each group matches at most one gold medication: a not-yet-matched one if possible,
   otherwise the first in gold order.
3. Predictions that match the same gold medication are **merged** into one: their attribute values are unioned.
   If the merged predictions disagree on `status`, status is scored as wrong.
4. Unmatched predictions = drug false positives; unmatched gold = drug false negatives.
5. Attribute fields (`dose`, `route`, `frequency`) are scored **per value**: each field is treated as a set of
   normalized values. For a matched pair, TP = values in both, FP = predicted only, FN = gold only.
   All values of an unmatched prediction are FP; all values of unmatched gold are FN.
6. `status` is one value per medication: correct on a matched pair = TP; wrong = FP + FN; on an unmatched
   prediction = FP; on unmatched gold = FN.
7. Invalid output is scored as an empty prediction (every gold item FN) and counted in the valid-output rate.
   Precision/recall/F1 are computed from summed counts (micro); an undefined ratio is reported as 0.0.
8. Only fields in the example's `gold_fields` are scored. Drug F1 is reported per dataset and never pooled across
   the two CASI tasks (the attribute task labels drug classes like "chemotherapy"; the status task excludes them).

### 10.2 Match modes
- **Exact:** string equality after trimming. Modes apply to attribute values; drug matching always uses the
  drug-name normalization of §10.1 (D12), so drug P/R/F1 is the same in both modes.
- **Relaxed:** after normalization of case, whitespace, punctuation, units ("81mg" = "81 mg"), and
  abbreviations ("po" = "by mouth", "bid" = "twice daily"). The normalization table lives in one place
  (`eval/normalize.py`).
- **Relaxed equates only forms with the same meaning.** Spelling and abbreviation variants match
  ("q.d." = "daily" = "each day"; "prn" = "p.r.n." = "as needed"); different meanings never do
  ("daily" ≠ "twice daily", "q.d." ≠ "q.o.d.").
- **p.r.n. is part of the value.** If gold frequency contains p.r.n./as needed, the prediction must too
  ("every 6 hours" ≠ "every 6 hours p.r.n.").
- **No partial credit.** A value matches completely or not at all (no token-overlap scoring), in every mode
  and in error analysis metrics. Clinically, a partly right dose or frequency is wrong.
- New normalization rules are derived from dev data or general clinical abbreviation conventions,
  never from test-set errors (hard rule 4).

### 10.3 Metrics
- Precision, recall, F1 per field (drug, dose, route, frequency, status) and micro-averaged, in both modes
- Valid-output rate; hallucination rate (ungrounded values / all extracted values)
- Seconds per note; peak RAM (CPU-only laptop profiling runs)
- Bootstrap 95% CIs (≥1,000 resamples, resampling examples); paired bootstrap for system-vs-system

### 10.4 Acceptance
- Unit tests cover: exact vs. relaxed matching, empty attribute lists, multi-value fields, extra predictions,
  duplicate drugs, alias matching and merging (including conflicting status), `gold_fields` filtering,
  empty outputs, invalid outputs, and the normalization table.
- A hand-worked example (gold vs. prediction with known P/R/F1) is included as a test.
- The scorer must work identically for every system; no system-specific logic.

---

## 11. Experiments

| ID | System | Settings | Datasets |
|---|---|---|---|
| E1 | 5 small models + Llama 3.1 8B | zero-shot × single/two-stage | CASI test, MTSamples, perturbation, n2c2 test* |
| E2 | 5 small models + Llama 3.1 8B | few-shot × single/two-stage | CASI test, MTSamples, perturbation, n2c2 test* |
| E3 | Rule-based | — | CASI test, MTSamples, perturbation, n2c2 test* |
| E4 | Llama 2 7B (optional) | best setting from E1/E2 | CASI test |
| E5 | Cloud API: OpenAI GPT-6 Luna (D28, D32) | zero/few-shot, single-stage | CASI test, MTSamples, perturbation |
| E6 | Fine-tuned 3B model* | learning curve; quantized | CASI test, MTSamples, perturbation, n2c2 test |
| E7 | All prompted systems | grounding on/off | all test sets |
| E8 | Small models, 8B, fine-tuned | CPU profiling | CASI test |

\* only if n2c2 is approved — **it was not (D16)**: E6 and all n2c2 test runs are dropped. The perturbation set was cut (D31): no experiment has perturbation runs. Each experiment is defined in a config file and reproducible from it.

---

## 12. Definition of done (project)

- All experiments in §11 that apply have results with CIs in one aggregate table
- Every system scored on identical test sets with the same scorer
- Error analysis categories counted (missed item, wrong value, hallucinated value, format error, negation/status error)
- Fresh clone + data download + configs reproduces the main table
- No data, keys, or n2c2-derived per-example outputs in Git history

---

## 13. Open decisions (TBD)

None open (Dec 6).

- Cloud model: GPT-6 Luna (D32).
- Few-shot example gold: done. Celine hand-completed the missing fields of 3 CASI dev snippets
  (`src/medext/prompts/fewshot_gold.json`, Dec 2); used only as prompt examples, never scored.
- Perturbation set: cut (D31).

Resolved decisions are listed in §14.

---

## 14. Decision log

Settled decisions. **Agents and teammates: treat these as fixed.** Do not change them in code or docs without
a team decision; if one seems wrong, raise it rather than working around it. Newest last.

| # | Date | Decision | Why / consequence |
|---|---|---|---|
| D1 | Nov 12 | Models: Llama 3.2 1B/3B, Qwen2.5 1.5B/3B, Phi-3.5-mini (4-bit, local); Llama 3.1 8B local reference (optional Llama 2 7B) | From `CLAUDE.md` §6; replaces the earlier Qwen3.5/Gemma 4 + Llama 3.3 70B plan |
| D2 | Nov 12 | Dates follow `PLAN.md` (n2c2 gate Fri Nov 20, freeze Sun Nov 29, submit Tue Dec 8) | Replaces the earlier Nov 13 / Nov 22 / Nov 29 dates |
| D3 | Nov 12 | Schema v1 (§3): `dose`/`route`/`frequency` are lists; `status` required; no `duration`/`reason` in output | CASI has multi-value fields; fewer fields for small models |
| D4 | Nov 12 | Gold uses `names` (aliases); predictions matching the same gold medication are merged (values unioned) | CASI groups aliases like Zofran/Ondansetron; no penalty for that grouping choice |
| D5 | Nov 12 | Each dataset declares `gold_fields`; only those are scored; drug F1 reported per dataset | The two CASI tasks label different fields and different snippets |
| D6 | Nov 12 | n2c2 `dose` = `Strength` + `Dosage` joined into one value per mention | Mirrors CASI dosage spans ("300 mg 2 tablets") |
| D7 | Nov 12 | CASI split = released 5 dev / 100 test per task; `casi_attr_0004` quarantined from all dev use | Test sets identical to Agrawal et al. (2022); cost: only 9 usable dev snippets for prompts, few-shot, and rules |
| D8 | Nov 12 | Schema defined as Pydantic v2 models; constrained-decoding JSON Schema generated from them | One source of truth for prompting, decoding, fine-tuning targets, and scoring |
| D9 | Nov 12 | Python 3.12; one conda env `medext` from the committed `environment.yml`; packages via its `pip:` section, pinned `==`; every new package added to the file in the same commit | Four members' agents add packages in parallel; one file keeps environments identical (reproducibility). medspaCy 1.3.1 (spaCy 3.8.18) verified on Python 3.12, Nov 12 |
| D10 | Nov 12 | Repo layout: one package `medext` under `src/`, folders per job (`data/`, `prompts/`, `backends/`, `pipeline/`, `finetune/`, `eval/`), `tests/` mirrors it; `runs/` gitignored | Four agents write code in parallel; one agreed layout avoids conflicting structures. Full tree in `CLAUDE.md` "Repo layout" |
| D11 | Nov 21 | `WORKLOG.md` at the repo root: every piece of work adds a short entry (what, files, what others must do) in the same commit; agents read recent entries at session start | Each member works with their own AI agent; the log is how agents learn what others changed |
| D12 | Nov 21 | Drug names: no brand/generic synonym list; match only gold `names` after case/punctuation/whitespace normalization | Predictions must be as specific as the gold label |
| D13 | Nov 21 | Relaxed mode equates only same-meaning variants (abbreviations, spelling, units); p.r.n./as needed is part of frequency and must be predicted when gold has it | "As needed" vs a fixed schedule is a clinical difference, and dropping it is a failure RQ2 should see |
| D14 | Nov 21 | No partial credit (no token-overlap mode); only exact and relaxed | Medical setting: a partly right dose or frequency is wrong |
| D15 | Nov 21 | Scorer details: exact/relaxed modes apply to attribute values only (drug matching always normalized); duplicate predicted drugs grouped before matching; invalid output = empty prediction | Keeps drug matching consistent with D12; duplicates are not double-penalized; invalid outputs cost recall and show up in the valid-output rate |
| D16 | Nov 21 | n2c2 access **not approved** at the Nov 20 gate: no fine-tuning (E6), no BERT baseline, no n2c2 test runs; fine-tuning becomes future work. Swaroop takes over the perturbation study analysis; Celine and Akash run grounding on/off ablations; Sebastian does profiling (PLAN.md Week 5) | No legitimate training data (never train on CASI, MTSamples or perturbation, §8). CASI test, MTSamples and the perturbation set remain the test sets; RQ4 is not answered |
| D17 | Nov 21 | Gold medications in one snippet that share a normalized drug name (via any alias) are merged into one, lists concatenated. Affects 3 CASI attr test snippets (Herceptin, gentamicin, Ondansetron/Zofran) | Systems output one entry per drug and the pipeline/scorer merge by name, so without this even perfect output scored drug F1 0.996 on CASI attr test. Proposed in PR by Sebastian; settled when Celine approves |
| D18 | Nov 21 | All changes go through pull requests: branch `<name>/<topic>`, PR into `main`, at least one teammate approves before merge; no direct pushes to `main` | Every teammate reviews and learns what others changed; catches problems (e.g. PR #1 review found the duplicate-drug gold issue) before they reach `main` |
| D20 | Nov 22 | Pipeline policies, proposed by Akash (settled when a teammate approves the PR): (a) merge keeps the first occurrence's `status` and counts conflicts; (b) an example is valid only if all of its chunks are valid; (c) grounding = surface match of the lowercase-alphanumeric form on token borders of the note; the drug and each dose/route/frequency value count as one value each, an ungrounded drug removes its medication, `status` is not checked; (d) two-stage call 2 sees only the free-text answer, few-shot examples are shown to call 1 only; (e) the few-shot gold file holds ids and completed gold only, never note text | SPEC §6 leaves these open and runs must be comparable and reproducible. Each is visible per run (`status_conflicts`, per-chunk validity and raw output, raw and grounded outputs, ungrounded values listed), so their effect can be checked and changed without guessing |
| D21 | Nov 22 | Rule-baseline lexicon = openFDA NDC prescription names + a CASI-dev-gold supplement for names FDA lacks; generated by script, never committed, hash recorded per run. RxNorm access was not granted in time; DrugBank open vocabulary evaluated and dropped | No licensed RxNorm access; DrugBank has almost no brand names and adds lab-compound false positives. Every name traces to FDA or CASI dev gold (no hand-written list). Cost: retired and OTC brand names are missed, so recall on test will be lower |
| D22 | Nov 23 | Results tables: `scripts/make_tables.py` (`eval/results.py`, `eval/tables.py`) scores each complete run × {relaxed, exact} × {grounding off, on} with 95% bootstrap CIs. **Headline = relaxed match, grounding off**, one table per dataset, only fields with gold. Final tables (aggregates only) are committed under `docs/results/<date>/`; working copies stay in `runs/`. Datasets map to examples only through `medext.data.registry.load_examples` (shared by runners and tables). Runs covering part of a dataset, incomplete runs, and runs without a loader are listed as not included, never partly scored | One scoring path for every system (rule 5); reproducible tables with seeds and commits (rule 6); a single loader guarantees a run and its scoring see the same example ids |
| D23 | Nov 24–25 | MTSamples labels, proposed by Sebastian (settled when a teammate approves the PR): notes chosen by rule, not by hand (non-empty, deduplicated on whitespace-collapsed text, dose pattern or medication header, ≤4000 chars → 823 eligible), shuffled with seed 20261124; positions 6–101 (96 notes) labeled by Gemini (web app, 12 files of 8 notes, prompt in `docs/MTSAMPLES_ANNOTATION.md`), **unreviewed: silver labels**, all five fields; Gemini's 506 rows are final and never edited (`prelabels_combined.csv`; notes in `notes_to_label.csv`); planned calibration (positions 1–5) and human review dropped; MTSamples is reported separately from CASI and described as silver | Time: no capacity for human labeling before the Nov 29 freeze. Hand-picking favors easy notes; a fixed rule + seed is reproducible. Gemini is not an evaluated system. Costs: label error rate unknown (some inferred routes seen); labels may favor LLM-like systems (cloud) over rules; Gemini web app not reproducible; fluids/anesthesia/class mentions included as Gemini chose; regex pre-filter misses notes without doses or headers; notes > 4000 chars not covered; ~40% surgery notes |
| D24 | Nov 25 | Exception to hard rule 3 (never commit data), proposed by Sebastian (settled when a teammate approves the PR): the two MTSamples files `data/processed/mtsamples/notes_to_label.csv` (96 notes) and `prelabels_combined.csv` (Gemini labels) are committed; `.gitignore` un-ignores exactly these two paths. No other data, no raw files, never n2c2 or anything restricted | MTSamples is public; the Gemini labels can't be regenerated (web app, intermediate files deleted), so git is the safest shared copy and every teammate gets the same test set. Cost: note text in the repo, so the dataset's license/terms must allow redistribution (checked on the Kaggle page before merging) |
| D26 | Dec 5 | Claude API backend, proposed by Akash (settled when a teammate approves the PR): (a) structured output through `output_config.format` (the schema generated from `medext.schema`, sent self-contained and without the keywords the API rejects, e.g. `minLength`), no longer a forced tool call; (b) `temperature=0` is sent only to models that accept it (e.g. `claude-opus-4-6`, `claude-sonnet-4-6`); Opus 4.7 and later and every Claude 5.x model reject any temperature, so for them it is omitted and `metadata.json` records "api default (not controllable)"; (c) thinking is not disabled unless configured (Opus 5.5 cannot disable it); `max_tokens` for Claude runs is 8192 because thinking tokens count toward it; (d) the model is chosen on the command line (`--models`) or in the config, still open (§13) | Verified against Anthropic's docs, Dec 5: forced tool use returns HTTP 400 on Opus 5.5 and Sonnet 5.5; temperature (even 0) returns 400 on Opus 4.7+ and all 5.x models; Opus 5.5 always thinks. Hard rule 6 (temperature 0, thinking off) therefore holds only for models like Opus 4.6 / Sonnet 4.6 (active until at least Feb 2027). The team decides which to report: a current model (stronger, not exactly repeatable) or an older one (rule-6 compliant); both can be run |
| D27 | Dec 5 | Credit guard, proposed by Akash (settled when a teammate approves the PR): (a) answers from cloud backends are cached on disk (`runs/_cache/`, gitignored), keyed by backend and model settings, messages, schema, `max_tokens` and seed, and replayed instead of paying again; the dataset allowlist is checked before the cache is read; the cache stores answers and token counts, never prompts; (b) `--force` moves existing results to `runs/_discarded/` instead of deleting them; (c) replayed answers are marked `cached` in a record's `warnings` | Paid runs must not lose or repeat work: a 1-note test then the full run, a forced re-run or a damaged folder otherwise pay again. Local runs are not cached (free, and replaying would distort speed). A replayed answer is exactly the first one, so a re-run reproduces results; to sample again, change the seed |
| D28 | Dec 5 | OpenAI API as an alternative cloud upper bound for E5, proposed by Akash (settled when a teammate approves the PR and the team picks which cloud model is reported, §13): `backends/openai_api.py`, standard library only (no new package); the same dataset allowlist as Claude, checked first; structured output via `response_format` strict `json_schema`; `max_completion_tokens`; `temperature=0` only for models that accept it (gpt-5 5.0, 5.5, 5.6 and o-series reject it, so it is omitted and recorded), no seed sent; empty balance never retried; `base_url` can only be api.openai.com (or loopback in tests); answers cached like Claude's (D27). The key comes from `OPENAI_API_KEY` | The team has OpenAI credits; one cloud model is still reported (CLAUDE.md §6 says "one API model"), so which one is a team decision. Hard rule 6 holds only for models that accept temperature; each run records what was used. Verified against OpenAI's structured-outputs guide and changelogs, Dec 5; never run against the real API from the dev sandbox |
| D25 | Dec 4 | All local models run as explicit **Q4_K_M** Ollama tags (`<model>-instruct-q4_K_M`; Phi: `phi3.5:3.8b-mini-instruct-q4_K_M`) in E1 and E2. Runs made with default tags at another quantization (e.g. `llama3.2:1b` = Q8_0) are re-run, not mixed into tables | Default tags are not all 4-bit, and the project studies 4-bit models (D1); one quantization keeps zero-shot vs few-shot and model-vs-model comparisons like for like |
| D29 | Dec 6 | Rule-baseline freeze check, proposed by Swaroop (settled when a teammate approves the PR): on test, `run_rules.py` requires `backends/rules.py`, `backends/lexicon.py` and `eval/normalize.py` to be byte-identical to tag `rules-v1-frozen` and a clean tree, instead of HEAD = the tag. The lexicon file is not checked by the runner (no hash comparison, no warning) | The old check (HEAD = tag) made MTSamples impossible to run: its loader postdates the tag. The rules themselves stay frozen (hard rule 4). The lexicon is regenerated from a daily-updated FDA download and is not committed, so the runner does not gate on it; `prompt_hash` in every run's metadata shows which lexicon was used, and results built from different lexicons must say so |
| D30 | Dec 6 | Rule-baseline lexicon re-frozen on openFDA NDC data dated **2026-12-04** (same builder `lex-v1`, same rules, tag `rules-v1-frozen` unchanged): 6,544 FDA + 12 dev-supplement names, sha256 `5af42190ed1aee8ad5cd4dec48dce6cd91e79bcded97b938dc13340ac389488d`. The Nov 22 build (NDC 2026-11-20, `00185fed…`) is superseded; all E3 runs (CASI status, CASI attr, MTSamples) are redone with the new lexicon and only those are reported | Neither the Nov 22 FDA download nor its lexicon was available for the final runs, and the directory changes daily, so the original lexicon could not be rebuilt from a new download. Re-running every E3 dataset on one lexicon keeps E3 a single system. No code changed and nothing was tuned on test: only the FDA input date differs (+12 FDA names net). Exception to §7's "new rules version" rule, since the rules and builder are unchanged |
| D31 | Dec 6 | **Perturbation set cut**, decided by Sebastian (settled when a teammate approves the PR): it is never built, labeled or scored; no perturbation runs exist in any table. The configs still list `perturbation`; the runner skips it (no loader), so the existing run ids and configs stay valid. D16's "Swaroop takes over the perturbation study" no longer applies | Not built by the Nov 29 freeze and no time to label ~100 items before Dec 8. Costs (report as limitations): no targeted negation/status probe beyond CASI status, and no memorization check on CASI test (published in 2022, so it may be in the models' training data) |
| D32 | Dec 6 | **Reported cloud upper bound = OpenAI GPT-6 Luna** (`gpt-6-luna`, `configs/e5_gpt.toml`, D28), zero-shot and few-shot, single-stage, on CASI status, CASI attr and MTSamples (6 runs). It runs at the API's default temperature (the API rejects `temperature`), recorded per run. No Claude model is reported; the Claude backend stays in the code. Closes §13 "Claude model for the cloud upper bound" | Akash had no Claude credits; the team had OpenAI credits. Hard rule 6 (temperature 0) does not hold for this one system; the report states it. Two-stage was not run for the cloud model (single-stage was as good or better for every local model) |
| D33 | Dec 8 | **Every code file starts with the course-required header**, proposed by Swaroop (settled when a teammate approves the PR): a comment block between two `# ====…` marker lines giving the project, all group members (Celine Isaacs, Swaroop Nayak, Akash Deep Singh, Sebastian Thomas), what the file does, its output, and its pipeline stage. It covers every `.py` file, the configs, `environment.yml` and `pyproject.toml`, but **not** the prompt templates (`prompts/v1/*.txt`): their text is sent to the model and hashed into `prompt_hash`. The rule-baseline freeze check (D29) removes exactly that leading block before comparing the three frozen files with tag `rules-v1-frozen`; every other byte must still match | Course requirement for the submission. The header was added after the freeze, and the check would otherwise block reproducing E3. Only comments change: rules, results, run ids and prompt hashes are unaffected |
