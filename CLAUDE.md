# CLAUDE.md — Small Local LMs for Clinical Medication Extraction

NLP final project (team of 4: Nov 2 – Dec 8, 2026; submission Tue Dec 8).
This file describes what the project is and the rules that must be followed. The environment and repo layout
are fixed (see "Environment" and "Repo layout"); other conventions are decided as we go.

**For AI agents working in this repo (each team member uses their own):** at the start of a session, read the recent
entries in `WORKLOG.md` (what teammates changed, where, and what you need to do). **When you finish a piece of work,
add a short entry at the top of `WORKLOG.md` in the same commit**, using its template.
Read `SPEC.md` (technical spec) and `PLAN.md` (owners and dates) before implementing anything. Settled decisions are in `SPEC.md` §14 — treat them as
fixed and don't change them without a team decision; open questions are in `SPEC.md` §13 — ask, don't guess.
When a new decision is made, record it in `SPEC.md` §14 and update every md file it affects.
**Git workflow (D18): never commit or push directly to `main`.** Pull `main`, create a branch `<name>/<topic>`,
commit there (code + tests + `WORKLOG.md` entry together), push it, and open a pull request with a short description
(what, why, how it was tested, what the reviewer should check). At least one teammate reviews and approves before
it is merged; don't merge your own PR without that approval. Keep PRs small and focused on one topic.
**Whenever you add or upgrade a Python package, add it to `environment.yml` (pinned with `==`) in the same commit**
— never install anything that isn't in that file (see "Environment" below).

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
2. Which fields and phenomena fail first as models shrink? (per-field F1; status errors via CASI status; the perturbation set was cut, SPEC D31)
3. Does single-stage constrained JSON hurt accuracy vs. two-stage (free text, then structure)?
4. Does QLoRA on 50–303 notes close the gap, and does the gain survive 4-bit quantization and cross-domain transfer?

---

## 2. HARD RULES

1. **Never send restricted data anywhere, including to Claude Code itself.** n2c2 data is under a data use
   agreement. Do NOT open, print, summarize, or paste n2c2 note text. Write code that processes it without
   displaying contents, and debug with CASI, MTSamples, or Asclepius instead. Only aggregate metrics from
   restricted data may be shown.
2. **No network calls in the extraction pipeline.** It must run fully offline against a local model server.
   The only network code allowed is the cloud upper-bound baseline, which must refuse to run on anything
   other than CASI or MTSamples.
3. **Never commit data** (raw, processed, or per-example predictions on restricted data). Only exception (D24):
   the two public MTSamples files `data/processed/mtsamples/{notes_to_label,prelabels_combined}.csv`.
4. **Never tune on the test split.** Prompts, few-shot examples, and regex rules are developed on the dev split only.
5. **Same test sets for every system**, scored with the same scorer.
6. **Reproducibility:** fixed seeds, `temperature=0` for extraction (the Claude API cannot on every model: SPEC D26), and log model, quantization, prompt version,
   and git commit with every result.
7. **Don't invent results or citations.** If something fails, report it.

---

## 3. Datasets

| Name | Source | Access | Labels | Role |
|---|---|---|---|---|
| CASI medication tasks | `huggingface.co/datasets/mitclinicalml/clinical-ie` | Public | Gold (status + attributes) | **Main test set** |
| n2c2 2018 Track 2 | `n2c2.dbmi.hms.harvard.edu/data-sets` (DBMI portal) | DUA, per member | Gold, 303 train / 202 test | Fine-tuning + BERT; 2nd test set |
| MTSamples | `kaggle.com/datasets/tboyle10/medicaltranscriptions` | Public | We label ~50 notes | Out-of-distribution test |
| Perturbation set | — | — | — | **Cut (SPEC D31): never built** |
| Asclepius | `huggingface.co/datasets/starmpcc/Asclepius-Synthetic-Clinical-Notes` | Public, non-commercial | None | Prototyping only, never reported |

- **CASI has two separate tasks on (almost) different snippets.** `medication_status` labels drug names with
  status only; `medication_attr` labels drug/dose/route/frequency/duration/reason spans (with offsets) but no
  status. Only 6 of 105 snippets appear in both. The full format doc is still to be written before loaders.
- **Splits:** CASI uses its **released** split, unchanged: 5 dev / 100 test per task (test identical to Agrawal
  et al., 2022). `casi_attr_0004` is quarantined from all dev use because its text is also status test snippet 72
  (`SPEC.md` §2.4). n2c2 uses its official train/test split, with 10% of train held out for validation.
  MTSamples is test only.

---

## 4. Extraction schema (v1, agreed Nov 12)

Each note maps to a list of medications. Full definition, gold format, and dataset mappings: `SPEC.md` §3.

```json
{"medications": [{"drug": "Depakote ER", "dose": ["250 mg", "500 mg"], "route": ["p.o."], "frequency": ["b.i.d."], "status": "active"}]}
```

- Defined once as **Pydantic v2** models; the JSON Schema for constrained decoding is generated from them, never hand-written.
- `drug` is required. `dose`, `route`, `frequency` are **lists** of strings; `[]` means not stated.
  `status` is required: `active`, `discontinued` (includes temporarily on hold), or `neither` (e.g. allergies,
  potential medications) — CASI's definitions.
- Systems do **not** output `duration` or `reason`; gold keeps them for error analysis only.
- Gold uses `names: [...]` instead of `drug`, so one medication can have aliases (e.g. "Ondansetron"/"Zofran").
- Each dataset declares which fields have gold (`gold_fields`); only those are scored. CASI status → drug, status;
  CASI attr → drug, dose, route, frequency; MTSamples → all five; n2c2 → drug, dose, route, frequency.
- **n2c2 mapping:** `dose` = `Strength` + `Dosage` joined into one value per mention (e.g. "81 mg 1 tablet"),
  mirroring CASI, whose dosage spans already mix both ("300 mg 2 tablets").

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
- **Cloud upper bound:** one API model, CASI and MTSamples only: OpenAI GPT-6 Luna (SPEC D32)
- **Rule-based baseline:** medSpaCy drug detection + regex for dose/route/frequency, built on the dev split only

**Experiment matrix:** {5 small models + 8B} × {zero-shot, few-shot} × {single-stage, two-stage} × {grounding on/off},
on CASI test and MTSamples; plus rules and cloud runs. (Perturbation set cut, SPEC D31; n2c2 and fine-tuning dropped, D16.)

---

## 7. Fine-tuning (conditional on n2c2 — decision gate Fri Nov 20)

> **Outcome: n2c2 was not approved (SPEC §14 D16). Fine-tuning and the BERT baseline are skipped; the rest of this section is future work.**

- Base: the best-performing 3B model from the prompting experiments.
- Method: QLoRA (4-bit frozen base) on n2c2 train, as instruction pairs (instruction + note chunk -> gold JSON).
- Starting hyperparameters: LoRA r=16, alpha=32, lr=2e-4, 2–3 epochs, max sequence length ~2048.
- Learning curve: adapters trained on 50 / 100 / 200 / 303 notes.
- Export: merge adapter, convert to GGUF, quantize to 4-bit (Q4_K_M), run locally.
- **Evaluate the quantized model**, not only the full-precision adapter.
- Training runs on the research computing cluster; n2c2 data must not go to any service its DUA doesn't permit.
- If n2c2 isn't approved by Nov 20, skip fine-tuning and the BERT baseline.

---

## 8. Evaluation

- **Matching:** a prediction matches a gold medication if its normalized drug name equals any of the gold
  `names`. Predictions matching the same gold medication are merged (attribute values unioned). Attribute fields
  are scored per value; values of unmatched medications count as FP/FN. Only a dataset's `gold_fields` are scored.
  Drug F1 is reported per dataset (the two CASI tasks label drug classes differently). Details: `SPEC.md` §10.
- **Exact and relaxed match** (relaxed = normalize case, whitespace, punctuation, units, common abbreviations
  like "po" = "by mouth", "bid" = "twice daily"). Keep normalization rules in one place, with tests.
  Relaxed equates only same-meaning forms; p.r.n. is part of frequency; **no drug synonym list** (brand ≠ generic);
  **no partial credit** (SPEC §10.2, D12–D14).
- **Metrics:** precision, recall, F1 per field and micro-averaged; hallucination rate; valid-output rate;
  seconds per note; peak RAM on CPU-only hardware.
- **Statistics:** bootstrap 95% CIs; paired bootstrap for system-vs-system comparisons.
- **Fine-tuned model:** compare against the same base model zero/few-shot, other small models, rules, BERT,
  8B, and cloud; report in-domain (n2c2) and cross-domain (CASI, MTSamples) separately.
- Test the scorer and normalization before running large experiments.



## Environment

- **Python 3.12**, one shared conda environment `medext`, defined in `environment.yml` at the repo root.
  Create it with `conda env create -f environment.yml`, then (once, inside the env) install our package in
  editable mode: `pip install -e . --no-build-isolation`. Run tests with `pytest` from the repo root.
- Conda provides Python only. **All packages go in the `pip:` section of `environment.yml`, pinned with `==`.**
- **To add a package:** add it to `environment.yml`, run `conda env update -f environment.yml --prune`, and commit
  the file in the same commit as the code that needs it. **Never** `pip install` / `conda install` a package
  without adding it to the file; never pin with `>=`.
- **After pulling:** if `environment.yml` changed, run `conda env update -f environment.yml --prune`.
- The QLoRA training environment on the cluster (CUDA torch, bitsandbytes, peft) is separate and kept in its own
  file; it is not part of `medext`.

---

## Repo layout

All code lives in one Python package, `medext`, under `src/`. Put new code in the folder that matches its job;
don't create new top-level folders or a second package without a team decision.

```
local-med-extraction/
├── CLAUDE.md, SPEC.md, PLAN.md, README.md
├── WORKLOG.md                 # running log of changes; read it at session start, add an entry per piece of work
├── environment.yml            # shared env (see "Environment")
├── pyproject.toml             # makes src/medext importable (pip install -e .); dependencies stay in environment.yml
├── src/medext/
│   ├── schema.py              # Pydantic models: the ONLY schema definition (SPEC §3). Everyone imports it.
│   ├── data/                  # Celine — loaders → unified Example format, splits, quarantine, n2c2 mapping
│   │   ├── casi.py
│   │   ├── registry.py        # load_examples(source, split): the ONE dataset→examples map (runners + results tables)
│   │   ├── mtsamples_select.py # which MTSamples notes we label + who labels them (rules + seed; D23)
│   │   ├── mtsamples_prelabel.py # combine + check Gemini pre-labels into one review sheet (D23)
│   │   ├── mtsamples.py       # committed notes + Gemini silver labels → Examples (test only; D23, D24)
│   │   └── n2c2.py            # path from env var; never prints note text (never written: D16)
│   ├── prompts/               # Akash — versioned prompt templates (text files) + few-shot selection (dev only)
│   ├── backends/              # one module per system, all implementing extract(text, config) (SPEC §4)
│   │   ├── local.py           # Akash — Ollama / llama.cpp on localhost (small models, 8B, fine-tuned)
│   │   ├── cloud.py           # Akash — Claude API, dataset allowlist enforced here
│   │   └── rules.py           # Swaroop — medSpaCy + regex baseline
│   ├── pipeline/              # Akash — chunk, extract, parse/validate, merge, ground, save (SPEC §6)
│   ├── finetune/              # Swaroop — n2c2 → instruction pairs, QLoRA scripts, GGUF export (cluster)
│   └── eval/                  # Sebastian — normalization table, matching, scorer, metrics, bootstrap, tables
│       ├── normalize.py       # ALL normalization rules live here and nowhere else
│       ├── scorer.py
│       ├── stats.py
│       ├── results.py         # runs/ → scores × {relaxed, exact} × {grounding off, on} + CIs + run metrics
│       └── tables.py          # rows → Markdown / CSV / JSON (headline: relaxed, grounding off)
├── tests/                     # pytest; mirrors src/medext/ (tests/eval/test_scorer.py, ...)
├── docs/                      # format docs; docs/results/ = final committed results tables (aggregates only, D22)
├── configs/                   # one config file per experiment (E1–E8, SPEC §11); runs are reproducible from these
├── scripts/                   # thin command-line entry points that call into src/medext (no logic here)
├── runs/                      # predictions + run metadata (SPEC §9) — gitignored, never committed
└── data/                      # raw + processed data — gitignored except data/DATA.md + the 2 MTSamples CSVs (D24)
```

Rules:
- **Import from `medext.schema`; never redefine schema fields elsewhere.** Same for normalization: only `eval/normalize.py`.
- **Dataset-specific logic stays in `data/`.** Everything downstream works on the unified `Example` format.
- **System-specific logic stays in `backends/`.** The scorer has no per-system code.
- **Every new code file starts with the course header (D33):** copy the `# ====…` block from any existing `.py` file and
  fill in what it does, its output, and its pipeline stage. Never add it to prompt templates (`prompts/v1/*.txt`).
- Tests for a module go in the matching path under `tests/`. Run all tests with `pytest` from the repo root.
- `medext.schema` exists (Nov 21): system output `Medication` / `ExtractionOutput`, gold `GoldMedication` /
  `GoldAnnotation` / `Span`, unified record `Example`, and `extraction_json_schema()` for constrained decoding.
- `medext.eval.scorer` exists (Nov 21): `score_dataset(examples, predictions, mode)` with `predictions` =
  `{example_id: ExtractionOutput or None (invalid)}`; mode `"exact"` or `"relaxed"`. One dataset per call.
  `medext.eval.stats`: `bootstrap_ci` and `paired_bootstrap` on the returned `DatasetScore`.
- **Results tables** (Nov 23): `python scripts/make_tables.py` scores every complete run in `runs/` and writes
  `tables.md` / `results.csv` / `results.json` (default `runs/tables/`, gitignored). Final tables go to
  `docs/results/<date>/` in a PR (D22). Get examples for a dataset only via `medext.data.registry.load_examples`.
- `medext.data.mtsamples` exists (Nov 25): `load_mtsamples()`, 96 test notes, registered as `mtsamples` (no dev split).
- `medext.backends` exists (Nov 22): `base.py` (`LLMBackend`, `Extractor`, `ExtractResult`, `ExtractConfig`), `local.py` (`OllamaBackend`),
  `cloud.py` (`ClaudeBackend`, dataset allowlist). `openai_api.py` (`OpenAIBackend`, same allowlist, D28), `cache.py` (`CachedBackend`: cloud answers are saved and replayed, D27). `medext.prompts` exists: versioned templates in `prompts/v1/`, `load_prompt_set()`,
  `load_fewshot()` (dev pool only; needs `prompts/fewshot_gold.json`, SPEC §13).
- `medext.pipeline` exists (Nov 22): `chunk`, `parse`, `merge`, `ground`, `extract` (`PromptedExtractor`), `run` (`run_dataset`,
  `load_predictions`), `config`/`factory`. It never loads datasets; `scripts/run_experiment.py <configs/eN.toml>` does that and
  writes `runs/<run_id>/` (resumable). `scripts/smoke_test.py` checks a model end to end. Policies: SPEC D20.

---

## 9. Team ownership

- **Celine:** Data and annotation
- **Swaroop:** Baselines and fine-tuning
- **Akash:** Pipeline and inference
- **Sebastian:** Evaluation and analysis

---

## 10. Milestones

Dates follow `PLAN.md`, which has the per-person breakdown.

- **Nov 4–8:** CASI downloaded and format documented; dev/test split fixed; schema agreed; models set up locally; one CASI snippet -> JSON end to end; scorer with tests; rule baseline started.
- **Nov 9–15:** all prompting runs on CASI test; rule baseline done; **Sun Nov 15: first results table**.
- **Nov 16–22:** 8B and cloud on all public test sets; MTSamples labels and perturbation set; grounding check; chunk merging; **Fri Nov 20: n2c2 decision gate**.
- **Nov 23–29:** QLoRA learning curve if approved (otherwise grounding/perturbation ablations); profiling; **feature freeze Sun Nov 29**.
- **Nov 30 – Dec 6:** error analysis, figures, report writing; **full draft Fri Dec 4**.
- **Dec 7–8:** proofread, code cleanup; **submit Tue Dec 8**.
