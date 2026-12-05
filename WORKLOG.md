# WORKLOG.md — What changed, where, and what others need to know

Short running log for teammates **and their AI agents**. Newest entry first.

- **Before starting work:** pull `main` and read the entries since your last session.
- **When you finish a piece of work:** add an entry at the top, **in the same commit** as the change.
  Keep it short (3–6 lines). Link files, don't paste code. Never include data or n2c2 content.

Template:

```
## YYYY-MM-DD — <name> — <one-line title>
- **What:** what was built or decided
- **Files:** paths added or changed
- **For others:** anything teammates must do or know (commands to run, new imports, decisions, breaking changes)
```

---

## 2026-12-05 — Akash — OpenAI API backend as an alternative cloud upper bound (proposed D28)
- **What:** `backends/openai_api.py`: the team has OpenAI credits, so GPT can be the E5 cloud model instead of (or next to) Claude. Standard
  library only (nothing new to install). Same dataset allowlist as Claude, checked before the key is read; strict structured output;
  `max_completion_tokens`; `temperature=0` only for models that accept it (gpt-5 5.0, 5.5, 5.6 and o-series reject it); no seed; retries for
  transient errors but never for an empty balance (the error says to add credits); answers cached like Claude's (D27).
  Never run against the real API (no network here): the first real call is yours.
- **Files:** `src/medext/backends/openai_api.py`, `src/medext/pipeline/{config,factory}.py`, `scripts/smoke_test.py`, `configs/e5_gpt.toml`,
  `tests/backends/{test_openai_api,test_network_boundary}.py`, `tests/pipeline/`, `SPEC.md` (§4, §11, D28), `CLAUDE.md`, `README.md`
- **For others:**
  - Everyone: which cloud model we report (Claude or GPT) is still a team decision (SPEC §13). Test with
    `python scripts/smoke_test.py --openai-model <id>` (needs `OPENAI_API_KEY`), then `run_experiment.py configs/e5_gpt.toml --models <id> --limit 3`.
  - Sebastian: GPT runs have `system="openai"`; `metadata.json` `backend` records the temperature/reasoning effort/seed actually used.
    Output tokens include reasoning tokens. s/note is network time, not comparable with local runs.

## 2026-12-05 — Akash — Credit guard: paid answers are cached, `--force` never deletes (proposed D27)
- **What:** `backends/cache.py` saves every cloud answer to `runs/_cache/` the moment it arrives and replays it when the same thing is
  asked again (small test run then full run, `--force`, damaged folder, crash before the run file was written). Dataset allowlist is
  checked before the cache is read; prompts are never stored; errors are never cached. On by default for cloud, never for local.
  `--force` now moves old results to `runs/_discarded/`. Replayed notes carry a `cached` warning.
- **Files:** `src/medext/backends/cache.py`, `src/medext/pipeline/{config,factory,extract,run}.py`, `scripts/run_experiment.py`,
  `tests/backends/test_cache.py`, `tests/pipeline/`, `SPEC.md` (D27), `README.md`
- **For others:**
  - Sebastian: nothing changes for scoring. `runs/_cache` and `runs/_discarded` are not runs (no `metadata.json` one level down).
    A `cached` warning means that note's answer was replayed (its `latency_s` is the original call's).
  - Everyone running paid models: zip `runs/` (cache included) to the shared drive after a run.

## 2026-12-05 — Akash — Claude API backend fixed for current models, E5 ready to test (proposed D26)
- **What:** Read Anthropic's docs before the first real call: forced tool use (what the backend did) returns HTTP 400 on Opus 5.5 and
  Sonnet 5.5, and `temperature` (even 0) returns 400 on Opus 4.7+ and every Claude 5.x model. Rebuilt `ClaudeBackend`: structured output
  via `output_config.format` (schema inlined, unsupported keywords dropped), `temperature=0` only for models that accept it, optional
  `thinking="disabled"` and `effort`, errors say which setting to change. What was used is recorded in `metadata.json` (D26: hard rule 6
  cannot hold on current Claude models; `claude-opus-4-6` / `claude-sonnet-4-6` can). Never run against the real API yet (no network here).
- **Files:** `src/medext/backends/cloud.py`, `src/medext/pipeline/{config,factory,extract}.py`, `scripts/{run_experiment,smoke_test}.py`,
  `configs/e5_claude.toml`, `tests/backends/test_cloud.py`, `tests/pipeline/`, `SPEC.md` (§4, D26), `CLAUDE.md` (rule 6), `README.md`
- **For others:**
  - Everyone: the Claude model is still the open decision (SPEC §13). Test with `python scripts/smoke_test.py --claude-model <id>`, then
    `run_experiment.py configs/e5_claude.toml --models <id> --limit 3` (needs `ANTHROPIC_API_KEY`). `--models` now works on every config.
  - Sebastian: Claude runs have `system="claude"`; `metadata.json` `backend` has the temperature/thinking/effort actually used. Claude
    s/note is network time, not comparable with local runs. Output tokens include thinking tokens.
## 2026-12-05 — Sebastian — E1 zero-shot + E2 few-shot results, all 6 models at Q4_K_M
- **What:** 72 runs (E1 + E2: 6 models × single/two-stage × CASI status, CASI attr, MTSamples), Q4_K_M, Mac GPU (s/note not CPU-only). Invalid outputs: E2 4/3,552, E1 34/3,552 (21 in Phi two-stage MTSamples). Paired bootstrap few-shot vs zero-shot (micro F1): better in 24/36, worse in 2 (Phi single CASI attr, Qwen 3B two-stage CASI status), n.s. in 10. Best: Llama 3.1 8B few-shot single (CASI attr 0.866, MTSamples 0.771); Llama 3.2 3B close on CASI (0.836).
- **Files:** docs/results/2026-12-05-sebastian/ (tables.md incl. paired comparisons, results.csv, results.json; aggregates only)
- **For others:** working snapshot, not the final table. Old default-tag E1 runs (llama3.2:1b Q8_0, llama3.2:3b) are superseded; don't mix them in. Run folders go to the shared drive.

## 2026-12-04 — Sebastian — Pin Q4_K_M model tags for E1/E2 (D25)
- **What:** E1 and E2 configs now use explicit Q4_K_M Ollama tags; default `llama3.2:1b` was Q8_0. Few-shot (E2) checked end to end (2-note smoke on 3B; prompt ~1.8k tokens, fits `num_ctx` 4096).
- **Files:** configs/e1_zero_shot.toml, configs/e2_few_shot.toml, tests/pipeline/test_pipeline_config.py, README.md, SPEC.md (D25)
- **For others:** pull the new tags before running (README "Running it"). Run ids now contain the full tag, e.g. `--only llama3.2-1b-instruct`. Earlier runs with default tags at a non-Q4_K_M quantization (Celine's 1B E1, Q8_0) must be re-run.

## 2026-12-02 — Celine — Few-shot gold completed (SPEC §13)
- **What:** 3 CASI dev examples (casi_attr_0001, casi_status_0000, casi_status_0001), missing fields completed by hand; used only as prompt examples, never scored. Judgment call: fentanyl "patch" not treated as a route.
- **Files:** src/medext/prompts/fewshot_gold.json, WORKLOG.md
- **For others:** E2 (few-shot) can now run.
## 2026-12-03 — Sebastian — How to share results (`docs/results/README.md`)
- **What:** Workflow for sharing results: each person commits their own `make_tables.py` output to
  `docs/results/<date>-<name>/` (PR + WORKLOG entry) and puts their `runs/<run_id>/` folders in the shared drive
  (never Git); Sebastian builds the combined final table + paired comparisons in `docs/results/<date>/`, which the
  report cites.
- **Files:** `docs/results/README.md`
- **For others:** after your runs, do both steps above; tell Sebastian when your run folders are in the drive.

## 2026-11-25 — Sebastian — MTSamples loader (`data/mtsamples.py`), registered in `registry.py`
- **What:** `load_mtsamples()` turns the committed `notes_to_label.csv` + `prelabels_combined.csv` into 96 test
  `Example`s (505 medications, 1 note with none), all five gold fields; `drug` ` | ` → aliases, `NONE` → no
  medications, same-name rows merged (D17); fails loudly on bad status, unknown/unlabeled notes, conflicting status.
  Test only (no dev). Gold-as-prediction scores 1.0 exact + relaxed; 1 known ungrounded gold value
  (`mtsamples_1981` "1% 20 mL"). Smoke run (Llama 3.2 3B, 2 notes) works end to end. 491 tests pass.
- **Files:** `src/medext/data/{mtsamples,registry}.py`, `tests/data/{test_mtsamples,test_registry}.py`,
  `tests/pipeline/test_pipeline_e2e.py` (uses `perturbation` as the dataset without a loader), `configs/e1_zero_shot.toml`
  (comment), `docs/MTSAMPLES_ANNOTATION.md`, `CLAUDE.md`
- **For others:** every runner now runs MTSamples automatically (`run_experiment.py`, `run_rules.py`); the cloud
  allowlist already includes it. Report it separately as silver labels (D23). Only `perturbation` is still unloaded.

## 2026-11-25 — Sebastian — MTSamples: 96 notes with Gemini silver labels (D23 updated)
- **What:** MTSamples labels are Gemini's, unreviewed and final (**silver**): 96 notes (positions 6–101), 506 rows,
  all five fields. Calibration and human review were dropped (time). `select_mtsamples.py` now assigns 4 × 24 and
  writes 8-note upload files; `scripts/combine_gemini.py` merged Gemini's replies unchanged with checks (all notes
  covered, 1 value not found in its note, 202 rows with Gemini `CHECK:` comments, kept as labels). Only two files
  remain: `notes_to_label.csv` and `prelabels_combined.csv`, **committed to git** as the one exception to hard rule 3
  (proposed D24; `.gitignore` un-ignores exactly these two paths). How they were made + prompt: `docs/MTSAMPLES_ANNOTATION.md`.
- **Files:** `data/processed/mtsamples/{notes_to_label,prelabels_combined}.csv`, `src/medext/data/{mtsamples_select,mtsamples_prelabel}.py`,
  `scripts/{select_mtsamples,combine_gemini}.py`, `tests/data/test_mtsamples_{select,prelabel}.py`,
  `docs/MTSAMPLES_ANNOTATION.md`, `SPEC.md` (D23, D24, §2, §3), `data/DATA.md`, `CLAUDE.md` (rule 3, layout), `.gitignore`
- **For others:**
  - Everyone: no labeling to do. Report MTSamples separately from CASI as silver labels; never tune on it.
  - Celine: MTSamples loader from the two files (spec at the end of `docs/MTSAMPLES_ANNOTATION.md`) + `registry.py`.

## 2026-11-24 — Sebastian — MTSamples selection + labeling guide (proposed D23)
- **What:** `scripts/select_mtsamples.py` picks the MTSamples notes we label by fixed rules + seed (4,999 rows →
  2,357 distinct → 1,190 with a medication signal → 823 ≤4000 chars) and assigns them: 5 calibration notes for all
  four annotators, then 30 each (125 distinct notes, 35 per person). Outputs (gitignored) in `data/processed/mtsamples/`:
  `MTSamples_filtered.csv` and `annotation_sheet.csv` (template for the shared sheet). Labeling rules in
  `docs/MTSAMPLES_ANNOTATION.md`. 21 tests.
- **Files:** `src/medext/data/mtsamples_select.py`, `scripts/select_mtsamples.py`, `tests/data/test_mtsamples_select.py`,
  `docs/MTSAMPLES_ANNOTATION.md`, `data/DATA.md` (MTSamples section, sha256), `SPEC.md` (D23), `CLAUDE.md`
- **For others:**
  - Everyone: read `docs/MTSAMPLES_ANNOTATION.md`; agree who is annotator_1–4; label the 5 calibration notes alone first.
  - Celine: the MTSamples loader should read the finished sheet (`note_id`, `drug`, …, values split on ` | `) into
    `Example`s (`source="mtsamples"`, all five gold fields) and be added to `data/registry.py`.
  - Raw file: `data/raw/MTSamples/mtsamples.csv` (sha256 in `data/DATA.md`); same file → same selection.

## 2026-11-23 — Sebastian — Results tables (`eval/results.py`, `eval/tables.py`, `scripts/make_tables.py`) (D22)
- **What:** Scores every complete run in `runs/` × {relaxed, exact} × {grounding off, on}: per-field + micro F1 with
  95% bootstrap CIs, valid-output rate, hallucination rate, s/note (model load excluded), status conflicts. Writes
  Markdown (headline = relaxed, grounding off; one table per dataset), CSV, JSON with provenance. `--compare A B`
  adds paired bootstrap rows. Dataset loading moved to `medext.data.registry.load_examples` (shared). 450 tests pass.
- **Files:** `src/medext/eval/{results,tables}.py`, `src/medext/data/registry.py`, `scripts/make_tables.py`,
  `scripts/{run_experiment,run_rules}.py` (import the shared loader), `docs/results/README.md`,
  `tests/eval/test_results.py`, `tests/data/{test_registry,test_dev}.py`, `SPEC.md` (D22), `CLAUDE.md`
- **For others:**
  - Everyone: share finished run folders (`runs/<run_id>/`) with Sebastian outside Git (shared drive/zip; CASI is
    public). Only full-dataset test runs are scored; `--limit` runs are listed as not included.
  - Celine: add new loaders (MTSamples, perturbation, ...) to `data/registry.py`; runners and tables pick them up.
  - Akash, Celine: one CASI gold value fails grounding: `casi_status_0019` gold "ARB" vs note "ARBs" (token borders),
    so a perfect system loses 1 status drug with grounding on. Pinned in `tests/eval/test_results.py`.
  - Prompt/pipeline/backend code must not import `medext.data.registry` (leak guard extended).

## 2026-11-22 — Swaroop — Rule baseline FROZEN (rules-v1, lex-v1) and E3 run on CASI test
- **What:** Rules `rules-v1` and lexicon `lex-v1` are frozen at git tag `rules-v1-frozen`; no change to either after this
  (a change = new version, new tag, new runs). Lexicon sha256 `00185fed27628d95d19aa2c73d2e448cd2fe407bc6287a77d81e0b40791c65ee`
  (openFDA NDC data dated 2026-11-20, 6,532 FDA names + 12 dev-supplement names). Nothing was tuned on test data.
  E3 then run once on CASI test (`casi_status`, `casi_attr`); MTSamples and perturbation runs wait for their loaders.
- **Files:** `scripts/run_rules.py` (runs E3 through `pipeline.run.run_dataset`; refuses the test split unless HEAD is the
  tagged commit and the tree is clean), `tests/backends/test_rules.py`
- **For others:**
  - Sebastian: runs are `runs/E3__rules__na__na__<dataset>__test/`; load with `load_predictions(run_dir, grounded=False|True)` as for
    every other system. `metadata.json` has `system="rules"`, `prompt_version="rules-v1"`, and the lexicon hash as `prompt_hash`.
  - Anyone re-running E3 needs the generated lexicon (`data/DATA.md`) with the same sha256, or the numbers will differ.

## 2026-11-22 — Swaroop — Rule baseline v1 + FDA-based lexicon (`backends/rules.py`, `backends/lexicon.py`)
- **What:** medSpaCy drug matcher + regex dose/route/frequency + ConText-style status cues, implementing `Extractor`
  (`RulesExtractor`, `ExtractResult`; invalid output is never produced). Drug lexicon is generated from the openFDA NDC
  directory (prescription names) plus a CASI-dev-gold supplement (D21); there is no hand-written list in the repo.
  RxNorm access was not granted in time; DrugBank's open vocabulary was evaluated and dropped (no brand names, lab-compound
  false positives). **Not frozen, not scored on any test set.** Dev scores are meaningless by construction (the supplement
  comes from dev gold); FDA-only coverage on dev was 9/14 (status) and 6/12 (attr) gold drugs.
- **Files:** `src/medext/backends/{rules,lexicon}.py`, `scripts/build_rules_lexicon.py`, `tests/backends/test_{rules,lexicon}.py`,
  `SPEC.md` (§7, D21), `data/DATA.md`
- **For others:**
  - To run the rules you need the lexicon: download the NDC JSON (`data/DATA.md`), then `python scripts/build_rules_lexicon.py`.
    Without it `RulesExtractor` raises `LexiconNotFound` with these instructions. Tests use mini fixtures and need no data.
  - Akash: `RulesExtractor().describe()` reports `system="rules"`, `prompt_version="rules-v1"` and the lexicon hash as
    `prompt_hash`. A rules run (E3) still needs a config/factory entry in `pipeline/` (not added: your area); say if you want me to.
  - `rules.py` imports `loguru` (installed with medSpaCy) only to silence PyRuSH debug logging.

## 2026-11-22 — Akash — Pipeline, runner, configs (E1, E2, E5)
- **What:** chunk, extract (zero/few-shot x single/two-stage), strict parse, merge, ground, save; resumable. `scripts/run_experiment.py
  <config>` runs a config's whole grid into `runs/<run_id>/`; `scripts/smoke_test.py` checks one model end to end. Policies the SPEC left
  open are proposed as D20. E1 and E2 configs are ready (6 models x 2 stages x 4 datasets); datasets without a loader and few-shot
  runs are SKIPPED with a reason, E5 (Claude) refuses to run until the model and best setting are chosen.
- **Files:** `src/medext/pipeline/*`, `scripts/{run_experiment,smoke_test}.py`, `configs/*.toml`, `tests/pipeline/`, `tests/backends/test_network_boundary.py`, `SPEC.md` (D20), `README.md`
- **For others:**
  - Sebastian: `load_predictions(run_dir, grounded=False|True)` (in `medext.pipeline.run`) returns `{id: ExtractionOutput | None}` for
    `score_dataset` (False = grounding off, True = on). `load_metadata(run_dir)` has model, quantization, setting, seed, commit,
    hardware, and a `summary` (valid-output rate, `n_ungrounded` / `n_values` for the hallucination rate, latency). Latency is wall
    clock per example; the first call of a run also loads the model, so for speed profiling subtract each chunk's `load_duration_s`.
  - Swaroop: 8B runs use the same configs: `python scripts/run_experiment.py configs/e1_zero_shot.toml --only llama3.1-8b`.
  - Celine: when the MTSamples / perturbation loaders are merged, add them to `load_examples()` in `scripts/run_experiment.py`
    (runs for them are skipped until then). Few-shot runs still wait for `prompts/fewshot_gold.json`.

## 2026-11-22 — Akash — Backends (Ollama, Claude) and versioned prompts
- **What:** `OllamaBackend` (localhost only, `temperature=0`, output constrained by the generated schema) and `ClaudeBackend`
  (dataset allowlist enforced first; model has no default, SPEC §13). Shared interfaces in `backends/base.py`. Prompts v1 in
  `prompts/v1/` (recorded as `prompt_version` + content hash); few-shot loader that only accepts CASI dev examples.
  v1 is untuned: dev-split iteration comes next (a change = new `v2/` folder, never edit `v1/` once results exist).
- **Files:** `src/medext/backends/{base,local,cloud}.py`, `src/medext/prompts/{__init__,fewshot}.py`, `src/medext/prompts/v1/*.txt`,
  `scripts/make_fewshot_skeleton.py`, `tests/backends/`, `tests/prompts/`, `environment.yml` (`anthropic==0.40.0`), `pyproject.toml` (package data)
- **For others:**
  - Everyone: `conda env update -f environment.yml --prune`.
  - Swaroop: `backends/rules.py` should implement `Extractor` from `backends/base.py`: `extract(text, ExtractConfig) -> ExtractResult`
    (`output=None` for invalid output, `raw=""` if there is no raw text). The pipeline (next PR) calls only that.
  - Celine: few-shot runs wait for `src/medext/prompts/fewshot_gold.json` (SPEC §13). `python scripts/make_fewshot_skeleton.py`
    writes a pre-filled file under `data/processed/` (gitignored); complete it as its `_comment` says. Ids + gold only, no note text.

## 2026-11-21 — Sebastian — Loader fixes after PR #1 review (D17); loader↔scorer integration test
- **What:** CASI attr loader merges gold medications that share a normalized drug name in one snippet (D17;
  3 test snippets). Loader now uses `eval.normalize.normalize_drug` instead of its own copy. Leak-guard test
  now covers `backends/` (where `rules.py` lives). New integration test: gold fed back as a prediction must
  score 1.0 on every CASI task/split/mode. `docs/CASI_FORMAT.md` updated to the current loader.
  `.gitattributes`: `WORKLOG.md merge=union` so parallel entries don't conflict. 184 tests pass.
- **Files:** `src/medext/data/{casi,dev}.py`, `tests/data/{test_casi,test_dev}.py`, `tests/eval/test_casi_integration.py`,
  `docs/CASI_FORMAT.md`, `SPEC.md` (§3.4, D17), `.gitattributes`, `WORKLOG.md`
- **For others:** Celine — please review D17 and the doc changes. Everyone — prompt/pipeline/backend code must get
  dev data from `medext.data.dev.dev_pool()`; importing `medext.data.casi` there now fails a test. After a
  `merge=union` merge, check that WORKLOG entries are still in order.

## 2026-11-21 — Sebastian — PR-only workflow (D18)
- **What:** From now on every change goes through a pull request reviewed and approved by a teammate;
  no direct pushes to `main`.
- **Files:** `CLAUDE.md` (agent note), `PLAN.md` (working agreements), `SPEC.md` (D18), `WORKLOG.md`
- **For others:** work on `<name>/<topic>` branches; open a PR with what/why/testing/what to check; review each
  other's PRs. Your agents read this rule in CLAUDE.md.

## 2026-11-21 — Swaroop — n2c2 not approved (D16); merged Celine's CASI loader
- **What:** Recorded D16: no fine-tuning, BERT or n2c2 runs. Merged `casi-loader` and `main`; took Sebastian's `schema.py`/`test_schema.py` over Celine's draft on conflict. Removed a duplicate `pandas` line in `environment.yml`.
- **Files:** `SPEC.md` (§8, §11, D16), `CLAUDE.md` §7, `PLAN.md` Week 5, `environment.yml`, `WORKLOG.md`
- **For others:** Celine — I adapted `data/casi.py` to the final schema: gold spans are now `Span` dicts and the medication-name span field is `"drug"` (was `"names"`); `span_offset_mismatches` and `tests/data/test_casi.py` updated. All 158 tests pass with CASI files present. Everyone: `conda env update -f environment.yml --prune`.

## 2026-11-21 — Sebastian — Bootstrap CIs and paired bootstrap (`medext.eval.stats`)
- **What:** `bootstrap_ci(ds, target, metric)` (95% percentile CI for a field or "micro") and
  `paired_bootstrap(a, b, target, metric)` (CI of A − B on the same resampled examples; `significant` if it
  excludes 0). Resamples whole examples with replacement; ≥1000 resamples enforced; default seed 6120,
  returned with every result. Pure Python (no new packages). 158 tests pass.
- **Files:** `src/medext/eval/stats.py`, `tests/eval/test_stats.py`
- **For others:** results tables should report the CI and the seed/n_resamples from the returned object.

## 2026-11-21 — Sebastian — Scorer + normalization (`medext.eval`)
- **What:** `normalize.py` (all relaxed-match rules: routes, frequencies incl. p.r.n., units, number words,
  decimals) and `scorer.py` (matching, alias merging, per-field TP/FP/FN, micro P/R/F1, valid-output rate).
  Includes the hand-worked example from SPEC §10.4. 144 tests pass.
- **Files:** `src/medext/eval/{__init__,normalize,scorer}.py`, `tests/eval/test_{normalize,scorer}.py`, `SPEC.md` (§10.1, §10.2, D15)
- **For others:**
  - Score with `score_dataset(examples, {id: ExtractionOutput | None}, "relaxed" | "exact")`; pass `None` for
    invalid output. One dataset per call (casi_status and casi_attr separately).
  - Pipeline (Akash): save the parsed output **and** a valid flag per example so the scorer can be fed directly.
  - Don't add normalization rules anywhere else; add them to `eval/normalize.py` with a test.
  - Not done yet: hallucination rate, results tables (bootstrap CIs: see entry above).

## 2026-11-21 — Sebastian — Scoring rules decided (D12–D14)
- **What:** No drug synonym list (brand ≠ generic; only gold `names` aliases count). Relaxed mode equates only
  same-meaning variants; p.r.n./as needed is part of frequency and must be predicted when gold has it.
  No partial credit — exact and relaxed only.
- **Files:** `SPEC.md` (§10.1, §10.2, §14), `CLAUDE.md` §8
- **For others:** prompts (Akash) should ask for drug names and frequencies **as written**, including "p.r.n."/"as needed".

## 2026-11-21 — Sebastian — Schema code (`medext.schema`) + package setup
- **What:** Implemented schema v1 (SPEC §3) as Pydantic v2 models: `Medication`, `ExtractionOutput` (system output),
  `GoldMedication`, `GoldAnnotation`, `Span` (gold), `Example` (unified record), plus `extraction_json_schema()`
  for constrained decoding. 35 tests pass.
- **Files:** `pyproject.toml`, `src/medext/__init__.py`, `src/medext/schema.py`, `tests/test_schema.py`, `WORKLOG.md`
- **For others:**
  - One-time, in the `medext` env: `pip install -e . --no-build-isolation`, then `pytest` from the repo root.
  - Import from `medext.schema`; don't redefine fields. Use `extraction_json_schema()` for Ollama/llama.cpp/Claude.
  - System output: **all five keys required**; lists must be lists (`[]`, never `null`); unknown keys and type
    coercion rejected. A `ValidationError` = invalid output (count it; don't repair).
  - `Example` checks gold against `gold_fields`: status set iff `"status"` declared; undeclared attribute fields
    must be empty. Allowed `source`: `casi_status`, `casi_attr`, `mtsamples`, `perturbation`, `n2c2`;
    `split`: `train`, `validation`, `dev`, `test`. Loaders (Celine) should build `Example` objects.

## 2026-11-12 — Sebastian — Repo layout, environment, schema v1, CASI split
- **What:** Agreed schema v1, CASI split (released 5/100, `casi_attr_0004` quarantined), models (CLAUDE.md §6),
  dates (PLAN.md), shared conda env `medext` (Python 3.12; medspaCy 1.3.1 verified), repo layout under `src/medext/`.
  All recorded as decisions D1–D10 in SPEC §14.
- **Files:** `CLAUDE.md`, `SPEC.md`, `PLAN.md`, `environment.yml`, `.gitignore` (`runs/`)
- **For others:** create the env with `conda env create -f environment.yml`; new packages go in that file (pinned `==`).
  Put code in the folder for its job (CLAUDE.md "Repo layout").
