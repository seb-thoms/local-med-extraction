# WORKLOG.md — What changed, where, and what others need to know

Short running log for teammates **and their AI agents**. Newest entry first.

- **Before starting work:** pull `main`, read **Project status** below and any entries above it.
- **When you finish a piece of work:** add an entry at the top (above Project status), **in the same commit** as the
  change. Keep it short (3–6 lines). Link files, don't paste code. Never include data or n2c2 content.
- Entries up to Dec 5 were consolidated into the status summary and the one-line history at the end (full text: git
  history of this file, before the consolidation commit).

Template:

```
## YYYY-MM-DD — <name> — <one-line title>
- **What:** what was built or decided
- **Files:** paths added or changed
- **For others:** anything teammates must do or know (commands to run, new imports, decisions, breaking changes)
```

---

<!-- New entries go here, newest first. -->

## 2026-12-08 — Swaroop — Course-required header in every code file (D33)
- **What:** every `.py` file, the 4 configs, `environment.yml` and `pyproject.toml` now start with a header block: project,
  group members, what the file does, its output, its pipeline stage. Prompt templates are excluded (their text is hashed into
  `prompt_hash`). The rule freeze check now ignores exactly that header block; the code must still match `rules-v1-frozen`.
  617 tests pass (3 new freeze-check tests).
- **Files:** all code files (header only), `scripts/run_rules.py` (`strip_header`), `tests/scripts/test_run_rules.py`,
  `SPEC.md` (§7, D33), `CLAUDE.md`, `WORKLOG.md`
- **For others:** new code files need the header too (copy it from any `.py` file).
## 2026-12-08 — Swaroop — README: how to run the pipeline, start to finish
- **What:** `README.md` rewritten as a run guide: env setup, data, Ollama Q4_K_M pulls, smoke test, E1/E2/E3/E5 commands and
  runner options, cloud key/allowlist/cache rules, scoring with `make_tables.py` / `grounding_analysis.py`, pipeline and folder
  overview. Reflects D31 (perturbation cut) and D32 (GPT-6 Luna). Docs only, no code changes.
- **Files:** `README.md`, `WORKLOG.md`
- **For others:** `backends/rules.py` imports `loguru`, which isn't pinned in `environment.yml` (comes in via medspacy); worth
  pinning.

## 2026-12-06 — Sebastian — Paired test: Llama 3.1 8B vs Llama 3.2 3B (supplement to the final table)
- **What:** 12 paired comparisons (8B − 3B; zero/few-shot × single/two-stage × CASI attr, CASI status, MTSamples), same
  scorer, seed 6120, 1000 resamples. 8B significantly better in 9/12 (micro). Best setting (few-shot, single-stage): CASI
  attr +0.030 [−0.002, +0.065] n.s., CASI status +0.036 sig, MTSamples +0.085 sig (mostly dose +0.20, drug +0.07). The
  per-run rows match `docs/results/2026-12-06/`. Aggregates only.
- **Files:** `docs/results/2026-12-06-sebastian-3b-vs-8b/{tables.md,results.csv,results.json}` (new), `WORKLOG.md`
- **For others:** the report cites `docs/results/2026-12-06/` for all scores and this folder only for the 3B-vs-8B
  comparisons. Existing folders and runs are unchanged.

## 2026-12-06 — Sebastian — Cleanup: perturbation set cut (D31), GPT-6 Luna is the cloud model (D32)
- **What:** D31: the perturbation set is cut (never built; a limitation in the report). D32: GPT-6 Luna is the reported
  cloud upper bound (zero/few-shot, single-stage, API-default temperature). SPEC §13 now has nothing open. Project status
  below updated (E3, E7 and the combined table are done).
- **Files:** `SPEC.md` (§1, §2.1, §3.3–3.4, §7, §11, §13, D31, D32), `CLAUDE.md`, `PLAN.md`, `WORKLOG.md`
- **For others:** no code or config changes. Configs still list `perturbation`; the runner skips it. Report limitations:
  no perturbation/memorization check (D31), GPT at API-default temperature (D32), MTSamples silver labels (D23).

## 2026-12-06 — Swaroop — Combined final results table (`docs/results/2026-12-06/`, the one the report cites)
- **What:** E1 + E2 + E3 + E5, 81 final runs (default-tag Llama 3.2 3B runs, `__limit3` and dev runs excluded), 86 paired
  comparisons: Sebastian's 45 (reproduced exactly), rules vs each small model on MTSamples (5), single- vs two-stage for every
  local model x prompting x dataset (36). Scores identical to the two per-person snapshots. New: single-stage significantly
  better than two-stage in 21/36, never worse; rules significantly better than Llama 1B, Qwen 1.5B, Phi-3.5 on MTSamples,
  n.s. vs Qwen 3B, worse than Llama 3B. Aggregates only.
- **Files:** `docs/results/2026-12-06/{tables.md,results.csv,results.json}`, `WORKLOG.md`
- **For others:** cite this folder in the report; the per-person folders are working snapshots. Rebuild: put the 81 run folders
  in one runs dir and run `make_tables.py --runs-dir <dir> --out docs/results/2026-12-06` with the 86 `--compare` pairs listed in
  `tables.md`.

## 2026-12-06 — Swaroop — E7 grounding breakdown on all final runs (Celine's `eval/grounding_analysis.py`)
- **What:** Celine's two `grounding-analysis` commits cherry-picked onto `main` (her code, unchanged; 10 tests pass) and run on
  the 81 final runs (E1/E2 Q4_K_M, E3, E5; default-tag Llama 3B, `__limit3` and dev runs excluded). Ungrounded rates match
  `make_tables.py`. Ungrounded values by category (single- / two-stage): unstated route/frequency 51% / 49%, schema-example
  copies 19% / 4% (mostly "iv", "p.o.", "b.i.d."), unsupported dose/drug 11% / 13%, placeholders ("not stated") 6% / 21%,
  wrong field 6% / 5%, correct rewordings 5% / 6%, near misses 2% / 2%. Aggregates only.
- **Files:** `src/medext/eval/grounding_analysis.py`, `scripts/grounding_analysis.py`, `tests/eval/test_grounding_analysis.py`
  (Celine), `docs/results/2026-12-06-swaroop/grounding_breakdown.md` (aggregates), `WORKLOG.md`
- **For others:** supersedes branch `grounding-analysis` (don't merge that one). Per-value output goes to
  `data/processed/grounding/ungrounded_values.csv` (gitignored). Run with explicit run dirs to skip superseded runs.

## 2026-12-06 — Swaroop — E3 (rule baseline) run on all three test sets
- **What:** E3 re-run on `main` (`b1eb40a`, clean) with the D30 lexicon (`5af42190…`): CASI status, CASI attr, MTSamples;
  296/296 valid, ~0.02 s/note. Micro F1 (relaxed, grounding off): CASI attr 0.593 [0.530, 0.654], CASI status 0.645
  [0.606, 0.683], MTSamples 0.623 [0.573, 0.661]. Rules trail every LLM on CASI but beat the 1–1.5B models, Phi-3.5 and
  Qwen 3B on MTSamples (point estimates; not yet paired-tested). Aggregates only.
- **Files:** `docs/results/2026-12-06-swaroop/{tables.md,results.csv,results.json}` (E3 only), `WORKLOG.md`
- **For others:** run folders zipped as `runs_swaroop_E3_2026-12-06.zip` for the shared drive (Sebastian: unzip into `runs/`
  for the combined table). The Nov 22 E3 runs are superseded; don't use them.

## 2026-12-06 — Swaroop — Rule lexicon re-frozen on Dec 4 NDC data; all E3 runs to be redone (D30)
- **What:** frozen lexicon is now `lex-v1` built from openFDA NDC 2026-12-04: 6,544 FDA + 12 dev names, sha256
  `5af42190…` (was NDC 2026-11-20, `00185fed…`; that file and lexicon weren't available for the final runs). Rules and tag `rules-v1-frozen` unchanged.
- **Files:** `SPEC.md` (§7, D30), `data/DATA.md`, `WORKLOG.md`
- **For others:** the Nov 22 CASI E3 runs are superseded; don't put them in tables. Swaroop re-runs E3 on
  `casi_status casi_attr mtsamples` after this PR is merged. Rebuilding the lexicon needs the Dec 4 NDC file; Swaroop puts it on the shared drive.

## 2026-12-06 — Swaroop — E3 freeze check unblocks MTSamples (D29)
- **What:** `run_rules.py` on test now needs `backends/rules.py`, `backends/lexicon.py`, `eval/normalize.py` byte-identical
  to tag `rules-v1-frozen` + a clean tree (was: HEAD = the tag, which predates the MTSamples loader). The tag is unchanged.
  The lexicon file is not checked by the runner (no hash comparison, no warning).
- **Files:** `scripts/run_rules.py`, `tests/scripts/test_run_rules.py` (new), `SPEC.md` (§7, D29), `WORKLOG.md`
- **For others:** E3 MTSamples can now run: `python scripts/run_rules.py --datasets mtsamples`. Before combining E3 tables,
  check `prompt_hash` in the E3 run metadata matches across CASI and MTSamples (same lexicon).

## 2026-12-05 — Sebastian — E5 GPT-6 Luna results added to the results tables
- **What:** `docs/results/2026-12-05-sebastian/` now covers E1 + E2 + E5 (78 runs, 45 paired comparisons: few- vs zero-shot
  per local model; GPT few-shot vs Llama 8B, Llama 3B and GPT zero-shot). GPT-6 Luna: 0 invalid, API-default temperature (D28).
  Aggregates only. Run folders + `_cache` zipped as `runs_sebastian_E1-E2-E5_2026-12-05.zip` for the shared drive.
- **Files:** `docs/results/2026-12-05-sebastian/{tables.md,results.csv,results.json}`, `WORKLOG.md`
- **For others:** still a working snapshot; the final table adds E3 (rules) when Swaroop's runs are on the drive.

---

## Project status (consolidated Dec 5, 2026; updated Dec 6)

Submission Tue Dec 8. Feature freeze was Nov 29; remaining work is runs, tables and the report.

### What exists (all merged on `main`)

| Area | What | Where | Decisions |
|---|---|---|---|
| Schema | Pydantic v2 models; JSON Schema for constrained decoding generated from them | `src/medext/schema.py` | SPEC §3 |
| Data | CASI loader (released split, `casi_attr_0004` quarantined, same-name merge); dev pool; MTSamples loader (96 notes, Gemini **silver** labels, test only); one dataset map | `data/{casi,dev,mtsamples,registry}.py` | D2, D17, D23, D24 |
| Prompts | v1 templates (untuned); few-shot = 3 hand-completed CASI dev examples | `prompts/v1/`, `prompts/fewshot_gold.json` | SPEC §5 |
| Backends | Ollama (localhost only); Claude and OpenAI (dataset allowlist checked first; answers cached in `runs/_cache/`); rule baseline (medSpaCy + regex, frozen at tag `rules-v1-frozen`) | `backends/{local,cloud,openai_api,cache,rules,lexicon}.py` | D20, D21, D26–D28 |
| Pipeline | chunk → extract (zero/few-shot × single/two-stage) → parse → merge → ground → save; resumable; `--force` moves old runs to `runs/_discarded/` | `pipeline/`, `scripts/run_experiment.py`, `scripts/run_rules.py` | D20, D27 |
| Evaluation | normalization, scorer, bootstrap CIs + paired bootstrap, results tables | `eval/`, `scripts/make_tables.py` | D12–D15, D22 |
| Configs | E1 zero-shot, E2 few-shot (6 models, explicit **Q4_K_M** tags), E5 Claude / GPT | `configs/` | D25 |

### Runs and results

| Exp. | System | Status | Where |
|---|---|---|---|
| E1 | 6 local models, zero-shot × single/two-stage, Q4_K_M | **done** (36 runs: CASI status, CASI attr, MTSamples) | `docs/results/2026-12-05-sebastian/` |
| E2 | same, few-shot | **done** (36 runs) | same |
| E5 | GPT-6 Luna (`gpt-6-luna`), zero/few-shot, single-stage | **done** (6 runs, 0 invalid) | `docs/results/2026-12-05-sebastian/` |
| E3 | rule baseline (D30 lexicon) | **done** (3 runs: CASI status, CASI attr, MTSamples; 0 invalid) | `docs/results/2026-12-06-swaroop/`; runs: `runs_swaroop_E3_2026-12-06.zip` (shared drive) |
| E7 | grounding on/off | **done**: computed for every run by `make_tables.py`; pattern breakdown on all 81 final runs | `docs/results/2026-12-06-swaroop/grounding_breakdown.md` |
| **All** | **combined final table** (E1 + E2 + E3 + E5, 81 runs, 86 paired comparisons) | **done**: the report cites this | `docs/results/2026-12-06/` |
| E8 | CPU-only profiling | **not done** (all timings so far are Mac GPU) | — |
| E4 | Llama 2 7B (optional) | not planned | — |
| E6 | fine-tuning, n2c2 | cancelled (n2c2 not approved, D16) | — |
| — | perturbation set | cut (D31) | — |

Headline (micro F1, relaxed, grounding off): GPT-6 Luna few-shot 0.907 / 0.933 / 0.869 (CASI attr / CASI status /
MTSamples) > Llama 3.1 8B few-shot single 0.866 / 0.854 / 0.771 > Llama 3.2 3B 0.836 / 0.818 / 0.686 > Qwen2.5 3B > Phi-3.5
> 1–1.5B models; rules 0.593 / 0.645 / 0.623. Few-shot beats zero-shot in 24/36 paired comparisons (worse in 2);
single-stage beats two-stage in 21/36 (never worse); on MTSamples, rules beat Llama 1B, Qwen 1.5B and Phi-3.5.

### Open (owner)

- **E8 CPU-only profiling (Sebastian).**
- **Stale branches:** `llama-1b-runs` (superseded by the Q4_K_M re-runs; raw predictions in `docs/results`, don't merge),
  `grounding-analysis` (superseded by Swaroop's cherry-pick), `swaroop/e3-results`, `celine/maccrobat-v2` (not in the plan).

### Standing instructions (still apply)

- **Running:** `python scripts/run_experiment.py configs/<eN>.toml [--only <text>] [--models <id>]`; resumable. Run ids
  contain the full model tag (`--only llama3.2-1b-instruct`). Pull models with the Q4_K_M tags in `README.md`.
- **Cloud:** API keys only from the environment (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`); a gitignored `.env` loaded with
  `set -a; source .env; set +a` is fine. Public datasets only (enforced). Smoke test → `--limit 3` → full run (cache makes
  the repeat free). Cloud models ignore `temperature=0` where the API rejects it (D26, D28): recorded per run, state it in the report.
- **Sharing results:** commit `make_tables.py --experiment <E..> --out docs/results/<date>-<name>` (aggregates only, D22)
  in a PR; zip `runs/` (incl. `_cache`) to the shared drive. Never commit run folders.
- **Scoring:** `load_predictions(run_dir, grounded=False|True)` + `score_dataset`; only full test runs are scored.
  Speeds are comparable only on the same machine; cloud s/note is network time.
- **Never mix** runs made at a different quantization or with the old default tags (D25).
- **Code rules:** schema only in `medext.schema`; normalization only in `eval/normalize.py`; `prompts/`, `pipeline/`,
  `backends/` must not import `medext.data.casi` or `medext.data.registry` (leak-guard test). New packages go in
  `environment.yml` pinned with `==`.
- **Workflow (D18):** branch `<name>/<topic>` → PR → teammate approval. `WORKLOG.md` uses `merge=union`: after a
  merge, check that entries are still in order.
- **Reporting:** MTSamples separately from CASI, as silver labels (D23). Known ungrounded gold values:
  `casi_status_0019` "ARB" vs note "ARBs"; `mtsamples_1981` "1% 20 mL".

---

## History (one line per entry, newest first)

- **Dec 5 — Sebastian:** E1 + E2 at Q4_K_M, 72 runs, tables + paired comparisons in `docs/results/2026-12-05-sebastian/`.
- **Dec 5 — Akash:** OpenAI backend (`backends/openai_api.py`, `configs/e5_gpt.toml`; D28).
- **Dec 5 — Akash:** credit guard: cloud answers cached in `runs/_cache/`, `--force` never deletes (D27).
- **Dec 5 — Akash:** Claude backend rebuilt for current models (structured output via `output_config.format`; D26).
- **Dec 4 — Sebastian:** explicit Q4_K_M Ollama tags in E1/E2 configs (D25).
- **Dec 3 — Sebastian:** results-sharing workflow in `docs/results/README.md`.
- **Dec 2 — Celine:** few-shot gold, 3 CASI dev examples (`prompts/fewshot_gold.json`).
- **Nov 25 — Sebastian:** MTSamples loader (`data/mtsamples.py`) registered in `registry.py`.
- **Nov 25 — Sebastian:** MTSamples: 96 notes with Gemini silver labels, two CSVs committed (D23, D24).
- **Nov 24 — Sebastian:** MTSamples note selection by fixed rules + seed (D23).
- **Nov 23 — Sebastian:** results tables (`eval/results.py`, `eval/tables.py`, `scripts/make_tables.py`; D22).
- **Nov 22 — Swaroop:** rule baseline frozen (`rules-v1`, `lex-v1`, tag `rules-v1-frozen`); E3 run on CASI test.
- **Nov 22 — Swaroop:** rule baseline v1 + FDA-based lexicon (`backends/rules.py`, `backends/lexicon.py`; D21).
- **Nov 22 — Akash:** pipeline, runner, configs E1/E2/E5 (D20).
- **Nov 22 — Akash:** Ollama and Claude backends, versioned prompts v1.
- **Nov 21 — Sebastian:** CASI loader fixes (same-name merge, D17); loader↔scorer integration test.
- **Nov 21 — Sebastian:** PR-only workflow (D18).
- **Nov 21 — Swaroop:** n2c2 not approved (D16); CASI loader merged.
- **Nov 21 — Sebastian:** bootstrap CIs and paired bootstrap (`eval/stats.py`).
- **Nov 21 — Sebastian:** scorer + normalization (`eval/normalize.py`, `eval/scorer.py`; D15).
- **Nov 21 — Sebastian:** scoring rules: no drug synonyms, relaxed = same meaning, no partial credit (D12–D14).
- **Nov 21 — Sebastian:** schema code (`medext.schema`) + package setup.
- **Nov 12 — Sebastian:** repo layout, environment, schema v1, CASI split (D1–D10).
