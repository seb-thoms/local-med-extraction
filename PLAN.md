# PLAN.md — Team Plan

Final submission: **Tue Dec 8, 2026**. Technical details are in `SPEC.md`; rules are in `CLAUDE.md`.

## Roles

| Member | Area | Owns |
|---|---|---|
| **Celine** | Data and annotation | CASI format doc, splits, loaders, schema mapping, MTSamples labels, perturbation set, annotator agreement |
| **Swaroop** | Baselines and fine-tuning | Rule-based baseline, Llama 3.1 8B reference, cluster setup, QLoRA fine-tuning and export |
| **Akash** | Pipeline and inference | Local model setup, prompts, zero/few-shot, single/two-stage, chunking, grounding, Claude API runner |
| **Sebastian** | Evaluation and analysis | Scorer and tests, metrics, statistics, profiling, results tables, figures |

**Everyone:** schema review, error analysis (~50 errors each), report writing.

**Models** (fixed, see `CLAUDE.md` §6): Llama 3.2 1B/3B, Qwen2.5 1.5B/3B, Phi-3.5-mini (4-bit, local);
Llama 3.1 8B local reference (optional Llama 2 7B). **Schema:** v1 agreed Nov 12 (`SPEC.md` §3).

## Key dates

| Date | Milestone |
|---|---|
| **Sun Nov 8** | Models running locally; CASI format documented; schema agreed (done Nov 12); split fixed (released 5/100, done Nov 12) |
| **Sun Nov 15** | First results table (small models + 8B zero/few-shot + rule baseline on CASI test) |
| **Fri Nov 20** | ⛳ n2c2 decision gate: fine-tune or drop |
| **Sun Nov 29** | Feature freeze — all experiments done |
| **Fri Dec 4** | Full report draft |
| **Tue Dec 8** | Submit |

---

## Week 2 · Nov 4–8 — Setup and foundations

| Member | Tasks |
|---|---|
| Celine | Inspect CASI medication files and write the format doc; propose schema from it; implement the released dev/test split and the `casi_attr_0004` quarantine in the loader (`SPEC.md` §2.4); confirm all four members have applied for n2c2 |
| Swaroop | Confirm cluster access works; check GPU memory available for QLoRA on a 3B model; set up Llama 3.1 8B (4-bit) locally; start rule-based baseline on CASI dev |
| Akash | Set up the five small models (4-bit) in Ollama/llama.cpp on a laptop; get one CASI snippet → JSON end to end |
| Sebastian | Write the scorer with exact and relaxed matching plus unit tests (including one hand-worked example); set up run metadata logging |
| **All** | **Review CASI format doc and agree on schema (done Nov 12)** |

**Done when:** schema agreed, models running locally, split committed, scorer tests pass, one snippet runs end to end.

## Week 3 · Nov 9–15 — Core prompting experiments

| Member | Tasks |
|---|---|
| Celine | Write annotation guidelines; start labeling MTSamples (~50 notes); write the CASI loader in the unified format |
| Swaroop | Finish and freeze the rule baseline; score it on CASI test; run Llama 3.1 8B in all four settings on CASI test |
| Akash | Run zero-shot and few-shot, each single-stage and two-stage, for all five small models on CASI test; build the Claude API runner with the dataset allowlist |
| Sebastian | Score all runs; add bootstrap CIs; build the main results table |

**Done when:** first results table exists (5 small models + 8B, 4 settings each, + rule baseline), with CIs.

## Week 4 · Nov 16–22 — References, extra test sets, gate

| Member | Tasks |
|---|---|
| Celine | Finish MTSamples labels; double-label ~20% with Sebastian; compute Cohen's kappa; build the perturbation set (~100 items); if n2c2 arrives, write its loader and schema mapping |
| Swaroop | Run Llama 3.1 8B on MTSamples and perturbation set; prepare QLoRA training scripts and dry-run them on a few hand-made examples |
| Akash | Run Claude API on public sets; build the grounding check and chunk merging; run the small models on MTSamples and perturbation set |
| Sebastian | Hallucination and valid-output metrics; double-label MTSamples subset with Celine; extend results table to all test sets |
| **All** | **Fri Nov 20: n2c2 decision gate** |

**Done when:** all non-fine-tuning systems scored on CASI test, MTSamples, and perturbation set; gate decided.

> **Perturbation set cut (SPEC D31, Dec 6):** never built; the perturbation tasks above did not happen.

## Week 5 · Nov 23–29 — Fine-tuning and full evaluation (Thanksgiving week)

**If n2c2 is approved:**

| Member | Tasks |
|---|---|
| Celine | Convert n2c2 train into instruction pairs; support schema mapping checks |
| Swaroop | QLoRA learning curve (50 / 100 / 200 / 303 notes) on the cluster; merge → GGUF → 4-bit; hand off to Akash |
| Akash | Run fine-tuned model locally on all test sets; run all systems on n2c2 test (local and cluster only) |
| Sebastian | Score fine-tuned runs; CPU speed and memory profiling; paired comparisons |

**If n2c2 is not approved (this is what happened, SPEC D16):** Swaroop takes over the perturbation study analysis (later cut, D31); Celine and Akash run grounding on/off ablations; Sebastian does profiling. Fine-tuning becomes future work.

**Done when:** feature freeze Sun Nov 29 — all numbers final.

## Week 6 · Nov 30 – Dec 6 — Analysis and writing

| Member | Tasks | Report sections |
|---|---|---|
| Celine | ~50 errors categorized | Data, annotation, agreement |
| Swaroop | ~50 errors categorized | Baselines, fine-tuning |
| Akash | ~50 errors categorized | System description, experimental setup |
| Sebastian | ~50 errors categorized; final figures and tables | Results, discussion |
| **All** | Introduction and related work drafted jointly | |

**Done when:** full draft by **Fri Dec 4**; sections swapped and edited over the weekend.

## Dec 7–8 — Submission

Final proofread, check figures and references, clean up the repo, **submit Tue Dec 8**.

---

## Dependencies

- Schema → scorer, prompts, rule baseline, loaders (everyone waits on this; settle it first)
- CASI split → any experiment
- Best 3B model (from prompting runs on CASI test) → fine-tuning base
- Cluster access → fine-tuning
- n2c2 access → fine-tuning, n2c2 test results

## Working agreements

- **Weekly sync:** 30 minutes, same time each week; post blockers in the group chat as they come up
- **Git:** one branch per person/feature (`<name>/<topic>`); pull request into `main`; one teammate reviews and
  approves before merging; **no direct pushes to `main`** (D18, from Nov 21); pull `main` at the start of each session
- **Results:** every run logged with its metadata; only Sebastian's aggregate table is the source of truth
- **Data:** nothing in Git; n2c2 stays outside the repo and never goes into Claude Code or any cloud tool
- **Decisions:** settled ones are logged in `SPEC.md` §14; open ones are in `SPEC.md` §13 (currently: Claude model,
  full gold for few-shot examples). Record every new decision in §14 and update the affected md files.
