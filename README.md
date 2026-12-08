# Local Medication Extraction with Small Language Models

NLP final project. A fully local pipeline reads a clinical note and outputs a structured medication list
(drug, dose, route, frequency, status). We compare small 4-bit models (1–4B parameters) with a local 8B model, a cloud
upper bound (public data only) and a rule-based baseline.

```json
{"medications": [{"drug": "Depakote ER", "dose": ["250 mg"], "route": ["p.o."], "frequency": ["b.i.d."], "status": "active"}]}
```

- Final results (aggregates only): [docs/results/2026-12-06/tables.md](docs/results/2026-12-06/tables.md); 8B vs 3B paired
  tests: [docs/results/2026-12-06-sebastian-3b-vs-8b/tables.md](docs/results/2026-12-06-sebastian-3b-vs-8b/tables.md)
- Technical spec and settled decisions (D1–D32): [SPEC.md](SPEC.md). Plan and owners: [PLAN.md](PLAN.md).
  Change log: [WORKLOG.md](WORKLOG.md).

The steps below go from a fresh clone to a results table.

---

## 1. Set up the environment

You need [conda](https://docs.conda.io) (Python 3.12 comes from `environment.yml`) and, for the LLM runs,
[Ollama](https://ollama.com).

```bash
git clone <repo url> local-med-extraction && cd local-med-extraction
conda env create -f environment.yml
conda activate medext
pip install -e . --no-build-isolation      # makes `medext` importable (once)
pytest                                     # all tests should pass
```

All packages are listed, pinned, in `environment.yml`. Don't install anything that isn't in that file. After you pull a
change to it, run `conda env update -f environment.yml --prune`.

## 2. Get the data

Data is never committed. The only exception is the two MTSamples files in `data/processed/mtsamples/` (D24).
[data/DATA.md](data/DATA.md) has the full instructions and checksums.

| Dataset | What to do | Used for |
|---|---|---|
| CASI (main test set) | `git clone https://huggingface.co/datasets/mitclinicalml/clinical-ie data/raw/casi` | `casi_status`, `casi_attr` |
| MTSamples (out-of-distribution test) | Nothing: the 96 labeled notes and their silver labels are already in the repo | `mtsamples` |
| openFDA NDC (rule-baseline lexicon only) | Download by hand (see DATA.md), unzip into `data/fda_ndc/`, then run `python scripts/build_rules_lexicon.py` | E3 |

The scorer only sees each test set's released split: 100 test notes per CASI task and 96 MTSamples notes. n2c2 was not
approved (D16), so no restricted data is used anywhere.

## 3. Pull the local models (Ollama)

Start Ollama (`ollama serve`, or the desktop app) on `localhost:11434` and pull the explicit 4-bit tags. The default
tags are not all 4-bit (D25).

```bash
for m in llama3.2:1b llama3.2:3b qwen2.5:1.5b qwen2.5:3b llama3.1:8b; do ollama pull $m-instruct-q4_K_M; done
ollama pull phi3.5:3.8b-mini-instruct-q4_K_M
```

## 4. Check a model end to end (no data needed)

```bash
python scripts/smoke_test.py --model llama3.2:3b-instruct-q4_K_M                 # one made-up note
python scripts/smoke_test.py --model qwen2.5:3b-instruct-q4_K_M --stage two_stage
python scripts/smoke_test.py                                                     # every model in configs/e1_zero_shot.toml
```

The smoke test prints the quantization the server reports (check that it is 4-bit), the raw output, the parsed and
grounded result, the time per note, and a score against the made-up gold.

## 5. Run the experiments

Each experiment is a config in `configs/`. A config's grid is models × prompting × stage × dataset. Each combination is
one run, saved to `runs/<run_id>/`, for example `runs/E1__llama3.2-3b-instruct-q4_K_M__zero_shot__single_stage__casi_attr__test/`.

| Exp. | System | Command |
|---|---|---|
| E1 | 6 local models, zero-shot, single- and two-stage | `python scripts/run_experiment.py configs/e1_zero_shot.toml` |
| E2 | same, few-shot (3 CASI dev examples) | `python scripts/run_experiment.py configs/e2_few_shot.toml` |
| E3 | rule baseline (medSpaCy + regex) | `python scripts/run_rules.py --datasets casi_status casi_attr mtsamples` |
| E5 | cloud upper bound, OpenAI (`gpt-6-luna`, the reported one, D32) | `python scripts/run_experiment.py configs/e5_gpt.toml --models gpt-6-luna` |
| E5 | cloud upper bound, Claude (alternative, not reported) | `python scripts/run_experiment.py configs/e5_claude.toml --models <model id>` |

Useful options for `run_experiment.py`:

```bash
python scripts/run_experiment.py configs/e1_zero_shot.toml --dry-run                   # list the runs, do nothing
python scripts/run_experiment.py configs/e1_zero_shot.toml --only llama3.2-3b two_stage # run ids containing ALL these words
python scripts/run_experiment.py configs/e1_zero_shot.toml --split dev --limit 3       # quick check on 3 dev notes
python scripts/run_experiment.py configs/e1_zero_shot.toml --force                     # start over (old run moves to runs/_discarded/)
```

- **Resumable:** each example is saved as soon as it finishes. Press Ctrl-C and run the same command again to continue
  where it stopped. Finished runs are never repeated.
- A run that fails (model not pulled, server down) doesn't stop the others. The exit code is 1 if any run failed.
- The configs still list `perturbation`; those runs are skipped with a message because the set was cut (D31).
- **Rule baseline:** on the test split, `run_rules.py` refuses to run unless the rule files match the tag
  `rules-v1-frozen` and the working tree is clean (D29). It needs the lexicon from step 2. The lexicon's sha256 is
  recorded in each run as `prompt_hash`; compare it with the value in DATA.md.
- **Cloud runs (E5)** need an API key in the environment, never in a file: `OPENAI_API_KEY` or `ANTHROPIC_API_KEY`.
  A gitignored `.env` loaded with `set -a; source .env; set +a` works. The backend refuses any dataset other than CASI
  or MTSamples. Test on a few notes first, then do the full run. Answers are cached in `runs/_cache/`, so repeating
  the test notes in the full run costs nothing:

  ```bash
  python scripts/smoke_test.py --openai-model gpt-6-luna                                 # one made-up note, one call
  python scripts/run_experiment.py configs/e5_gpt.toml --models gpt-6-luna --limit 3
  python scripts/run_experiment.py configs/e5_gpt.toml --models gpt-6-luna
  ```

  Some cloud models reject `temperature=0`. Each run records the settings actually used (D26, D28).

Each run folder holds `metadata.json` (model, quantization, prompt version and hash, git commit, settings, timings) and
`predictions.jsonl`. `runs/` is gitignored. Share run folders by zipping them to the team drive, never through Git:
`zip -r runs_backup_$(date +%F).zip runs`.

## 6. Score the runs and build the tables

```bash
python scripts/make_tables.py                                         # every complete test run in runs/ -> runs/tables/
python scripts/make_tables.py --experiment E1 E3 --dataset casi_attr  # a subset
python scripts/make_tables.py --compare runs/<run_a> runs/<run_b>     # paired bootstrap of F1(A) - F1(B)
python scripts/make_tables.py --out docs/results/<YYYY-MM-DD>         # final tables to commit (aggregates only)
python scripts/grounding_analysis.py                                  # E7: why values were ungrounded, by category
```

`make_tables.py` writes `tables.md`, `results.csv` and `results.json`. They contain precision, recall and F1 per field
and micro-averaged, with bootstrap 95% CIs, for relaxed and exact match, each with grounding off and on. They also give
the valid-output rate, the hallucination (ungrounded) rate and seconds per note. The headline setting is relaxed match
with grounding off. `--limit` runs and dev runs are listed but not scored. To rebuild the final table, put the 81 final
run folders in one directory and run `make_tables.py --runs-dir <dir> --out <dir>` with the 86 `--compare` pairs listed
in [docs/results/2026-12-06/tables.md](docs/results/2026-12-06/tables.md).

To score from Python:

```python
from pathlib import Path
from medext.data.registry import load_examples
from medext.pipeline.run import load_predictions
from medext.eval.scorer import score_dataset

examples = load_examples("casi_attr", "test")
preds = load_predictions(Path("runs/<run_id>"), grounded=False)
score = score_dataset(examples, preds, mode="relaxed")   # or "exact"
```

---

## How the pipeline works

`chunk → extract → parse/validate → merge → ground → save`, in [src/medext/pipeline/](src/medext/pipeline/):

1. **Chunk:** long notes are split into sentence-aware chunks of up to 3,000 characters, with a 300-character
   overlap. Character offsets are kept.
2. **Extract:** zero- or few-shot. **Single-stage** asks for JSON directly, constrained by the JSON Schema generated
   from [src/medext/schema.py](src/medext/schema.py). **Two-stage** asks for a free-text answer first, then a second
   call turns it into the schema.
3. **Parse/validate:** the output is checked against the Pydantic models. Invalid output counts as an invalid
   prediction and is not retried.
4. **Merge:** medications from all chunks are combined and deduplicated by normalized drug name.
5. **Ground:** values that don't appear in the note are flagged. Results are reported with and without them.

| Folder | What it holds |
|---|---|
| `src/medext/schema.py` | The only schema definition (system output, gold, unified `Example`) |
| `src/medext/data/` | Dataset loaders → `Example`; `registry.load_examples(source, split)` |
| `src/medext/prompts/` | Versioned prompt templates (`v1/`), few-shot gold (CASI dev only) |
| `src/medext/backends/` | Ollama (localhost only), Claude, OpenAI (dataset allowlist + answer cache), rules |
| `src/medext/pipeline/` | The steps above, plus the resumable runner |
| `src/medext/eval/` | Normalization (the only place for it), scorer, bootstrap statistics, tables |
| `configs/`, `scripts/` | One config per experiment; thin command-line entry points |

## Rules for contributors

- Never commit data, run folders or per-example predictions. Never send restricted data anywhere.
- The extraction pipeline makes no network calls except to the local Ollama server. Cloud backends refuse anything
  other than CASI or MTSamples.
- Prompts, few-shot examples and rules are developed on the dev split only, never on test.
- Work on a branch `<name>/<topic>` and open a PR; a teammate approves it before it is merged (D18). Add a
  `WORKLOG.md` entry in the same commit.
