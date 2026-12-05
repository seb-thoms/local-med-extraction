# Local Medication Extraction with Small Language Models
 
This is our NLP final project (work in progress): a fully local pipeline that extracts medications and their dose, route, and frequency from clinical notes using small (1–4B parameter) language models on CPU-only hardware, compared against a larger local model, a cloud upper bound on public data, and a rule-based baseline, with optional QLoRA fine-tuning

## Running it

```bash
conda env create -f environment.yml && conda activate medext && pip install -e . --no-build-isolation
for m in llama3.2:1b llama3.2:3b qwen2.5:1.5b qwen2.5:3b llama3.1:8b; do ollama pull $m-instruct-q4_K_M; done   # 4-bit tags (D25)
ollama pull phi3.5:3.8b-mini-instruct-q4_K_M   # Ollama serving on localhost

python scripts/smoke_test.py --model llama3.2:3b          # one made-up note end to end, no data needed
python scripts/run_experiment.py configs/e1_zero_shot.toml --dry-run
python scripts/run_experiment.py configs/e1_zero_shot.toml --only llama3.2-3b-instruct
```

Claude API (E5, public data only; needs `ANTHROPIC_API_KEY` in your environment, never in a file; see `configs/e5_claude.toml` and SPEC D26):

```bash
python scripts/smoke_test.py --claude-model claude-opus-4-6          # one made-up note, one call
python scripts/run_experiment.py configs/e5_claude.toml --models claude-opus-4-6 --limit 3
```

Results go to `runs/<run_id>/` (`metadata.json`, `predictions.jsonl`; gitignored). Interrupt and re-run any time: finished
examples are kept. Score a run with `medext.pipeline.run.load_predictions(run_dir, grounded=False)` and
`medext.eval.scorer.score_dataset`. Details: `SPEC.md`, `PLAN.md`, `WORKLOG.md`.

OpenAI API instead of (or next to) Claude (needs an OpenAI API balance and `OPENAI_API_KEY`; see `configs/e5_gpt.toml`, SPEC D28):

```bash
python scripts/smoke_test.py --openai-model <model id>                                  # one made-up note, one call
python scripts/run_experiment.py configs/e5_gpt.toml --models <model id> --limit 3
```

### Protecting paid (cloud) results

- Every example is saved the moment it finishes, and a finished run is never repeated. Re-running the same command resumes.
- Answers from a cloud model are also saved in `runs/_cache/`, keyed by exactly what was asked. Asking the same thing again
  (a 3-note test followed by the full run, `--force`, a damaged run folder) is answered from disk and costs nothing; such
  notes show `cached` in their `warnings`. A different model, prompt, schema or seed is a new question.
- `--force` never deletes: the old run moves to `runs/_discarded/`.
- Back up before anything risky, and put it on the shared drive: `zip -r runs_backup_$(date +%F).zip runs` (includes the cache).
