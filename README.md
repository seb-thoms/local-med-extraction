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

Results go to `runs/<run_id>/` (`metadata.json`, `predictions.jsonl`; gitignored). Interrupt and re-run any time: finished
examples are kept. Score a run with `medext.pipeline.run.load_predictions(run_dir, grounded=False)` and
`medext.eval.scorer.score_dataset`. Details: `SPEC.md`, `PLAN.md`, `WORKLOG.md`.
