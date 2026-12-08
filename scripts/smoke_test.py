# ==================================================================================================
# Project: Small Local LMs for Clinical Medication Extraction (NLP final project)
# Group:   Celine Isaacs, Swaroop Nayak, Akash Deep Singh, Sebastian Thomas
#
# What it does: Checks one model end to end on a made-up note: model call, JSON parsing, merging,
#               grounding and scoring.
# Output: A report printed to the screen; exit code 1 if the output was invalid.
# Pipeline stage: Setup check before running experiments.
# ==================================================================================================
"""Check that a model works end to end: synthetic note -> backend -> JSON -> merge -> grounding -> scorer.

    python scripts/smoke_test.py --model llama3.2:3b
    python scripts/smoke_test.py --model llama3.2:3b --model qwen2.5:3b --stage two_stage
    python scripts/smoke_test.py                      # every model in configs/e1_zero_shot.toml
    ANTHROPIC_API_KEY=... python scripts/smoke_test.py --claude-model claude-opus-5-5   # the Claude API (one call)
    OPENAI_API_KEY=...    python scripts/smoke_test.py --openai-model <model id>       # the OpenAI API (one call)

Uses a made-up note (no dataset needed, nothing restricted leaves the machine). Prints what the backend reports about
the model (Ollama: check the quantization is 4-bit; Claude: the temperature/thinking settings actually used), the raw
output, the parsed and grounded result, the time, and a relaxed-mode score against the made-up gold.
Exit code 1 if any model's output was invalid.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from medext.backends.base import BackendError, ExtractConfig
from medext.backends.cloud import EFFORT_LEVELS, ClaudeBackend
from medext.backends.openai_api import OpenAIBackend
from medext.backends.local import DEFAULT_HOST, OllamaBackend
from medext.eval.scorer import score_dataset
from medext.pipeline.config import load_config
from medext.pipeline.extract import PromptedExtractor
from medext.pipeline.run import RunSettings, run_example
from medext.prompts import load_prompt_set
from medext.schema import Example, ExtractionOutput

NOTE = (
    "Pt was started on Lisinopril 10 mg po daily. Metoprolol 25 mg p.o. b.i.d. was continued. "
    "Aspirin was held on admission. Allergic to penicillin."
)
_MEDS = [
    ("Lisinopril", ["10 mg"], ["po"], ["daily"], "active"),
    ("Metoprolol", ["25 mg"], ["p.o."], ["b.i.d."], "active"),
    ("Aspirin", [], [], [], "discontinued"),
    ("penicillin", [], [], [], "neither"),
]
EXAMPLE = Example.model_validate({
    "id": "smoke_0000", "source": "perturbation", "split": "test", "text": NOTE,
    "gold_fields": ["drug", "dose", "route", "frequency", "status"],
    "gold": {"medications": [
        {"names": [d], "dose": dose, "route": route, "frequency": freq, "status": status}
        for d, dose, route, freq, status in _MEDS]},
})
E1_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "e1_zero_shot.toml"


def _backends(args) -> list[tuple[str, object, int]]:
    """(label, backend, max_tokens) for every model asked for."""
    ollama = args.model or ([] if (args.claude_model or args.openai_model) else load_config(E1_CONFIG).grid.models)
    found: list[tuple[str, object, int]] = [
        (m, OllamaBackend(m, host=args.host), ExtractConfig().max_tokens) for m in ollama
    ]
    for m in args.claude_model or []:
        backend = ClaudeBackend(
            m, temperature=args.claude_temperature, thinking=args.claude_thinking, effort=args.claude_effort
        )
        found.append((m, backend, 4096))  # thinking tokens count toward max_tokens: leave room
    for m in args.openai_model or []:
        backend = OpenAIBackend(m, temperature=args.openai_temperature, reasoning_effort=args.openai_reasoning_effort)
        found.append((m, backend, 4096))  # reasoning tokens count toward the limit too
    return found


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", action="append", help="Ollama model tag (repeatable)")
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--stage", choices=["single_stage", "two_stage"], default="single_stage")
    parser.add_argument("--claude-model", action="append", help="Claude model id (repeatable); needs ANTHROPIC_API_KEY")
    parser.add_argument("--claude-temperature", choices=["zero", "omit"], help="default: automatic per model (D26)")
    parser.add_argument("--claude-thinking", choices=["default", "disabled"], default="default")
    parser.add_argument("--claude-effort", choices=list(EFFORT_LEVELS))
    parser.add_argument("--openai-model", action="append", help="OpenAI model id (repeatable); needs OPENAI_API_KEY")
    parser.add_argument("--openai-temperature", choices=["zero", "omit"], help="default: automatic per model (D28)")
    parser.add_argument("--openai-reasoning-effort", help="default: the model's own default")
    args = parser.parse_args(argv)

    print(f"note: {NOTE}\n")
    invalid = 0
    for label, backend, max_tokens in _backends(args):
        print(f"=== {label} ({args.stage}) ===")
        try:
            extractor = PromptedExtractor(backend, load_prompt_set(), prompting="zero_shot", stage=args.stage)
            info = backend.describe()  # Ollama: asks the server (fails here if the model is not pulled)
            if info["system"] == "ollama":
                print(f"server: quantization={info['quantization']} size={info['parameter_size']} family={info['family']}")
            elif info["system"] == "claude":
                print(f"claude: temperature={info['temperature']} thinking={info['thinking']} effort={info['effort']}")
            else:
                print(f"openai: temperature={info['temperature']} reasoning_effort={info['reasoning_effort']} seed={info['seed']}")
            settings = RunSettings(run_id="smoke", experiment="smoke", config=ExtractConfig(seed=42, max_tokens=max_tokens))
            record = run_example(EXAMPLE, extractor, settings)
        except BackendError as e:
            print(f"FAILED: {e}\n")
            invalid += 1
            continue
        chunk = record.chunks[0]
        if chunk["stage1"] is not None:
            print(f"stage 1 (free text):\n{chunk['stage1']}")
        print(f"raw output: {chunk['raw']}")
        print(f"valid: {record.valid}  time: {record.latency_s:.1f}s  tokens: {record.prompt_tokens} in / {record.completion_tokens} out  warnings: {record.warnings or 'none'}")
        if not record.valid:
            print(f"error: {chunk['error']}\n")
            invalid += 1
            continue
        print("parsed:", json.dumps(record.parsed))
        if record.ungrounded:
            print("ungrounded (removed from the grounded output):", record.ungrounded)
        prediction = {EXAMPLE.id: ExtractionOutput.model_validate(record.parsed)}
        score = score_dataset([EXAMPLE], prediction, "relaxed")
        print(f"relaxed F1 vs the made-up gold: micro {score.micro.f1:.2f}  " + "  ".join(
            f"{f} {c.f1:.2f}" for f, c in score.per_field.items()) + "\n")
    return 1 if invalid else 0


if __name__ == "__main__":
    sys.exit(main())
