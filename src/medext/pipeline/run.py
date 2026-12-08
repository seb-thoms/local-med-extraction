# ==================================================================================================
# Project: Small Local LMs for Clinical Medication Extraction (NLP final project)
# Group:   Celine Isaacs, Swaroop Nayak, Akash Deep Singh, Sebastian Thomas
#
# What it does: Runs one system on one dataset, resumably, and loads saved predictions back for
#               scoring.
# Output: runs/<run_id>/metadata.json and predictions.jsonl.
# Pipeline stage: 6. Save (and the loop over steps 2-5).
# ==================================================================================================
"""Run one system on one dataset and save it (SPEC.md §6, §9).

Layout: `runs/<run_id>/metadata.json` + `runs/<run_id>/predictions.jsonl` (gitignored, never committed).

- Records are appended one example at a time and flushed, so a crash or Ctrl-C loses at most the example in flight.
  Running the same run again RESUMES: examples already in the file are skipped. The metadata carries a fingerprint
  of everything that affects the output (model, prompts, settings, example ids); resuming with a different
  fingerprint is refused, so a run never mixes results of two setups. `force=True` starts over (the old results are moved to `runs/_discarded/`, never deleted).
- An example is valid only if every one of its chunks is valid. Chunks of an invalid example are still recorded
  (raw output, error) for error analysis, but `parsed`/`grounded` are None and the scorer counts an empty prediction.
- Nothing here prints note text; progress lines hold ids and counts only.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from medext.backends.base import ExtractConfig, Extractor
from medext.pipeline.chunk import chunk_note
from medext.pipeline.ground import ground_output
from medext.pipeline.merge import merge_outputs
from medext.pipeline.records import PredictionRecord
from medext.pipeline.runinfo import git_state, hardware_description
from medext.schema import Example, ExtractionOutput

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_RUNS_DIR = REPO_ROOT / "runs"
_RUN_ID = re.compile(r"^[A-Za-z0-9._-]+$")


class RunMismatch(RuntimeError):
    """An existing run directory does not match the run being started (or is damaged)."""


@dataclass(frozen=True)
class RunSettings:
    run_id: str
    experiment: str
    config: ExtractConfig = ExtractConfig()  # `dataset` is set per example by run_example
    chunk_max_chars: int = 3000
    chunk_overlap_chars: int = 300

    def __post_init__(self) -> None:
        if not _RUN_ID.match(self.run_id):
            raise ValueError(f"run_id must match {_RUN_ID.pattern}: {self.run_id!r}")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _write_json(path: Path, obj: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


# --- one example --------------------------------------------------------------------------------------

def run_example(example: Example, extractor: Extractor, settings: RunSettings) -> PredictionRecord:
    config = replace(settings.config, dataset=example.source)
    chunks = chunk_note(example.text, settings.chunk_max_chars, settings.chunk_overlap_chars)
    results = [extractor.extract(chunk.text, config) for chunk in chunks]

    chunk_records = [
        {
            "index": c.index, "start": c.start, "end": c.end, "valid": r.valid, "error": r.error,
            "raw": r.raw, "stage1": r.stage1, "latency_s": r.latency_s, "prompt_tokens": r.prompt_tokens,
            "completion_tokens": r.completion_tokens, "load_duration_s": r.load_duration_s,
            "retries": r.retries, "warnings": r.warnings,
        }
        for c, r in zip(chunks, results)
    ]
    warnings = sorted({w for r in results for w in r.warnings})
    tokens = {
        key: (None if all(getattr(r, key) is None for r in results) else sum(getattr(r, key) or 0 for r in results))
        for key in ("prompt_tokens", "completion_tokens")
    }
    common = dict(
        id=example.id, source=example.source, split=example.split,
        latency_s=sum(r.latency_s for r in results), warnings=warnings, chunks=chunk_records, **tokens,
    )

    if not all(r.valid for r in results):
        return PredictionRecord(valid=False, parsed=None, grounded=None, n_values=0, ungrounded=[],
                                status_conflicts=0, **common)
    merged = merge_outputs([r.output for r in results])
    grounding = ground_output(example.text, merged.output)
    return PredictionRecord(
        valid=True,
        parsed=merged.output.model_dump(),
        grounded=grounding.output.model_dump(),
        n_values=grounding.n_values,
        ungrounded=[vars(u) for u in grounding.ungrounded],
        status_conflicts=merged.status_conflicts,
        **common,
    )


# --- one dataset --------------------------------------------------------------------------------------

def _fingerprint(info: dict[str, Any], examples: Sequence[Example], settings: RunSettings) -> str:
    material = {
        "extractor": info,
        "dataset": examples[0].source,
        "split": examples[0].split,
        "example_ids": hashlib.sha256("\n".join(e.id for e in examples).encode()).hexdigest(),
        "seed": settings.config.seed,
        "num_ctx": settings.config.num_ctx,
        "max_tokens": settings.config.max_tokens,
        "chunk_max_chars": settings.chunk_max_chars,
        "chunk_overlap_chars": settings.chunk_overlap_chars,
    }
    return hashlib.sha256(json.dumps(material, sort_keys=True, default=str).encode()).hexdigest()


def _read_records(path: Path) -> list[PredictionRecord]:
    """Existing records; a half-written last line (crash mid-write) is dropped, damage elsewhere is an error."""
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    records: list[PredictionRecord] = []
    for i, line in enumerate(lines):
        try:
            records.append(PredictionRecord.from_json(line))
        except (json.JSONDecodeError, TypeError):
            if i != len(lines) - 1:
                raise RunMismatch(f"{path} is damaged at line {i + 1}; delete the run or use force") from None
            path.write_text("".join(lines[:i]), encoding="utf-8")  # drop the partial last line
    return records


def _summary(records: Sequence[PredictionRecord]) -> dict[str, Any]:
    n = len(records)
    warnings = Counter(w for r in records for w in r.warnings)
    return {
        "n_valid": sum(r.valid for r in records),
        "valid_output_rate": sum(r.valid for r in records) / n if n else 0.0,
        "n_values": sum(r.n_values for r in records),
        "n_ungrounded": sum(len(r.ungrounded) for r in records),
        "status_conflicts": sum(r.status_conflicts for r in records),
        "total_latency_s": sum(r.latency_s for r in records),
        "mean_latency_s": sum(r.latency_s for r in records) / n if n else 0.0,
        "warnings": dict(warnings),
    }


def run_dataset(
    examples: Sequence[Example],
    extractor: Extractor,
    settings: RunSettings,
    *,
    runs_dir: Path = DEFAULT_RUNS_DIR,
    force: bool = False,
    env: dict[str, Any] | None = None,
    log: Callable[[str], None] = print,
) -> Path:
    """Run `extractor` on all `examples` (one dataset) and save; returns the run directory.

    `env` overrides the recorded git/hardware facts (tests); normally they are measured.
    """
    if not examples:
        raise ValueError("no examples")
    if len({e.source for e in examples}) != 1 or len({e.split for e in examples}) != 1:
        raise ValueError("a run covers exactly one dataset and split (D5)")
    if len({e.id for e in examples}) != len(examples):
        raise ValueError("duplicate example ids")

    info = extractor.describe()  # asks the backend (e.g. Ollama /api/show): fails early if the model is missing
    fingerprint = _fingerprint(info, examples, settings)
    run_dir = Path(runs_dir) / settings.run_id
    meta_path, pred_path = run_dir / "metadata.json", run_dir / "predictions.jsonl"

    if force and run_dir.exists():
        # Never delete results (they may have cost credits): move them aside, under runs/_discarded/.
        archive = Path(runs_dir) / "_discarded" / f"{settings.run_id}__{datetime.now(timezone.utc):%Y%m%dT%H%M%S}"
        archive.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(run_dir), str(archive))
        log(f"[{settings.run_id}] force: previous results kept in {archive}")
    run_dir.mkdir(parents=True, exist_ok=True)
    env = env if env is not None else {**git_state(REPO_ROOT), "hardware": hardware_description()}

    done: dict[str, PredictionRecord] = {}
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("fingerprint") != fingerprint:
            raise RunMismatch(
                f"{run_dir} was made with a different setup (model, prompts, settings, or examples). "
                "Use a new run id or force=True to start over."
            )
        done = {r.id: r for r in _read_records(pred_path)}
        if meta.get("ended_at") and len(done) == len(examples):
            log(f"[{settings.run_id}] already complete ({len(done)} examples)")
            return run_dir
        meta["ended_at"] = None
        meta.setdefault("resumed", []).append({"at": _now(), "git_commit": env.get("git_commit")})
        log(f"[{settings.run_id}] resuming: {len(done)}/{len(examples)} examples already done")
    else:
        pred_path.write_text("", encoding="utf-8")
        meta = {
            "run_id": settings.run_id,
            "experiment": settings.experiment,
            "system": info.get("system"),
            "model": info.get("model"),
            "quantization": info.get("quantization"),
            "prompt_version": info.get("prompt_version"),
            "prompt_hash": info.get("prompt_hash"),
            "setting": f"{info.get('prompting')}/{info.get('stage')}",
            "dataset": examples[0].source,
            "split": examples[0].split,
            "seed": settings.config.seed,
            "num_ctx": settings.config.num_ctx,
            "max_tokens": settings.config.max_tokens,
            "chunk_max_chars": settings.chunk_max_chars,
            "chunk_overlap_chars": settings.chunk_overlap_chars,
            "n_shots": info.get("n_shots"),
            "shot_ids": info.get("shot_ids"),
            "max_retries": info.get("max_retries"),
            "backend": info,
            "n_examples": len(examples),
            "started_at": _now(),
            "ended_at": None,
            "resumed": [],
            "fingerprint": fingerprint,
            **env,
        }
    _write_json(meta_path, meta)

    with pred_path.open("a", encoding="utf-8") as out:
        for n, example in enumerate(examples, start=1):
            if example.id in done:
                continue
            record = run_example(example, extractor, settings)
            out.write(record.to_json() + "\n")
            out.flush()
            done[example.id] = record
            log(f"[{settings.run_id}] {n}/{len(examples)} {example.id} valid={record.valid} {record.latency_s:.1f}s")

    meta["ended_at"] = _now()
    meta["n_done"] = len(done)
    meta["summary"] = _summary(list(done.values()))
    _write_json(meta_path, meta)
    return run_dir


# --- reading a run back (for the scorer) --------------------------------------------------------------

def load_metadata(run_dir: Path) -> dict[str, Any]:
    return json.loads((Path(run_dir) / "metadata.json").read_text(encoding="utf-8"))


def load_records(run_dir: Path) -> list[PredictionRecord]:
    return _read_records(Path(run_dir) / "predictions.jsonl")


def load_predictions(
    run_dir: Path, *, grounded: bool = False, require_complete: bool = True
) -> dict[str, ExtractionOutput | None]:
    """`{example_id: ExtractionOutput | None}` for `medext.eval.scorer.score_dataset` (None = invalid output).

    `grounded=True` returns the outputs with ungrounded values removed (grounding on); False returns the raw
    parsed outputs (grounding off).
    """
    meta = load_metadata(run_dir)
    records = load_records(run_dir)
    if require_complete and (meta.get("ended_at") is None or len(records) != meta["n_examples"]):
        raise RunMismatch(f"{run_dir} is incomplete ({len(records)}/{meta['n_examples']}); finish the run first")
    predictions: dict[str, ExtractionOutput | None] = {}
    for record in records:
        data = record.grounded if grounded else record.parsed
        predictions[record.id] = None if data is None else ExtractionOutput.model_validate(data)
    return predictions
