# ==================================================================================================
# Project: Small Local LMs for Clinical Medication Extraction (NLP final project)
# Group:   Celine Isaacs, Swaroop Nayak, Akash Deep Singh, Sebastian Thomas
#
# What it does: Saves cloud-model answers on disk and replays them, so a repeated request is never
#               paid for twice.
# Output: Cached answers in runs/_cache/ (gitignored).
# Pipeline stage: 3. Extract (model backends) (cloud systems only).
# ==================================================================================================
"""Never pay twice for the same answer: a response cache for the paid (cloud) backends.

Every answer a cloud model returns is written to disk the moment it arrives, keyed by exactly what was asked
(model and its decoding settings, messages, schema, `max_tokens`, seed). Asking the same thing again is answered from
disk and costs nothing. This protects credits in the situations the per-example run files do not cover:
  - a 3-note test run, then the full run: the 3 test notes are not paid for again;
  - `--force`, a changed run id, or a damaged run folder: re-running replays the saved answers;
  - a crash after the API answered but before the run file was written.

Rules:
- Only for cloud backends (local runs are free, and replaying would distort speed measurements).
- The dataset allowlist (hard rule 2) is checked FIRST, before the cache is even read, so a cache file can never
  be used to get around it.
- The cache holds the model's answer and token counts, never the prompt (the note text), and lives under `runs/`
  (gitignored). A different model, setting, prompt, schema, `max_tokens` or seed is a different key, so a changed
  experiment is never answered with an old result. A retry (seed + 1) is a new key on purpose.
- Errors are never cached (nothing was paid for). A damaged cache file is ignored and the call is made.
- A cached answer is exactly what was returned the first time, including an invalid one. To sample again, change the
  seed or delete the file.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from medext.backends.base import ExtractConfig, GenerationResult, LLMBackend, Message
from medext.backends.cloud import check_dataset


class CachedBackend:
    def __init__(self, inner: LLMBackend, cache_dir: Path) -> None:
        self.inner = inner
        self.name = inner.name
        self.directory = Path(cache_dir) / inner.name

    # -- LLMBackend ---------------------------------------------------------------------------------

    def describe(self) -> dict[str, Any]:
        return self.inner.describe()  # unchanged: turning the cache on or off must not change a run's fingerprint

    def key(self, messages: Sequence[Message], json_schema: dict[str, Any] | None, config: ExtractConfig) -> str:
        material = {
            "backend": self.inner.describe(),
            "messages": [dict(m) for m in messages],
            "schema": json_schema,
            "max_tokens": config.max_tokens,
            "seed": config.seed,
        }
        return hashlib.sha256(json.dumps(material, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()

    def generate(
        self,
        messages: Sequence[Message],
        *,
        json_schema: dict[str, Any] | None,
        config: ExtractConfig,
    ) -> GenerationResult:
        check_dataset(config.dataset)  # hard rule 2, before any cache access
        path = self.directory / f"{self.key(messages, json_schema, config)}.json"

        hit = self._read(path)
        if hit is not None:
            return hit

        result = self.inner.generate(messages, json_schema=json_schema, config=config)
        self._write(path, result)
        return result

    # -- storage ------------------------------------------------------------------------------------

    def _read(self, path: Path) -> GenerationResult | None:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return GenerationResult(
                text=data["text"],
                latency_s=float(data["latency_s"]),
                prompt_tokens=data["prompt_tokens"],
                completion_tokens=data["completion_tokens"],
                truncated=bool(data["truncated"]),
                meta={**data["meta"], "cached": True},
            )
        except (OSError, ValueError, KeyError, TypeError):
            return None  # missing or damaged: just ask again

    def _write(self, path: Path, result: GenerationResult) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        record = {
            "text": result.text,
            "latency_s": result.latency_s,
            "prompt_tokens": result.prompt_tokens,
            "completion_tokens": result.completion_tokens,
            "truncated": result.truncated,
            "meta": {k: v for k, v in result.meta.items() if k != "cached"},
            "model": self.inner.describe().get("model"),
        }
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)  # all or nothing: a crash never leaves a half-written answer
