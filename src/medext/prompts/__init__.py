# ==================================================================================================
# Project: Small Local LMs for Clinical Medication Extraction (NLP final project)
# Group:   Celine Isaacs, Swaroop Nayak, Akash Deep Singh, Sebastian Thomas
#
# What it does: Loads the versioned prompt templates (prompts/v1/) and renders the model messages.
# Output: None (library code, imported by other modules).
# Pipeline stage: 3. Extract (prompts).
# ==================================================================================================
"""Versioned prompt templates (SPEC.md §5).

Templates are plain text files in `prompts/<version>/`. A version is never edited after results exist for it: a
change means a new directory (`v2/`), so every run's recorded `prompt_version` + `prompt_hash` identify the exact
text that was used.

Placeholders are `{{NAME}}`, substituted in ONE pass over the template, so text inserted for one placeholder (for
example a note that happens to contain `{{SCHEMA}}`) is never itself substituted. The JSON Schema shown to the model
is generated from `medext.schema` (D8), never written by hand.

Code here must not import test-capable loaders (hard rule 4); few-shot examples come from the dev pool only.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from medext.backends.base import Message
from medext.prompts.fewshot import FewShot
from medext.schema import ExtractionOutput, extraction_json_schema

PROMPTS_DIR = Path(__file__).parent
DEFAULT_VERSION = "v1"
TEMPLATE_NAMES = ("rules", "instructions", "user", "stage1_system", "stage2_system", "stage2_user")

_PLACEHOLDER = re.compile(r"\{\{([A-Z_]+)\}\}")


def render(template: str, **values: str) -> str:
    """Substitute `{{NAME}}` placeholders in one pass. Unknown or unused names raise (catches typos)."""
    found = set(_PLACEHOLDER.findall(template))
    if found != set(values):
        raise KeyError(f"placeholders in template {sorted(found)} do not match values given {sorted(values)}")
    return _PLACEHOLDER.sub(lambda m: values[m.group(1)], template)


def render_freetext(output: ExtractionOutput) -> str:
    """The stage-1 answer format for an output, used to show few-shot examples to the free-text stage."""
    if not output.medications:
        return "No medications mentioned."

    def joined(values: list[str]) -> str:
        return "; ".join(values) if values else "not stated"

    return "\n".join(
        f"- {m.drug} | dose: {joined(m.dose)} | route: {joined(m.route)} | "
        f"frequency: {joined(m.frequency)} | status: {m.status}"
        for m in output.medications
    )


def render_json(output: ExtractionOutput) -> str:
    """The single-stage answer format for an output (compact JSON, field order of the schema)."""
    return json.dumps(output.model_dump(), ensure_ascii=False)


@dataclass(frozen=True)
class PromptSet:
    version: str
    templates: Mapping[str, str]

    @property
    def sha256(self) -> str:
        """Fingerprint of all template texts; recorded with every run."""
        digest = hashlib.sha256()
        for name in TEMPLATE_NAMES:
            digest.update(name.encode() + b"\0" + self.templates[name].encode("utf-8") + b"\0")
        return digest.hexdigest()

    def _schema_text(self) -> str:
        return json.dumps(extraction_json_schema(), indent=2)

    def _note_message(self, note: str) -> Message:
        return {"role": "user", "content": render(self.templates["user"], NOTE=note)}

    def single_stage_messages(self, note: str, shots: Sequence[FewShot] = ()) -> list[Message]:
        """One call, answer constrained to the schema. Zero-shot when `shots` is empty."""
        system = render(self.templates["instructions"], SCHEMA=self._schema_text(), RULES=self.templates["rules"])
        messages: list[Message] = [{"role": "system", "content": system}]
        for shot in shots:
            messages.append(self._note_message(shot.note))
            messages.append({"role": "assistant", "content": render_json(shot.output)})
        messages.append(self._note_message(note))
        return messages

    def stage1_messages(self, note: str, shots: Sequence[FewShot] = ()) -> list[Message]:
        """Two-stage, call 1: free-text answer (no constrained decoding). Examples are shown in the free-text form."""
        system = render(self.templates["stage1_system"], RULES=self.templates["rules"])
        messages: list[Message] = [{"role": "system", "content": system}]
        for shot in shots:
            messages.append(self._note_message(shot.note))
            messages.append({"role": "assistant", "content": render_freetext(shot.output)})
        messages.append(self._note_message(note))
        return messages

    def stage2_messages(self, answer: str) -> list[Message]:
        """Two-stage, call 2: map the stage-1 answer (only the answer, not the note) to the schema."""
        system = render(self.templates["stage2_system"], SCHEMA=self._schema_text())
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": render(self.templates["stage2_user"], ANSWER=answer)},
        ]


def load_prompt_set(version: str = DEFAULT_VERSION) -> PromptSet:
    directory = PROMPTS_DIR / version
    if not directory.is_dir():
        raise FileNotFoundError(f"no prompt version {version!r} (looked in {directory})")
    templates = {}
    for name in TEMPLATE_NAMES:
        file = directory / f"{name}.txt"
        if not file.exists():
            raise FileNotFoundError(f"prompt version {version!r} is missing {file.name}")
        templates[name] = file.read_text(encoding="utf-8").rstrip("\n")
    return PromptSet(version=version, templates=templates)
