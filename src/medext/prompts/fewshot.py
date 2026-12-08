# ==================================================================================================
# Project: Small Local LMs for Clinical Medication Extraction (NLP final project)
# Group:   Celine Isaacs, Swaroop Nayak, Akash Deep Singh, Sebastian Thomas
#
# What it does: Loads the few-shot examples, drawn only from the CASI dev split.
# Output: None (library code, imported by other modules).
# Pipeline stage: 3. Extract (few-shot prompts, E2).
# ==================================================================================================
"""Few-shot examples for the prompts (SPEC.md §5, §13).

Rules enforced here, by API and not by convention:
- Examples come from the CASI dev pool only (`medext.data.dev.dev_pool()`): never test, never the quarantined
  `casi_attr_0004` (SPEC §2.4, hard rule 4).
- Few-shot examples must show the full output schema, but no CASI dev snippet has gold for all five fields
  (status snippets lack dose/route/frequency; attr snippets lack status). The completed gold is therefore kept in a
  separate file, `fewshot_gold.json`, hand-completed by a human (open decision, SPEC §13: Celine). It is used only
  as prompt examples and is never scored.
- The file stores ids and completed gold ONLY. The note text is taken from the dev pool at run time, so no CASI
  text is committed to Git (hard rule 3). The loader rejects a file that contains note text.
- Until that file exists, `load_fewshot` raises `FewShotUnavailable` and few-shot runs cannot start; zero-shot runs
  are unaffected. `skeleton()` / `scripts/make_fewshot_skeleton.py` produce a pre-filled file to complete.

File format (`fewshot_gold.json`, order = order of the examples in the prompt):

    {"format": 1,
     "examples": [{"id": "casi_status_0001",
                   "medications": [{"drug": "...", "dose": [], "route": [], "frequency": [], "status": "active"}]}]}
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from medext.schema import Example, ExtractionOutput

FEWSHOT_FILE = Path(__file__).with_name("fewshot_gold.json")
MIN_SHOTS, MAX_SHOTS = 3, 5  # SPEC §5: 3-5 examples, fixed per run
_FILE_FORMAT = 1
_ALLOWED_TOP = {"format", "examples", "_comment"}
_ALLOWED_EXAMPLE = {"id", "medications"}


class FewShotUnavailable(RuntimeError):
    """The completed few-shot gold file does not exist yet (open decision, SPEC §13)."""


class FewShotError(ValueError):
    """The few-shot file is malformed or breaks a rule."""


@dataclass(frozen=True)
class FewShot:
    example_id: str
    note: str  # taken from the dev pool, never from the file
    output: ExtractionOutput  # fully completed gold, all five keys per medication


def load_fewshot(
    n_shots: int | None = None,
    *,
    path: Path | None = None,
    pool: Sequence[Example] | None = None,
) -> list[FewShot]:
    """Load the first `n_shots` examples (all if None) from the few-shot gold file.

    `pool` defaults to the CASI dev pool; tests pass their own.
    """
    path = FEWSHOT_FILE if path is None else Path(path)
    if n_shots is not None and not MIN_SHOTS <= n_shots <= MAX_SHOTS:
        raise FewShotError(f"n_shots must be between {MIN_SHOTS} and {MAX_SHOTS} (SPEC §5), got {n_shots}")
    if not path.exists():
        raise FewShotUnavailable(
            f"{path.name} does not exist yet: few-shot examples need hand-completed gold for all five fields "
            "(SPEC §13, open decision). Generate a pre-filled file with scripts/make_fewshot_skeleton.py, "
            "complete it, and save it as src/medext/prompts/fewshot_gold.json."
        )
    if pool is None:
        from medext.data.dev import dev_pool

        pool = dev_pool()
    by_id = {ex.id: ex for ex in pool}

    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise FewShotError(f"{path.name} is not valid JSON: {e}") from e
    if not isinstance(raw, dict) or raw.get("format") != _FILE_FORMAT or not isinstance(raw.get("examples"), list):
        raise FewShotError(f"{path.name}: expected an object with format={_FILE_FORMAT} and a list 'examples'")
    extra_top = set(raw) - _ALLOWED_TOP
    if extra_top:
        raise FewShotError(f"{path.name}: unexpected top-level keys {sorted(extra_top)}")

    shots: list[FewShot] = []
    seen: set[str] = set()
    for i, item in enumerate(raw["examples"]):
        if not isinstance(item, dict):
            raise FewShotError(f"{path.name}: example {i} is not an object")
        extra = set(item) - _ALLOWED_EXAMPLE
        if extra:
            raise FewShotError(
                f"{path.name}: example {i} has unexpected keys {sorted(extra)}. Only 'id' and 'medications' are "
                "allowed: note text must not be committed (hard rule 3); it is read from the dev pool."
            )
        example_id = item.get("id")
        if example_id in seen:
            raise FewShotError(f"{path.name}: duplicate example id {example_id!r}")
        seen.add(example_id)
        if example_id not in by_id:
            raise FewShotError(
                f"{path.name}: {example_id!r} is not in the CASI dev pool (test examples and the quarantined "
                "casi_attr_0004 can never be few-shot examples, SPEC §2.4)"
            )
        try:
            output = ExtractionOutput.model_validate({"medications": item.get("medications")})
        except ValidationError as e:
            raise FewShotError(
                f"{path.name}: example {example_id} is not complete, valid gold for all five fields "
                f"(drug, dose, route, frequency, status): {e.errors()[0]['loc']}: {e.errors()[0]['msg']}"
            ) from e
        shots.append(FewShot(example_id=example_id, note=by_id[example_id].text, output=output))

    if n_shots is not None:
        if len(shots) < n_shots:
            raise FewShotError(f"{path.name} has {len(shots)} examples, but n_shots={n_shots} was requested")
        shots = shots[:n_shots]
    elif not MIN_SHOTS <= len(shots) <= MAX_SHOTS:
        raise FewShotError(f"{path.name} has {len(shots)} examples; SPEC §5 asks for {MIN_SHOTS} to {MAX_SHOTS}")
    return shots


def skeleton(pool: Sequence[Example]) -> dict[str, Any]:
    """A pre-filled file for a human to complete. `null` marks every field that has no released gold.

    Contains the note text for reference, so it must be written outside Git (the loader rejects it until the
    `note` and `source` keys are removed and every `null` is filled in).
    """
    examples = []
    for ex in pool:
        has_status = "status" in ex.gold_fields
        meds = []
        for med in ex.gold.medications:
            meds.append(
                {
                    "drug": med.names[0],
                    "dose": list(med.dose) if "dose" in ex.gold_fields else None,
                    "route": list(med.route) if "route" in ex.gold_fields else None,
                    "frequency": list(med.frequency) if "frequency" in ex.gold_fields else None,
                    "status": med.status if has_status else None,
                }
            )
        examples.append({"id": ex.id, "source": ex.source, "note": ex.text, "medications": meds})
    return {
        "format": _FILE_FORMAT,
        "_comment": (
            "Replace every null with the correct value read from the note (use [] when a field is not stated). "
            "Delete 'source' and 'note' from each example, delete this comment, keep 3 to 5 examples, "
            "and save as src/medext/prompts/fewshot_gold.json."
        ),
        "examples": examples,
    }
