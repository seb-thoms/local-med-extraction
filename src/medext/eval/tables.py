# ==================================================================================================
# Project: Small Local LMs for Clinical Medication Extraction (NLP final project)
# Group:   Celine Isaacs, Swaroop Nayak, Akash Deep Singh, Sebastian Thomas
#
# What it does: Formats results rows as Markdown tables, CSV and JSON.
# Output: tables.md, results.csv, results.json, when called by scripts/make_tables.py.
# Pipeline stage: 7. Evaluate.
# ==================================================================================================
"""Render `eval.results` rows as Markdown tables, CSV, and JSON.

Headline table (D22): **relaxed match, grounding off**, one table per dataset (datasets are never pooled, D5).
Secondary tables: exact/off, relaxed/on, exact/on. Each table shows only the fields the dataset has gold for.
Cells are `F1 [low, high]` with the 95% bootstrap CI.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from medext.eval.results import ResultRow, RunProblem
from medext.schema import SCORED_FIELDS

VARIANTS = (  # (mode, grounding, heading); the first one is the headline
    ("relaxed", "off", "Headline: relaxed match, grounding off"),
    ("exact", "off", "Exact match, grounding off"),
    ("relaxed", "on", "Relaxed match, grounding on (ungrounded values removed)"),
    ("exact", "on", "Exact match, grounding on (ungrounded values removed)"),
)


def system_label(row: ResultRow) -> str:
    if row.system == "rules":
        return f"rules ({row.prompt_version})" if row.prompt_version else "rules"
    return row.model or row.system


def setting_label(row: ResultRow) -> str:
    return row.setting.replace("/", " · ") if row.setting else "—"


def _ci(cell) -> str:
    return f"{cell.f1:.3f} [{cell.low:.3f}, {cell.high:.3f}]"


def _pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def _sort_key(row: ResultRow) -> tuple:
    return (row.experiment, system_label(row), setting_label(row), row.run_id)


def _fields_of(rows: Sequence[ResultRow]) -> list[str]:
    present = {f for r in rows for f in r.fields if f != "micro"}
    return [f for f in SCORED_FIELDS if f in present]


def markdown_table(rows: Sequence[ResultRow]) -> str:
    """One table for rows of a single dataset, mode and grounding."""
    if len({(r.dataset, r.split, r.mode, r.grounding) for r in rows}) > 1:
        raise ValueError("markdown_table expects rows of one dataset, split, mode and grounding")
    fields = _fields_of(rows)
    head = ["Exp", "System", "Setting", *[f"{f} F1" for f in fields], "micro F1", "valid", "halluc.", "s/note"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in sorted(rows, key=_sort_key):
        cells = [r.experiment, system_label(r), setting_label(r)]
        cells += [_ci(r.fields[f]) if f in r.fields else "—" for f in fields]
        cells += [_ci(r.fields["micro"]), _pct(r.valid_output_rate), _pct(r.hallucination_rate), f"{r.sec_per_note:.2f}"]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def render_markdown(rows: Sequence[ResultRow], problems: Sequence[RunProblem] = (),
                    provenance: dict[str, Any] | None = None) -> str:
    out = ["# Results", ""]
    if provenance:
        out += [f"- {k}: `{v}`" for k, v in provenance.items()] + [""]
    if rows:
        r0 = rows[0]
        out += [
            f"Cells: F1 [{int(100 * r0.level)}% bootstrap CI] ({r0.n_resamples} resamples of examples, seed {r0.ci_seed}). "
            "valid = valid-output rate; halluc. = ungrounded values / all extracted values (raw output); "
            "s/note = mean seconds per example without model load time. Drug F1 is the same in both modes (D15).",
            "",
        ]
    for mode, grounding, heading in VARIANTS:
        variant = [r for r in rows if r.mode == mode and r.grounding == grounding]
        if not variant:
            continue
        out += [f"## {heading}", ""]
        for dataset, split in sorted({(r.dataset, r.split) for r in variant}):
            sub = [r for r in variant if (r.dataset, r.split) == (dataset, split)]
            out += [f"### {dataset} ({split}, n={sub[0].n_examples})", "", markdown_table(sub), ""]
    dirty = sorted({r.run_id for r in rows if r.git_dirty})
    if dirty:
        out += ["## Warnings", "", "Runs made from a working tree with uncommitted changes:", ""]
        out += [f"- `{run_id}`" for run_id in dirty] + [""]
    if problems:
        out += ["## Runs not included", ""] + [f"- `{p.run_id}`: {p.reason}" for p in problems] + [""]
    if not rows and not problems:
        out += ["No runs found.", ""]
    return "\n".join(out)


_META = ["run_id", "experiment", "system", "model", "quantization", "prompt_version", "setting", "dataset", "split",
         "mode", "grounding", "n_examples", "valid_output_rate", "hallucination_rate", "n_values", "n_ungrounded",
         "status_conflicts", "sec_per_note", "git_commit", "git_dirty", "run_seed", "ci_seed", "n_resamples", "level"]
_STATS = ["f1", "low", "high", "precision", "recall", "tp", "fp", "fn"]


def write_csv(rows: Sequence[ResultRow], path: Path) -> None:
    """One line per run x mode x grounding; field columns are empty where a dataset has no gold for that field."""
    fields = [*_fields_of(rows), "micro"]
    header = _META + [f"{f}_{s}" for f in fields for s in _STATS]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        for r in sorted(rows, key=lambda r: (*_sort_key(r), r.mode, r.grounding)):
            d = r.to_dict()
            line = [d[k] for k in _META]
            for f in fields:
                cell = r.fields.get(f)
                line += [getattr(cell, s) if cell else "" for s in _STATS]
            w.writerow(line)


def write_json(rows: Sequence[ResultRow], problems: Sequence[RunProblem], path: Path,
               provenance: dict[str, Any] | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = {
        "provenance": provenance or {},
        "rows": [r.to_dict() for r in sorted(rows, key=lambda r: (*_sort_key(r), r.mode, r.grounding))],
        "problems": [vars(p) for p in problems],
    }
    path.write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
