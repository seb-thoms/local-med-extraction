# ==================================================================================================
# Project: Small Local LMs for Clinical Medication Extraction (NLP final project)
# Group:   Celine Isaacs, Swaroop Nayak, Akash Deep Singh, Sebastian Thomas
#
# What it does: Turns saved runs into scores with confidence intervals, for exact/relaxed match and
#               grounding off/on.
# Output: None (library code, imported by other modules).
# Pipeline stage: 7. Evaluate.
# ==================================================================================================
"""Results: saved runs -> scores with confidence intervals (SPEC.md §10.3, §11).

For every complete run under `runs/` (one system on one dataset and split, written by `medext.pipeline.run`):

1. load the gold examples for the run's dataset and split (`medext.data.registry`, the same loader the runners use),
2. load the run's predictions with grounding off (raw parsed output) and on (ungrounded values removed, E7),
3. score each with the scorer in `relaxed` and `exact` mode,
4. add a 95% bootstrap CI (`eval.stats.bootstrap_ci`) to every field's F1 and the micro F1,
5. add run-level metrics: valid-output rate, hallucination rate, seconds per note, status conflicts.

The result is one flat `ResultRow` per run x mode x grounding; `eval.tables` turns rows into tables and files.
Runs that can't be scored (incomplete, covering only part of the dataset, no loader) are reported as
`RunProblem`s, never silently dropped or partly scored.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

from medext.data.registry import LoaderUnavailable, load_examples
from medext.eval.scorer import Counts, DatasetScore, score_dataset
from medext.eval.stats import DEFAULT_SEED, MIN_RESAMPLES, PairedResult, bootstrap_ci, paired_bootstrap
from medext.pipeline.run import RunMismatch, load_metadata, load_predictions, load_records
from medext.schema import Example

Grounding = Literal["off", "on"]
MODES = ("relaxed", "exact")
GROUNDINGS: tuple[Grounding, ...] = ("off", "on")
Loader = Callable[[str, str], list[Example]]


class RunNotScorable(RuntimeError):
    """A run exists but can't be scored as a full dataset run."""


@dataclass(frozen=True)
class FieldResult:
    """One field (or "micro") for one run, mode and grounding."""

    f1: float
    low: float  # bootstrap CI of F1
    high: float
    precision: float
    recall: float
    tp: int
    fp: int
    fn: int


@dataclass(frozen=True)
class ResultRow:
    run_id: str
    experiment: str
    system: str
    model: str | None
    quantization: str | None
    prompt_version: str | None
    setting: str | None  # "zero_shot/single_stage", ...; None for systems without prompting
    dataset: str
    split: str
    mode: str  # "relaxed" | "exact"
    grounding: Grounding
    n_examples: int
    valid_output_rate: float
    hallucination_rate: float  # ungrounded values / all extracted values (a property of the raw output)
    n_values: int
    n_ungrounded: int
    status_conflicts: int
    sec_per_note: float  # mean wall clock per example, model load time excluded
    fields: dict[str, FieldResult]  # scored fields of the dataset + "micro"
    git_commit: str | None
    git_dirty: bool | None
    run_seed: int | None
    ci_seed: int
    n_resamples: int
    level: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RunProblem:
    run_id: str
    reason: str


@dataclass
class Results:
    rows: list[ResultRow] = field(default_factory=list)
    problems: list[RunProblem] = field(default_factory=list)


# --- finding runs ------------------------------------------------------------------------------------

def find_runs(
    runs_dir: Path,
    *,
    experiments: Iterable[str] | None = None,
    datasets: Iterable[str] | None = None,
    split: str | None = "test",
) -> list[Path]:
    """Run directories (those with a metadata.json) matching the filters, sorted by run id."""
    experiments = set(experiments) if experiments else None
    datasets = set(datasets) if datasets else None
    found = []
    for meta_path in sorted(Path(runs_dir).glob("*/metadata.json")):
        meta = load_metadata(meta_path.parent)
        if experiments and meta.get("experiment") not in experiments:
            continue
        if datasets and meta.get("dataset") not in datasets:
            continue
        if split and meta.get("split") != split:
            continue
        found.append(meta_path.parent)
    return found


# --- scoring one run ---------------------------------------------------------------------------------

def _gold_for(meta: dict[str, Any], records_ids: Sequence[str], loader: Loader) -> list[Example]:
    examples = loader(meta["dataset"], meta["split"])
    gold_ids, run_ids = {e.id for e in examples}, set(records_ids)
    if run_ids != gold_ids:
        missing, extra = len(gold_ids - run_ids), len(run_ids - gold_ids)
        raise RunNotScorable(
            f"covers {len(run_ids & gold_ids)} of {len(gold_ids)} {meta['dataset']}/{meta['split']} examples "
            f"({missing} missing, {extra} unknown); only full-dataset runs are scored"
        )
    return examples


def _field_result(ds: DatasetScore, target: str, counts: Counts, *, n_resamples: int, seed: int,
                  level: float) -> FieldResult:
    ci = bootstrap_ci(ds, target, "f1", n_resamples=n_resamples, seed=seed, level=level)
    return FieldResult(f1=counts.f1, low=ci.low, high=ci.high, precision=counts.precision, recall=counts.recall,
                       tp=counts.tp, fp=counts.fp, fn=counts.fn)


def score_run_variant(run_dir: Path, mode: str, grounding: Grounding, *, loader: Loader = load_examples) -> DatasetScore:
    """The scorer's DatasetScore for one run, mode and grounding (also used for paired comparisons)."""
    meta = load_metadata(run_dir)
    predictions = load_predictions(run_dir, grounded=(grounding == "on"))
    examples = _gold_for(meta, list(predictions), loader)
    return score_dataset(examples, predictions, mode)


def score_run(
    run_dir: Path,
    *,
    loader: Loader = load_examples,
    n_resamples: int = MIN_RESAMPLES,
    seed: int = DEFAULT_SEED,
    level: float = 0.95,
) -> list[ResultRow]:
    """One row per mode x grounding for a complete run. Raises RunMismatch / RunNotScorable / LoaderUnavailable."""
    meta = load_metadata(run_dir)
    records = load_records(run_dir)
    preds = {g: load_predictions(run_dir, grounded=(g == "on")) for g in GROUNDINGS}  # checks completeness
    examples = _gold_for(meta, [r.id for r in records], loader)

    n = len(records)
    n_values = sum(r.n_values for r in records)
    n_ungrounded = sum(len(r.ungrounded) for r in records)
    net_latency = [r.latency_s - sum(c.get("load_duration_s") or 0.0 for c in r.chunks) for r in records]
    setting = meta.get("setting")
    common = dict(
        run_id=meta["run_id"], experiment=meta.get("experiment", ""), system=meta.get("system") or "unknown",
        model=meta.get("model"), quantization=meta.get("quantization"), prompt_version=meta.get("prompt_version"),
        setting=None if setting in (None, "None/None") else setting,
        dataset=meta["dataset"], split=meta["split"], n_examples=n,
        hallucination_rate=n_ungrounded / n_values if n_values else 0.0, n_values=n_values, n_ungrounded=n_ungrounded,
        status_conflicts=sum(r.status_conflicts for r in records),
        sec_per_note=sum(net_latency) / n if n else 0.0,
        git_commit=meta.get("git_commit"), git_dirty=meta.get("git_dirty"), run_seed=meta.get("seed"),
        ci_seed=seed, n_resamples=n_resamples, level=level,
    )

    rows = []
    for grounding in GROUNDINGS:
        for mode in MODES:
            ds = score_dataset(examples, preds[grounding], mode)
            kw = dict(n_resamples=n_resamples, seed=seed, level=level)
            fields = {f: _field_result(ds, f, ds.per_field[f], **kw) for f in ds.fields}
            fields["micro"] = _field_result(ds, "micro", ds.micro, **kw)
            rows.append(ResultRow(mode=mode, grounding=grounding, valid_output_rate=ds.valid_output_rate,
                                  fields=fields, **common))
    return rows


def collect_results(
    runs_dir: Path,
    *,
    experiments: Iterable[str] | None = None,
    datasets: Iterable[str] | None = None,
    split: str | None = "test",
    loader: Loader = load_examples,
    n_resamples: int = MIN_RESAMPLES,
    seed: int = DEFAULT_SEED,
    level: float = 0.95,
) -> Results:
    """Score every matching run; runs that can't be scored become `problems`."""
    results = Results()
    for run_dir in find_runs(runs_dir, experiments=experiments, datasets=datasets, split=split):
        try:
            results.rows += score_run(run_dir, loader=loader, n_resamples=n_resamples, seed=seed, level=level)
        except (RunMismatch, RunNotScorable, LoaderUnavailable) as e:
            results.problems.append(RunProblem(run_dir.name, str(e)))
    return results


# --- paired comparison -------------------------------------------------------------------------------

def compare_runs(
    run_a: Path,
    run_b: Path,
    *,
    mode: str = "relaxed",
    grounding: Grounding = "off",
    target: str = "micro",
    loader: Loader = load_examples,
    n_resamples: int = MIN_RESAMPLES,
    seed: int = DEFAULT_SEED,
    level: float = 0.95,
) -> PairedResult:
    """Paired bootstrap of F1(A) - F1(B) on the same examples (SPEC §10.3). Both runs: same dataset and split."""
    a = score_run_variant(run_a, mode, grounding, loader=loader)
    b = score_run_variant(run_b, mode, grounding, loader=loader)
    return paired_bootstrap(a, b, target, "f1", n_resamples=n_resamples, seed=seed, level=level)
