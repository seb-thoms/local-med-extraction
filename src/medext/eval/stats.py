# ==================================================================================================
# Project: Small Local LMs for Clinical Medication Extraction (NLP final project)
# Group:   Celine Isaacs, Swaroop Nayak, Akash Deep Singh, Sebastian Thomas
#
# What it does: Bootstrap 95% confidence intervals and paired bootstrap tests between two systems.
# Output: None (library code, imported by other modules).
# Pipeline stage: 7. Evaluate.
# ==================================================================================================
"""Bootstrap confidence intervals and paired bootstrap comparisons (SPEC.md §10.3).

How it works: the scorer keeps TP/FP/FN per example. A resample draws example indices **with replacement**
(same size as the test set), sums those examples' counts, and recomputes the metric from the sums (micro, as in
the main score). Nothing is generated or re-run; real examples are reused. Repeating this `n_resamples` times
gives a distribution; its percentiles are the confidence interval.

- Whole examples (notes/snippets) are resampled, never individual medications or values, because errors within
  one note are correlated.
- Paired bootstrap: both systems are evaluated on the **same** resampled examples each time, and the
  difference (A − B) is recorded.
- Fixed seeds; the seed and number of resamples are returned with every result so they can be logged (rule 6).
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Literal

from medext.eval.scorer import Counts, DatasetScore

Metric = Literal["precision", "recall", "f1"]
DEFAULT_SEED = 6120
MIN_RESAMPLES = 1000  # SPEC §10.3


@dataclass(frozen=True)
class BootstrapCI:
    target: str  # field name or "micro"
    metric: Metric
    estimate: float  # metric on the real (non-resampled) test set
    low: float
    high: float
    level: float
    n_resamples: int
    seed: int


@dataclass(frozen=True)
class PairedResult:
    target: str
    metric: Metric
    diff: float  # A − B on the real test set
    low: float  # CI of the difference
    high: float
    frac_b_ge_a: float  # share of resamples where B matched or beat A (small = A reliably better)
    level: float
    n_resamples: int
    seed: int

    @property
    def significant(self) -> bool:
        """True if the CI of the difference excludes 0."""
        return self.low > 0 or self.high < 0


# --- Helpers ---------------------------------------------------------------------------------

def percentile(sorted_values: list[float], q: float) -> float:
    """Percentile with linear interpolation (q in [0, 1]); `sorted_values` must be sorted."""
    if not sorted_values:
        raise ValueError("no values")
    pos = q * (len(sorted_values) - 1)
    lo, hi = math.floor(pos), math.ceil(pos)
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (pos - lo)


def _per_example(ds: DatasetScore, target: str) -> list[tuple[int, int, int]]:
    if target == "micro":
        fields = ds.fields
    elif target in ds.fields:
        fields = [target]
    else:
        raise ValueError(f"target {target!r} is not 'micro' or one of the scored fields {ds.fields}")
    rows = []
    for s in ds.examples:
        tp = sum(s.counts[f].tp for f in fields)
        fp = sum(s.counts[f].fp for f in fields)
        fn = sum(s.counts[f].fn for f in fields)
        rows.append((tp, fp, fn))
    return rows


def _metric(rows: list[tuple[int, int, int]], idx: list[int] | range, metric: Metric) -> float:
    tp = fp = fn = 0
    for i in idx:
        r = rows[i]
        tp += r[0]
        fp += r[1]
        fn += r[2]
    return getattr(Counts(tp, fp, fn), metric)


def _check(n_resamples: int, level: float, metric: str) -> None:
    if n_resamples < MIN_RESAMPLES:
        raise ValueError(f"n_resamples must be >= {MIN_RESAMPLES} (SPEC §10.3)")
    if not 0 < level < 1:
        raise ValueError("level must be between 0 and 1")
    if metric not in ("precision", "recall", "f1"):
        raise ValueError(f"unknown metric {metric!r}")


# --- Public API ------------------------------------------------------------------------------

def bootstrap_ci(
    ds: DatasetScore,
    target: str = "micro",
    metric: Metric = "f1",
    *,
    n_resamples: int = MIN_RESAMPLES,
    seed: int = DEFAULT_SEED,
    level: float = 0.95,
) -> BootstrapCI:
    """Percentile bootstrap CI for one system on one dataset, for a field or the micro average."""
    _check(n_resamples, level, metric)
    rows = _per_example(ds, target)
    n = len(rows)
    if n == 0:
        raise ValueError("no examples")
    rng = random.Random(seed)
    values = sorted(_metric(rows, rng.choices(range(n), k=n), metric) for _ in range(n_resamples))
    alpha = 1 - level
    return BootstrapCI(
        target=target,
        metric=metric,
        estimate=_metric(rows, range(n), metric),
        low=percentile(values, alpha / 2),
        high=percentile(values, 1 - alpha / 2),
        level=level,
        n_resamples=n_resamples,
        seed=seed,
    )


def paired_bootstrap(
    a: DatasetScore,
    b: DatasetScore,
    target: str = "micro",
    metric: Metric = "f1",
    *,
    n_resamples: int = MIN_RESAMPLES,
    seed: int = DEFAULT_SEED,
    level: float = 0.95,
) -> PairedResult:
    """Paired bootstrap of A − B. Both must be scored on the same examples, dataset, and mode."""
    _check(n_resamples, level, metric)
    if a.source != b.source or a.mode != b.mode or a.fields != b.fields:
        raise ValueError("systems must be scored on the same dataset, mode, and fields")
    ids_a = [s.id for s in a.examples]
    ids_b = [s.id for s in b.examples]
    if sorted(ids_a) != sorted(ids_b):
        raise ValueError("systems were scored on different examples")
    rows_a = _per_example(a, target)
    order_b = {s.id: i for i, s in enumerate(b.examples)}
    rows_b_all = _per_example(b, target)
    rows_b = [rows_b_all[order_b[i]] for i in ids_a]  # align B to A's example order
    n = len(rows_a)
    if n == 0:
        raise ValueError("no examples")

    rng = random.Random(seed)
    diffs = []
    b_ge_a = 0
    for _ in range(n_resamples):
        idx = rng.choices(range(n), k=n)  # the same draw for both systems
        d = _metric(rows_a, idx, metric) - _metric(rows_b, idx, metric)
        diffs.append(d)
        b_ge_a += d <= 0
    diffs.sort()
    alpha = 1 - level
    return PairedResult(
        target=target,
        metric=metric,
        diff=_metric(rows_a, range(n), metric) - _metric(rows_b, range(n), metric),
        low=percentile(diffs, alpha / 2),
        high=percentile(diffs, 1 - alpha / 2),
        frac_b_ge_a=b_ge_a / n_resamples,
        level=level,
        n_resamples=n_resamples,
        seed=seed,
    )
