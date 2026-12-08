# ==================================================================================================
# Project: Small Local LMs for Clinical Medication Extraction (NLP final project)
# Group:   Celine Isaacs, Swaroop Nayak, Akash Deep Singh, Sebastian Thomas
#
# What it does: Tests for bootstrap confidence intervals and paired bootstrap.
# Output: Pass/fail test results only; writes nothing outside pytest's temporary folders.
# Pipeline stage: Tests (pytest).
# ==================================================================================================
"""Tests for medext.eval.stats (bootstrap CIs, paired bootstrap)."""

import pytest

from medext.eval.scorer import Counts, DatasetScore, ExampleScore, aggregate
from medext.eval.stats import bootstrap_ci, paired_bootstrap, percentile


def make_ds(rows, ids=None, source="casi_attr", mode="relaxed", fields=("dose",)):
    """DatasetScore from per-example (tp, fp, fn) rows for the given fields (same counts in each field)."""
    fields = list(fields)
    ids = ids or [f"ex{i}" for i in range(len(rows))]
    examples = [
        ExampleScore(id=i, valid=True, counts={f: Counts(*r) for f in fields}) for i, r in zip(ids, rows)
    ]
    per_field, micro = aggregate(examples, fields)
    return DatasetScore(source=source, mode=mode, fields=fields, per_field=per_field, micro=micro,
                        n_examples=len(examples), n_valid=len(examples), examples=examples)


# The toy table from the explanation: real total TP 7, FP 2, FN 4 -> F1 = 14/20.
TOY = [(2, 0, 0), (1, 1, 1), (0, 0, 2), (3, 1, 0), (1, 0, 1)]


def test_percentile_interpolates():
    v = [0.0, 1.0, 2.0, 3.0, 4.0]
    assert percentile(v, 0.0) == 0.0
    assert percentile(v, 1.0) == 4.0
    assert percentile(v, 0.5) == 2.0
    assert percentile(v, 0.125) == pytest.approx(0.5)


def test_estimate_is_the_real_score():
    ci = bootstrap_ci(make_ds(TOY), "dose")
    assert ci.estimate == pytest.approx(0.70)
    assert ci.low <= ci.estimate <= ci.high
    assert (ci.n_resamples, ci.level) == (1000, 0.95)


def test_micro_sums_fields():
    ds = make_ds(TOY, fields=("dose", "route"))
    assert bootstrap_ci(ds, "micro").estimate == pytest.approx(0.70)  # same counts in both fields
    with pytest.raises(ValueError):
        bootstrap_ci(ds, "status")


def test_same_seed_same_result_and_seed_is_reported():
    ds = make_ds(TOY * 10)
    a, b = bootstrap_ci(ds, "dose", seed=1), bootstrap_ci(ds, "dose", seed=1)
    assert a == b and a.seed == 1
    assert bootstrap_ci(ds, "dose", seed=2) != a


def test_identical_examples_give_zero_width():
    ci = bootstrap_ci(make_ds([(1, 1, 0)] * 20), "dose")
    assert ci.low == ci.high == ci.estimate == pytest.approx(2 / 3)


def test_more_examples_narrower_interval():
    small = bootstrap_ci(make_ds(TOY), "dose")
    large = bootstrap_ci(make_ds(TOY * 20), "dose")
    assert (large.high - large.low) < (small.high - small.low)


def test_other_metrics():
    ds = make_ds(TOY)
    assert bootstrap_ci(ds, "dose", "precision").estimate == pytest.approx(7 / 9)
    assert bootstrap_ci(ds, "dose", "recall").estimate == pytest.approx(7 / 11)


@pytest.mark.parametrize("kwargs", [{"n_resamples": 999}, {"level": 1.0}, {"metric": "accuracy"}])
def test_bad_arguments(kwargs):
    with pytest.raises(ValueError):
        bootstrap_ci(make_ds(TOY), "dose", **kwargs)


# --- Paired ----------------------------------------------------------------------------------

def test_paired_identical_systems():
    r = paired_bootstrap(make_ds(TOY), make_ds(TOY), "dose")
    assert r.diff == r.low == r.high == 0
    assert r.frac_b_ge_a == 1.0 and not r.significant


def test_paired_a_never_worse_and_better_on_half():
    a = make_ds([(2, 0, 0)] * 30)
    b = make_ds([(1, 1, 1)] * 15 + [(2, 0, 0)] * 15)
    r = paired_bootstrap(a, b, "dose")
    assert r.diff > 0 and r.low > 0 and r.significant
    assert r.frac_b_ge_a == 0.0


def test_paired_aligns_by_id():
    ids = [f"ex{i}" for i in range(5)]
    a = make_ds(TOY, ids=ids)
    b = make_ds(list(reversed(TOY)), ids=list(reversed(ids)))  # same per-id counts, different order
    r = paired_bootstrap(a, b, "dose")
    assert r.diff == r.low == r.high == 0


def test_paired_rejects_mismatches():
    a = make_ds(TOY)
    with pytest.raises(ValueError, match="different examples"):
        paired_bootstrap(a, make_ds(TOY, ids=[f"x{i}" for i in range(5)]), "dose")
    with pytest.raises(ValueError, match="same dataset"):
        paired_bootstrap(a, make_ds(TOY, mode="exact"), "dose")
    with pytest.raises(ValueError, match="same dataset"):
        paired_bootstrap(a, make_ds(TOY, source="casi_status"), "dose")
