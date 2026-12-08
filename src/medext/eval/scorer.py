# ==================================================================================================
# Project: Small Local LMs for Clinical Medication Extraction (NLP final project)
# Group:   Celine Isaacs, Swaroop Nayak, Akash Deep Singh, Sebastian Thomas
#
# What it does: Matches predicted medications to gold ones and counts precision, recall and F1 per
#               field.
# Output: None (library code, imported by other modules).
# Pipeline stage: 7. Evaluate.
# ==================================================================================================
"""Scorer: compares system output with gold (SPEC.md §10.1, decisions D4, D5, D12–D14).

Same code for every system; there is no system-specific logic here (hard rule 5).

Per example:
1. Group predicted medications by normalized drug name (duplicates merged, values unioned).
2. Match each group to a gold medication whose `names` contain the same normalized drug name, preferring a
   gold medication not yet matched; otherwise the first match in gold order. Groups matching the same gold
   medication are merged (D4), e.g. "Zofran" and "Ondansetron" when gold lists both as aliases.
3. Count, for each field in the example's `gold_fields`:
   - drug:      matched gold = TP; unmatched gold = FN; unmatched prediction group = FP
   - dose/route/frequency: sets of normalized values. Matched: TP = both, FP = predicted only,
                FN = gold only. Unmatched prediction: all values FP. Unmatched gold: all values FN.
   - status:    matched and all merged predictions agree with gold = TP; otherwise FP + FN.
                Unmatched prediction = FP; unmatched gold = FN.
Invalid output (`prediction is None`) is scored as an empty prediction and counted in the valid-output rate.

Drug matching always uses `normalize_drug` (D12). The mode (`exact` / `relaxed`) applies to attribute values.
Metrics are computed from summed counts (micro), never averaged per example.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

from medext.eval.normalize import Mode, normalize_drug, normalize_value
from medext.schema import ATTRIBUTE_FIELDS, SCORED_FIELDS, Example, ExtractionOutput


# --- Counts and metrics ----------------------------------------------------------------------

@dataclass
class Counts:
    tp: int = 0
    fp: int = 0
    fn: int = 0

    def __iadd__(self, other: Counts) -> Counts:
        self.tp += other.tp
        self.fp += other.fp
        self.fn += other.fn
        return self

    @property
    def precision(self) -> float:
        # 0.0 when undefined (no predictions). Reported counts make this visible.
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else 0.0

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else 0.0

    @property
    def f1(self) -> float:
        denom = 2 * self.tp + self.fp + self.fn
        return 2 * self.tp / denom if denom else 0.0


@dataclass
class ExampleScore:
    id: str
    valid: bool
    counts: dict[str, Counts]  # one entry per field in the example's gold_fields
    missed_gold: list[str] = field(default_factory=list)  # first gold name of each unmatched gold medication
    extra_pred: list[str] = field(default_factory=list)  # drug of each unmatched prediction group


@dataclass
class DatasetScore:
    source: str
    mode: Mode
    fields: list[str]
    per_field: dict[str, Counts]
    micro: Counts  # summed over all scored fields
    n_examples: int
    n_valid: int
    examples: list[ExampleScore]  # kept for bootstrap and error analysis

    @property
    def valid_output_rate(self) -> float:
        return self.n_valid / self.n_examples if self.n_examples else 0.0


# --- Per-example scoring ---------------------------------------------------------------------

@dataclass
class _PredGroup:
    drug: str  # first spelling seen, for error analysis
    values: dict[str, set[str]]
    statuses: set[str]


def _group_predictions(prediction: ExtractionOutput | None, mode: Mode) -> dict[str, _PredGroup]:
    groups: dict[str, _PredGroup] = {}
    if prediction is None:
        return groups
    for med in prediction.medications:
        key = normalize_drug(med.drug)
        if not key:  # e.g. drug = "---": cannot match anything, but still a false positive
            key = f"\x00{len(groups)}"
        g = groups.setdefault(key, _PredGroup(med.drug, {f: set() for f in ATTRIBUTE_FIELDS}, set()))
        for f in ATTRIBUTE_FIELDS:
            g.values[f].update(normalize_value(f, v, mode) for v in getattr(med, f))
        g.statuses.add(med.status)
    return groups


def score_example(example: Example, prediction: ExtractionOutput | None, mode: Mode) -> ExampleScore:
    fields = list(example.gold_fields)
    gold = example.gold.medications
    gold_keys = [{normalize_drug(n) for n in g.names} for g in gold]
    gold_values = [
        {f: {normalize_value(f, v, mode) for v in getattr(g, f)} for f in ATTRIBUTE_FIELDS} for g in gold
    ]

    # Match prediction groups to gold medications.
    matched: dict[int, list[_PredGroup]] = {}
    unmatched: list[_PredGroup] = []
    for key, group in _group_predictions(prediction, mode).items():
        candidates = [i for i, keys in enumerate(gold_keys) if key in keys]
        if not candidates:
            unmatched.append(group)
            continue
        free = [i for i in candidates if i not in matched]
        matched.setdefault((free or candidates)[0], []).append(group)

    counts = {f: Counts() for f in fields}
    for i, g in enumerate(gold):
        groups = matched.get(i)
        if "drug" in counts:
            counts["drug"] += Counts(tp=1) if groups else Counts(fn=1)
        for f in ATTRIBUTE_FIELDS:
            if f not in counts:
                continue
            gv = gold_values[i][f]
            pv = set().union(*(grp.values[f] for grp in groups)) if groups else set()
            counts[f] += Counts(tp=len(gv & pv), fp=len(pv - gv), fn=len(gv - pv))
        if "status" in counts:
            statuses = set().union(*(grp.statuses for grp in groups)) if groups else set()
            if not groups:
                counts["status"] += Counts(fn=1)
            elif statuses == {g.status}:
                counts["status"] += Counts(tp=1)
            else:
                counts["status"] += Counts(fp=1, fn=1)

    for grp in unmatched:
        if "drug" in counts:
            counts["drug"] += Counts(fp=1)
        for f in ATTRIBUTE_FIELDS:
            if f in counts:
                counts[f] += Counts(fp=len(grp.values[f]))
        if "status" in counts:
            counts["status"] += Counts(fp=1)

    return ExampleScore(
        id=example.id,
        valid=prediction is not None,
        counts=counts,
        missed_gold=[g.names[0] for i, g in enumerate(gold) if i not in matched],
        extra_pred=[grp.drug for grp in unmatched],
    )


# --- Dataset scoring -------------------------------------------------------------------------

def aggregate(scores: Iterable[ExampleScore], fields: list[str]) -> tuple[dict[str, Counts], Counts]:
    """Sum per-example counts into per-field and micro totals (also used by the bootstrap)."""
    per_field = {f: Counts() for f in fields}
    micro = Counts()
    for s in scores:
        for f in fields:
            per_field[f] += s.counts[f]
            micro += s.counts[f]
    return per_field, micro


def score_dataset(
    examples: list[Example],
    predictions: Mapping[str, ExtractionOutput | None],
    mode: Mode,
) -> DatasetScore:
    """Score one system on one dataset.

    `predictions` maps example id -> parsed output, or None if the output was invalid. It must cover exactly
    the given examples. All examples must come from one source with the same gold_fields: datasets are never
    pooled (D5).
    """
    if not examples:
        raise ValueError("no examples to score")
    sources = {e.source for e in examples}
    if len(sources) != 1:
        raise ValueError(f"examples come from several sources {sorted(sources)}; score each dataset separately")
    field_sets = {tuple(e.gold_fields) for e in examples}
    if len({frozenset(fs) for fs in field_sets}) != 1:
        raise ValueError(f"examples have different gold_fields: {sorted(field_sets)}")
    ids = [e.id for e in examples]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate example ids")
    missing = set(ids) - set(predictions)
    extra = set(predictions) - set(ids)
    if missing or extra:
        raise ValueError(f"prediction ids don't match examples: {len(missing)} missing, {len(extra)} extra")

    fields = [f for f in SCORED_FIELDS if f in examples[0].gold_fields]
    scores = [score_example(e, predictions[e.id], mode) for e in examples]
    per_field, micro = aggregate(scores, fields)
    return DatasetScore(
        source=examples[0].source,
        mode=mode,
        fields=fields,
        per_field=per_field,
        micro=micro,
        n_examples=len(scores),
        n_valid=sum(s.valid for s in scores),
        examples=scores,
    )
