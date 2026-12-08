# ==================================================================================================
# Project: Small Local LMs for Clinical Medication Extraction (NLP final project)
# Group:   Celine Isaacs, Swaroop Nayak, Akash Deep Singh, Sebastian Thomas
#
# What it does: Flags extracted values that do not appear in the note, and keeps a copy of the
#               output without them.
# Output: None (library code, imported by other modules).
# Pipeline stage: 5. Ground.
# ==================================================================================================
"""Grounding check (SPEC.md §6 step 5, hard rule: report results with and without ungrounded values).

A value is *grounded* if its normalized form appears in the note. The check is a surface match, not a clinical
one: both the value and the note are reduced to lowercase letters and digits (the same character class that
`eval.normalize.normalize_drug` keeps), so case, punctuation and spacing differences don't matter ("p.o." matches
"PO", "500 mg" matches "500mg"). The match must start and end on a token border of the original note, so "5 mg" is
not grounded by "25 mg" and "po" is not grounded by "pop". Because values are meant to be copied as written
(SPEC §3.1), a value the model rewrote ("twice daily" for "BID") is ungrounded: this is what "hallucination rate"
measures. `status` is a judgment, not a span of text, and is not checked.

What counts: the drug and every dose/route/frequency value each count as one value. An ungrounded drug removes its
whole medication from the grounded output; an ungrounded attribute value removes just that value.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from medext.eval.normalize import normalize_drug
from medext.schema import ATTRIBUTE_FIELDS, ExtractionOutput, Medication


def _keep(char: str) -> bool:
    return "0" <= char <= "9" or "a" <= char <= "z"


@dataclass(frozen=True)
class _Compact:
    text: str  # note reduced to [0-9a-z] (same as normalize_drug)
    starts: frozenset[int]  # indices in `text` where an original token starts
    ends: frozenset[int]  # indices (exclusive) in `text` where an original token ends


def _compact(note: str) -> _Compact:
    kept: list[str] = []
    origin: list[int] = []  # original index of each kept character
    for i, ch in enumerate(note):
        for c in ch.casefold():
            if _keep(c):
                kept.append(c)
                origin.append(i)
    starts = {j for j in range(len(kept)) if j == 0 or origin[j] - origin[j - 1] > 1}
    ends = {j + 1 for j in range(len(kept)) if j == len(kept) - 1 or origin[j + 1] - origin[j] > 1}
    return _Compact("".join(kept), frozenset(starts), frozenset(ends))


def _grounded_in(note: _Compact, value: str) -> bool:
    key = normalize_drug(value)
    if not key:  # nothing but punctuation: cannot be verified
        return False
    pos = note.text.find(key)
    while pos != -1:
        if pos in note.starts and pos + len(key) in note.ends:
            return True
        pos = note.text.find(key, pos + 1)
    return False


def is_grounded(note_text: str, value: str) -> bool:
    return _grounded_in(_compact(note_text), value)


@dataclass(frozen=True)
class UngroundedValue:
    med_index: int  # index in the (merged) output the value came from
    drug: str
    field: str  # "drug" | "dose" | "route" | "frequency"
    value: str


@dataclass
class GroundingResult:
    output: ExtractionOutput  # ungrounded values removed
    ungrounded: list[UngroundedValue] = field(default_factory=list)
    n_values: int = 0  # all checked values: drugs + dose/route/frequency values

    @property
    def n_ungrounded(self) -> int:
        return len(self.ungrounded)

    @property
    def hallucination_rate(self) -> float:
        """Ungrounded values / all extracted values; 0.0 when nothing was extracted."""
        return self.n_ungrounded / self.n_values if self.n_values else 0.0


def ground_output(note_text: str, output: ExtractionOutput) -> GroundingResult:
    note = _compact(note_text)
    kept: list[Medication] = []
    ungrounded: list[UngroundedValue] = []
    n_values = 0
    for index, med in enumerate(output.medications):
        n_values += 1
        drug_ok = _grounded_in(note, med.drug)
        if not drug_ok:
            ungrounded.append(UngroundedValue(index, med.drug, "drug", med.drug))
        values: dict[str, list[str]] = {}
        for f in ATTRIBUTE_FIELDS:
            values[f] = []
            for v in getattr(med, f):
                n_values += 1
                if _grounded_in(note, v):
                    values[f].append(v)
                else:
                    ungrounded.append(UngroundedValue(index, med.drug, f, v))
        if drug_ok:
            kept.append(Medication(drug=med.drug, status=med.status, **values))
    return GroundingResult(ExtractionOutput(medications=kept), ungrounded, n_values)
