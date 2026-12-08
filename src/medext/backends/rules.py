# ==================================================================================================
# Project: Small Local LMs for Clinical Medication Extraction (NLP final project)
# Group:   Celine Isaacs, Swaroop Nayak, Akash Deep Singh, Sebastian Thomas
#
# What it does: Rule-based baseline: medSpaCy drug detection, regex for dose/route/frequency,
#               context rules for status.
# Output: None (library code, imported by other modules).
# Pipeline stage: 3. Extract (model backends) (rule baseline, E3).
# ==================================================================================================
"""Rule-based baseline (SPEC.md §7): medSpaCy drug detection + regex attributes + ConText-style status.

Implements the shared `Extractor` interface (`backends/base.py`): `RulesExtractor.extract(text, config) -> ExtractResult`.
No network, no model. The drug lexicon is a generated file (`backends/lexicon.py`, D21), never part of the repo.
Rules are developed on the CASI dev split only (medext.data.dev.dev_pool) and frozen before any test scoring.
Values are returned as written in the note; normalization happens only in eval/normalize.py.
"""

from __future__ import annotations

import os
import re
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

import spacy
from loguru import logger
from medspacy.context import ConTextRule
from medspacy.target_matcher import TargetRule

from medext.backends.base import ExtractConfig, ExtractResult
from medext.backends.lexicon import DEFAULT_LEXICON, NAME_SUFFIXES, file_sha256, read_names
from medext.eval.normalize import normalize_drug
from medext.schema import ExtractionOutput, Medication

logger.disable("PyRuSH")  # PyRuSH logs every token at DEBUG

RULES_VERSION = "rules-v1"
LEXICON_ENV = "MEDEXT_DRUG_LEXICON"


# --- Attribute patterns -----------------------------------------------------------------------

_UNITS = (
    r"mg|mcg|micrograms?|µg|gm|gms|g|grams?|ml|cc|l|units?|iu|meq|tablets?|tabs?|capsules?|caps?|"
    r"packets?|puffs?|drops?|gtts?|patch(?:es)?|sprays?|inhalations?|%"
)
_NUM = r"\d+(?:[.,]\d+)?(?:\s*(?:-|to)\s*\d+(?:[.,]\d+)?)?"
# "500 mg", "10 ml", "300 mg 2 tablets" (strength + dosage kept together, SPEC D6 / CASI style)
_DOSE = re.compile(
    rf"(?<![\w.]){_NUM}\s*(?:{_UNITS})\b(?:\s+{_NUM}\s*(?:tablets?|tabs?|capsules?|caps?)\b)?", re.I
)

_ROUTE = re.compile(
    r"(?<![\w.])(?:p\.\s?o\.?|po|by mouth|orally|per os|i\.\s?v\.?(?:\s?p\.?b\.?)?|iv|intravenous(?:ly)?|"
    r"i\.\s?m\.?|im|intramuscular(?:ly)?|s\.\s?c\.?|sq|subq|subcutaneous(?:ly)?|s\.\s?l\.?|sublingual(?:ly)?|"
    r"p\.\s?r\.?|pr|rectally|topical(?:ly)?|inhaled|nebulized|n\.\s?g\.?(?:\s?t\.?)?|ng|g[\s-]?tube|"
    r"intrathecal(?:ly)?)(?![\w])",
    re.I,
)
_PRN = r"(?:\s+(?:p\.\s?r\.\s?n\.?|prn|as needed))?"
_FREQ = re.compile(
    r"(?<![\w.])(?:"
    r"q\.?\s?d\.?|qd|b\.\s?i\.\s?d\.?|bid|t\.\s?i\.\s?d\.?|tid|q\.\s?i\.\s?d\.?|qid|"
    r"q\.\s?h\.\s?s\.?|qhs|q\.\s?a\.\s?m\.?|qam|q\.\s?p\.\s?m\.?|qpm|q\.\s?o\.\s?d\.?|qod|q\.\s?a\.\s?c\.?|"
    r"q\.?\s?\d+(?:\s?-\s?\d+)?\s?(?:h|hr|hrs|hours?)\b\.?|"
    r"every\s+\d+(?:\s?-\s?\d+)?\s+(?:hours?|hrs?|days?|weeks?)|"
    r"every\s+(?:other\s+day|day|night|morning|evening|week|month)|"
    r"(?:once|twice|one|two|three|four)\s+(?:times?\s+)?(?:a|per)\s+(?:day|week|month)|"
    r"(?:once|twice|two times|three times|four times)\s+(?:daily|weekly|monthly)|"
    r"daily|nightly|weekly|monthly|at\s+bedtime|before\s+meals|with\s+meals"
    rf"){_PRN}|"
    r"(?<![\w.])(?:p\.\s?r\.\s?n\.?|prn|as needed)",
    re.I,
)

# --- Status cues (ConText-style; direction and scope are per cue) ------------------------------

# FORWARD: cue before the drug ("switched from dapsone"); BACKWARD: cue after ("Timentin was discontinued").
# Scope is the maximum number of tokens the cue reaches; 0 means "no limit" (sentence end).
_DISCONTINUED_CUES = [
    ("switched from", "FORWARD", 2), ("changed from", "FORWARD", 2), ("stopped", "FORWARD", 2),
    ("discontinue", "FORWARD", 2), ("discontinued", "FORWARD", 2), ("d/c", "FORWARD", 2),
    ("hold", "FORWARD", 2), ("held", "FORWARD", 2), ("weaned off", "FORWARD", 3), ("off of", "FORWARD", 2),
    ("discontinued", "BACKWARD", 6), ("was stopped", "BACKWARD", 6), ("were stopped", "BACKWARD", 6),
    ("was held", "BACKWARD", 6), ("then discontinue", "BACKWARD", 6),
    ("switched to", "BACKWARD", 8), ("changed to", "BACKWARD", 8),
]
_NEITHER_CUES = [
    ("allergic to", "FORWARD", 4), ("allergy to", "FORWARD", 4), ("allergies", "FORWARD", 6),
    ("no known", "FORWARD", 3), ("denies", "FORWARD", 3), ("no history of", "FORWARD", 3),
    ("not on", "FORWARD", 3), ("refused", "FORWARD", 2), ("would consider", "FORWARD", 3),
    ("consider starting", "FORWARD", 3), ("recommend starting", "FORWARD", 3), ("may start", "FORWARD", 2),
]


class LexiconNotFound(FileNotFoundError):
    """The generated drug lexicon is missing (it is built from downloaded data, not shipped with the repo)."""


def lexicon_path() -> Path:
    return Path(os.environ.get(LEXICON_ENV, DEFAULT_LEXICON))


@lru_cache(maxsize=1)
def _lexicon() -> tuple[str, ...]:
    path = lexicon_path()
    if not path.exists():
        raise LexiconNotFound(
            f"drug lexicon not found at {path}. Build it with `python scripts/build_rules_lexicon.py` "
            f"(needs the openFDA NDC download, see data/DATA.md) or point ${LEXICON_ENV} at a lexicon file."
        )
    return read_names(path)


@lru_cache(maxsize=1)
def _nlp():
    nlp = spacy.blank("en")
    nlp.add_pipe("medspacy_pyrush")
    nlp.add_pipe("medspacy_target_matcher").add([TargetRule(n, "DRUG") for n in _lexicon()])
    ctx = nlp.add_pipe("medspacy_context", config={"rules": None})
    rules = []
    for cat, cues in (("DISCONTINUED", _DISCONTINUED_CUES), ("NEITHER", _NEITHER_CUES)):
        for text, direction, scope in cues:
            kw = {"max_scope": scope} if scope else {}
            rules.append(ConTextRule(text, cat, direction=direction, **kw))
    ctx.add(rules)
    return nlp


def _unique(values: list[str]) -> list[str]:
    seen, out = set(), []
    for v in values:
        key = re.sub(r"\s+", " ", v.casefold()).strip(" .,;")
        if key not in seen:
            seen.add(key)
            out.append(v.strip(" ,;"))
    return out


def _clean(match: re.Match) -> str:
    return re.sub(r"\s+", " ", match.group(0)).strip(" ,;")


def _attributes(text: str, start: int, end: int, prev_end: int, next_start: int) -> dict[str, list[str]]:
    """Dose/route/frequency for the drug mention at text[start:end]: the span up to the next drug mention
    or sentence end (capped), plus a dose written just before the drug ("25 gm of Tylenol")."""
    after = text[end:next_start]
    # Stop at a list-item boundary ("... q.i.d. 10. Nystatin") or a sentence break, whichever is first.
    cut = re.search(r"\s\d{1,2}\.\s+[A-Z]|\.\s+[A-Z]|[;\n]", after)
    after = after[: cut.start() + 1] if cut else after
    after = after[:160]
    # A dose written right before the next drug ("1250 mg of Benadryl") belongs to that drug.
    after = re.sub(rf"{_NUM}\s*(?:{_UNITS})\b\s+(?:of\s+)?$", "", after, flags=re.I)

    values = {
        "dose": [_clean(m) for m in _DOSE.finditer(after)],
        "route": [_clean(m) for m in _ROUTE.finditer(after)],
        "frequency": [_clean(m) for m in _FREQ.finditer(after)],
    }
    before = text[max(prev_end, start - 40):start]
    pre = re.search(rf"({_NUM}\s*(?:{_UNITS})\b)\s+(?:of\s+)?$", before, re.I)
    if pre and not values["dose"]:
        values["dose"].append(pre.group(1).strip())
    return {k: _unique(v) for k, v in values.items()}


def _status(ent) -> str:
    cats = {m.category for m in ent._.modifiers}
    if "NEITHER" in cats:
        return "neither"
    if "DISCONTINUED" in cats:
        return "discontinued"
    return "active"


# "This was discontinued." refers to the last drug of the previous sentence.
_STOP_SENTENCE = re.compile(
    r"^\W*(?:this|it|that|they|these)\b[^.]{0,20}\b(?:discontinued|stopped|held|d/c'?d)\b", re.I
)


def _extend_name(doc, ent) -> tuple[int, int]:
    """Character span of the drug mention, extended by an adjacent suffix token such as 'IR' or 'SS'."""
    nxt = doc[ent.end] if ent.end < len(doc) else None
    if nxt is not None and nxt.text in NAME_SUFFIXES and nxt.idx == ent.end_char + 1:
        return ent.start_char, nxt.idx + len(nxt.text)
    return ent.start_char, ent.end_char


def _sentence_referents(doc, ents) -> set[int]:
    """Indices of entities discontinued by a following 'This was discontinued.' sentence."""
    out = set()
    sents = list(doc.sents)
    for prev, cur in zip(sents, sents[1:]):
        if _STOP_SENTENCE.match(cur.text):
            idx = [i for i, e in enumerate(ents) if e.start_char >= prev.start_char and e.end_char <= prev.end_char]
            if idx:
                out.add(idx[-1])
    return out


def extract_medications(text: str) -> list[Medication]:
    doc = _nlp()(text)
    ents = list(doc.ents)
    stopped_by_reference = _sentence_referents(doc, ents)
    merged: dict[str, dict] = {}
    for i, ent in enumerate(ents):
        prev_end = ents[i - 1].end_char if i else 0
        next_start = ents[i + 1].start_char if i + 1 < len(ents) else len(text)
        start, end = _extend_name(doc, ent)
        attrs = _attributes(text, start, end, prev_end, next_start)
        status = "discontinued" if i in stopped_by_reference else _status(ent)
        name = text[start:end]
        key = normalize_drug(name)
        if key not in merged:
            merged[key] = {"drug": name, "status": status, **{k: list(v) for k, v in attrs.items()}}
            continue
        m = merged[key]
        for k, v in attrs.items():
            m[k] = _unique(m[k] + v)
        # A later discontinuation/non-active mention outranks an earlier "active" one.
        if m["status"] == "active":
            m["status"] = status
    return [Medication(**m) for m in merged.values()]


class RulesExtractor:
    """The rule-based baseline as a system: same `Extractor` interface as the prompted LLM extractors."""

    def describe(self) -> dict[str, Any]:
        path = lexicon_path()
        _lexicon()  # fail early, with the build instructions, if the lexicon is missing
        return {
            "system": "rules",
            "model": None,
            "quantization": None,
            "prompt_version": RULES_VERSION,  # rules version; the lexicon hash below changes the run fingerprint
            "prompt_hash": file_sha256(path),
            "lexicon_path": path.name,
            "prompting": None,
            "stage": None,
        }

    def extract(self, text: str, config: ExtractConfig | None = None) -> ExtractResult:
        """`config` is accepted for interface parity and unused (no model, no seed)."""
        t0 = time.perf_counter()
        output = ExtractionOutput(medications=extract_medications(text))
        return ExtractResult(output=output, raw=output.model_dump_json(), latency_s=time.perf_counter() - t0)
