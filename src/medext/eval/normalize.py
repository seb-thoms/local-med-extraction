# ==================================================================================================
# Project: Small Local LMs for Clinical Medication Extraction (NLP final project)
# Group:   Celine Isaacs, Swaroop Nayak, Akash Deep Singh, Sebastian Thomas
#
# What it does: All normalization rules used for scoring: case, punctuation, units, standard
#               clinical abbreviations.
# Output: None (library code, imported by other modules).
# Pipeline stage: 7. Evaluate (also used by the rule baseline to merge drug mentions).
# ==================================================================================================
"""All normalization rules for scoring (SPEC.md §10.2, decisions D12–D14). Nowhere else.

- `normalize_drug`: used to match medications, in both modes (D12). Case, punctuation and whitespace only;
  no brand/generic synonyms.
- `normalize_value`: attribute values. `exact` mode only trims; `relaxed` mode maps forms with the **same
  meaning** to one canonical string (abbreviations, spelling, units, number words). Different meanings must
  never collapse ("daily" vs "twice daily", "q.d." vs "q.o.d."), and "p.r.n."/"as needed" is kept (D13).

Rules come from general clinical abbreviation conventions or dev data, never from test-set errors (rule 4).
When adding a rule, add a test for it in tests/eval/test_normalize.py.
"""

from __future__ import annotations

import re
from typing import Literal

Mode = Literal["exact", "relaxed"]
MODES: tuple[str, ...] = ("exact", "relaxed")


# --- Drug names (both modes) -----------------------------------------------------------------

_NON_ALNUM = re.compile(r"[^0-9a-z]+")


def normalize_drug(name: str) -> str:
    """'Neutra-Phos' -> 'neutraphos', 'Ceftriaxone.' -> 'ceftriaxone', '6 MP' -> '6mp'."""
    return _NON_ALNUM.sub("", name.casefold())


# --- Shared text cleanup (relaxed mode) ------------------------------------------------------

_NUMBER_WORDS = {
    "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6",
    "seven": "7", "eight": "8", "nine": "9", "ten": "10", "eleven": "11", "twelve": "12",
}

# Unit / dose-form spellings -> canonical token (whole tokens only).
_UNIT_TOKENS = {
    "mg": "mg", "mgs": "mg", "milligram": "mg", "milligrams": "mg",
    "g": "g", "gm": "g", "gms": "g", "gram": "g", "grams": "g",
    "mcg": "mcg", "mcgs": "mcg", "ug": "mcg", "microgram": "mcg", "micrograms": "mcg",  # µg -> ug in _clean
    "ml": "ml", "mls": "ml", "milliliter": "ml", "milliliters": "ml", "cc": "ml",
    "l": "l", "liter": "l", "liters": "l",
    "meq": "meq",
    "unit": "unit", "units": "unit",
    "tab": "tablet", "tabs": "tablet", "tablet": "tablet", "tablets": "tablet",
    "cap": "capsule", "caps": "capsule", "capsule": "capsule", "capsules": "capsule",
    "puff": "puff", "puffs": "puff",
    "drop": "drop", "drops": "drop", "gtt": "drop", "gtts": "drop",
    "packet": "packet", "packets": "packet",
    "patch": "patch", "patches": "patch",
    "inhalation": "inhalation", "inhalations": "inhalation",
    "spray": "spray", "sprays": "spray",
}


def _clean(value: str) -> str:
    s = value.casefold().strip()
    s = s.replace("µ", "u").replace("μ", "u")  # micro sign / Greek mu -> u (µg -> ug)
    s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", s)  # 1,000 -> 1000
    s = re.sub(r"(?<=\d)(?=[a-z])", " ", s)  # 500mg -> 500 mg
    s = re.sub(r"(?:^|(?<=\s))\.(?=\d)", "0.", s)  # leading decimal: .5 -> 0.5 (but not q.6)
    s = re.sub(r"(\d+\.\d*?)0+\b", r"\1", s)  # trailing decimal zeros: 0.50 -> 0.5, 5.0 -> "5."
    s = re.sub(r"(?<!\d)\.|\.(?!\d)", "", s)  # drop periods except decimal points: p.o. -> po, "5." -> 5
    s = re.sub(r"(?<!\d)-|-(?!\d)", " ", s)  # hyphens except numeric ranges: g-tube -> g tube, 4-6 kept
    s = re.sub(r"[^0-9a-z/\-. ]+", " ", s)  # other punctuation -> space: "(iv" -> " iv"
    tokens = [_NUMBER_WORDS.get(t, t) for t in s.split()]
    return " ".join(tokens)


# --- Field-specific canonical forms (relaxed mode) -------------------------------------------

# Whole-value route synonyms (after _clean).
_ROUTES = {
    "po": "po", "by mouth": "po", "orally": "po", "oral": "po", "per os": "po", "p o": "po",
    "iv": "iv", "intravenous": "iv", "intravenously": "iv", "iv push": "iv push",
    "im": "im", "intramuscular": "im", "intramuscularly": "im",
    "subcut": "subcut", "subcu": "subcut", "subq": "subcut", "sq": "subcut", "sc": "subcut",
    "subcutaneous": "subcut", "subcutaneously": "subcut",
    "sl": "sl", "sublingual": "sl", "sublingually": "sl",
    "ia": "ia", "intra arterial": "ia", "intraarterial": "ia", "intra arterially": "ia",
    "gt": "gt", "g tube": "gt", "per g tube": "gt", "via g tube": "gt", "per gt": "gt",
    "ng": "ng", "nasogastric": "ng", "per ng tube": "ng", "ng tube": "ng",
    "pr": "pr", "per rectum": "pr", "rectally": "pr", "rectal": "pr",
    "topical": "topical", "topically": "topical",
    "inh": "inhaled", "inhaled": "inhaled", "by inhalation": "inhaled",
    "td": "transdermal", "transdermal": "transdermal",
}

# Ordered phrase substitutions for frequency (after _clean). Each maps a same-meaning phrase to one
# canonical token. Longer phrases come first so they are not split by shorter ones.
_N = r"(\d+(?:-\d+)?)"
_FREQUENCY_RULES: list[tuple[re.Pattern[str], str]] = [
    (re.compile(p), r) for p, r in [
        # as needed (kept, D13)
        (r"\b(?:as needed|as necessary|prn)\b", "prn"),
        # every N hours / q N h
        (rf"\b(?:every|q)\s*{_N}\s*(?:hours|hour|hrs|hr|h)\b", r"q\1h"),
        # N times a day / week
        (r"\b(?:twice|2 times)\s+(?:a|per|each)\s+week\b|\b(?:twice|2 times)\s+weekly\b", "2x_weekly"),
        (r"\b(\d+) times\s+(?:a|per|each)\s+week\b|\b(\d+) times\s+weekly\b", r"\1\2x_weekly"),
        (r"\b(?:twice|2 times)\s+(?:a|per|each)\s+day\b|\b(?:twice|2 times) daily\b|\bbid\b", "bid"),
        (r"\b3 times\s+(?:a|per|each)\s+day\b|\b3 times daily\b|\btid\b", "tid"),
        (r"\b4 times\s+(?:a|per|each)\s+day\b|\b4 times daily\b|\bqid\b", "qid"),
        # every other day (before 'every day')
        (r"\b(?:every other day|qod)\b", "qod"),
        # time of day
        (r"\b(?:qhs|at bedtime|every night at bedtime|nightly at bedtime|hs)\b", "qhs"),
        (r"\b(?:qam|every morning|each morning|in the morning)\b", "qam"),
        (r"\b(?:qpm|every evening|each evening|in the evening)\b", "qpm"),
        # weekly
        (r"\b(?:once a week|once weekly|every week|q week|qweek|q weekly|qweekly|weekly)\b", "weekly"),
        # daily
        (r"\b(?:once (?:a|per) day|once daily|1 time (?:a|per) day|every day|each day|per day|"
         r"a day|q day|qday|qd|daily)\b", "daily"),
    ]
]


def _normalize_frequency(s: str) -> str:
    for pattern, repl in _FREQUENCY_RULES:
        s = pattern.sub(repl, s)
    # Word order doesn't change meaning here ("prn q6h" = "q6h prn").
    return " ".join(sorted(s.split()))


def _normalize_dose(s: str) -> str:
    # Token order is kept: sorting could equate "5 mg 10 ml" with "10 mg 5 ml".
    return " ".join(_UNIT_TOKENS.get(t, t) for t in s.split())


def normalize_value(field: str, value: str, mode: Mode) -> str:
    """Normalize one attribute value (`dose`, `route`, `frequency`) for comparison."""
    if mode == "exact":
        return value.strip()
    if mode != "relaxed":
        raise ValueError(f"unknown mode: {mode!r}")
    s = _clean(value)
    if field == "route":
        return _ROUTES.get(s, s)
    if field == "frequency":
        return _normalize_frequency(s)
    if field == "dose":
        return _normalize_dose(s)
    raise ValueError(f"no value normalization for field {field!r}")
