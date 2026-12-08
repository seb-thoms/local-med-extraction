# ==================================================================================================
# Project: Small Local LMs for Clinical Medication Extraction (NLP final project)
# Group:   Celine Isaacs, Swaroop Nayak, Akash Deep Singh, Sebastian Thomas
#
# What it does: Builds and reads the drug-name list used by the rule baseline.
# Output: The lexicon file, when called by scripts/build_rules_lexicon.py.
# Pipeline stage: 3. Extract (model backends) (rule baseline, E3).
# ==================================================================================================
"""Drug-name lexicon for the rule-based baseline (SPEC.md §7, D21).

Built offline from two sources and written to a plain text file (one name per line, `#` comments):

1. **openFDA NDC directory** (public, downloaded by hand): human *prescription* products only. Names come from
   `brand_name_base`, `generic_name` and `active_ingredients`, with salt/form words removed.
2. **CASI dev supplement**: gold drug names from the usable CASI dev snippets (`medext.data.dev.dev_pool`) that
   the FDA names do not cover (mostly retired brands such as Timentin and abbreviations such as "6 MP").
   The baseline is developed on dev only (hard rule 4); no test or restricted data is used anywhere.

The generated file lives under `data/` (gitignored), never in Git. Run `python scripts/build_rules_lexicon.py`.
RxNorm access was not granted in time and DrugBank's open vocabulary was evaluated and dropped (D21).
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable
from pathlib import Path

from medext.eval.normalize import normalize_drug

LEXICON_VERSION = "lex-v1"
REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_NDC_JSON = REPO_ROOT / "data" / "fda_ndc" / "drug-ndc-0001-of-0001.json"
DEFAULT_LEXICON = REPO_ROOT / "data" / "lexicons" / "rules_lexicon.txt"

# Release-form / formulation suffixes that CASI keeps inside the drug name ("OxyContin IR", "Bactrim SS").
NAME_SUFFIXES = frozenset({"IR", "ER", "XR", "SR", "CR", "XL", "SS", "DS", "PM", "LA", "DR", "CD"})

PRESCRIPTION = "HUMAN PRESCRIPTION DRUG"  # OTC products added false positives on dev (creatinine, x-ray, ...)

# Salt, form and packaging words removed from FDA generic names ("Vincristine Sulfate" -> "Vincristine").
_SALTS = re.compile(
    r"\b(?:hydrochloride|hcl|sulfate|sodium|potassium|calcium|phosphate|acetate|maleate|mesylate|tartrate|"
    r"succinate|citrate|bromide|chloride|besylate|fumarate|hydrobromide|nitrate|disodium|dihydrate|"
    r"monohydrate|anhydrous|injection|tablets?|capsules?)\b",
    re.I,
)
# Ordinary words that occur as FDA product names or generic-name fragments and are not drugs in running text.
STOPLIST = frozenset(
    """oral complete control cycle pain relief cold allergy sleep energy focus water vitamin extra strength daily
    night day plus kids natural sensitive clear fresh pure gentle ultra active advanced original maximum regular
    sterile topical liquid cream ointment lotion patch spray gel""".split()
)
MAX_WORDS = 3
MIN_CHARS = 4


def _strip_salts(name: str) -> str:
    return re.sub(r"\s+", " ", _SALTS.sub(" ", name)).strip(" ,-")


def _usable(name: str) -> bool:
    """Filter for FDA-derived names only (the dev supplement is exempt: gold names are what they are)."""
    return (
        len(name) >= MIN_CHARS
        and len(name.split()) <= MAX_WORDS
        and not re.search(r"[\d,()\[\]/%]", name)
        and name.casefold() not in STOPLIST
    )


def fda_names(records: Iterable[dict]) -> list[str]:
    """Candidate names from NDC records: prescription brand names, generic names and active ingredients."""
    out: list[str] = []
    for rec in records:
        if rec.get("product_type") != PRESCRIPTION:
            continue
        candidates = [rec.get("brand_name_base")]
        candidates.append(_strip_salts(rec["generic_name"]) if rec.get("generic_name") else None)
        candidates += [_strip_salts(a["name"]) for a in rec.get("active_ingredients") or [] if a.get("name")]
        out += [c for c in candidates if c and _usable(c)]
    return out


def dev_supplement(dev_names: Iterable[str], covered: set[str]) -> list[str]:
    """Dev gold names not covered by the FDA names (`covered` = their normalized keys).

    A name that is only a covered name plus a release-form suffix ("OxyContin IR") is covered too: the baseline
    attaches such suffixes itself."""
    out: list[str] = []
    for name in dev_names:
        parts = name.split()
        base = " ".join(parts[:-1]) if len(parts) > 1 and parts[-1] in NAME_SUFFIXES else None
        if normalize_drug(name) in covered or (base and normalize_drug(base) in covered):
            continue
        out.append(name)
    return out


def _by_key(names: Iterable[str]) -> dict[str, str]:
    """One spelling per normalized name, chosen independently of input order: not all-caps first, then alphabetical."""
    groups: dict[str, set[str]] = {}
    for n in names:
        groups.setdefault(normalize_drug(n), set()).add(n)
    return {k: min(v, key=lambda n: (n.isupper(), n)) for k, v in groups.items()}


def build_lexicon(records: Iterable[dict], dev_names: Iterable[str]) -> tuple[list[str], dict]:
    """(names, stats). Names are deduplicated by normalized form and sorted, so the output is deterministic."""
    fda = _by_key(fda_names(records))
    supplement = _by_key(dev_supplement(dev_names, set(fda)))
    merged = {**fda, **supplement}
    names = [merged[k] for k in sorted(merged)]
    return names, {"n_fda": len(fda), "n_dev_supplement": len(supplement), "dev_supplement": sorted(supplement.values())}


def render(names: list[str], header: dict) -> str:
    lines = [
        "# Drug-name lexicon for the rule-based baseline (SPEC §7, D21). Generated file: do not edit, do not commit.",
        *(f"# {k}: {v}" for k, v in header.items()),
    ]
    return "\n".join(lines + names) + "\n"


def read_names(path: Path) -> tuple[str, ...]:
    lines = (ln.strip() for ln in path.read_text(encoding="utf-8").splitlines())
    return tuple(ln for ln in lines if ln and not ln.startswith("#"))


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_file(ndc_json: Path, out: Path) -> dict:
    """Read the NDC JSON and the CASI dev gold, write the lexicon file, return a summary."""
    from medext.data.dev import dev_pool

    payload = json.loads(Path(ndc_json).read_text(encoding="utf-8"))
    dev_names = sorted({n for ex in dev_pool() for med in ex.gold.medications for n in med.names})
    names, stats = build_lexicon(payload["results"], dev_names)
    header = {
        "version": LEXICON_VERSION,
        "source": "openFDA NDC directory, human prescription products",
        "ndc_last_updated": payload.get("meta", {}).get("last_updated"),
        "ndc_products": len(payload["results"]),
        "fda_names": stats["n_fda"],
        "dev_supplement_names": stats["n_dev_supplement"],
        "dev_supplement": "; ".join(stats["dev_supplement"]),
    }
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render(names, header), encoding="utf-8", newline="\n")
    return {**stats, "n_names": len(names), "path": str(out), "sha256": file_sha256(out)}
