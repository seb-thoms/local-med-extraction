# ==================================================================================================
# Project: Small Local LMs for Clinical Medication Extraction (NLP final project)
# Group:   Celine Isaacs, Swaroop Nayak, Akash Deep Singh, Sebastian Thomas
#
# What it does: Builds the rule baseline's drug-name list from the openFDA NDC download plus CASI
#               dev drug names.
# Output: data/lexicons/rules_lexicon.txt (gitignored).
# Pipeline stage: Setup for the rule baseline (E3); run once before scripts/run_rules.py.
# ==================================================================================================
"""Build the rule baseline's drug lexicon from the openFDA NDC download + CASI dev gold (SPEC §7, D21).

    python scripts/build_rules_lexicon.py [--ndc PATH] [--out PATH]

Output goes under data/ (gitignored). Logic lives in medext.backends.lexicon.
"""

import argparse
import sys

from medext.backends.lexicon import DEFAULT_LEXICON, DEFAULT_NDC_JSON, build_file


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ndc", default=DEFAULT_NDC_JSON, help="openFDA drug-ndc JSON (downloaded by hand)")
    ap.add_argument("--out", default=DEFAULT_LEXICON, help="where to write the lexicon")
    args = ap.parse_args()
    try:
        summary = build_file(args.ndc, args.out)
    except FileNotFoundError as e:
        print(f"missing input: {e}", file=sys.stderr)
        return 1
    print(f"{summary['n_names']} names ({summary['n_fda']} FDA + {summary['n_dev_supplement']} dev supplement)")
    print(f"dev supplement: {summary['dev_supplement']}")
    print(f"wrote {summary['path']}\nsha256 {summary['sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
