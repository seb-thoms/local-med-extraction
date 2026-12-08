# ==================================================================================================
# Project: Small Local LMs for Clinical Medication Extraction (NLP final project)
# Group:   Celine Isaacs, Swaroop Nayak, Akash Deep Singh, Sebastian Thomas
#
# What it does: Writes a pre-filled file of CASI dev examples for a person to complete as few-shot
#               prompt examples.
# Output: data/processed/fewshot_skeleton.json (gitignored).
# Pipeline stage: Prompt preparation (one-off); its completed result is
#                 src/medext/prompts/fewshot_gold.json.
# ==================================================================================================
"""Write a pre-filled few-shot gold file for a human to complete (SPEC.md §13).

    python scripts/make_fewshot_skeleton.py            # -> data/processed/fewshot_skeleton.json

Needs the CASI files (data/DATA.md). The output holds CASI note text for reference, so it goes under data/
(gitignored) and must never be committed. After completing it (see the `_comment` key in the file), save the
result as src/medext/prompts/fewshot_gold.json.
"""

import json
import sys
from pathlib import Path

from medext.data.dev import dev_pool
from medext.prompts.fewshot import skeleton

OUT = Path(__file__).resolve().parents[1] / "data" / "processed" / "fewshot_skeleton.json"


def main() -> int:
    pool = dev_pool()  # dev only, quarantine excluded
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(skeleton(pool), indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {OUT} ({len(pool)} dev examples). Complete it, then save it as src/medext/prompts/fewshot_gold.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
