# ==================================================================================================
# Project: Small Local LMs for Clinical Medication Extraction (NLP final project)
# Group:   Celine Isaacs, Swaroop Nayak, Akash Deep Singh, Sebastian Thomas
#
# What it does: Groups the extraction pipeline: chunk -> extract -> parse -> merge -> ground ->
#               save.
# Output: None (library code, imported by other modules).
# Pipeline stage: 2-6. Extraction pipeline.
# ==================================================================================================
"""Pipeline (SPEC.md §6): chunk -> extract -> parse -> merge -> ground -> save.

Rule (hard rule 4 / SPEC §2.4): nothing in this package loads datasets. It works on `Example` objects handed to it,
so prompt and few-shot code can never reach test data through here. Dataset loading lives in `scripts/`.
"""
