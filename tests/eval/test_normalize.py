# ==================================================================================================
# Project: Small Local LMs for Clinical Medication Extraction (NLP final project)
# Group:   Celine Isaacs, Swaroop Nayak, Akash Deep Singh, Sebastian Thomas
#
# What it does: Tests for the normalization rules (same meaning -> equal, different meaning ->
#               different).
# Output: Pass/fail test results only; writes nothing outside pytest's temporary folders.
# Pipeline stage: Tests (pytest).
# ==================================================================================================
"""Tests for medext.eval.normalize: same meaning -> equal, different meaning -> different (D12–D14)."""

import pytest

from medext.eval.normalize import normalize_drug, normalize_value


def same(field, a, b, mode="relaxed"):
    return normalize_value(field, a, mode) == normalize_value(field, b, mode)


# --- Drug names (D12) ----------------------------------------------------------------------------

@pytest.mark.parametrize("a, b", [
    ("Neutra-Phos", "neutraphos"),
    ("Ceftriaxone.", "ceftriaxone"),
    ("6 MP", "6-MP"),
    ("Bactrim SS", "bactrim ss"),
    ("COUMADIN", "Coumadin"),
])
def test_drug_same(a, b):
    assert normalize_drug(a) == normalize_drug(b)


@pytest.mark.parametrize("a, b", [
    ("Zofran", "ondansetron"),  # brand vs generic: no synonym list
    ("Lantus", "Lantus insulin"),  # must be as specific as gold
    ("Tylenol", "Tylenol PM"),
    ("Depakote ER", "Depakote EC"),
])
def test_drug_different(a, b):
    assert normalize_drug(a) != normalize_drug(b)


# --- Exact mode ---------------------------------------------------------------------------------

def test_exact_only_trims():
    assert normalize_value("route", "  p.o. ", "exact") == "p.o."
    assert not same("route", "P.O.", "p.o.", mode="exact")
    assert not same("dose", "500mg", "500 mg", mode="exact")


def test_unknown_mode_and_field():
    with pytest.raises(ValueError):
        normalize_value("route", "po", "fuzzy")
    with pytest.raises(ValueError):
        normalize_value("duration", "x 7 days", "relaxed")


# --- Route --------------------------------------------------------------------------------------

@pytest.mark.parametrize("a, b", [
    ("p.o.", "PO"), ("p.o", "po"), ("by mouth", "p.o."), ("orally", "po"),
    ("IV", "intravenously"), ("intravenous", "iv"), ("(IV", "IV"),
    ("G-tube", "GT"), ("subcutaneously", "subq"), ("subcu", "SC"), ("intra-arterial", "IA"),
    ("sublingual", "SL"), ("IM", "intramuscularly"),
])
def test_route_same(a, b):
    assert same("route", a, b)


@pytest.mark.parametrize("a, b", [("po", "iv"), ("iv", "ia"), ("sl", "po"), ("gt", "ng"), ("iv", "iv push")])
def test_route_different(a, b):
    assert not same("route", a, b)


# --- Frequency (p.r.n. kept, D13) ---------------------------------------------------------------

@pytest.mark.parametrize("a, b", [
    ("q.d.", "daily"), ("q. day", "daily"), ("each day", "daily"), ("once a day", "daily"), ("per day", "daily"),
    ("b.i.d.", "twice daily"), ("BID", "twice a day"), ("2 times daily", "bid"),
    ("t.i.d.", "three times a day"), ("q.i.d.", "four times daily"),
    ("q.o.d.", "every other day"), ("q.h.s.", "at bedtime"), ("q.a.m.", "every morning"), ("q.p.m.", "every evening"),
    ("p.r.n.", "as needed"), ("PRN", "as necessary"),
    ("every 6 hours p.r.n.", "q6h prn"), ("q.6 h.", "every 6 hours"), ("q 6 hrs", "q6h"),
    ("q.4-6 hours p.r.n.", "every 4-6 hours as needed"),
    ("prn q6h", "q6h prn"), ("daily p.r.n.", "p.r.n. daily"),
    ("q.weekly", "weekly"), ("once a week", "weekly"),
    ("twice weekly", "two times a week"), ("three times weekly", "3 times a week"),
])
def test_frequency_same(a, b):
    assert same("frequency", a, b)


@pytest.mark.parametrize("a, b", [
    ("daily", "twice daily"), ("q.d.", "q.o.d."), ("bid", "tid"), ("tid", "qid"),
    ("every 6 hours", "every 6 hours p.r.n."),  # p.r.n. must be predicted (D13)
    ("p.r.n.", "daily"), ("q6h", "q8h"), ("q4-6h", "q6h"),
    ("weekly", "twice weekly"), ("twice weekly", "three times weekly"),
    ("q.a.m.", "q.p.m."), ("q.h.s.", "q.a.m."), ("every other day", "every day"),
])
def test_frequency_different(a, b):
    assert not same("frequency", a, b)


# --- Dose ---------------------------------------------------------------------------------------

@pytest.mark.parametrize("a, b", [
    ("500mg", "500 mg"), ("500 MG", "500 mg"), ("25 gm", "25 g"), ("1 gram", "1 g"),
    ("1 tab", "one tablet"), ("10 mEq 2 tabs", "10 meq 2 tablets"), ("2 puffs", "two puffs"),
    ("5.0 mg", "5 mg"), ("10.0mg", "10 mg"), (".5 mg", "0.5 mg"), ("0.50 mg", "0.5 mg"),
    ("1,000 mg", "1000 mg"), ("100 µg", "100 mcg"), ("100 ug", "100 mcg"), ("5 cc", "5 ml"),
])
def test_dose_same(a, b):
    assert same("dose", a, b)


@pytest.mark.parametrize("a, b", [
    ("0.5 mg", "5 mg"), ("500 mg", "50 mg"), ("1 g", "1 mg"), ("0.125 mg", "0.25 mg"), ("1.05 mg", "1.5 mg"),
    ("5 mg 10 ml", "10 mg 5 ml"),  # order matters in doses
    ("600/250", "250/600"),
    ("300 mg 2 tablets", "300 mg"),  # no partial credit (D14)
    ("10 units", "10 mg"),
])
def test_dose_different(a, b):
    assert not same("dose", a, b)
