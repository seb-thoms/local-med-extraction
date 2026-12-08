# ==================================================================================================
# Project: Small Local LMs for Clinical Medication Extraction (NLP final project)
# Group:   Celine Isaacs, Swaroop Nayak, Akash Deep Singh, Sebastian Thomas
#
# What it does: Tests for merging chunk outputs.
# Output: Pass/fail test results only; writes nothing outside pytest's temporary folders.
# Pipeline stage: Tests (pytest).
# ==================================================================================================
from medext.pipeline.merge import merge_outputs
from medext.schema import ExtractionOutput


def out(*meds):
    return ExtractionOutput.model_validate({"medications": [
        {"drug": d, "dose": dose, "route": route, "frequency": freq, "status": status}
        for d, dose, route, freq, status in meds]})


def test_empty_inputs():
    assert merge_outputs([]).output.medications == []
    assert merge_outputs([out()]).output.medications == []


def test_duplicates_are_merged_by_normalized_drug_name():
    a = out(("Zofran", ["4 mg"], ["IV"], [], "active"))
    b = out(("zofran.", ["8 mg"], [], ["q8h"], "active"), ("ZOFRAN", [], ["PO"], [], "active"))
    merged = merge_outputs([a, b]).output.medications
    assert len(merged) == 1
    m = merged[0]
    assert m.drug == "Zofran"  # first spelling kept
    assert (m.dose, m.route, m.frequency) == (["4 mg", "8 mg"], ["IV", "PO"], ["q8h"])


def test_values_are_unioned_in_order_without_exact_duplicates():
    a = out(("X", ["5 mg", "10 mg"], [], [], "active"))
    b = out(("X", ["10 mg", " 5 mg ", "20 mg"], [], [], "active"))
    assert merge_outputs([a, b]).output.medications[0].dose == ["5 mg", "10 mg", "20 mg"]


def test_spelling_variants_of_values_are_not_collapsed():
    a = out(("X", [], ["po"], [], "active"))
    b = out(("X", [], ["p.o."], [], "active"))
    assert merge_outputs([a, b]).output.medications[0].route == ["po", "p.o."]  # the scorer's relaxed mode handles this


def test_first_status_wins_and_conflicts_are_counted():
    a = out(("X", [], [], [], "active"), ("Y", [], [], [], "neither"))
    b = out(("X", [], [], [], "discontinued"), ("Y", [], [], [], "neither"))
    result = merge_outputs([a, b])
    assert [m.status for m in result.output.medications] == ["active", "neither"]
    assert result.status_conflicts == 1


def test_conflict_inside_one_output_is_counted_too():
    result = merge_outputs([out(("X", [], [], [], "active"), ("x", [], [], [], "discontinued"))])
    assert len(result.output.medications) == 1 and result.status_conflicts == 1


def test_order_is_first_appearance_across_outputs():
    a = out(("B", [], [], [], "active"), ("A", [], [], [], "active"))
    b = out(("C", [], [], [], "active"), ("B", [], [], [], "active"))
    assert [m.drug for m in merge_outputs([a, b]).output.medications] == ["B", "A", "C"]


def test_drugs_without_alphanumerics_are_kept_apart():
    result = merge_outputs([out(("---", [], [], [], "active"), ("...", [], [], [], "active"))])
    assert len(result.output.medications) == 2


def test_inputs_are_not_mutated():
    a = out(("X", ["5 mg"], [], [], "active"))
    b = out(("X", ["10 mg"], [], [], "active"))
    merge_outputs([a, b])
    assert a.medications[0].dose == ["5 mg"] and b.medications[0].dose == ["10 mg"]
