# ==================================================================================================
# Project: Small Local LMs for Clinical Medication Extraction (NLP final project)
# Group:   Celine Isaacs, Swaroop Nayak, Akash Deep Singh, Sebastian Thomas
#
# What it does: Tests for the rule baseline's drug-lexicon builder, on small hand-made records.
# Output: Pass/fail test results only; writes nothing outside pytest's temporary folders.
# Pipeline stage: Tests (pytest).
# ==================================================================================================
"""Tests for the lexicon builder. Mini hand-made NDC-style records; the real FDA file is never needed."""

from medext.backends import lexicon


def rec(product_type="HUMAN PRESCRIPTION DRUG", brand=None, generic=None, ingredients=()):
    return {
        "product_type": product_type,
        "brand_name_base": brand,
        "generic_name": generic,
        "active_ingredients": [{"name": n, "strength": "1 mg/1"} for n in ingredients],
    }


def test_only_prescription_products_are_used():
    names = lexicon.fda_names([rec(brand="Zosyn"), rec(product_type="HUMAN OTC DRUG", brand="Tylenol")])
    assert names == ["Zosyn"]


def test_salts_and_forms_are_stripped_from_generic_names():
    names = lexicon.fda_names([rec(generic="Vincristine Sulfate", ingredients=["METOPROLOL TARTRATE"])])
    assert "Vincristine" in names and "METOPROLOL" in names


def test_unusable_names_are_dropped():
    names = lexicon.fda_names(
        [rec(brand="Cold Relief", generic="Oral", ingredients=["Vitamin B-12 1000 mcg", "abc", "A B C D"])]
    )
    assert names == ["Cold Relief"] or names == []  # "Cold Relief" is 2 words, not stoplisted as a whole
    assert "Oral" not in names and "abc" not in names and "A B C D" not in names
    assert not any(any(c.isdigit() for c in n) for n in names)


def test_dev_supplement_adds_only_uncovered_names():
    covered = {lexicon.normalize_drug("Cefotetan"), lexicon.normalize_drug("OxyContin")}
    out = lexicon.dev_supplement(["Cefotetan", "Timentin", "6 MP", "OxyContin IR", "Tylenol PM"], covered)
    assert out == ["Timentin", "6 MP", "Tylenol PM"]


def test_build_is_deterministic_deduplicated_and_sorted():
    recs = [rec(brand="Zosyn", generic="Piperacillin"), rec(brand="ZOSYN")]
    names, stats = lexicon.build_lexicon(recs, ["Timentin", "zosyn"])
    assert names == sorted(names, key=lexicon.normalize_drug)
    assert [lexicon.normalize_drug(n) for n in names].count("zosyn") == 1
    assert stats["dev_supplement"] == ["Timentin"]
    assert lexicon.build_lexicon(list(reversed(recs)), ["zosyn", "Timentin"])[0] == names


def test_render_and_read_roundtrip(tmp_path):
    path = tmp_path / "lex.txt"
    path.write_text(lexicon.render(["Aspirin", "Zosyn"], {"version": "x"}), encoding="utf-8")
    assert lexicon.read_names(path) == ("Aspirin", "Zosyn")
    assert len(lexicon.file_sha256(path)) == 64
