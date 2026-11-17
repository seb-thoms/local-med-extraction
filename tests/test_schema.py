import pytest
from pydantic import ValidationError

from medext.schema import ExtractionOutput, GoldMedication, output_json_schema

GOOD = {"drug": "Depakote ER", "dose": ["250 mg", "500 mg"], "route": ["p.o."],
        "frequency": ["b.i.d."], "status": "active"}


def test_valid_output():
    out = ExtractionOutput.model_validate({"medications": [GOOD]})
    assert out.medications[0].dose == ["250 mg", "500 mg"]


@pytest.mark.parametrize("change", [
    {"drug": ""}, {"drug": "   "}, {"dose": None}, {"route": "p.o."},
    {"status": "stopped"}, {"duration": ["5 days"]},
])
def test_strict_validation_rejects(change):
    with pytest.raises(ValidationError):
        ExtractionOutput.model_validate({"medications": [{**GOOD, **change}]})


def test_missing_list_field_is_invalid():
    med = {k: v for k, v in GOOD.items() if k != "frequency"}
    with pytest.raises(ValidationError):
        ExtractionOutput.model_validate({"medications": [med]})


def test_gold_allows_null_status_and_needs_a_name():
    assert GoldMedication(names=["Zofran", "Ondansetron"]).status is None
    with pytest.raises(ValidationError):
        GoldMedication(names=[])


def test_json_schema_is_generated_and_strict():
    schema = output_json_schema()
    med = schema["$defs"]["OutputMedication"]
    assert set(med["required"]) == {"drug", "dose", "route", "frequency", "status"}
    assert med["additionalProperties"] is False
