import sys
from pathlib import Path
import json

import pytest
import sklearn

sys.path.append(str(Path(__file__).resolve().parents[1]))

from predictor import ClinicalPredictor, COLUMN_MAP, YN_BOOL_FIELDS


def test_risk_zone_and_bundle_counterfactuals():
    predictor = ClinicalPredictor()
    payload = {}
    for api_key, csv_column in COLUMN_MAP.items():
        value = predictor.defaults.get(csv_column)
        if api_key in YN_BOOL_FIELDS:
            payload[api_key] = str(value).strip().lower() == "yes"
        elif isinstance(value, (int, float)):
            payload[api_key] = value
        else:
            payload[api_key] = value
    payload.update({
        "gender": "female",
        "financial_difficulties": True,
        "satisfied_with_living_conditions": False,
        "learning_disabilities": True,
        "difficulty_memorizing_lessons": True,
        "field_of_study": "engineering",
        "unbalanced_meals": True,
        "irregular_rhythm_of_meals": True,
        "parental_home": True,
        "height_cm": 165,
        "weight_kg": 72,
        "systolic_blood_pressure_mmhg": 140,
        "diastolic_blood_pressure_mmhg": 90,
        "heart_rate_bpm": 88,
    })

    result = predictor.predict(payload)

    assert result["risk_zone"] in {"green", "yellow", "red"}
    assert result["risk_zone"] == "red" or result["risk_zone"] == "yellow"
    assert result["counterfactuals"]
    assert any(cf.get("intervention") for cf in result["counterfactuals"])


def test_predictor_rejects_missing_fields():
    predictor = ClinicalPredictor()
    try:
        predictor.predict({"gender": "female"})
    except ValueError as exc:
        assert "Missing required inference fields" in str(exc)
    else:
        raise AssertionError("Missing fields were silently substituted")


def test_predictor_rejects_incompatible_sklearn(monkeypatch):
    monkeypatch.setattr(sklearn, "__version__", "0.0.0")
    with pytest.raises(RuntimeError, match="model/installation mismatch"):
        ClinicalPredictor()
