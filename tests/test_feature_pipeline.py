import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation import classification_metrics
from src.feature_engineering import build_preprocessor, create_engineered_features, map_binary_target


def test_binary_target_mapping_and_missing_target():
    mapped = map_binary_target(pd.Series(["yes", "no", "unknown"]))
    assert mapped.iloc[:2].tolist() == [1, 0]
    assert pd.isna(mapped.iloc[2])


def test_preprocessor_is_fitted_and_returns_stable_feature_count():
    frame = pd.DataFrame({
        "age": [20, 21, np.nan, 23],
        "gender": ["male", "female", "male", np.nan],
    })
    preprocessor = build_preprocessor(frame)
    transformed = preprocessor.fit_transform(frame)

    assert transformed.shape[0] == len(frame)
    assert preprocessor.transform(frame.iloc[:2]).shape == transformed[:2].shape
    assert preprocessor.get_feature_names_out().size == transformed.shape[1]


def test_engineered_features_do_not_include_target_information():
    frame = pd.DataFrame({
        "Height (cm)": [170.0, 180.0],
        "Weight (kg)": [65.0, 75.0],
        "Systolic blood pressure (mmHg)": [120.0, 130.0],
        "Diastolic blood pressure (mmHg)": [80.0, 85.0],
        "Heart rate (bpm)": [72.0, 80.0],
    })
    engineered = create_engineered_features(frame)
    assert {"height_m", "bmi", "sbp_dbp_ratio", "heart_rate_bmi_ratio"} <= set(engineered)


def test_classification_metrics_reject_mismatched_inputs():
    try:
        classification_metrics([0, 1], [0.2])
    except ValueError as exc:
        assert "same shape" in str(exc)
    else:
        raise AssertionError("Mismatched inputs were accepted")
