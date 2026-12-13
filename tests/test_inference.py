"""Pengujian unit untuk pipeline preprocessing, model bundle, dan inferensi aplikasi."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.inference import load_model_bundle, predict_stroke_risk


def test_inference_high_and_low_risk() -> None:
    bundle = load_model_bundle()
    assert len(bundle["feature_names"]) == 19
    assert bundle["architecture"] == [32]
    assert bundle["scheme"] == "adasyn_zscore"

    low_risk_patient = {
        "gender": "Female",
        "age": 24.0,
        "hypertension": 0,
        "heart_disease": 0,
        "ever_married": "No",
        "work_type": "Private",
        "Residence_type": "Urban",
        "avg_glucose_level": 82.0,
        "bmi": 22.0,
        "smoking_status": "never smoked",
    }
    res_low = predict_stroke_risk(low_risk_patient, bundle=bundle)

    high_risk_patient = {
        "gender": "Male",
        "age": 76.0,
        "hypertension": 1,
        "heart_disease": 1,
        "ever_married": "Yes",
        "work_type": "Private",
        "Residence_type": "Urban",
        "avg_glucose_level": 225.0,
        "bmi": 34.5,
        "smoking_status": "formerly smoked",
    }
    res_high = predict_stroke_risk(high_risk_patient, bundle=bundle)

    print("Low risk output :", res_low)
    print("High risk output:", res_high)

    assert 0.0 <= res_low["probability_stroke"] <= 1.0
    assert 0.0 <= res_high["probability_stroke"] <= 1.0
    assert res_high["probability_stroke"] > res_low["probability_stroke"]
    assert res_low["prediction"] == 0
    assert res_high["prediction"] == 1


if __name__ == "__main__":
    test_inference_high_and_low_risk()
    print("ALL INFERENCE TESTS PASSED")
