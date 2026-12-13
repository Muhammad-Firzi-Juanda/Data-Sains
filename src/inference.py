"""Modul inferensi model BPNN terbaik untuk aplikasi prediksi risiko stroke."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
BUNDLE_PATH = BASE_DIR / "models" / "best_bpnn_bundle.joblib"


def load_model_bundle(bundle_path: Path = BUNDLE_PATH) -> dict[str, Any]:
    """Memuat bundle model BPNN terbaik beserta scaler, imputer, dan metadata."""
    return joblib.load(bundle_path)


def encode_single_input(user_input: dict[str, Any], feature_names: list[str]) -> pd.DataFrame:
    """Mengubah satu data input pasien (10 fitur klinis) menjadi DataFrame 19 fitur."""
    row: dict[str, float] = {col: 0.0 for col in feature_names}

    row["age"] = float(user_input["age"])
    row["hypertension"] = float(user_input["hypertension"])
    row["heart_disease"] = float(user_input["heart_disease"])
    row["ever_married"] = 1.0 if user_input["ever_married"] == "Yes" else 0.0
    row["avg_glucose_level"] = float(user_input["avg_glucose_level"])
    row["bmi"] = float(user_input["bmi"])

    for prefix, val in [
        ("gender", user_input["gender"]),
        ("work_type", user_input["work_type"]),
        ("Residence_type", user_input["Residence_type"]),
        ("smoking_status", user_input["smoking_status"]),
    ]:
        col_name = f"{prefix}_{val}"
        if col_name in row:
            row[col_name] = 1.0

    return pd.DataFrame([row], columns=feature_names, dtype=float)


def predict_stroke_risk(
    user_input: dict[str, Any],
    bundle: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Menjalankan preprocessing (imputasi, encoding, scaling) dan prediksi BPNN."""
    if bundle is None:
        bundle = load_model_bundle()

    feature_names: list[str] = bundle["feature_names"]
    X_raw = encode_single_input(user_input, feature_names)

    if bundle.get("imputer") is not None:
        X_raw_arr = bundle["imputer"].transform(X_raw)
    else:
        X_raw_arr = X_raw.to_numpy(dtype=float)
    if bundle.get("scaler") is not None:
        X_scaled = bundle["scaler"].transform(X_raw_arr)
    else:
        X_scaled = X_raw_arr

    prob_stroke = float(bundle["model"].predict_proba(X_scaled)[0, 1])
    pred_class = int(prob_stroke >= 0.5)

    if prob_stroke >= 0.70:
        risk_tier = "Risiko Tinggi"
    elif prob_stroke >= 0.50:
        risk_tier = "Risiko Sedang-Tinggi (Terdeteksi Berisiko)"
    elif prob_stroke >= 0.25:
        risk_tier = "Risiko Sedang-Rendah"
    else:
        risk_tier = "Risiko Rendah"

    return {
        "prediction": pred_class,
        "label": "Berisiko Stroke (1)" if pred_class == 1 else "Tidak Berisiko Stroke (0)",
        "probability_stroke": prob_stroke,
        "probability_non_stroke": 1.0 - prob_stroke,
        "risk_tier": risk_tier,
    }
