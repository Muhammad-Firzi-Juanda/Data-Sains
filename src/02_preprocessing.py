"""Tahap 2: Preprocessing, Encoding (19 Fitur), Pembagian Data, dan Balancing.

Modul ini menyediakan pipeline preprocessing yang bebas data leakage:
1. Encoding kategorikal menjadi 19 fitur input sesuai referensi Gunawan et al. (2026).
2. Stratified train-test split (80:20) dengan data uji mempertahankan distribusi asli.
3. Imputasi median BMI di-fit hanya pada data latih.
4. Dukungan skema normalisasi & balancing sesuai referensi:
   - Tanpa Balancing (baseline)
   - SMOTE + MinMaxScaler
   - ADASYN + Z-Score (StandardScaler)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from imblearn.over_sampling import ADASYN, SMOTE
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler

BASE_DIR = Path(__file__).resolve().parent.parent
CLEAN_BASE_PATH = BASE_DIR / "Dataset" / "stroke_cleaned_base.csv"
BALANCING_FIG_PATH = BASE_DIR / "outputs" / "experiments" / "fig_04_adasyn_before_after.png"

ONEHOT_COLS = ["gender", "work_type", "Residence_type", "smoking_status"]
NUMERIC_COLS = ["age", "hypertension", "heart_disease", "ever_married", "avg_glucose_level", "bmi"]


def encode_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Mengubah fitur mentah menjadi tepat 19 fitur numerik dan target biner.

    Rincian 19 fitur:
    - age, hypertension, heart_disease, ever_married (Yes=1/No=0),
      avg_glucose_level, bmi (6 fitur)
    - gender (2 one-hot: Female, Male)
    - work_type (5 one-hot: Govt_job, Never_worked, Private, Self-employed, children)
    - Residence_type (2 one-hot: Rural, Urban)
    - smoking_status (4 one-hot: Unknown, formerly smoked, never smoked, smokes)
    Total = 19 fitur input.
    """
    data = df.copy()
    data["ever_married"] = data["ever_married"].map({"Yes": 1, "No": 0}).astype(int)

    dummies = pd.get_dummies(data[ONEHOT_COLS], prefix=ONEHOT_COLS, dtype=int)
    X = pd.concat([data[NUMERIC_COLS], dummies], axis=1)
    y = data["stroke"].astype(int)
    return X, y


def split_and_impute(
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict[str, Any]:
    """Memuat data bersih, melakukan encoding, stratified split, dan imputasi anti-leakage."""
    df = pd.read_csv(CLEAN_BASE_PATH)
    X, y = encode_features(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    imputer = SimpleImputer(strategy="median")
    X_train_imp = pd.DataFrame(
        imputer.fit_transform(X_train), columns=X.columns, index=X_train.index
    )
    X_test_imp = pd.DataFrame(
        imputer.transform(X_test), columns=X.columns, index=X_test.index
    )

    return {
        "feature_names": list(X.columns),
        "X_train": X_train_imp,
        "X_test": X_test_imp,
        "y_train": y_train,
        "y_test": y_test,
        "imputer": imputer,
        "bmi_train_median": float(imputer.statistics_[list(X.columns).index("bmi")]),
    }


def prepare_scheme_data(
    split_data: dict[str, Any],
    scheme: str,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Any]:
    """Menyiapkan data latih dan uji sesuai skema balancing dan normalisasi.

    Skema yang didukung:
    - 'raw_unscaled': Tanpa balancing, tanpa normalisasi (baseline murni).
    - 'raw_minmax': Tanpa balancing + MinMaxScaler.
    - 'smote_minmax': SMOTE + MinMaxScaler (pilihan #2 sesuai referensi).
    - 'adasyn_zscore': ADASYN + Z-Score / StandardScaler (sesuai referensi).

    Catatan anti-leakage:
    Scaler hanya di-fit pada data latih; SMOTE/ADASYN hanya diterapkan pada data latih;
    data uji tetap mempertahankan distribusi kelas aslinya.
    """
    X_train = split_data["X_train"].to_numpy(dtype=float)
    X_test = split_data["X_test"].to_numpy(dtype=float)
    y_train = split_data["y_train"].to_numpy(dtype=int)
    y_test = split_data["y_test"].to_numpy(dtype=int)

    if scheme == "raw_unscaled":
        return X_train, y_train, X_test, y_test, None

    if scheme == "raw_minmax":
        scaler = MinMaxScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_test_s = scaler.transform(X_test)
        return X_train_s, y_train, X_test_s, y_test, scaler

    if scheme == "smote_minmax":
        scaler = MinMaxScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_test_s = scaler.transform(X_test)
        smote = SMOTE(random_state=random_state)
        X_train_bal, y_train_bal = smote.fit_resample(X_train_s, y_train)
        return X_train_bal, y_train_bal, X_test_s, y_test, scaler

    if scheme == "adasyn_zscore":
        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_test_s = scaler.transform(X_test)
        adasyn = ADASYN(random_state=random_state)
        X_train_bal, y_train_bal = adasyn.fit_resample(X_train_s, y_train)
        return X_train_bal, y_train_bal, X_test_s, y_test, scaler

    raise ValueError(f"Skema tidak dikenali: {scheme}")


def save_balancing_visualization(split_data: dict[str, Any], random_state: int = 42) -> str:
    """Membuat visualisasi distribusi kelas dan sebaran sampel sebelum & sesudah ADASYN + Z-Score."""
    BALANCING_FIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    X_tr_raw_orig = split_data["X_train"].to_numpy(dtype=float)
    y_tr_raw = split_data["y_train"].to_numpy(dtype=int)
    X_te_orig = split_data["X_test"].to_numpy(dtype=float)
    y_te = split_data["y_test"].to_numpy(dtype=int)

    scaler = StandardScaler()
    X_tr_z = scaler.fit_transform(X_tr_raw_orig)
    _ = scaler.transform(X_te_orig)
    X_tr_adasyn, y_tr_adasyn = ADASYN(random_state=random_state).fit_resample(X_tr_z, y_tr_raw)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    # Panel 1: Perbandingan jumlah kelas Train Sebelum ADASYN, Train Sesudah ADASYN, dan Test Asli
    groups = ["Train\nSebelum ADASYN", "Train\nSesudah ADASYN", "Test Asli\n(Tanpa Balancing)"]
    non_stroke = [
        int((y_tr_raw == 0).sum()),
        int((y_tr_adasyn == 0).sum()),
        int((y_te == 0).sum()),
    ]
    stroke = [
        int((y_tr_raw == 1).sum()),
        int((y_tr_adasyn == 1).sum()),
        int((y_te == 1).sum()),
    ]
    x = np.arange(len(groups))
    w = 0.35
    b1 = axes[0].bar(x - w / 2, non_stroke, w, label="Non-Stroke (0)", color="#4C72B0")
    b2 = axes[0].bar(x + w / 2, stroke, w, label="Stroke (1)", color="#C44E52")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(groups)
    axes[0].set_ylabel("Jumlah Sampel")
    axes[0].set_title("Distribusi Kelas Sebelum & Sesudah ADASYN")
    axes[0].set_ylim(0, max(max(non_stroke), max(stroke)) * 1.18)
    axes[0].legend()
    for bars in (b1, b2):
        for bar in bars:
            h = int(bar.get_height())
            axes[0].text(
                bar.get_x() + bar.get_width() / 2,
                h + 70,
                f"{h}",
                ha="center",
                fontsize=9,
                fontweight="bold",
            )

    # Panel 2: Sebaran fitur age vs avg_glucose_level (Z-Score) kelas Stroke asli vs sintetis ADASYN
    n_orig = len(y_tr_raw)
    feat_names = split_data["feature_names"]
    age_idx = feat_names.index("age")
    glu_idx = feat_names.index("avg_glucose_level")

    orig_non = X_tr_z[y_tr_raw == 0]
    orig_str = X_tr_z[y_tr_raw == 1]
    synth_str = X_tr_adasyn[n_orig:]

    axes[1].scatter(
        orig_non[:, age_idx],
        orig_non[:, glu_idx],
        c="#4C72B0",
        alpha=0.18,
        s=14,
        label=f"Non-Stroke Asli ({len(orig_non)})",
    )
    axes[1].scatter(
        synth_str[:, age_idx],
        synth_str[:, glu_idx],
        c="#F59E0B",
        alpha=0.35,
        s=18,
        label=f"Stroke Sintetis ADASYN ({len(synth_str)})",
    )
    axes[1].scatter(
        orig_str[:, age_idx],
        orig_str[:, glu_idx],
        c="#B91C1C",
        edgecolors="white",
        linewidths=0.4,
        alpha=0.95,
        s=32,
        label=f"Stroke Asli ({len(orig_str)})",
    )
    axes[1].set_xlabel("Usia Terstandarisasi Z-Score (age)")
    axes[1].set_ylabel("Glukosa Terstandarisasi Z-Score (avg_glucose_level)")
    axes[1].set_title("Sebaran Data Latih Asli vs Sampel Sintetis ADASYN")
    axes[1].legend(loc="upper left", fontsize=8.5)

    plt.tight_layout()
    fig.savefig(BALANCING_FIG_PATH, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return str(BALANCING_FIG_PATH)


if __name__ == "__main__":
    data = split_and_impute()
    fig_path = save_balancing_visualization(data)
    print(f"Jumlah fitur input : {len(data['feature_names'])}")
    print("Daftar fitur       :", data["feature_names"])
    print(f"Median BMI latih   : {data['bmi_train_median']:.2f}")
    print(f"Train shape        : {data['X_train'].shape}, Stroke={int(data['y_train'].sum())}/{len(data['y_train'])}")
    print(f"Test shape         : {data['X_test'].shape}, Stroke={int(data['y_test'].sum())}/{len(data['y_test'])}")
    for s in ["raw_unscaled", "raw_minmax", "smote_minmax", "adasyn_zscore"]:
        Xtr, ytr, Xte, yte, _ = prepare_scheme_data(data, s)
        u_tr, c_tr = np.unique(ytr, return_counts=True)
        u_te, c_te = np.unique(yte, return_counts=True)
        print(f"Skema {s:14s} -> Train={dict(zip(u_tr.tolist(), c_tr.tolist()))}, Test={dict(zip(u_te.tolist(), c_te.tolist()))}")
    print(f"Grafik ADASYN      : {fig_path}")
