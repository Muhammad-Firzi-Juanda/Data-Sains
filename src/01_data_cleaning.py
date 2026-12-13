"""Tahap 1: Audit Kualitas Data dan Pembersihan Dataset Stroke.

Script ini memuat dataset mentah Stroke Prediction Dataset (Kaggle - Fedesoriano),
melakukan audit kualitas data (missing value, duplikat, kategori langka, dan outlier),
membersihkan data secara terdokumentasi, menyimpan dataset hasil pembersihan,
serta menghasilkan visualisasi dan ringkasan statistik untuk laporan BAB IV.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DATA_PATH = BASE_DIR / "Dataset" / "healthcare-dataset-stroke-data.csv"
CLEAN_BASE_PATH = BASE_DIR / "Dataset" / "stroke_cleaned_base.csv"
CLEAN_IMPUTED_PATH = BASE_DIR / "Dataset" / "stroke_cleaned_imputed.csv"
OUTPUT_DIR = BASE_DIR / "outputs" / "cleaning"


def detect_iqr_outliers(series: pd.Series) -> dict[str, Any]:
    """Menghitung batas bawah, batas atas, dan jumlah outlier metode IQR (1.5 * IQR)."""
    clean = series.dropna()
    q1 = float(clean.quantile(0.25))
    q3 = float(clean.quantile(0.75))
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    low_count = int((clean < lower).sum())
    high_count = int((clean > upper).sum())
    return {
        "q1": round(q1, 4),
        "median": round(float(clean.median()), 4),
        "q3": round(q3, 4),
        "iqr": round(iqr, 4),
        "lower_bound": round(lower, 4),
        "upper_bound": round(upper, 4),
        "outliers_low": low_count,
        "outliers_high": high_count,
        "outliers_total": low_count + high_count,
        "min": round(float(clean.min()), 4),
        "max": round(float(clean.max()), 4),
        "skewness": round(float(clean.skew()), 4),
    }


def audit_raw_dataset(df: pd.DataFrame) -> dict[str, Any]:
    """Melakukan audit menyeluruh terhadap dataset mentah sebelum pembersihan."""
    missing_by_col = {col: int(cnt) for col, cnt in df.isna().sum().items()}
    bmi_missing_by_stroke = (
        pd.crosstab(df["bmi"].isna(), df["stroke"])
        .rename(index={False: "bmi_present", True: "bmi_missing"})
        .to_dict()
    )

    feature_cols = [c for c in df.columns if c != "id"]
    return {
        "raw_shape": {"rows": int(df.shape[0]), "cols": int(df.shape[1])},
        "columns": list(df.columns),
        "missing_values": missing_by_col,
        "bmi_missing_by_stroke": {
            str(k): {str(inner_k): int(inner_v) for inner_k, inner_v in v.items()}
            for k, v in bmi_missing_by_stroke.items()
        },
        "exact_duplicate_rows": int(df.duplicated().sum()),
        "duplicate_ids": int(df["id"].duplicated().sum()),
        "feature_duplicates_without_id": int(df[feature_cols].duplicated().sum()),
        "gender_counts": {str(k): int(v) for k, v in df["gender"].value_counts().items()},
        "smoking_status_counts": {
            str(k): int(v) for k, v in df["smoking_status"].value_counts().items()
        },
        "stroke_distribution": {
            str(k): int(v) for k, v in df["stroke"].value_counts().items()
        },
        "iqr_analysis": {
            col: detect_iqr_outliers(df[col])
            for col in ["age", "avg_glucose_level", "bmi"]
        },
    }


def clean_dataset(df_raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Membersihkan dataset sesuai prinsip Data Science anti-data-leakage."""
    df = df_raw.copy()
    log: dict[str, Any] = {}

    df = df.drop(columns=["id"])
    log["dropped_columns"] = ["id"]

    before_dedup = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    log["duplicates_removed"] = int(before_dedup - len(df))

    other_mask = df["gender"] == "Other"
    other_count = int(other_mask.sum())
    df = df.loc[~other_mask].reset_index(drop=True)
    log["gender_other_removed"] = other_count

    for col in ["hypertension", "heart_disease", "stroke"]:
        df[col] = df[col].astype(int)
    for col in ["age", "avg_glucose_level", "bmi"]:
        df[col] = df[col].astype(float)

    df_base = df.copy()

    df_imputed = df.copy()
    bmi_median = float(df_imputed["bmi"].median())
    missing_bmi_count = int(df_imputed["bmi"].isna().sum())
    df_imputed["bmi"] = df_imputed["bmi"].fillna(bmi_median)

    log["bmi_missing_count"] = missing_bmi_count
    log["bmi_global_median_for_eda"] = round(bmi_median, 4)
    log["cleaned_shape"] = {"rows": int(df_base.shape[0]), "cols": int(df_base.shape[1])}
    log["cleaned_stroke_distribution"] = {
        str(k): int(v) for k, v in df_base["stroke"].value_counts().items()
    }
    return df_base, df_imputed, log


def save_cleaning_visualizations(df_raw: pd.DataFrame, df_imputed: pd.DataFrame) -> list[str]:
    """Membuat visualisasi audit data dan hasil pembersihan untuk dokumentasi."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", palette="Set2")
    saved_files: list[str] = []

    ct = pd.crosstab(
        df_raw["stroke"].map({0: "Non-Stroke (0)", 1: "Stroke (1)"}),
        df_raw["bmi"].isna().map({False: "BMI Tersedia", True: "BMI Hilang (N/A)"}),
        normalize="index",
    ) * 100
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ct.plot(kind="bar", stacked=True, ax=ax, color=["#4C72B0", "#DD8452"])
    ax.set_title("Proporsi Missing Value BMI Berdasarkan Kelas Stroke")
    ax.set_ylabel("Persentase (%)")
    ax.set_xlabel("Kelas Target")
    ax.tick_params(axis="x", rotation=0)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f%%", label_type="center", fontsize=9)
    ax.legend(title="Status BMI", loc="upper right", framealpha=0.95)
    plt.tight_layout()
    p1 = OUTPUT_DIR / "fig_01_missing_bmi_by_stroke.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved_files.append(str(p1))

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))
    num_cols = ["age", "avg_glucose_level", "bmi"]
    titles = ["Usia (age)", "Rata-rata Glukosa (mg/dL)", "BMI (kg/m²)"]
    for ax, col, title in zip(axes, num_cols, titles):
        sns.boxplot(y=df_imputed[col], ax=ax, color="#55A868")
        ax.set_title(title)
        ax.set_xlabel("")
    fig.suptitle("Distribusi dan Outlier Fitur Numerik Setelah Pembersihan", y=1.02)
    plt.tight_layout()
    p2 = OUTPUT_DIR / "fig_02_numeric_outliers_boxplot.png"
    fig.savefig(p2, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved_files.append(str(p2))

    counts = df_imputed["stroke"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    bars = ax.bar(
        ["Non-Stroke (0)", "Stroke (1)"],
        [int(counts[0]), int(counts[1])],
        color=["#4C72B0", "#C44E52"],
    )
    ax.set_title("Distribusi Kelas Target Setelah Pembersihan (n = 5.109)")
    ax.set_ylabel("Jumlah Sampel")
    total = int(counts.sum())
    for bar in bars:
        val = int(bar.get_height())
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 60,
            f"{val} ({val / total * 100:.2f}%)",
            ha="center",
            fontsize=10,
            fontweight="bold",
        )
    ax.set_ylim(0, max(counts) * 1.15)
    plt.tight_layout()
    p3 = OUTPUT_DIR / "fig_03_class_distribution.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved_files.append(str(p3))

    return saved_files


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df_raw = pd.read_csv(RAW_DATA_PATH, na_values=["N/A", "NA", ""])

    audit_report = audit_raw_dataset(df_raw)
    df_base, df_imputed, cleaning_log = clean_dataset(df_raw)

    df_base.to_csv(CLEAN_BASE_PATH, index=False)
    df_imputed.to_csv(CLEAN_IMPUTED_PATH, index=False)
    plots = save_cleaning_visualizations(df_raw, df_imputed)

    summary = {
        "audit_raw": audit_report,
        "cleaning_log": cleaning_log,
        "outputs": {
            "clean_base_csv": str(CLEAN_BASE_PATH),
            "clean_imputed_csv": str(CLEAN_IMPUTED_PATH),
            "visualizations": plots,
        },
    }
    summary_path = OUTPUT_DIR / "cleaning_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=== PEMBERSIHAN DATASET SELESAI ===")
    print(f"Dataset mentah  : {audit_report['raw_shape']['rows']} baris x {audit_report['raw_shape']['cols']} kolom")
    print(f"Dataset bersih  : {cleaning_log['cleaned_shape']['rows']} baris x {cleaning_log['cleaned_shape']['cols']} kolom")
    print(f"Distribusi kelas: {cleaning_log['cleaned_stroke_distribution']}")


if __name__ == "__main__":
    main()
