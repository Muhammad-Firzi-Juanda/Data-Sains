"""Tahap Eksperimen Tunggal: 4 Model BPNN dengan ADASYN + Z-Score (Terbaik di Jurnal).

Menjalankan 4 konfigurasi model BPNN dengan variasi arsitektur, learning rate
(0.1, 0.01, 0.001, 0.0001 sesuai rentang jurnal), dan epoch (> 150):
- Model 1       : 19 -> 16 -> 1       (1 Hidden Layer: 16,    LR = 0.1,    Epoch = 200)
- Model 2 (Ref) : 19 -> 29 -> 1       (1 Hidden Layer: 29,    LR = 0.01,   Epoch = 250) [Sama dgn Arsitektur & LR Terbaik Jurnal]
- Model 3       : 19 -> 32 -> 1       (1 Hidden Layer: 32,    LR = 0.001,  Epoch = 300)
- Model 4       : 19 -> 32 -> 16 -> 1 (2 Hidden Layer: 32-16, LR = 0.0001, Epoch = 350)

Seluruh model menggunakan ADASYN + Z-Score (StandardScaler) pada data latih saja
dan dievaluasi pada data uji asli (1.022 sampel: 972 non-stroke, 50 stroke).
"""

from __future__ import annotations

import importlib.util
import json
import warnings
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.neural_network import MLPClassifier

warnings.filterwarnings("ignore", category=ConvergenceWarning)

BASE_DIR = Path(__file__).resolve().parent.parent
PREPROC_PATH = BASE_DIR / "src" / "02_preprocessing.py"
EXP_DIR = BASE_DIR / "outputs" / "experiments"
MODEL_DIR = BASE_DIR / "models"


def load_preproc_module():
    spec = importlib.util.spec_from_file_location("preproc", PREPROC_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_bpnn(
    hidden_layers: tuple[int, ...],
    max_iter: int,
    learning_rate_init: float = 0.001,
    batch_size: int = 64,
    alpha: float = 0.5,
    random_state: int = 42,
) -> MLPClassifier:
    """Membangun model BPNN dengan epoch penuh sesuai konfigurasi."""
    return MLPClassifier(
        hidden_layer_sizes=hidden_layers,
        activation="relu",
        solver="adam",
        alpha=alpha,
        batch_size=batch_size,
        learning_rate_init=learning_rate_init,
        max_iter=max_iter,
        tol=1e-7,
        n_iter_no_change=max_iter + 10,
        shuffle=True,
        random_state=random_state,
        early_stopping=False,
    )


def evaluate_model(
    model: MLPClassifier,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> dict[str, Any]:
    """Mengevaluasi model BPNN pada data uji asli."""
    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()

    return {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "n_iter": int(model.n_iter_),
        "final_loss": round(float(model.loss_), 6),
        "y_prob": y_prob,
        "y_pred": y_pred,
        "cm": cm,
        "loss_curve": [float(v) for v in model.loss_curve_],
    }


def select_best_index(records: list[dict[str, Any]]) -> int:
    """Memilih model terbaik berdasarkan kemampuan deteksi stroke (ROC-AUC, Recall, F1-Score)."""
    ranked = sorted(
        enumerate(records),
        key=lambda item: (item[1]["roc_auc"], item[1]["recall"], item[1]["f1_score"]),
        reverse=True,
    )
    return ranked[0][0]


def save_visualizations(results: list[dict[str, Any]]) -> list[str]:
    """Menyimpan grafik perbandingan 4 model, kurva loss, confusion matrix, dan kurva ROC."""
    EXP_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    saved: list[str] = []

    # 1. Grouped Bar Chart Metrik Evaluasi 4 Model
    df_plot = pd.DataFrame(
        [
            {
                "Model": f"{r['name']}\n({r['hidden_layer']}, LR {r['learning_rate']}, Ep {r['epoch']})",
                "Accuracy": r["accuracy"],
                "Precision": r["precision"],
                "Recall": r["recall"],
                "F1-Score": r["f1_score"],
                "ROC-AUC": r["roc_auc"],
            }
            for r in results
        ]
    )
    df_melt = df_plot.melt(id_vars="Model", var_name="Metrik", value_name="Nilai")
    fig, ax = plt.subplots(figsize=(10.5, 5))
    sns.barplot(data=df_melt, x="Model", y="Nilai", hue="Metrik", ax=ax)
    ax.set_title("Perbandingan Performa 4 Model BPNN (ADASYN + Z-Score)")
    ax.set_ylim(0, 1.05)
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    p1 = EXP_DIR / "fig_05_model_comparison.png"
    fig.savefig(p1, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p1))

    # 2. Kurva Training Loss 4 Model
    fig, ax = plt.subplots(figsize=(9.2, 4.8))
    for r in results:
        ax.plot(
            r["loss_curve"],
            label=f"{r['name']} ({r['hidden_layer']}, LR={r['learning_rate']}, Ep={r['epoch']}, loss={r['final_loss']:.4f})",
            linewidth=2,
        )
    ax.set_title("Kurva Training Loss 4 Model BPNN (ADASYN + Z-Score)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Log-Loss")
    ax.legend(fontsize=8.5)
    plt.tight_layout()
    p2 = EXP_DIR / "fig_06_loss_curves.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved.append(str(p2))

    # 3. Confusion Matrix 2x2 Grid
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 8.6))
    for ax, r in zip(axes.ravel(), results):
        disp = ConfusionMatrixDisplay(
            confusion_matrix=r["cm"],
            display_labels=["Non-Stroke (0)", "Stroke (1)"],
        )
        disp.plot(ax=ax, cmap="Reds", colorbar=False, values_format="d")
        ax.set_title(
            f"{r['name']} ({r['hidden_layer']}, LR={r['learning_rate']}, Ep={r['epoch']})\n"
            f"(Rec={r['recall']:.2%}, F1={r['f1_score']:.4f}, AUC={r['roc_auc']:.4f})"
        )
        ax.grid(False)
    fig.suptitle("Confusion Matrix 4 Model BPNN pada Data Uji Asli (ADASYN + Z-Score)", y=1.01)
    plt.tight_layout()
    p3 = EXP_DIR / "fig_07_confusion_matrices.png"
    fig.savefig(p3, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p3))

    # 4. Kurva ROC 4 Model
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    for r in results:
        fpr, tpr, _ = roc_curve(r["y_test"], r["y_prob"])
        ax.plot(
            fpr,
            tpr,
            linewidth=2,
            label=f"{r['name']} ({r['hidden_layer']}, LR={r['learning_rate']}, Ep={r['epoch']}) AUC={r['roc_auc']:.4f}",
        )
    ax.plot([0, 1], [0, 1], "k--", alpha=0.6, label="Random (AUC = 0.5000)")
    ax.set_title("Kurva ROC 4 Model BPNN pada Data Uji Asli (ADASYN + Z-Score)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate (Recall)")
    ax.legend(loc="lower right", fontsize=8.5)
    plt.tight_layout()
    p4 = EXP_DIR / "fig_08_roc_curves.png"
    fig.savefig(p4, dpi=150)
    plt.close(fig)
    saved.append(str(p4))

    return saved


def main() -> None:
    EXP_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    preproc = load_preproc_module()
    split_data = preproc.split_and_impute(test_size=0.2, random_state=42)
    bal_fig = preproc.save_balancing_visualization(split_data, random_state=42)

    X_train_ad, y_train_ad, X_test_z, y_test, scaler_z = preproc.prepare_scheme_data(
        split_data, "adasyn_zscore", random_state=42
    )

    bs_val = 64
    alpha_val = 0.5

    configs = [
        {"name": "Model 1", "hidden": (16,), "lr": 0.1, "epoch": 200, "note": "1 Layer (16 neuron)"},
        {"name": "Model 2 (Ref)", "hidden": (29,), "lr": 0.01, "epoch": 250, "note": "1 Layer (29 neuron & LR 0.01 sama dgn Skema 5 jurnal)"},
        {"name": "Model 3", "hidden": (32,), "lr": 0.001, "epoch": 300, "note": "1 Layer (32 neuron)"},
        {"name": "Model 4", "hidden": (32, 16), "lr": 0.0001, "epoch": 350, "note": "2 Layer (32-16 neuron)"},
    ]

    results: list[dict[str, Any]] = []
    trained_models: list[MLPClassifier] = []
    for cfg in configs:
        model = build_bpnn(
            hidden_layers=cfg["hidden"],
            max_iter=cfg["epoch"],
            learning_rate_init=cfg["lr"],
            batch_size=bs_val,
            alpha=alpha_val,
            random_state=42,
        )
        model.fit(X_train_ad, y_train_ad)
        metrics = evaluate_model(model, X_test_z, y_test)
        results.append(
            {
                "name": cfg["name"],
                "note": cfg["note"],
                "hidden_layers": list(cfg["hidden"]),
                "hidden_layer": "-".join(str(x) for x in cfg["hidden"]),
                "jumlah_layer": len(cfg["hidden"]),
                "total_node": int(sum(cfg["hidden"])),
                "learning_rate": cfg["lr"],
                "epoch": cfg["epoch"],
                "batch_size": bs_val,
                "y_test": y_test,
                **metrics,
            }
        )
        trained_models.append(model)

    best_idx = select_best_index(results)
    best_res = results[best_idx]
    best_model = trained_models[best_idx]

    best_bundle = {
        "model": best_model,
        "scaler": scaler_z,
        "imputer": split_data["imputer"],
        "feature_names": split_data["feature_names"],
        "bmi_train_median": split_data["bmi_train_median"],
        "architecture": best_res["hidden_layers"],
        "scheme": "adasyn_zscore",
        "scheme_label": "ADASYN + Z-Score (StandardScaler)",
        "metrics": {
            "accuracy": best_res["accuracy"],
            "precision": best_res["precision"],
            "recall": best_res["recall"],
            "f1_score": best_res["f1_score"],
            "roc_auc": best_res["roc_auc"],
            "confusion_matrix": [
                [best_res["tn"], best_res["fp"]],
                [best_res["fn"], best_res["tp"]],
            ],
        },
        "hyperparameters": {
            "activation_hidden": "relu",
            "activation_output": "logistic (sigmoid)",
            "optimizer": "adam",
            "alpha_l2": alpha_val,
            "learning_rate_init": best_res["learning_rate"],
            "max_iter": best_res["epoch"],
            "batch_size": bs_val,
            "early_stopping": False,
            "n_iter_converged": best_res["n_iter"],
        },
    }
    bundle_path = MODEL_DIR / "best_bpnn_bundle.joblib"
    joblib.dump(best_bundle, bundle_path)

    plots = [bal_fig] + save_visualizations(results)

    summary_cols = [
        "name",
        "note",
        "hidden_layers",
        "hidden_layer",
        "jumlah_layer",
        "total_node",
        "learning_rate",
        "epoch",
        "batch_size",
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "roc_auc",
        "tn",
        "fp",
        "fn",
        "tp",
        "n_iter",
        "final_loss",
    ]
    df_out = pd.DataFrame([{k: r[k] for k in summary_cols} for r in results])
    df_out.to_csv(EXP_DIR / "model_comparison.csv", index=False)

    u_tr, c_tr = np.unique(y_train_ad, return_counts=True)
    summary_json = {
        "preprocessing_scheme": "ADASYN + Z-Score (StandardScaler)",
        "train_distribution_after_adasyn": dict(zip(u_tr.tolist(), c_tr.tolist())),
        "test_distribution_original": {"0": int((y_test == 0).sum()), "1": int((y_test == 1).sum())},
        "models": df_out.to_dict(orient="records"),
        "best_model": {
            "name": best_res["name"],
            "architecture": best_res["hidden_layers"],
            "epoch": best_res["epoch"],
            "metrics": best_bundle["metrics"],
            "hyperparameters": best_bundle["hyperparameters"],
        },
        "visualizations": plots,
        "model_bundle_path": str(bundle_path),
    }
    (EXP_DIR / "experiments_summary.json").write_text(
        json.dumps(summary_json, indent=2), encoding="utf-8"
    )

    print("=== EKSPERIMEN 4 MODEL BPNN (ADASYN + Z-Score, Epoch > 150) ===")
    print(
        df_out[
            [
                "name",
                "hidden_layer",
                "jumlah_layer",
                "total_node",
                "learning_rate",
                "epoch",
                "batch_size",
                "accuracy",
                "precision",
                "recall",
                "f1_score",
                "roc_auc",
                "tp",
                "fn",
            ]
        ].to_string(index=False)
    )
    print(f"\nModel terbaik terpilih: {best_res['name']} (19 -> {best_res['hidden_layer']} -> 1, Epoch {best_res['epoch']})")
    print(f"Bundle model disimpan ke: {bundle_path}")


if __name__ == "__main__":
    main()
