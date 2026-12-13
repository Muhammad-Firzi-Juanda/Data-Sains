"""Aplikasi Prediksi Risiko Penyakit Stroke (BPNN) — UI Minimalis Merah & Putih."""

from __future__ import annotations

import streamlit as st

from src.inference import load_model_bundle, predict_stroke_risk

st.set_page_config(
    page_title="Prediksi Risiko Stroke - BPNN",
    page_icon="❤️",
    layout="centered",
    initial_sidebar_state="collapsed",
)

CUSTOM_CSS = """
<style>
/* Sembunyikan header, toolbar, tombol Deploy, menu, footer, dan sidebar */
header[data-testid="stHeader"],
[data-testid="stToolbar"],
[data-testid="stAppDeployButton"],
.stDeployButton,
[data-testid="stSidebar"],
[data-testid="collapsedControl"],
#MainMenu,
footer {
    display: none !important;
    visibility: hidden !important;
}

.stApp {
    background-color: #FFFFFF;
    color: #1F2937;
}

.block-container {
    max-width: 780px;
    padding-top: 1.8rem !important;
    padding-bottom: 2.2rem !important;
}

.hero-banner {
    background: linear-gradient(135deg, #B91C1C 0%, #DC2626 100%);
    color: #FFFFFF;
    padding: 1.25rem 1.5rem;
    border-radius: 12px;
    margin-bottom: 1.25rem;
    box-shadow: 0 4px 14px rgba(185, 28, 28, 0.16);
}

.hero-banner h1 {
    margin: 0;
    font-size: 1.55rem;
    font-weight: 700;
    color: #FFFFFF;
}

.hero-banner p {
    margin: 0.35rem 0 0 0;
    font-size: 0.92rem;
    color: #FEE2E2;
}

/* Styling tombol utama merah */
div.stFormSubmitButton > button {
    width: 100%;
    background-color: #C81E1E !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 8px !important;
    padding: 0.65rem 1.2rem !important;
    font-weight: 600 !important;
    font-size: 1rem !important;
}

div.stFormSubmitButton > button:hover {
    background-color: #991B1B !important;
}

/* Form container putih bersih dengan border merah lembut */
[data-testid="stForm"] {
    background-color: #FFFFFF;
    border: 1.5px solid #FECACA;
    border-radius: 12px;
    padding: 1.2rem 1.25rem;
}

.result-card-risk {
    background-color: #FEF2F2;
    border: 1.5px solid #DC2626;
    border-left: 6px solid #B91C1C;
    border-radius: 10px;
    padding: 1rem 1.25rem;
    margin-top: 0.75rem;
}

.result-card-safe {
    background-color: #FFFFFF;
    border: 1.5px solid #FCA5A5;
    border-left: 6px solid #16A34A;
    border-radius: 10px;
    padding: 1rem 1.25rem;
    margin-top: 0.75rem;
}

.model-pill {
    background-color: #FFF5F5;
    border: 1px solid #FECACA;
    border-radius: 8px;
    padding: 0.75rem 1rem;
    font-size: 0.86rem;
    color: #7F1D1D;
    margin-top: 1rem;
}
</style>
"""


@st.cache_resource
def get_bundle():
    return load_model_bundle()


def collect_risk_factors(user_input: dict) -> list[str]:
    """Mengidentifikasi faktor risiko klinis dari input pengguna."""
    factors = []
    if float(user_input["age"]) >= 60:
        factors.append(f"Usia {user_input['age']:.0f} tahun (>= 60 tahun)")
    if int(user_input["hypertension"]) == 1:
        factors.append("Riwayat hipertensi")
    if int(user_input["heart_disease"]) == 1:
        factors.append("Riwayat penyakit jantung")
    if float(user_input["avg_glucose_level"]) >= 126:
        factors.append(f"Glukosa darah tinggi ({user_input['avg_glucose_level']:.1f} mg/dL)")
    if float(user_input["bmi"]) >= 30:
        factors.append(f"BMI obesitas ({user_input['bmi']:.1f} kg/m²)")
    if user_input["smoking_status"] in {"smokes", "formerly smoked"}:
        factors.append("Perokok aktif" if user_input["smoking_status"] == "smokes" else "Mantan perokok")
    return factors


def main() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    bundle = get_bundle()
    metrics = bundle["metrics"]
    hp = bundle["hyperparameters"]
    arch_str = f"19 → {' → '.join(str(n) for n in bundle['architecture'])} → 1"

    st.markdown(
        f"""
        <div class="hero-banner">
            <h1>Klasifikasi Risiko Penyakit Stroke</h1>
            <p>Backpropagation Neural Network (BPNN) • {bundle['scheme_label']}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.form("stroke_form"):
        col1, col2 = st.columns(2)
        with col1:
            gender = st.selectbox("Jenis Kelamin", ["Female", "Male"])
            age = st.number_input("Usia (Tahun)", min_value=0.1, max_value=100.0, value=55.0, step=1.0)
            hypertension = st.selectbox(
                "Hipertensi",
                options=[0, 1],
                format_func=lambda x: "Ya" if x == 1 else "Tidak",
            )
            heart_disease = st.selectbox(
                "Penyakit Jantung",
                options=[0, 1],
                format_func=lambda x: "Ya" if x == 1 else "Tidak",
            )
            ever_married = st.selectbox("Pernah Menikah", ["Yes", "No"])

        with col2:
            avg_glucose_level = st.number_input(
                "Rata-rata Glukosa (mg/dL)", min_value=40.0, max_value=350.0, value=105.0, step=0.5
            )
            bmi = st.number_input("BMI (kg/m²)", min_value=10.0, max_value=100.0, value=28.1, step=0.1)
            work_type = st.selectbox(
                "Jenis Pekerjaan",
                ["Private", "Self-employed", "Govt_job", "children", "Never_worked"],
            )
            residence_type = st.selectbox("Tempat Tinggal", ["Urban", "Rural"])
            smoking_status = st.selectbox(
                "Status Merokok",
                ["never smoked", "formerly smoked", "smokes", "Unknown"],
            )

        submitted = st.form_submit_button("Prediksi Risiko Stroke")

    if submitted:
        user_input = {
            "gender": gender,
            "age": age,
            "hypertension": hypertension,
            "heart_disease": heart_disease,
            "ever_married": ever_married,
            "work_type": work_type,
            "Residence_type": residence_type,
            "avg_glucose_level": avg_glucose_level,
            "bmi": bmi,
            "smoking_status": smoking_status,
        }
        result = predict_stroke_risk(user_input, bundle=bundle)
        prob_pct = result["probability_stroke"] * 100
        factors = collect_risk_factors(user_input)

        card_cls = "result-card-risk" if result["prediction"] == 1 else "result-card-safe"
        title_color = "#B91C1C" if result["prediction"] == 1 else "#15803D"
        factors_html = (
            "".join(f"<li>{f}</li>" for f in factors)
            if factors
            else "<li>Tidak ada faktor risiko mayor yang menonjol.</li>"
        )

        st.markdown(
            f"""
            <div class="{card_cls}">
                <div style="font-size:1.15rem;font-weight:700;color:{title_color};">
                    {result['label']} — {result['risk_tier']}
                </div>
                <div style="margin:0.4rem 0 0.5rem 0;font-size:0.98rem;">
                    Probabilitas Stroke: <strong>{prob_pct:.2f}%</strong>
                    &nbsp;|&nbsp; Non-Stroke: <strong>{result['probability_non_stroke']*100:.2f}%</strong>
                </div>
                <div style="font-size:0.88rem;color:#374151;">
                    <strong>Faktor Risiko Terdeteksi:</strong>
                    <ul style="margin:0.25rem 0 0 1.1rem;padding:0;">{factors_html}</ul>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        f"""
        <div class="model-pill" style="line-height:1.6;">
            <div style="font-weight:700;font-size:0.95rem;color:#991B1B;margin-bottom:0.35rem;">
                Informasi Metode &amp; Model yang Digunakan
            </div>
            <div><strong>Metode:</strong> Backpropagation Neural Network (BPNN / Multi-Layer Perceptron)</div>
            <div><strong>Arsitektur:</strong> <code>{arch_str}</code> (Hidden: {hp['activation_hidden'].upper()}, Output: Sigmoid)</div>
            <div><strong>Pelatihan:</strong> Optimizer {hp['optimizer'].title()}, Learning Rate {hp['learning_rate_init']}, {hp['max_iter']} Epoch, Batch Size {hp['batch_size']}</div>
            <div><strong>Preprocessing:</strong> {bundle['scheme_label']} (Imputasi Median &amp; Balancing khusus data latih)</div>
            <div><strong>Evaluasi Data Uji Asli (n = 1.022):</strong> Accuracy {metrics['accuracy']*100:.2f}% | Recall {metrics['recall']*100:.2f}% | Precision {metrics['precision']*100:.2f}% | F1-Score {metrics['f1_score']:.4f} | ROC-AUC {metrics['roc_auc']:.4f}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
