# Data-Sains — Klasifikasi Penyakit Stroke Menggunakan Backpropagation Neural Network (BPNN)

Tugas Project 3 Mata Kuliah Data Sains: pengembangan model klasifikasi risiko penyakit stroke menggunakan metode **Backpropagation Neural Network (BPNN)** dengan teknik *preprocessing* **ADASYN + Z-Score (`StandardScaler`)** bebas *data leakage*, serta implementasi ke dalam aplikasi web interaktif berbasis **Streamlit**.

## Struktur Proyek
- `Dataset/` — Dataset mentah Kaggle (*Stroke Prediction Dataset* oleh Fedesoriano) dan hasil pembersihan (`stroke_cleaned_base.csv`, `stroke_cleaned_imputed.csv`).
- `src/01_data_cleaning.py` — Audit kualitas data, pembersihan kolom `id` & kategori `Other`, serta visualisasi audit.
- `src/02_preprocessing.py` — Encoding `19` fitur, *stratified split* `80:20`, imputasi median data latih, standardisasi `Z-Score`, *oversampling* `ADASYN` khusus data latih, dan grafik sebaran `ADASYN`.
- `src/03_experiments.py` — Eksperimen 4 model BPNN (`16`, `29` [referensi], `32`, dan `32–16` neuron) dengan variasi *learning rate* (`0,1`, `0,01`, `0,001`, `0,0001`) dan *epoch* (`200`, `250`, `300`, `350`).
- `src/inference.py` & `app.py` — Aplikasi web prediksi risiko stroke (UI minimalis merah–putih).
- `models/best_bpnn_bundle.joblib` — Model terbaik (`Model 3: 19 → 32 → 1`, `LR = 0,001`, `Epoch = 300`, `ADASYN + Z-Score`).
- `outputs/` — Grafik visualisasi audit, pelatihan, *confusion matrix*, kurva ROC, serta ringkasan CSV/JSON.
- `tests/test_inference.py` — Pengujian unit alur inferensi.
- `LAPORAN_PROJECT_3.md` — Laporan lengkap Project 3 (BAB I–V & Daftar Pustaka).

## Ringkasan Hasil Model (Data Uji Asli `n = 1.022`)
| Model | Hidden Layer | Learning Rate | Epoch | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---|---|---|---|---|---|---|---|
| Model 1 | `16` | 0,1 | 200 | 0,7515 | 0,1331 | 0,7400 | 0,2256 | 0,8174 |
| Model 2 (Ref) | `29` | 0,01 | 250 | 0,6849 | 0,1069 | 0,7400 | 0,1869 | 0,8063 |
| **Model 3 (Terbaik)** | **`32`** | **0,001** | **300** | **0,7466** | **0,1333** | **0,7600** | **0,2269** | **0,8266** |
| Model 4 | `32-16` | 0,0001 | 350 | 0,7935 | 0,1454 | 0,6600 | 0,2383 | 0,7980 |

## Cara Menjalankan
```bash
pip install -r requirements.txt
python src/01_data_cleaning.py
python src/02_preprocessing.py
python src/03_experiments.py
streamlit run app.py
```
