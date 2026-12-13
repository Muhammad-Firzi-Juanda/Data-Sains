# LAPORAN PROJECT 3 MATA KULIAH DATA SAINS

**Judul Project:** Klasifikasi Penyakit Stroke Menggunakan Backpropagation Neural Network (BPNN)  
**Dataset:** Stroke Prediction Dataset (Kaggle — Fedesoriano)  
**Referensi Utama Penelitian Terdahulu:** Gunawan, A., Hermawan, A., & Avianto, D. (2026)  

---

## BAB I – PENDAHULUAN

### 1.1 Latar Belakang
Stroke merupakan penyakit tidak menular yang terjadi akibat gangguan mendadak aliran darah ke jaringan otak—baik karena sumbatan (*iskemik*) maupun pecahnya pembuluh darah (*hemoragik*)—yang dapat menyebabkan kecacatan permanen hingga kematian apabila tidak ditangani secara cepat (Gunawan et al., 2026; Feigin et al., 2024). Berdasarkan studi beban penyakit global *Global Burden of Disease (GBD) 2021*, terdapat sekitar 11,9 juta kasus insiden stroke dan 93,8 juta kasus prevalensi stroke di seluruh dunia, dengan faktor risiko metabolik dan gaya hidup seperti hipertensi, kadar glukosa darah tinggi, dan indeks massa tubuh (BMI) tinggi berkontribusi besar terhadap beban disabilitas global (Feigin et al., 2024).

Deteksi dini risiko stroke sangat penting untuk membantu tenaga kesehatan dan masyarakat melakukan intervensi preventif sebelum kejadian akut terjadi. Namun, keterkaitan antar faktor risiko klinis dan demografis—seperti usia, hipertensi, penyakit jantung, kadar glukosa, BMI, dan kebiasaan merokok—bersifat kompleks serta non-linear. Pendekatan *Machine Learning*, khususnya *Backpropagation Neural Network* (BPNN), mampu mempelajari pola non-linear multivariat tersebut melalui fase *feedforward* dan propagasi balik kesalahan (*backpropagation*) untuk memperbarui bobot jaringan secara iteratif (Azhima et al., 2024; Gunawan et al., 2026).

Penelitian terdahulu oleh Gunawan, Hermawan, dan Avianto (2026) menguji *Stroke Prediction Dataset* (5.110 data pasien) menggunakan satu arsitektur BPNN tetap (`19 : 29 : 1`), dan menyimpulkan bahwa skema terbaiknya (Skema 5) adalah kombinasi **`ADASYN + Z-Score` serta *hyperparameter tuning*** (`learning rate` `0,01` dan `epoch` `100` dari rentang `50–150`). Berangkat dari temuan tersebut, penelitian ini menerapkan teknik *preprocessing* terbaik dari jurnal referensi (**`ADASYN + Z-Score`**) secara ketat tanpa *data leakage* (hanya pada data latih), lalu **mengembangkan** pemodelan melalui **4 konfigurasi model BPNN** dengan variasi arsitektur *hidden layer*, variasi *learning rate* sesuai rentang jurnal (`0,1`, `0,01`, `0,001`, `0,0001`—di mana model berarsitektur sama `19 → 29 → 1` mempertahankan `learning rate = 0,01` milik Skema 5 jurnal), serta **jumlah *epoch* yang berbeda dan lebih tinggi dari jurnal (`200`, `250`, `300`, dan `350` *epoch*)**, dievaluasi dengan metrik lengkap termasuk **ROC-AUC** dan **Confusion Matrix** pada data uji asli sebelum diimplementasikan ke dalam aplikasi web.

### 1.2 Rumusan Masalah
1. Bagaimana tahapan pembersihan, *encoding*, imputasi median, standardisasi `Z-Score`, *oversampling* `ADASYN`, dan pembagian data bebas *data leakage* pada *Stroke Prediction Dataset* (5.110 baris, 12 kolom)?
2. Bagaimana perbandingan kinerja 4 model BPNN dengan variasi arsitektur (`19 → 16 → 1`, `19 → 29 → 1` [referensi], `19 → 32 → 1`, dan `19 → 32 → 16 → 1`), variasi *learning rate* (`0,1`, `0,01`, `0,001`, `0,0001`), dan variasi *epoch* (`200`, `250`, `300`, `350`) menggunakan pendekatan terbaik jurnal (`ADASYN + Z-Score`) ketika dievaluasi pada data uji asli menggunakan *Accuracy*, *Precision*, *Recall*, *F1-Score*, *Confusion Matrix*, dan *ROC-AUC*?
3. Model manakah yang menghasilkan performa paling optimal dalam mengenali kelas stroke, dan bagaimana implementasinya ke dalam aplikasi prediksi risiko stroke?

### 1.3 Tujuan
1. Mengidentifikasi permasalahan deteksi dini risiko stroke dan menjelaskan landasan referensi ilmiah bagi setiap fitur yang digunakan pada *Stroke Prediction Dataset*.
2. Menerapkan alur *Data Science* bebas *data leakage* mulai dari pembersihan data, *one-hot encoding* menjadi 19 fitur input, pembagian data latih–uji 80:20 secara *stratified*, imputasi median latih, standardisasi `Z-Score`, dan *balancing* `ADASYN` khusus pada data latih.
3. Melakukan eksperimen perbandingan **4 model BPNN** dengan variasi arsitektur, variasi *learning rate* (`0,1`, `0,01`, `0,001`, `0,0001`), dan variasi *epoch* yang lebih tinggi dari referensi (`200`, `250`, `300`, `350` *epoch*).
4. Menentukan model terbaik secara objektif berdasarkan hasil evaluasi nyata (dengan fokus pada *Recall* dan *ROC-AUC* untuk kelas stroke) dan mengimplementasikannya menjadi aplikasi web Streamlit yang sederhana dan mudah digunakan.

### 1.4 Manfaat
1. **Manfaat Akademis:** Memberikan kajian empiris yang ringkas dan dapat direproduksi mengenai pengaruh arsitektur *hidden layer* BPNN dan jumlah *epoch* (`200–350`) pada skema `ADASYN + Z-Score` yang dievaluasi secara jujur pada data uji asli.
2. **Manfaat Praktis:** Menghasilkan aplikasi skrining awal risiko stroke berbasis web yang menampilkan probabilitas, kategori risiko, faktor risiko teridentifikasi, serta informasi model secara jelas.

---

## BAB II – TINJAUAN PUSTAKA

### 2.1 Data Science
*Data Science* adalah disiplin interdisipliner yang mengintegrasikan statistika, pemrograman, dan pengetahuan domain untuk mengekstraksi pola bermakna dari data melalui tahapan sistematis: perumusan masalah, pengumpulan data, pemahaman dan pembersihan data, *preprocessing*, pemodelan, evaluasi, hingga implementasi aplikasi pendukung keputusan.

### 2.2 Machine Learning
*Machine Learning* merupakan cabang kecerdasan buatan yang memungkinkan sistem mempelajari pola dari data tanpa pemrograman aturan eksplisit. Pada klasifikasi biner medis seperti prediksi stroke, algoritma *supervised learning* memetakan vektor fitur klinis $X \in \mathbb{R}^d$ menuju label target diskrit $y \in \{0, 1\}$.

### 2.3 Backpropagation Neural Network (BPNN)
*Backpropagation Neural Network* (BPNN) adalah arsitektur jaringan saraf tiruan *feedforward* berlapis jamak (*Multi-Layer Perceptron*) yang terdiri dari *input layer*, satu atau lebih *hidden layer*, dan *output layer*. Pembelajaran berlangsung dalam dua fase (Gunawan et al., 2026):
1. **Fase *Feedforward*:** Sinyal masukan mengalir dari *input layer* ke *hidden layer* dengan fungsi aktivasi **ReLU** ($f(z) = \max(0, z)$) untuk mempercepat konvergensi dan mencegah *vanishing gradient*, lalu ke *output layer* menggunakan fungsi aktivasi **Sigmoid** ($\sigma(z) = \frac{1}{1 + e^{-z}}$) untuk menghasilkan probabilitas kelas positif pada rentang $(0, 1)$.
2. **Fase *Backpropagation*:** Selisih (*log-loss*) antara keluaran prediksi dan target aktual dipropagasikan balik dari lapisan keluaran menuju lapisan tersembunyi untuk memperbarui bobot dan bias menggunakan optimizer *Adam*.

### 2.4 Permasalahan/Domain yang Diteliti (Penyakit Stroke)
Penyakit stroke dipicu oleh interaksi faktor demografis, vaskular, metabolik, dan gaya hidup. Studi internasional **INTERSTROKE** di 32 negara membuktikan sepuluh faktor risiko yang dapat dimodifikasi—termasuk hipertensi, penyakit jantung, diabetes/glukosa darah tinggi, obesitas, dan merokok—bertanggung jawab atas sekitar 90% risiko stroke global (O'Donnell et al., 2016). Karena proporsi penderita stroke jauh lebih kecil dibanding non-stroke, dataset klinis stroke bersifat sangat *imbalanced*, sehingga evaluasi wajib memperhatikan sensitivitas (*Recall*) dan *ROC-AUC* (Melnykova et al., 2025).

### 2.5 Dataset
Dataset yang digunakan adalah **Stroke Prediction Dataset** oleh Fedesoriano dari Kaggle (`healthcare-dataset-stroke-data.csv`), terdiri dari **5.110 baris data pasien** dan **12 kolom** (1 pengenal `id`, 10 fitur klinis/demografis, dan 1 variabel target `stroke`).

### 2.6 Fitur yang Digunakan dan Referensi Pendukung
Setiap fitur yang digunakan memiliki landasan referensi ilmiah yang dapat diverifikasi sebagai berikut:

| No | Nama Fitur | Tipe & Nilai | Alasan Penggunaan & Referensi Pendukung |
|---|---|---|---|
| 1 | `gender` | Kategorikal (`Female`, `Male`, `Other`) | Digunakan karena studi epidemiologi *GBD 2021* dan penelitian klinis menunjukkan perbedaan profil insiden serta faktor risiko stroke antara laki-laki dan perempuan (Feigin et al., 2024; Gunawan et al., 2026). |
| 2 | `age` | Numerik (`0,08` – `82,0` tahun) | Digunakan karena usia merupakan prediktor demografis terkuat risiko stroke akibat penuaan vaskular dan akumulasi komorbiditas (Feigin et al., 2024; Tang et al., 2026). |
| 3 | `hypertension` | Biner (`0` = Tidak, `1` = Ya) | Digunakan karena studi **INTERSTROKE** membuktikan hipertensi sebagai faktor risiko tunggal terbesar dengan *Population Attributable Risk* (PAR) sebesar 47,9% terhadap seluruh kejadian stroke global (O'Donnell et al., 2016). |
| 4 | `heart_disease` | Biner (`0` = Tidak, `1` = Ya) | Digunakan karena gangguan jantung (seperti fibrilasi atrium dan penyakit jantung koroner) meningkatkan risiko emboli kardioembolik ke pembuluh darah otak (O'Donnell et al., 2016). |
| 5 | `ever_married` | Kategorikal (`Yes`, `No`) | Digunakan karena meta-analisis Wong et al. (2018) serta studi Dhindsa et al. (2020) menunjukkan hubungan signifikan antara status pernikahan dengan dukungan sosial, kepatuhan kesehatan, dan perbedaan risiko stroke; juga berkorelasi erat dengan struktur usia pada dataset (Elangovan et al., 2024). |
| 6 | `work_type` | Kategorikal (`Private`, `Self-employed`, `Govt_job`, `children`, `Never_worked`) | Digunakan karena jenis pekerjaan mencerminkan paparan stres psikososial, pola aktivitas fisik, dan kondisi sosioekonomi yang berkontribusi terhadap risiko stroke (O'Donnell et al., 2016; Elangovan et al., 2024). |
| 7 | `Residence_type` | Kategorikal (`Urban`, `Rural`) | Digunakan karena studi GBD dan evaluasi prediksi stroke menunjukkan perbedaan lingkungan tempat tinggal (*perkotaan* vs *pedesaan*) memengaruhi gaya hidup dan akses layanan kesehatan vaskular (Feigin et al., 2024; Gunawan et al., 2026). |
| 8 | `avg_glucose_level` | Numerik (`55,12` – `271,74` mg/dL) | Digunakan karena kadar glukosa darah tinggi (*hiperglikemia*/diabetes) mempercepat kerusakan endotel pembuluh darah dan aterosklerosis yang memicu stroke (O'Donnell et al., 2016; Feigin et al., 2024). |
| 9 | `bmi` | Numerik (`10,3` – `97,6` kg/m², 201 `N/A`) | Digunakan karena indeks massa tubuh (BMI) tinggi berkontribusi terhadap beban disabilitas stroke melalui jalur sindrom metabolik dan hipertensi (Feigin et al., 2024; O'Donnell et al., 2016). |
| 10 | `smoking_status` | Kategorikal (`never smoked`, `formerly smoked`, `smokes`, `Unknown`) | Digunakan karena kebiasaan merokok aktif maupun riwayat merokok merusak dinding pembuluh darah dan meningkatkan risiko stroke iskemik maupun hemoragik (O'Donnell et al., 2016). |
| — | `stroke` *(Target)* | Biner (`0` = Non-Stroke, `1` = Stroke) | Variabel target klasifikasi biner sebagai indikator pernah/tidaknya pasien mengalami stroke (Fedesoriano, 2021; Gunawan et al., 2026). |

*(Kolom `id` tidak digunakan sebagai fitur karena hanya berupa pengenal administratif unik tanpa nilai prediktif klinis).*

### 2.7 Penelitian Terdahulu
1. **Gunawan, Hermawan, dan Avianto (2026)** menguji BPNN arsitektur tetap `19 : 29 : 1` pada dataset stroke Kaggle dengan variasi teknik *balancing* (`Tanpa Balancing`, `SMOTE + MinMaxScaler`, dan `ADASYN + Z-Score`) serta variasi `epoch` (`50`, `100`, `150`). Kesimpulan jurnal menunjukkan bahwa kombinasi **`ADASYN + Z-Score`** memberikan performa terbaik di antara seluruh skema.
2. **Azhima et al. (2024)** menerapkan BPNN dengan *oversampling* dan normalisasi pada dataset stroke serta menunjukkan peningkatan signifikan dalam mengenali kelas minoritas dibanding data mentah.
3. **Tang et al. (2026)** menegaskan bahwa proses *oversampling* wajib diterapkan **hanya pada data latih** setelah pembagian data untuk menghindari *data leakage*, sekaligus menyoroti `age` dan `avg_glucose_level` sebagai fitur paling berpengaruh.
4. **Solikhun dan Amalya (2023)** menguji BPNN metode *Levenberg-Marquardt* (`10-10-1`) pada 5.110 data stroke dan memperoleh MSE `0,0550`.
5. **Alwaliyanto et al. (2025)** menerapkan **ADASYN** pada data uji tidak seimbang asli menggunakan SVM dan melaporkan performa realistis untuk kelas stroke sebesar `ROC-AUC = 0,8333`, `Recall = 0,7827`, dan `F1-Score = 0,2181`.

---

## BAB III – METODOLOGI

### 3.1 Tahapan Penelitian
Penelitian mengikuti alur *Data Science* yang ringkas dan terstruktur:
1. **Identifikasi Masalah & Tinjauan Referensi Fitur**
2. **Audit & Pembersihan Data** (`src/01_data_cleaning.py`)
3. **Preprocessing & Pembagian Data Anti-*Data Leakage*** (`src/02_preprocessing.py`: *encoding* `19` fitur, *stratified split* `80:20`, imputasi median latih, standardisasi `Z-Score`, serta `ADASYN` khusus data latih)
4. **Eksperimen Tunggal 4 Model BPNN** (`src/03_experiments.py`: 4 variasi arsitektur dan 4 variasi *epoch* `200, 250, 300, 350`)
5. **Evaluasi, Pemilihan Model Terbaik, & Implementasi Aplikasi Web** (`src/inference.py` & `app.py`)

### 3.2 Sumber Data
Data sekunder bersumber dari Kaggle: *Stroke Prediction Dataset* oleh Fedesoriano (`Dataset/healthcare-dataset-stroke-data.csv`), berjumlah `5.110` baris dan `12` kolom.

### 3.3 Deskripsi Dataset
Dataset memiliki 3 fitur numerik (`age`, `avg_glucose_level`, `bmi`), 2 fitur biner (`hypertension`, `heart_disease`), 5 fitur kategorikal (`gender`, `ever_married`, `work_type`, `Residence_type`, `smoking_status`), 1 kolom `id`, dan 1 label target `stroke`.

### 3.4 Pemilihan Fitur dan Encoding
Agar sesuai dengan struktur 19 neuron masukan pada jurnal referensi (Gunawan et al., 2026):
- `ever_married` dikodekan biner (`Yes` → `1`, `No` → `0`) = `1` fitur.
- `gender` (2), `work_type` (5), `Residence_type` (2), dan `smoking_status` (4) diubah dengan *One-Hot Encoding* = `13` fitur.
- `age`, `hypertension`, `heart_disease`, `avg_glucose_level`, `bmi` = `5` fitur.  
Total = **19 fitur input**.

### 3.5 Preprocessing, Standardisasi Z-Score, dan Balancing ADASYN
- **Pembersihan Data:** Menghapus kolom `id`, memverifikasi duplikat (`0` baris duplikat), dan menghapus 1 baris anomali `gender == 'Other'` (`stroke = 0`, 0,02% data) sehingga tersisa `5.109` baris (`4.860` non-stroke dan `249` stroke).
- **Penanganan Missing Value `bmi` (201 baris):** Nilai `bmi` kosong tidak dihapus karena 40 dari 201 baris tersebut adalah kasus `stroke = 1` (16,06% kelas minoritas). Digunakan **imputasi median** yang di-*fit* **hanya pada data latih** (`SimpleImputer(strategy='median')`) setelah *split* agar bebas *data leakage*.
- **Penanganan Outlier & `'Unknown'`:** Nilai `avg_glucose_level` dan `bmi` tinggi dipertahankan karena bermakna klinis, begitu pula kategori `'Unknown'` pada `smoking_status` (30,22%).
- **Metode Terbaik Referensi (`ADASYN + Z-Score`):**
  1. **Z-Score Standardization (`StandardScaler`):** Menstandarkan setiap fitur menggunakan rata-rata $\mu$ dan simpangan baku $\sigma$ dari data latih:
     $$z = \frac{x - \mu}{\sigma}$$
  2. **ADASYN (*Adaptive Synthetic Sampling*, He et al., 2008):** Menghitung tingkat kesulitan setiap sampel minoritas berdasarkan proporsi tetangga mayoritas ($r_i = \Delta_i / k$) dan membangkitkan sampel sintetis $G_i = r_i \times G$ secara adaptif **hanya pada data latih** agar BPNN lebih sensitif mengenali kasus stroke di area perbatasan.

### 3.6 Pembagian Data
Dataset bersih (`5.109` baris) dibagi dengan **Stratified Train-Test Split 80:20** (`random_state = 42`):
- **Data Latih (80%):** `4.087` baris (`3.888` non-stroke [95,13%] dan `199` stroke [4,87%]). Setelah `ADASYN`, menjadi `7.837` baris (`3.888` non-stroke dan `3.949` stroke).
- **Data Uji (20%):** `1.022` baris (`972` non-stroke [95,13%] dan `50` stroke [4,87%]) — **tetap dipertahankan dalam distribusi asli tanpa *oversampling*** agar bebas *data leakage*.

### 3.7 Perancangan Arsitektur dan Skenario 4 Model BPNN
Penelitian ini menggunakan **1 tahap eksperimen terpadu** yang menguji **4 model BPNN** (seluruhnya menggunakan `ADASYN + Z-Score`), di mana `Model 2` memakai arsitektur (`19 → 29 → 1`) dan *learning rate* (`0,01`) yang sama dengan model terbaik Skema 5 jurnal referensi, sementara tiga model lainnya memvariasikan arsitektur, *learning rate* (`0,1`, `0,001`, `0,0001`), serta *epoch* yang **lebih tinggi dari batas maksimum jurnal (`150` *epoch*)**:
1. **Model 1:** `19 → 16 → 1` (1 *hidden layer*: `16` neuron, **`LR = 0,1`**, **`Epoch = 200`**)
2. **Model 2 (Ref):** `19 → 29 → 1` (1 *hidden layer*: `29` neuron, **`LR = 0,01`**, **`Epoch = 250`** — *arsitektur & LR sama dengan Skema 5 jurnal*)
3. **Model 3:** `19 → 32 → 1` (1 *hidden layer*: `32` neuron, **`LR = 0,001`**, **`Epoch = 300`**)
4. **Model 4:** `19 → 32 → 16 → 1` (2 *hidden layer*: `32–16` neuron, **`LR = 0,0001`**, **`Epoch = 350`**)

### 3.8 Parameter Model
Seluruh model BPNN dibangun menggunakan `MLPClassifier` (`scikit-learn 1.9.1`) dengan konfigurasi:
- **Input Neuron:** `19` | **Output Neuron:** `1`
- **Aktivasi Hidden Layer:** `ReLU` | **Aktivasi Output Layer:** `Sigmoid` (`logistic`)
- **Optimizer:** `Adam` | **Learning Rate:** `0,1`, `0,01`, `0,001`, `0,0001` (berbeda tiap model sesuai rentang *tuning* jurnal)
- **Regularisasi L2 (`alpha`):** `0,5` (mencegah *overfitting* pada titik sintetis ADASYN)
- **Batch Size:** `64` | **Epoch:** `200`, `250`, `300`, `350` (dijalankan penuh sesuai konfigurasi tiap model)

### 3.9 Metode Evaluasi
Setiap model dievaluasi pada data uji asli (`n = 1.022`) menggunakan **Confusion Matrix** ($TP, TN, FP, FN$), **Accuracy**, **Precision**, **Recall (Sensitivity)**, **F1-Score**, dan **ROC-AUC**. Karena dataset tidak seimbang, pemilihan model terbaik memprioritaskan kemampuan mendeteksi kelas stroke (**ROC-AUC**, **Recall**, dan **F1-Score**).

### 3.10 Perancangan Aplikasi
Model terbaik beserta `SimpleImputer` dan `StandardScaler` disimpan dalam `models/best_bpnn_bundle.joblib`, lalu diintegrasikan melalui `src/inference.py` ke aplikasi web Streamlit minimalis bernuansa merah–putih (`app.py`) tanpa *sidebar* maupun *toolbar* atas.

---

## BAB IV – HASIL DAN PEMBAHASAN

### 4.1 Hasil Data Understanding dan Pembersihan Data
Hasil audit pada `5.110` data mentah melalui `src/01_data_cleaning.py`:
- **Missing Value:** Hanya kolom `bmi` yang kosong (`201` baris / `3,93%`), dengan proporsi `16,06%` (`40/249`) pada kelas stroke dan `3,31%` (`161/4.861`) pada kelas non-stroke. Karena itu digunakan imputasi median (bukan penghapusan) agar tidak membuang 16,06% kasus stroke. *(Catatan audit: jurnal referensi menulis `4.881` non-stroke + `249` stroke = `5.110`, sedangkan jumlah aktual pada dataset Kaggle adalah `4.861` non-stroke + `249` stroke = `5.110`).*
- **Duplikat & Anomali:** Terdapat `0` duplikat baris maupun fitur, serta `1` baris `gender == 'Other'` (`stroke = 0`) yang dihapus sehingga dataset bersih berjumlah `5.109` baris × `11` kolom (`4.860` non-stroke, `249` stroke, rasio **19,52 : 1**).
- **Analisis Outlier IQR:** `age` memiliki `0` outlier (`0,08–82,0`), `avg_glucose_level` memiliki `627` nilai di atas batas atas IQR (`> 169,36 mg/dL`, maks `271,74`), dan `bmi` memiliki `110` nilai di atas batas atas IQR (`> 47,50 kg/m²`, maks `97,6`).

Visualisasi audit dan pembersihan tersedia pada `outputs/cleaning/fig_01_missing_bmi_by_stroke.png`, `outputs/cleaning/fig_02_numeric_outliers_boxplot.png`, dan `outputs/cleaning/fig_03_class_distribution.png`.

### 4.2 Hasil Preprocessing (`ADASYN + Z-Score`)
Setelah *stratified split* 80:20 dan *encoding* `19` fitur input:
- Median `bmi` dari data latih adalah `28,10`.
- Data latih sebelum *balancing*: `3.888` non-stroke dan `199` stroke (`4.087` sampel).
- Data latih setelah `ADASYN + Z-Score`: `3.888` non-stroke dan `3.949` stroke (`7.837` sampel).
- Data uji tetap asli: `972` non-stroke dan `50` stroke (`1.022` sampel).  
Visualisasi distribusi sebelum & sesudah `ADASYN` beserta sebaran titik sintetisnya tersedia pada `outputs/experiments/fig_04_adasyn_before_after.png`.

### 4.3 Hasil Training
Keempat model menjalani seluruh *epoch* dan *learning rate* yang dikonfigurasikan:
- `Model 1` (`16` neuron, `LR = 0,1`, `200` epoch): *final log-loss* `0,481376`
- `Model 2 (Ref)` (`29` neuron, `LR = 0,01`, `250` epoch): *final log-loss* `0,434192`
- `Model 3` (`32` neuron, `LR = 0,001`, `300` epoch): *final log-loss* `0,424467`
- `Model 4` (`32-16` neuron, `LR = 0,0001`, `350` epoch): *final log-loss* `0,396315`  
Kurva *training loss* keempat model tersaji pada `outputs/experiments/fig_06_loss_curves.png`.

### 4.4 & 4.5 Hasil Eksperimen dan Evaluasi 4 Model
Tabel berikut menyajikan hasil evaluasi keempat model pada data uji asli (`n = 1.022`: `972` non-stroke dan `50` stroke) menggunakan format tabel Panduan Project 3:

| Eksperimen | Hidden Layer | Jumlah Layer | Total Node | Learning Rate | Epoch | Batch Size | Accuracy | Precision | Recall | F1-Score | ROC-AUC | TP | FN | FP | TN |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Model 1 | `16` | 1 | 16 | 0,1 | 200 | 64 | 0,7515 | 0,1331 | 0,7400 | 0,2256 | 0,8174 | 37 | 13 | 241 | 731 |
| Model 2 (Ref) | `29` | 1 | 29 | 0,01 | 250 | 64 | 0,6849 | 0,1069 | 0,7400 | 0,1869 | 0,8063 | 37 | 13 | 309 | 663 |
| **Model 3 (Terbaik)** | **`32`** | **1** | **32** | **0,001** | **300** | **64** | **0,7466** | **0,1333** | **0,7600** | **0,2269** | **0,8266** | **38** | **12** | **247** | **725** |
| Model 4 | `32-16` | 2 | 48 | 0,0001 | 350 | 64 | 0,7935 | 0,1454 | 0,6600 | 0,2383 | 0,7980 | 33 | 17 | 194 | 778 |

Visualisasi perbandingan metrik, *Confusion Matrix*, dan kurva ROC keempat model tersedia pada `outputs/experiments/fig_05_model_comparison.png`, `fig_07_confusion_matrices.png`, dan `fig_08_roc_curves.png`.

### 4.6 Perbandingan dan Pemilihan Model Terbaik
1. **Model 3 (`19 → 32 → 1`, `LR = 0,001`, `Epoch = 300`, `ADASYN + Z-Score`)** terpilih sebagai **model terbaik** karena memperoleh **ROC-AUC tertinggi (`0,8266`)** dan **Recall tertinggi (`76,00%` — berhasil mendeteksi 38 dari 50 kasus stroke)**, dengan *F1-Score* `0,2269`.
2. **Keunggulan atas Konfigurasi Referensi (`Model 2: 19 → 29 → 1`, `LR = 0,01`, `Epoch = 250`):** Pada pengujian data uji asli yang sama, `Model 3` (`32` neuron, `LR = 0,001`, `300` epoch) mengungguli arsitektur dan *learning rate* Skema 5 jurnal di seluruh metrik: *Accuracy* (`74,66%` vs `68,49%`), *Precision* (`0,1333` vs `0,1069`), *Recall* (`76,00%` vs `74,00%`), *F1-Score* (`0,2269` vs `0,1869`), dan *ROC-AUC* (`0,8266` vs `0,8063`). Hal ini sejalan dengan temuan bahwa *learning rate* yang terlalu besar (`0,01`–`0,1`) cenderung membuat batas keputusan berosilasi pada data *ADASYN*, sedangkan `0,001` lebih stabil.
3. **Dampak Arsitektur 2 Layer (`Model 4: 32-16`, `LR = 0,0001`, `Epoch = 350`):** Dengan *learning rate* sangat kecil (`0,0001`) pada 2 *hidden layer*, model mencatat *Accuracy* (`79,35%`) dan *F1-Score* (`0,2383`) tertinggi karena lebih konservatif memprediksi positif (`FP` turun menjadi `194`), namun **Recall turun menjadi `66,00%`** (`33/50` stroke terdeteksi) dan *ROC-AUC* lebih rendah (`0,7980`), sehingga kurang sensitif dibanding `Model 3` untuk skrining awal stroke.

### 4.7 Analisis Perbedaan dengan Jurnal Referensi
Pada Gunawan et al. (2026), Skema 5 (`ADASYN + Z-Score + Tuning`) melaporkan `Accuracy = 96,47%` dan `F1-Score = 96,47%` karena evaluasi *5-fold cross-validation* dilakukan di atas distribusi data yang ikut diseimbangkan (50:50). Sebaliknya, pada penelitian ini **100% data uji mempertahankan distribusi klinis asli (`972` non-stroke vs `50` stroke = 4,87%)** agar bebas *data leakage*, sehingga hasil `Recall = 76,00%`, `F1-Score = 0,2269`, dan `ROC-AUC = 0,8266` sejalan dengan hasil realistis pada studi *imbalanced* Alwaliyanto et al. (2025) yang mencatat `Recall = 78,27%`, `F1-Score = 0,2181`, dan `ROC-AUC = 0,8333`.

### 4.8 Implementasi Aplikasi
Model terbaik (`Model 3: 19 → 32 → 1`, `300` epoch, `ADASYN + Z-Score`) disimpan pada `models/best_bpnn_bundle.joblib` dan diimplementasikan ke dalam aplikasi web Streamlit (`app.py` + `src/inference.py`). Pengujian unit melalui `tests/test_inference.py` menunjukkan:
- **Skenario Pasien Risiko Rendah** (Perempuan, 24 tahun, tanpa hipertensi/penyakit jantung, glukosa `82,0 mg/dL`, BMI `22,0`, tidak pernah merokok): menghasilkan probabilitas stroke **`1,20%`** → klasifikasi **`Tidak Berisiko Stroke (0)`** (`Risiko Rendah`).
- **Skenario Pasien Risiko Tinggi** (Laki-laki, 76 tahun, hipertensi, penyakit jantung, glukosa `225,0 mg/dL`, BMI `34,5`, mantan perokok): menghasilkan probabilitas stroke **`92,98%`** → klasifikasi **`Berisiko Stroke (1)`** (`Risiko Tinggi`).

### 4.9 Tampilan & Cara Menjalankan Aplikasi
Untuk menjalankan antarmuka aplikasi secara lokal:
```bash
streamlit run app.py
```
Aplikasi dirancang minimalis dominan merah dan putih tanpa *sidebar* maupun *toolbar* atas, menampilkan *banner* judul, formulir input 2 kolom (10 fitur klinis), kartu hasil prediksi beserta probabilitas dan faktor risiko yang teridentifikasi, serta kartu **Informasi Metode & Model yang Digunakan** (`19 → 32 → 1`, `ADASYN + Z-Score`, `300` Epoch, `LR = 0,001`, `Batch Size = 64`).

### 4.10 Pembahasan Menyeluruh
Penggunaan pendekatan terbaik dari jurnal (`ADASYN + Z-Score`) yang dipadukan dengan eksperimen 4 model BPNN bervariasi arsitektur, *learning rate* (`0,1`–`0,0001`), dan *epoch* (`200–350`) membuktikan bahwa konfigurasi `19 → 32 → 1` dengan `LR = 0,001` pada `300` epoch dan regularisasi L2 (`alpha = 0,5`) mampu memaksimalkan deteksi kasus stroke (`Recall = 76,00%`, `ROC-AUC = 0,8266`) secara jujur dan bebas *data leakage*.

---

## BAB V – KESIMPULAN

### 5.1 Kesimpulan
1. Pembersihan *Stroke Prediction Dataset* (`5.110` baris) menghasilkan `5.109` baris bersih (`4.860` non-stroke dan `249` stroke) dengan mempertahankan seluruh kasus stroke melalui imputasi median `bmi` khusus data latih (`28,10`), dilanjutkan standardisasi `Z-Score` dan *balancing* `ADASYN` khusus data latih (`3.888` non-stroke dan `3.949` stroke) sementara `1.022` data uji tetap asli.
2. Dari 4 model BPNN dengan variasi arsitektur, *learning rate* (`0,1`, `0,01`, `0,001`, `0,0001`), dan *epoch* di atas 150 (`200`, `250`, `300`, `350`), **Model 3 (`19 → 32 → 1`, `LR = 0,001`, `Epoch = 300`, `Batch Size = 64`)** terpilih sebagai model terbaik dengan **`Recall = 76,00%` (`38/50` kasus stroke terdeteksi)**, **`ROC-AUC = 0,8266`**, **`F1-Score = 0,2269`**, **`Precision = 13,33%`**, dan **`Accuracy = 74,66%`**—mengungguli konfigurasi referensi `19 → 29 → 1` dengan `LR = 0,01` (`Recall = 74,00%`, `ROC-AUC = 0,8063`, `F1 = 0,1869`).
3. Model terbaik berhasil diimplementasikan ke dalam aplikasi web Streamlit (`app.py`) dengan antarmuka sederhana merah–putih untuk memprediksi risiko stroke secara *real-time*.

### 5.2 Saran dan Pengembangan
1. Melakukan penyesuaian *decision threshold* berbasis kurva *Precision–Recall* pada probabilitas keluaran BPNN jika ingin menyeimbangkan ulang rasio *False Positive* dan *Recall* sesuai kebutuhan klinis.
2. Melakukan validasi eksternal pada dataset klinis rumah sakit lokal agar generalisasi model lebih teruji.

---

## DAFTAR PUSTAKA

- Alwaliyanto, Gusti, S. K., Afrianty, I., & Syafria, F. (2025). Penerapan Metode ADASYN Dalam Mengatasi Imbalanced Data Untuk Klasifikasi Penyakit Stroke Menggunakan Support Vector Machine. *Bulletin of Computer Science Research*, 5(4), 532–541. https://doi.org/10.47065/bulletincsr.v5i4.612
- Azhima, M., Afrianty, I., Budianita, E., & Gusti, S. K. (2024). Penerapan Metode Backpropagation Neural Network untuk Klasifikasi Penyakit Stroke. *KLIK: Kajian Ilmiah Informatika dan Komputer*, 4(6), 3013–3021. https://doi.org/10.30865/klik.v4i6.1956
- Dhindsa, D. S., Khambhati, J., Schultz, W. M., Tahhan, A. S., & Quyyumi, A. A. (2020). Marital status and outcomes in patients with cardiovascular disease. *Trends in Cardiovascular Medicine*, 30(4), 215–220. https://doi.org/10.1016/j.tcm.2019.05.012
- Elangovan, V. S., Devarajan, R., Khalaf, O. I., Sharif, M. S., & Elmedany, W. (2024). Analyzing an Imbalanced Stroke Prediction Dataset Using Machine Learning Techniques. *Karbala International Journal of Modern Science*, 10(2), 246–259. https://doi.org/10.33640/2405-609X.3355
- Fedesoriano. (2021). *Stroke Prediction Dataset*. Kaggle. https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset
- Feigin, V. L., et al. (GBD 2021 Stroke Risk Factor Collaborators). (2024). Global, regional, and national burden of stroke and its risk factors, 1990–2021: a systematic analysis for the Global Burden of Disease Study 2021. *The Lancet Neurology*, 23(10), 973–1003. https://doi.org/10.1016/S1474-4422(24)00369-7
- Gunawan, A., Hermawan, A., & Avianto, D. (2026). Analisis Pengaruh Preprocessing Data dan Hyperparameter Tuning pada Backpropagation Neural Network dalam Klasifikasi Stroke. *Bulletin of Computer Science Research*, 6(2), 682–692. https://doi.org/10.47065/bulletincsr.v6i2.956
- He, H., Bai, Y., Garcia, E. A., & Li, S. (2008). ADASYN: Adaptive synthetic sampling approach for imbalanced learning. *2008 IEEE International Joint Conference on Neural Networks (IJCNN)*, 1322–1328. https://doi.org/10.1109/IJCNN.2008.4633969
- Melnykova, N., Patereha, Y., Skopivskyi, S., Farion, M., Fedushko, S., & Drohomyretska, K. (2025). Machine learning for stroke prediction using imbalanced data. *Scientific Reports*, 15(1), 1–20. https://doi.org/10.1038/s41598-025-01855-w
- O'Donnell, M. J., Chin, S. L., Rangarajan, S., et al. (INTERSTROKE Investigators). (2016). Global and regional effects of potentially modifiable risk factors associated with acute stroke in 32 countries (INTERSTROKE): a case-control study. *The Lancet*, 388(10046), 761–775. https://doi.org/10.1016/S0140-6736(16)30506-2
- Solikhun, & Amalya, N. (2023). Algoritma Backpropagation Metode Levenberg Marquardt Dalam Memprediksi Penyakit Stroke. *Bulletin of Computer Science Research*, 3(2), 191–196. https://doi.org/10.47065/bulletincsr.v3i2.229
- Tang, X., Tang, M., Liu, W., & Cui, S. (2026). Explainable machine learning for stroke risk prediction: a comparative study with SHAP-based interpretation. *Frontiers in Neurology*, 16, 1–12. https://doi.org/10.3389/fneur.2025.1716984
- Wong, C. W., Kwok, C. S., Narain, A., Gulati, M., Mihailidou, A. S., Wu, P., Alasnag, M., Myint, P. K., & Mamas, M. A. (2018). Marital status and risk of cardiovascular diseases: a systematic review and meta-analysis. *Heart*, 104(23), 1937–1948. https://doi.org/10.1136/heartjnl-2018-313005
