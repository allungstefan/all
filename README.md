# Klasifikasi Status Kerusakan Tanaman Akibat Hama dan Pestisida (FNN, XGBoost & Ensemble)

Aplikasi web berbasis **Streamlit** untuk mengklasifikasikan kondisi tanaman ke dalam 3 status kerusakan menggunakan data pertanian tabular, dilengkapi *feature engineering*, *hyperparameter tuning*, dan *soft-voting ensemble*.

## a. Deskripsi Proyek

### Latar Belakang
Serangan hama dan penggunaan pestisida yang tidak tepat dapat menurunkan hasil panen serta menimbulkan risiko kerusakan lahan. Analisis berbasis *Machine Learning* membantu memetakan pola hubungan antara jumlah serangga, dosis pestisida mingguan, durasi pemakaian, jenis tanah, dan musim tanam terhadap kondisi tanaman.

### Tujuan Pengembangan
1. Membangun pipeline klasifikasi multi-kelas yang bebas *data leakage* untuk memprediksi kolom target `Crop_Damage`:
   - `0` — **Sehat (Alive)**
   - `1` — **Rusak - Penyebab Lain / Hama** *(label asli dataset: Damage due to other causes)*
   - `2` — **Rusak - Pestisida**
2. Membandingkan kinerja beberapa arsitektur model (XGBoost, Feedforward Neural Network, HistGradientBoosting, dan Soft-Voting Ensemble) pada data dengan ketidakseimbangan kelas (*class imbalance*).
3. Menerapkan model ke dalam antarmuka web interaktif yang responsif, mendukung prediksi tunggal, prediksi batch CSV, dan visualisasi evaluasi.

## b. Langkah-langkah Instalasi

### Prasyarat
- Python 3.11 / 3.12 (sesuai `runtime.txt` dan konfigurasi proyek)
- [PDM](https://pdm-project.org/) atau `pip`

### 1. Clone Repositori
```bash
git clone [https://github.com/allungstefan/all.git](https://github.com/allungstefan/all.git)
cd all
```

### 2. Pasang Dependensi

**Menggunakan PDM (disarankan):**
```bash
pdm install
```

**Menggunakan `pip` (alternatif):**
```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux/macOS:
# source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Jalankan Training (Opsional)
Artefak model sudah tersimpan di folder `src/model/`. Jalankan perintah berikut hanya jika ingin melatih ulang dari awal:
```bash
pdm run train
```

### 4. Jalankan Aplikasi Web (Lokal)
```bash
# Dengan PDM:
pdm run app

# Atau langsung dengan Streamlit:
streamlit run src/app.py
```

Aplikasi akan terbuka secara lokal di `http://localhost:8501`.

## c. Deskripsi Model

### Pra-pemrosesan & Feature Engineering
Pipeline memakai `ColumnTransformer` (imputasi median & `StandardScaler` untuk numerik, imputasi modus & `OneHotEncoder` untuk kategorikal) yang hanya di-*fit* pada data latih. Dari 8 fitur asli, ditambahkan fitur rekayasa deterministik:
- `Weeks_Used_Was_Missing` — indikator nilai kosong awal pada `Number_Weeks_Used`
- `Insects_Log` — transformasi `log1p(Estimated_Insects_Count)`
- `Total_Doses` — `Number_Doses_Week × Number_Weeks_Used`
- `Insects_per_Dose` & `Doses_per_Insect` — rasio intensitas serangga dan dosis
- `Total_Duration` & `Active_Exposure_Ratio` — proporsi waktu aktif penggunaan pestisida
- `Dose_x_Exposure` — interaksi total dosis terhadap rasio paparan aktif

### Arsitektur Model
1. **Baseline XGBoost (Balanced):** Model pembanding awal tanpa *feature engineering*, menggunakan `sample_weight="balanced"`.
2. **XGBoost Tuned:** Seleksi beberapa kandidat hiperparameter (`max_depth`, `learning_rate`, `min_child_weight`, `subsample`, `colsample_bytree`, `reg_alpha`, `reg_lambda`) dengan `early_stopping_rounds` pada *validation set*.
3. **Feedforward Neural Network (Keras):** MLP (`Dense 192 → 96 → 48 → 3`) dengan regularisasi L2, `BatchNormalization`, `Dropout`, `EarlyStopping`, dan `ReduceLROnPlateau`.
4. **HistGradientBoostingClassifier (scikit-learn):** Model *tree boosting* tambahan untuk meningkatkan keragaman *ensemble*.
5. **Soft-Voting Ensemble:** Penggabungan probabilitas XGBoost Tuned, FNN, dan HistGB dengan bobot optimal hasil minimasi *log loss* (SLSQP) pada *validation set*.
   - **Mode Standar:** Memakai probabilitas gabungan asli (fokus pada akurasi keseluruhan).
   - **Mode Sensitif Risiko:** Memakai *class multiplier* hasil optimasi *validation set* untuk meningkatkan *Macro F1* pada kelas minoritas (`1` dan `2`).

## d. Hasil dan Analisis

> **Catatan:** Perbarui angka `[Isi]` di tabel berikut dengan hasil aktual dari file `src/model/hasil_evaluasi.json` setelah `pdm run train` selesai dijalankan.

| Model | Accuracy | Precision (Macro) | Recall (Macro) | F1 (Macro) | F1 (Weighted) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Baseline XGBoost (Balanced) | [Isi] | [Isi] | [Isi] | [Isi] | [Isi] |
| XGBoost Tuned | [Isi] | [Isi] | [Isi] | [Isi] | [Isi] |
| FNN (Keras) | [Isi] | [Isi] | [Isi] | [Isi] | [Isi] |
| HistGradientBoosting | [Isi] | [Isi] | [Isi] | [Isi] | [Isi] |
| Ensemble (Standar) | [Isi] | [Isi] | [Isi] | [Isi] | [Isi] |
| Ensemble (Macro-F1 Tuned) | [Isi] | [Isi] | [Isi] | [Isi] | [Isi] |

### Ringkasan Analisis
- Dataset memiliki ketidakseimbangan kelas yang cukup tajam (mayoritas berada pada kelas `0: Sehat`), sehingga **Macro F1-Score** menjadi metrik penting selain **Accuracy**.
- Model **Ensemble (Standar)** umumnya menyeimbangkan kalibrasi probabilitas dan akurasi keseluruhan, sedangkan **Ensemble (Macro-F1 Tuned)** dirancang lebih peka mendeteksi risiko kerusakan tanaman pada kelas minoritas (`1` dan `2`).

### Visualisasi Evaluasi
- Distribusi Kelas:
  ![Distribusi Kelas](src/model/distribusi_kelas.png)
- Perbandingan Metrik Model:
  ![Perbandingan Metrik](src/model/perbandingan_metrik.png)
- Confusion Matrix:
  ![Confusion Matrix](src/model/confusion_matrix.png)
- Kurva Pelatihan FNN:
  ![Kurva Training FNN](src/model/kurva_training_fnn.png)
- Feature Importance XGBoost:
  ![Feature Importance XGBoost](src/model/feature_importance_xgb.png)

## e. Tautan Demo Langsung

- **Repositori GitHub:** [https://github.com/allungstefan/all](https://github.com/allungstefan/all)
- **Aplikasi Streamlit (Live Demo):** `[Ganti dengan URL Streamlit Community Cloud setelah deploy]`