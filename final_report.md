# Deep Autoencoder for Industrial Failure Detection

## 1. Executive Summary & Selected Model

Proyek ini melatih model deteksi anomali tanpa pengawasan (*unsupervised anomaly detection*) menggunakan **Deep Autoencoder** yang hanya melihat pengamatan normal pada fase pelatihan, lalu memakai galat rekonstruksi (*reconstruction error*) untuk mendeteksi pengamatan terkait kegagalan mesin (*machine failure*). Eksperimen mengevaluasi trade-off antara kegagalan terlewat (*missed failures / false negatives*) dan alarm palsu (*false positives*) di bawah batas *False Positive Rate* (FPR) pra-spesifikasi **≤ 5%** yang dikalibrasi pada split *validation* sebelum menyentuh split *test* yang terkunci.

**Model terpilih:** **Conditional Deep Autoencoder (`z = 2`, Type-conditioned)** terpilih baik sebagai kandidat neural utama maupun sebagai model dengan performa terbaik pada split *test* terkunci dibanding seluruh baseline pada anggaran fitur yang sama:

| Model (Anggaran Fitur) | Split | AP (PR-AUC) | ROC-AUC | Threshold | Precision | Recall | F1 | FPR Aktual | TP / FP / FN / Support Fail |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Deep Autoencoder (`numeric + Type cond`)** | `validation` | 0.2659 | 0.8884 | 0.2166 | 17.54% | 44.44% | 0.2516 | 4.81% | 20 / 94 / 25 / 45 |
| **Deep Autoencoder (`numeric + Type cond`)** | **`test`** | **0.1856** | **0.8982** | **0.2166** | **19.79%** | **48.72%** | **0.2815** | **3.93%** | **19 / 77 / 20 / 39** |
| **Robust Z-Score (`numeric + Type cond`)** | `validation` | 0.1899 | 0.8556 | 2.4082 | 12.61% | 31.11% | 0.1795 | 4.96% | 14 / 97 / 31 / 45 |
| **Robust Z-Score (`numeric + Type cond`)** | `test` | 0.1019 | 0.8754 | 2.4082 | 9.41% | 20.51% | 0.1290 | 3.93% | 8 / 77 / 31 / 39 |
| **Isolation Forest (`numeric + Type`)** | `validation` | 0.0853 | 0.8095 | 0.0853 | 10.59% | 20.00% | 0.1385 | 3.89% | 9 / 76 / 36 / 45 |
| **Isolation Forest (`numeric + Type`)** | `test` | 0.0477 | 0.7716 | 0.0853 | 5.56% | 10.26% | 0.0721 | 3.47% | 4 / 68 / 35 / 39 |

Pada split *test* terkunci (`n = 2.000`, `39` kegagalan / prevalensi `1.95%`), **Deep Autoencoder** mencapai **Average Precision 0.1856** (~9,5× di atas baseline acak `0.0195`), **ROC-AUC 0.8982**, dan **Recall 48.72% (`19/39`)** dengan **FPR aktual 3.93% (`77/1.961`)**, mengungguli `Robust Z-Score` (`AP = 0.1019`, `Recall = 20.51%`) dan `Isolation Forest` (`AP = 0.0477`, `Recall = 10.26%`) pada anggaran fitur yang sama maupun `Isolation Forest (Numeric-Only)` (`AP = 0.1803`, `Recall = 33.33%`).

---

## 2. Dataset, Audit Data, dan Protokol Split

### 2.1 Sumber, Lisensi, dan Verifikasi Integritas
- **Dataset:** [UCI AI4I 2020 Predictive Maintenance](dataset/ai4i2020.csv) (Stephan Matzka, 2020 · DOI `10.24432/C5HS5C` · Lisensi **CC BY 4.0** · **10.000** observasi proses manufaktur sintetis).
- **SHA-256 Terverifikasi:** `dc6630cd9b1f0f853922fad78a1b6436570d3f1ec863f1dd5c4340ac56bc8a8e` (cocok 100% saat pemuatan di `src/data_prep.py`).
- **Unit Observasi:** Satu baris pengukuran mesin industri sintetis yang diindeks oleh `UDI`.
- **Sasaran & Batasan Penggunaan:** Mendeteksi kondisi anomali terkait kegagalan mesin pada saat pengukuran berlangsung berdasarkan 5 sensor numerik dan kategori `Type`. Data bersifat sintetis sehingga tidak mengklaim akar penyebab mekanis, waktu menuju kegagalan berikutnya (*time-to-failure*), maupun generalisasi langsung ke lini pabrik nyata tanpa kalibrasi ulang.

### 2.2 Skema, Audit Kualitas Data, dan Inkonsistensi Mode Kegagalan
- **Jumlah baris sebelum & sesudah pembersihan:** `10.000` -> `10.000` (tidak ada baris yang dibuang; urutan `UDI` `1..10.000` monoton naik tanpa celah).
- **Nilai kosong & duplikat ([`duplicate_audit.json`](artifacts/processed/duplicate_audit.json)):** `0` nilai kosong di seluruh 14 kolom; `0` duplikat baris penuh; `0` duplikat `UDI`, `Product ID`, maupun vektor fitur (`Type` + 5 sensor).
- **Fitur input model (6 kolom):** `Air temperature [K]`, `Process temperature [K]`, `Rotational speed [rpm]`, `Torque [Nm]`, `Tool wear [min]`, dan `Type` (`L`: 6.000 / 60,0%, failure rate `3,92%`; `M`: 2.997 / 30,0%, failure rate `2,77%`; `H`: 1.003 / 10,0%, failure rate `2,09%`).
- **Kolom yang dikeluarkan dari fitur:** `UDI`, `Product ID`, serta indikator mode `TWF` (46), `HDF` (115), `PWF` (95), `OSF` (98), `RNF` (19). Kelima indikator mode hanya disimpan untuk audit evaluasi pasca-prediksi.
- **Audit inkonsistensi label ([`audit_inconsistencies.csv`](artifacts/processed/audit_inconsistencies.csv)):** Ditemukan **27 baris** dengan ketidakcocokan antara `Machine failure` (total `339` failure, `9.661` normal) dan indikator mode, serta `24` baris dengan lebih dari satu mode aktif:
  - **18 baris** memiliki `RNF = 1` (*Random Failure*) namun `Machine failure = 0`.
  - **9 baris** memiliki `Machine failure = 1` namun seluruh 5 indikator mode (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`) bernilai `0` (termasuk `UDI 8507` dan `UDI 9016` pada split *test*).

### 2.3 Protokol Split Berurutan UDI, Pencegahan Leakage, dan Drift
Dataset diurutkan berdasarkan `UDI` (sebagai proksi urutan pengamatan tanpa klaim interval waktu fisik) dan dibagi ke dalam tiga blok berurutan tanpa *oversampling* ([`split_manifest.json`](artifacts/processed/split_manifest.json)):

| Blok Split | Rentang UDI | Total Baris | Normal (`0`) | Failure (`1`) | Failure Rate | Tipe (`L / M / H`) |
|---|---|---:|---:|---:|---:|---|
| **Train** | `1–6000` | 6.000 | 5.745 | 255 | 4.25% | 3.608 / 1.791 / 601 |
| **Validation** | `6001–8000` | 2.000 | 1.955 | 45 | 2.25% | 1.208 / 611 / 181 |
| **Test (Terkunci)** | `8001–10000` | 2.000 | 1.961 | 39 | 1.95% | 1.184 / 595 / 221 |

- **Kecukupan label & pencegahan leakage:** Blok `validation` (45 failure) dan `test` (39 failure) memenuhi ambang kecukupan minimal (`>= 20` failure), sehingga protokol blok berurutan UDI dipertahankan tanpa *fallback*. `RobustScaler` dan `OneHotEncoder` di-fit **hanya pada 5.745 pengamatan normal di split `train`**, dan seluruh model unsupervised hanya dilatih pada subset normal `train` yang sama. Overlap fitur lintas split adalah `0`.
- **Audit pergeseran distribusi ([`distribution_shift.csv`](artifacts/processed/distribution_shift.csv)):** `Rotational speed [rpm]`, `Torque [Nm]`, dan `Tool wear [min]` stabil lintas blok (`|SMD| < 0.05`, KS `p > 0.14`). Sebaliknya, terjadi pergeseran suhu yang jelas: `Air temperature [K]` turun pada blok *test* (`mean = 298.40 K` vs `train 300.28 K`, `SMD = -0.82`, `KS = 0.471`), dan `Process temperature [K]` naik pada blok *validation* (`mean = 310.86 K` vs `train 309.91 K`, `SMD = +0.57`). Hal ini menyebabkan *Heat Dissipation Failure* (`HDF`) tidak terjadi di blok *test* (`0` baris `HDF` di `UDI 8001–10000`) serta menurunkan failure rate dari `4.25%` (`train`) menjadi `1.95%` (`test`).

---

## 3. Arsitektur Model, Baseline, dan Konfigurasi Pelatihan

### 3.1 Arsitektur Deep Autoencoder & Keputusan Cabang Kategorikal
- **Kelas model:** `ConditionalDeepAutoencoder` ([`src/models.py`](src/models.py)), checkpoint tersimpan di [`artifacts/models/best_autoencoder.pt`](artifacts/models/best_autoencoder.pt).
- **Keputusan cabang kategorikal (`Type`):** Encoding one-hot `Type` (`[L, M, H]`, dimensi `3`) diberikan sebagai **kondisi yang tidak direkonstruksi** (*conditioning input*) pada input encoder (`5 + 3 = 8`) dan digabungkan ke vektor laten *bottleneck* `z` pada input decoder (`z + 3`), sedangkan decoder hanya merekonstruksi 5 sensor numerik fisik (`MSE` per sensor). Keputusan ini menjaga agar manifold operasi normal tetap peka terhadap tipe kualitas produk sekaligus memastikan skor anomali merupakan jumlah galat rekonstruksi kuadrat yang sepadan antar sensor fisik (`Air temperature [K]`, `Process temperature [K]`, `Rotational speed [rpm]`, `Torque [Nm]`, `Tool wear [min]`).
- **Arsitektur terpilih (`z = 2`):** Encoder `8 -> 32 -> 16 -> 2`, Decoder simetris `5 -> 16 -> 32 -> 5`, menggunakan `LayerNorm`, aktivasi `SiLU`, dan `Dropout(0.05)` (`1.847` parameter).
- **Pemilihan bottleneck pada validation ([`bottleneck_ablation.csv`](artifacts/metrics/bottleneck_ablation.csv)):**

| Kandidat Arsitektur | Best Epoch | Val Normal MSE | Val AP | Val ROC-AUC | Val Recall @ FPR≤5% | Val FPR | Durasi (detik) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Deep Autoencoder (`z = 2`, dipilih)** | **10** | 0.0935 | **0.2659** | **0.8884** | **44.44%** | 4.81% | 7.32 |
| Deep Autoencoder (`z = 3`) | 62 | 0.0233 | 0.1878 | 0.7177 | 31.11% | 4.09% | 22.20 |
| Deep Autoencoder (`z = 4`) | 50 | 0.0232 | 0.2180 | 0.7213 | 26.67% | 2.81% | 18.38 |

Bottleneck lebih sempit (`z = 2`) memberikan pemisahan normal-vs-anomali jauh lebih baik pada *validation* (`Val AP 0.2659` vs `0.1878`/`0.2180`), karena kapasitas laten yang terlalu lebar (`z = 3, 4`) cenderung ikut merekonstruksi pola anomali.

### 3.2 Baseline & Konfigurasi Reproduksibilitas
- **Baseline 1 — Robust Z-Score:** Menggunakan median dan *consistency-scaled MAD* (`1.4826 * MAD`) yang di-fit per tipe produk pada `train` normal, dengan skor anomali berupa rata-rata kuadrat robust z-score pada 5 sensor.
- **Baseline 2 — Isolation Forest:** `IsolationForest(n_estimators=300, contamination="auto", random_state=42)` yang di-fit pada fitur gabungan `RobustScaler(numeric) + OneHot(Type)` dari subset normal `train`, dengan skor `-decision_function(x)`.
- **Parameter & Perangkat Pelatihan ([`run_metadata.json`](artifacts/metrics/run_metadata.json)):**
  - `seed = 42`, `optimizer = AdamW(lr=1e-3, weight_decay=1e-5)`, scheduler `ReduceLROnPlateau(factor=0.5, patience=5)`, `batch_size = 128`, `max_epochs = 150`, `early_stopping_patience = 15` terhadap `val_normal_mse` (`1.955` baris normal *validation*).
  - **Perangkat yang digunakan:** Profil ringan **CPU** (`torch 2.15.0+cpu`, Python `3.12.10`, `scikit-learn 1.9.1`, `pandas 3.1.2`, `numpy 2.5.5` pada Windows 11); durasi pelatihan model terpilih `7.32` detik (`25` epoch berjalan, `best_epoch = 10`).

---

## 4. Evaluasi Lengkap, Ablasi, dan Analisis Kasus

### 4.1 Ablasi Fitur (`Numeric + Type` vs `Numeric-Only`)
Hasil dari [`model_comparison.csv`](artifacts/metrics/model_comparison.csv) pada split *test* terkunci:

| Model | Anggaran Fitur | Test AP | Test ROC-AUC | Test Recall | Test Precision | Test F1 | Test FPR |
|---|---|---:|---:|---:|---:|---:|---:|
| **Deep Autoencoder** | `numeric + Type (cond)` | **0.1856** | 0.8982 | **48.72%** (19/39) | **19.79%** | **0.2815** | 3.93% |
| Deep Autoencoder (Numeric-Only) | `numeric only` | 0.0816 | 0.7538 | 23.08% (9/39) | 15.00% | 0.1818 | 2.60% |
| Isolation Forest | `numeric + Type` | 0.0477 | 0.7716 | 10.26% (4/39) | 5.56% | 0.0721 | 3.47% |
| Isolation Forest (Numeric-Only) | `numeric only` | 0.1803 | **0.9288** | 33.33% (13/39) | 18.84% | 0.2407 | 2.86% |
| Robust Z-Score | `numeric + Type (cond)` | 0.1019 | 0.8754 | 20.51% (8/39) | 9.41% | 0.1290 | 3.93% |
| Robust Z-Score (Numeric-Only) | `numeric only` | 0.1023 | 0.8774 | 20.51% (8/39) | 9.41% | 0.1290 | 3.93% |

**Interpretasi:** Penambahan kondisi `Type` meningkatkan `Deep Autoencoder` secara drastis (`Test AP` naik dari `0.0816` ke `0.1856`, `Recall` naik dari `23.08%` ke `48.72%`). Sebaliknya, pada `Isolation Forest`, pemisahan partisi pohon pada fitur one-hot `Type` justru menaikkan alarm palsu pada kelompok minoritas `Type = H` (`FPR = 21.72%` atau `48/221` pada `Type = H`), sehingga varian numeric-only bekerja lebih baik untuk Isolation Forest, meski masih di bawah Deep Autoencoder pada `AP`, `F1`, dan `Recall`.

### 4.2 Performa per Tipe Produk dan Mode Kegagalan (Test Terkunci)
Sumber: [`breakdown_by_type.csv`](artifacts/metrics/breakdown_by_type.csv) dan [`breakdown_by_mode.csv`](artifacts/metrics/breakdown_by_mode.csv) untuk **Deep Autoencoder** (`threshold = 0.2166`):

| Segmen Test | Support Total | Support Failure | AP | ROC-AUC | Recall (Detected) | Precision | FPR Aktual |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Type `L`** | 1.184 | 32 | 0.2578 | 0.8915 | 46.88% (`15/32`) | 27.27% | 3.47% (`40/1.152`) |
| **Type `M`** | 595 | 7 | 0.1488 | 0.9427 | 57.14% (`4/7`) | 13.33% | 4.42% (`26/588`) |
| **Type `H`** | 221 | 0 | N/A | N/A | N/A (`0/0`) | 0.00% | 4.98% (`11/221`) |
| **Mode `PWF`** | — | 10 | — | — | **60.00%** (`6/10`) | — | Mean score `0.3507` |
| **Mode `OSF`** | — | 21 | — | — | **52.38%** (`11/21`) | — | Mean score `0.2303` |
| **Mode `TWF`** | — | 10 | — | — | **40.00%** (`4/10`) | — | Mean score `0.2203` |
| **Mode `HDF` / `RNF`** | — | 0 / 0 | — | — | N/A (0 kasus di test) | — | — |

### 4.3 Contoh Prediksi Sukses, Gagal, dan Alarm Palsu ([`test_predictions.csv`](artifacts/metrics/test_predictions.csv))
- **Sukses Terdeteksi (TP):**
  - `UDI 8399` (`L55578`, `Type L`, `PWF`): `Rotational speed = 2.617 rpm`, `Torque = 12.1 Nm` -> skor `1.3149` (94% kontribusi galat pada `Rotational speed [rpm]`).
  - `UDI 9085` (`L56264`, `Type L`, `PWF + OSF`): `Rotational speed = 1.326 rpm`, `Torque = 75.4 Nm`, `Tool wear = 172 min` -> skor `0.4402` (81% `Torque`, 13% `Tool wear`).
  - `UDI 8200` (`L55379`, `Type L`, `TWF`): `Tool wear = 225 min` -> skor `0.3615` (86% `Tool wear`).
- **Kegagalan Terlewat (FN):**
  - `UDI 9614` (`L56793`, `Type L`, `PWF`): `Rotational speed = 1.377 rpm`, `Torque = 62.5 Nm`, `Tool wear = 92 min` -> skor `0.0609 < 0.2166`. Meski daya mekanisnya sedikit melewati batas `9.000 W` (`9.012 W`), nilai tiap sensor secara individual masih berada dekat pusat distribusi normal.
  - `UDI 8507` (`L55686`) dan `UDI 9016` (`L56195`): keduanya adalah baris inkonsisten dengan `Machine failure = 1` tetapi seluruh mode = `0`, dengan skor `0.1117` dan `0.1171`.
- **Alarm Palsu (FP):**
  - `UDI 9940` (`H39353`, `Type H`, Normal): `Rotational speed = 2.636 rpm`, `Torque = 12.8 Nm` -> skor `1.7824` (93,7% galat pada `Rotational speed`). Pengamatan normal berkecepatan sangat tinggi pada tipe minoritas `H` jarang muncul sehingga berada di ekor distribusi normal.

### 4.4 Keterbatasan dan Anggapan
1. Data AI4I 2020 bersifat sintetis; urutan `UDI` diperlakukan sebagai proksi urutan proses tanpa interval waktu fisik nyata.
2. Pada kalibrasi *unsupervised* dengan batas `FPR <= 5%`, sekitar separuh kegagalan ringan/kombinasional (`FN = 20/39`) tidak melewati ambang skor rekonstruksi karena berada di wilayah tumpang-tindih dengan ekor operasi normal.
3. Tidak ada kasus `HDF` dan `RNF` di split `test` akibat pergeseran suhu udara pada 2.000 baris terakhir.

---

## 5. Visualisasi Analitis dan QA Tangkapan Layar Streamlit

### 5.1 Grafik Analitis Wajib (`figures/`)
- [kegagalan-per-split.png](figures/kegagalan-per-split.png) — Jumlah normal/gagal dan failure rate antar blok UDI (`2225 × 1140` px, 200 dpi).
- [kurva-rekonstruksi.png](figures/kurva-rekonstruksi.png) — Kurva loss rekonstruksi MSE normal pada train vs validation (`1983 × 1123` px, 200 dpi).
- [distribusi-skor.png](figures/distribusi-skor.png) — Distribusi skor rekonstruksi normal vs failure di test dengan garis threshold beku (`2031 × 1163` px, 200 dpi).
- [precision-recall.png](figures/precision-recall.png) — Kurva Precision-Recall seluruh model pada split test terkunci (`2040 × 1183` px, 200 dpi).
- [galat-per-sensor.png](figures/galat-per-sensor.png) — Perbandingan galat rekonstruksi per sensor (Normal vs TP) serta studi kasus atribusi alarm (`2365 × 1165` px, 200 dpi).

### 5.2 Tangkapan Layar Aplikasi Streamlit & Tabel QA (`streamlit/screenshots/`)
Seluruh halaman aplikasi diverifikasi dalam dua format (`streamlit/screenshots/full page/` pada lebar `1440 px` @ 2× dengan tinggi penuh konten, serta `streamlit/screenshots/16 9/` pada rasio `16:9` `1920×1080` CSS @ 2× = `3840×2160` px), dengan **0 console error**, **0 page error**, dan **0 horizontal overflow**.

| Halaman / Rute | Tautan Full Page | Dimensi Full Page (px) | Tautan 16:9 | Dimensi 16:9 (px) | State Saat Capture | Status QA |
|---|---|---:|---|---:|---|---|
| **Ikhtisar** (`/ikhtisar`) | [01-ikhtisar-full-page.png](<streamlit/screenshots/full page/01-ikhtisar-full-page.png>) | `2880 × 4162` | [01-ikhtisar-16-9.png](<streamlit/screenshots/16 9/01-ikhtisar-16-9.png>) | `3840 × 2160` | Render awal penuh (`2` chart Plotly, `4` tabel) | **Lulus** |
| **Evaluasi** (`/evaluasi`) | [02-evaluasi-full-page.png](<streamlit/screenshots/full page/02-evaluasi-full-page.png>) | `2880 × 4308` | [02-evaluasi-16-9.png](<streamlit/screenshots/16 9/02-evaluasi-16-9.png>) | `3840 × 2160` | Filter default: `Deep Autoencoder`, `Semua` tipe & mode | **Lulus** |
| **Demo** (`/demo`) | [03-demo-full-page.png](<streamlit/screenshots/full page/03-demo-full-page.png>) | `2880 × 3778` | [03-demo-16-9.png](<streamlit/screenshots/16 9/03-demo-16-9.png>) | `3840 × 2160` | Mengisi preset `Contoh Normal (Aman)` dan menjalankan inferensi checkpoint | **Lulus** |
| **Galeri Kesalahan** (`/galeri-kesalahan`) | [04-galeri-kesalahan-full-page.png](<streamlit/screenshots/full page/04-galeri-kesalahan-full-page.png>) | `2880 × 4114` | [04-galeri-kesalahan-16-9.png](<streamlit/screenshots/16 9/04-galeri-kesalahan-16-9.png>) | `3840 × 2160` | Filter default (`97` baris FP+FN), tombol unduh CSV aktif | **Lulus** |

---

## 6. Cara Setup, Reproduksi End-to-End, dan Verifikasi Bersih

### 6.1 Setup Environment (Windows PowerShell)
```powershell
# Buat virtual environment dengan Python 3.12 dan pasang dependensi beku
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 6.2 Urutan Perintah Reproduksi End-to-End (dari root proyek)
```powershell
# 1. Smoke test terisolasi (memverifikasi loader, training mini, parity, & error handling)
.\.venv\Scripts\python.exe -m src.smoke_test

# 2. Persiapan data, verifikasi SHA-256, audit EDA, dan split blok berurutan UDI
.\.venv\Scripts\python.exe -m src.data_prep

# 3. Pelatihan Deep Autoencoder + baseline, kalibrasi validation, dan evaluasi test terkunci
.\.venv\Scripts\python.exe -m src.train_eval

# 4. Ekspor 5 grafik PNG resolusi tinggi ke figures/
.\.venv\Scripts\python.exe -m scripts.export_charts

# 5. Verifikasi parity demo vs pipeline batch dan pengulangan split pada artefak produksi
.\.venv\Scripts\python.exe -m src.smoke_test --verify-production

# 6. Jalankan aplikasi multipage Streamlit
.\.venv\Scripts\python.exe -m streamlit run streamlit/app.py

# 7. (Opsional) Tangkap ulang tangkapan layar full-page & QA otomatis via Playwright
.\.venv\Scripts\python.exe -m scripts.capture_screenshots
```

### 6.3 Hasil Verifikasi Akhir
- **Jalur checkpoint & preprocessor Demo:** [`artifacts/models/best_autoencoder.pt`](artifacts/models/best_autoencoder.pt), [`artifacts/models/preprocessor.joblib`](artifacts/models/preprocessor.joblib), [`artifacts/models/threshold_config.json`](artifacts/models/threshold_config.json).
- **Smoke test terisolasi & penanganan error:** `PASSED` (`src/smoke_test.py` menguji file hilang, skema CSV invalid, encoding non-UTF-8, `Type` kosong/invalid, sensor `NaN`, di luar batas fisik, serta input string >32 karakter).
- **Parity Demo vs Batch (`test_predictions.csv`):** Terverifikasi pada 5 sampel lintas split *test* dengan selisih skor maksimum `3.015e-08` dan kecocokan status alarm `100%`.
- **Repeatability split:** Pengulangan `src.data_prep` pada direktori sementara menghasilkan `split_manifest` yang identik.
- **Catatan teknis:** Pelatihan dijalankan dengan profil CPU ringan (`torch 2.15.0+cpu` dalam `7.32` detik untuk model terpilih) karena Python default sistem (`3.15.2`) tidak dipakai dan `.venv` dikonfigurasi dengan Python `3.12.10`.
