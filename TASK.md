# Deep Autoencoder for Industrial Failure Detection

**Kategori proyek** · Deep Learning

Latih autoencoder pada pengamatan normal, lalu gunakan galat rekonstruksi untuk mendeteksi pengamatan yang terkait kegagalan. Eksperimen menguji trade-off antara kegagalan terlewat dan alarm palsu.

## 1. Ruang lingkup dan persiapan

Jalankan proyek ini sampai model terlatih, evaluasi terukur, aplikasi Streamlit berfungsi, seluruh PNG diverifikasi, dan `final_report.md` berisi hasil aktual. Kerjakan dari folder tempat `TASK.md` berada. Gunakan judul bahasa Inggris di atas untuk aplikasi dan laporan, serta Bahasa Indonesia untuk penjelasan pengguna.

- Periksa ruang disk, Python yang kompatibel dengan pustaka, RAM dan ketersediaan GPU. Buat virtual environment dan bekukan versi dependensi yang berhasil dipakai dalam `requirements.txt`. Simpan seed, parameter, perangkat dan versi paket. Pakai profil CPU ringan bila perlu dan laporkan kapasitas pelatihan yang benar-benar digunakan.
- Sediakan jalur Python yang bisa dijalankan ulang dari root untuk persiapan, training/evaluasi, ekspor grafik dan tangkapan layar. Buat smoke run dengan input kecil yang sengaja dipisahkan dari eksperimen penuh. Tangani encoding UTF-8, path Windows dan Linux, seed, kegagalan baca dan format yang tidak valid.
- Perlakukan file dalam `dataset/` sebagai sumber. Verifikasi SHA-256 dalam tabel lalu simpan data olahan, ID/split, catatan duplikat dan mapping label di `artifacts/`. Simpan jumlah data sebelum dan setelah setiap perubahan. Definisikan unit observasi, target atau sasaran generasi, batasan penggunaan serta metrik utama.
- Jalankan EDA sebelum training. Simpan ringkasan ukuran, isi kosong, duplikat, distribusi panjang dan label atau atribut, serta potensi kebocoran dan mismatch lintas split. Gunakan diagnosis test untuk pelaporan setelah protokol dibekukan. Fit preprocessing yang dipelajari hanya pada partisi train yang diizinkan.
- Setelah pelatihan, simpan checkpoint/model, tokenizer atau vectorizer, skema output, log training, tabel metrik dan prediksi evaluasi. Catat konfigurasi final serta cara pemilihan model. Masukkan model terpilih dan preprocessing yang sama ke aplikasi. Jika kandidat utama kalah dari baseline, laporkan hasil keduanya dan jelaskan model yang didemokan.

**Syarat selesai untuk Deep Learning.** Implementasikan dan latih deep autoencoder pada dataset lokal. Simpan checkpoint dan bukti kurva pelatihan, evaluasi model neural pada split test yang terkunci, lalu panggil checkpoint tersebut lewat halaman Demo. Tampilkan hasil baseline berdampingan pada halaman Evaluasi.

## 2. Dataset lokal dan sumber

**AI4I 2020 Predictive Maintenance** · CSV sensor numerik dan kategori produk · 10.000 pengamatan industri sintetis

| File di `dataset/` | Isi terverifikasi | SHA-256 |
|---|---|---|
| [ai4i2020.csv](dataset/ai4i2020.csv) | 10.000 record | `dc6630cd9b1f0f853922fad78a1b6436570d3f1ec863f1dd5c4340ac56bc8a8e` |

- [UCI AI4I 2020 Predictive Maintenance](https://archive.ics.uci.edu/dataset/601/ai4i), DOI 10.24432/C5HS5C. Kreditkan Stephan Matzka (2020). Dataset sintetis dengan lisensi CC BY 4.0.

Pemeriksaan awal menemukan 339 baris dengan label gagal dan 9.661 baris normal.

## 3. Protokol proyek dan halaman aplikasi

### Data, fitur, dan eksperimen

1. Baca `ai4i2020.csv`. Gunakan `Air temperature [K]`, `Process temperature [K]`, `Rotational speed [rpm]`, `Torque [Nm]`, `Tool wear [min]` dan `Type` sebagai input. Gunakan `Machine failure` sebagai label evaluasi. Keluarkan UDI, Product ID, TWF, HDF, PWF, OSF, RNF dari fitur. Simpan mode kegagalan hanya untuk audit evaluasi. Profilkan perbedaan antara label utama dan indikator mode serta dokumentasikan baris tidak konsisten.
2. Urutkan berdasarkan UDI dan buat train/validation/test pada tiga blok berurutan. Gunakan UDI sebagai proksi urutan data, tanpa klaim interval waktu. Audit duplikat lintas blok dan deteksi perubahan distribusi; pertahankan satu protokol yang ditentukan sebelum test. Periksa kecukupan failure pada validation dan test. Tetapkan split cadangan berdasarkan cakupan label sebelum training bila partisi tidak dapat dievaluasi. Jangan melakukan oversampling validation/test.
3. Fit scaler numerik dan encoding `Type` pada pengamatan normal train, lalu bandingkan robust z-score dan Isolation Forest dengan **deep autoencoder**. Gunakan encoder multilapis, bottleneck misalnya dimensi 2–4, decoder simetris, early stopping terhadap loss rekonstruksi pengamatan normal validation, dan galat rekonstruksi terukur. Untuk cabang kategori gunakan cross-entropy per kategori atau perlakukan `Type` sebagai kondisi yang tidak direkonstruksi dan jelaskan keputusan. Samakan anggaran fitur untuk pembanding atau laporkan ablation numerik saja. Gunakan subset normal train yang sama.
4. Kalibrasikan alarm pada validation, misalnya threshold yang memaksimalkan recall dengan batas false positive rate 5% yang ditetapkan terlebih dahulu. Laporkan threshold, angka cakupan validation, dan FPR aktual test. Ukur AP, ROC-AUC, precision/recall, FPR, dan confusion matrix test dengan threshold beku. Jika memakai model supervised sebagai pembanding tambahan, pisahkan akses label latih dan jelaskan perbedaannya. Laporkan performa per tipe produk dan mode bila cukup support, dan tampilkan kontribusi galat tiap sensor untuk contoh.
5. Simpan preprocessor, checkpoint, threshold dan daftar sensor yang masuk skor. Bukti dari data sintetis mendukung analisis benchmark dan menggambarkan status kegagalan pada saat pengukuran. Penyebab, waktu kegagalan berikutnya, dan performa lapangan memerlukan data tambahan.

### Grafik PNG wajib

- `kegagalan-per-split.png` untuk jumlah normal/gagal dan rate antar blok.
- `kurva-rekonstruksi.png` untuk loss train dan validation normal.
- `distribusi-skor.png` untuk distribusi skor normal/gagal dengan garis threshold.
- `precision-recall.png` untuk seluruh model pada test.
- `galat-per-sensor.png` untuk selisih rekonstruksi dan contoh alarm.

### Konten tiap halaman Streamlit

- **Ikhtisar** menampilkan sensor, tipe produk, sumber sintetis dan komposisi blok.
- **Evaluasi** menampilkan PR curve dan confusion matrix, dengan filter model, tipe produk dan mode kegagalan jika didukung.
- **Demo** menyediakan form sensor dan tipe, preset contoh normal/anomali, skor, ambang dan status alarm. Paparkan kontribusi galat per sensor dan jalankan inferensi checkpoint lokal.
- **Galeri Kesalahan** menampilkan false alarm dan failure terlewat dengan filter serta unduhan skor evaluasi.

## 4. Struktur hasil dan cara menjalankan

Gunakan struktur berikut dari root proyek. Tambahkan modul seperlunya dan dokumentasikan perintah yang benar-benar telah diuji di `final_report.md`.

```text
TASK.md
dataset/                           file sumber yang sudah tersedia
src/                               persiapan, training, evaluasi dan inferensi bersama
scripts/                           utilitas ekspor grafik dan tangkapan layar
artifacts/
  processed/                       data kerja dan manifest split
  models/                          checkpoint serta tokenizer atau pipeline
  metrics/                         tabel hasil, log eksperimen dan prediksi
visualizations/                    grafik analitis PNG
.streamlit/config.toml             konfigurasi tema
app.py                             entry point aplikasi multipage
screenshots/                       tangkapan layar aplikasi PNG
requirements.txt                   versi dependensi yang dapat dipasang ulang
final_report.md                    laporan hasil akhir proyek
```

- Sediakan urutan perintah instalasi, persiapan data, training, evaluasi, ekspor chart, jalankan aplikasi, dan tangkap layar. Jalankan aplikasi dari root dengan `python -m streamlit run app.py`. Beri pesan yang dapat ditindaklanjuti saat model atau tabel metrik hilang.
- Gunakan metrik yang sudah disimpan untuk halaman evaluasi dan muat checkpoint lokal untuk demo interaktif. Gunakan caching untuk model atau data besar. Validasi input kosong, terlalu panjang dan format salah. Tetapkan batas yang eksplisit, pertahankan status form secara wajar, dan tampilkan label serta satuan metrik. Uji bahwa filter dan unduhan menghasilkan data yang sesuai.
- Tetapkan `[theme]` dengan `base = "dark"` pada `.streamlit/config.toml`. Terapkan tema gelap pula pada chart, legenda, tabel dan input. Gunakan navigasi jelas, kontras teks yang terbaca, layout tanpa overflow horizontal, dan halaman demonstrasi yang langsung dapat digunakan. Uji seluruh rute dari sesi baru serta navigasi antarhalaman. Gunakan empat halaman yang ditetapkan pada bagian 3.

## 5. Ekspor PNG dan tangkapan layar full page

1. Ekspor **semua grafik wajib** ke `visualizations/` sebagai PNG asli dari skrip grafik, misalnya dengan Matplotlib atau Plotly + Kaleido. Simpan ukuran dan metode ekspor. Gunakan resolusi minimal 1.600 px lebar atau sekitar 200 dpi untuk grafik berukuran wajar. Periksa judul, label sumbu, tick, legenda, anotasi, margin dan kontras pada file akhir.
2. Jalankan Streamlit lokal, buka navigasi, dan inventarisasi semua rute yang bisa diakses. Gunakan Playwright Chromium atau alat browser yang mendukung full-page dengan viewport desktop awal **1.440 × 1.000 CSS px** dan scale **2×**. Gunakan keadaan visual yang bisa direproduksi. Buka panel yang mengandung konten utama. Untuk Demo, isi contoh aman, jalankan inferensi dan tunggu hasil muncul.
3. Untuk setiap rute, catat URL, judul, konten akhir halaman dan widget yang harus terlihat. Tunggu heading/rute, font, grafik dan data siap, lalu periksa spinner, error dan console. Scroll kontainer halaman sampai bawah bila diperlukan untuk memicu konten lazy-load, kemudian kembalikan posisi scroll ke atas sebelum menangkap.
4. Simpan satu full-page PNG per halaman, misalnya `screenshots/01-ikhtisar-full-page.png`, `02-evaluasi-full-page.png`, `03-demo-full-page.png`, dan `04-galeri-kesalahan-full-page.png`. Tangkap juga tiap rute tambahan bila dibuat. Gunakan `full_page=True` jika seluruh dokumen benar-benar bisa ditangkap. Periksa scroll container Streamlit dengan membandingkan `scrollHeight` dan `clientHeight`; bila konten berada pada scroller internal, sesuaikan tinggi viewport ke tinggi konten pada lebar tetap atau perluas scroller saat capture tanpa mengubah susunan UI. Untuk halaman yang melebihi batas browser, gunakan penjahitan tile yang tervalidasi sebagai PNG utuh, dengan top/bottom dan sidebar konsisten.
5. Verifikasi setiap gambar baik dalam tampilan keseluruhan maupun zoom 100%. Pastikan judul, navigasi, konten pertama dan terakhir, chart, legenda, serta bagian bawah halaman terlihat. Periksa tidak ada label, kartu, tabel atau panel yang terpotong, tile berulang, scroll horizontal, area kosong akibat salah ukuran, atau overlap. Gunakan wrapping/paginasi yang jelas untuk tabel dalam UI dan pastikan area preview utuh. Betulkan layout atau capture lalu tangkap ulang bila perlu. Catat dimensi piksel, rute, state, metode, dan status QA setiap PNG dalam laporan.

[Rujukan tema Streamlit](https://docs.streamlit.io/develop/concepts/configuration/theming) · [Rujukan screenshot Playwright](https://playwright.dev/docs/screenshots).

## 6. Laporan dan verifikasi akhir

Isi `final_report.md` dengan hasil yang dapat diperiksa:

1. Judul, tujuan, ringkasan hasil dan model terpilih berdasarkan metrik aktual.
2. Sumber dan lisensi, ukuran data asli dan hasil audit, skema, distribusi, aturan cleaning, protokol split dan pencegahan leakage.
3. Baseline, arsitektur, fitur/tokenizer, parameter, seed, perangkat, durasi, dan metode pemilihan. Untuk SSL, tambahkan anggaran label, aturan karantina label, penerimaan pseudo-label dan ablasinya.
4. Tabel metrik dengan split, support atau denominator, variasi yang relevan, serta interpretasi perbandingan. Tautkan prediksi tersimpan, contoh sukses dan gagal, keterbatasan dan anggapan. Gunakan angka yang bersumber dari file metrik.
5. Tautan relatif ke masing-masing grafik PNG dan semua screenshot halaman. Sertakan tabel QA tangkapan layar, langkah menjalankan demo, setup environment, perintah reproduksi end-to-end, dan jalur checkpoint.
6. Uji eksekusi dari environment bersih sejauh layak. Jalankan smoke test loader dan inferensi, pastikan pemisahan data bertahan saat diulang, cocokkan output demo dengan pipeline inferensi untuk contoh yang sama, lalu buka tiap rute dan PNG. Periksa tautan relatif dan isi laporan sebelum menandai selesai. Jika ada kegagalan, perbaiki dan ulangi pemeriksaannya. Catat batasan teknis yang masih tersisa dengan langkah yang sudah dicoba.
