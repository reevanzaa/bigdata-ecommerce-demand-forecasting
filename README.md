# Demand Forecasting — REES46 eCommerce Behavior (Oct–Nov 2019)

Proyek Big Data & Machine Learning untuk melakukan **peramalan permintaan harian per produk (*product-level daily demand forecasting*)** menggunakan data perilaku pengguna e-commerce berskala besar (**109,95 juta event**, ~13,67 GiB CSV mentah).

Pipeline proyek dibagi menjadi tiga tahap utama:
1. **Big Data Processing & EDA Awal (`PySpark` + `Parquet`):** Membaca dan memproses file CSV mentah berukuran gigabyte secara paralel menggunakan Apache Spark, mengonversi ke format kolumnar Parquet terkompresi Snappy, memeriksa kualitas data, serta melakukan agregasi ke level harian per produk.
2. **EDA Lanjutan — Analisis Permintaan Pasar (`Pandas` + `PyArrow`):** Mengeksplorasi Top 10 kategori & brand, pola musiman mingguan (dengan & tanpa anomali `2019-11-17`), distribusi harga transaksi, serta kurva Pareto konsentrasi *long-tail* produk aktif.
3. **Demand Forecasting & Evaluation (`LightGBM`):** Membangun panel harian penuh untuk produk aktif, membuat fitur deret waktu (*lag*, *rolling*, rasio konversi, momentum, harga relatif, kalender, dan agregat kategori), membandingkan model LightGBM terhadap baseline (*Naive* & *Moving Average 7-Hari*), serta menganalisis dampak anomali lonjakan transaksi tanggal `2019-11-17`.

---

## Sumber Dataset

- **Nama Dataset:** *eCommerce behavior data from multi category store* (REES46)
- **Sumber:** [Kaggle — REES46 eCommerce Behavior Data from Multi Category Store](https://www.kaggle.com/datasets/mkechinov/ecommerce-behavior-data-from-multi-category-store)
- **File yang Digunakan:**
  - `data/raw/2019-Oct.csv` (~5,28 GiB)
  - `data/raw/2019-Nov.csv` (~8,39 GiB)
- **Statistik Utama (Gabungan Okt–Nov 2019):**
  - Total baris: **109.950.743** event (`2019-10-01` s.d. `2019-11-30`, 61 hari)
  - Distribusi `event_type`: `view` (94,89%), `cart` (3,60%), `purchase` (1,51% / 1.659.788 transaksi)
  - Perkiraan entitas unik: ~5,93 juta user, ~207.969 produk, ~686 kategori, ~22,30 juta sesi
  - Definisi target *demand*: **1 event `purchase` = 1 unit terjual** (dataset tidak menyediakan kolom kuantitas)

---

## Struktur Folder

```text
FinalProject/
├── .gitignore
├── README.md
├── requirements.txt
├── notebooks/
│   ├── 01_eda_pyspark.ipynb                # Big Data EDA, pembersihan & agregasi (PySpark)
│   ├── 01b_eda_market_demand.ipynb         # EDA lanjutan permintaan pasar (kategori, brand, musiman, harga, Pareto)
│   └── 02_demand_forecast_lgbm.ipynb       # Feature engineering, modeling & evaluasi (LightGBM)
├── data/                                   # (Dikecualikan di .gitignore)
│   ├── raw/                                # File CSV mentah (2019-Oct.csv, 2019-Nov.csv)
│   ├── interim/                            # Hasil konversi CSV -> Parquet (events_parquet/)
│   └── processed/                          # Tabel siap pakai (purchase_events, daily_product, daily_summary)
├── outputs/
│   ├── figures/
│   │   ├── eda_missing_and_event_type.png  # Missing values & distribusi event_type
│   │   ├── eda_daily_trend.png             # Tren harian views vs purchases
│   │   ├── eda_top_categories_brands.png   # Top 10 kategori & brand berdasarkan total pembelian
│   │   ├── eda_weekly_seasonality.png      # Pola permintaan harian Senin–Minggu (dengan vs tanpa 17 Nov)
│   │   ├── eda_price_distribution.png      # Distribusi harga pembelian (<= P99) + median & mean
│   │   ├── eda_product_concentration.png   # Kurva Pareto & konsentrasi long-tail 7.552 produk aktif
│   │   ├── model_comparison.png            # Perbandingan MAE, RMSE, Non-zero MAPE antar model
│   │   ├── actual_vs_predicted.png         # Total permintaan harian aktual vs prediksi (17–30 Nov)
│   │   └── feature_importance.png          # Top 15 fitur paling berpengaruh (LightGBM terbaik)
│   ├── models/                             # (Dikecualikan di .gitignore)
│   │   └── lgbm_best_model.joblib          # Artefak model LightGBM terbaik
│   └── tables/
│       ├── eda_daily_summary.csv           # Ringkasan transaksi harian
│       ├── eda_event_type.csv              # Distribusi event_type
│       ├── eda_missing_values.csv          # Ringkasan missing values
│       ├── eda_top_categories.csv          # Top 10 kategori berdasarkan pembelian
│       ├── eda_top_brands.csv              # Top 10 brand berdasarkan pembelian
│       ├── eda_weekly_seasonality.csv      # Rata-rata pembelian per hari dalam seminggu
│       ├── eda_price_summary.csv           # Statistik distribusi harga pembelian
│       ├── eda_product_concentration.csv   # Ringkasan konsentrasi Pareto produk aktif vs long-tail
│       └── model_comparison.csv            # Tabel perbandingan metrik semua model
└── spark_tmp/                              # Direktori scratch/shuffle lokal PySpark (diabaikan Git)
```

---

## Prasyarat Lingkungan

1. **Python:** Versi **3.11** (teruji pada Python 3.11.9).
2. **Java Development Kit (JDK):** Versi **11, 17, 21, atau 23** untuk menjalankan Apache Spark / PySpark (`4.3.0`). Pastikan variabel lingkungan `JAVA_HOME` mengarah ke direktori instalasi JDK dan `%JAVA_HOME%\bin` ada di `PATH`.
3. **Hadoop Windows Binaries (`winutils.exe` & `hadoop.dll`) — Khusus Windows:**
   - PySpark membutuhkan binari Hadoop agar dapat menulis file Parquet ke disk lokal di Windows.
   - Letakkan `winutils.exe` dan `hadoop.dll` di `C:\hadoop\bin\`.
   - Set environment variable `HADOOP_HOME=C:\hadoop` (notebook `01_eda_pyspark.ipynb` juga otomatis mendeteksi `C:\hadoop` jika folder tersebut tersedia).
4. **Spesifikasi Hardware yang Disarankan:**
   - RAM minimal **8 GB** (disarankan 16 GB; `spark.driver.memory` dikonfigurasi `6g`).
   - Ruang disk kosong minimal **20 GB** untuk menampung CSV mentah (~14 GB), Parquet interim (~3,6 GB), dan direktori shuffle Spark.

---

## Langkah Instalasi

1. **Clone / buka direktori proyek:**
   ```powershell
   cd <path-ke-FinalProject>
   ```

2. **Buat dan aktifkan virtual environment (Windows PowerShell):**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

3. **Install dependensi Python:**
   ```powershell
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

4. **Siapkan dataset mentah:**
   - Unduh `2019-Oct.csv` dan `2019-Nov.csv` dari Kaggle (REES46 eCommerce Behavior Data).
   - Ekstrak kedua file tersebut ke dalam folder `data/raw/`.

---

## Urutan Menjalankan Notebook

Pastikan kernel Jupyter yang dipilih mengarah ke virtual environment proyek (`.venv`). Jalankan notebook secara berurutan:

### 1. `notebooks/01_eda_pyspark.ipynb`
- Mengonfigurasi `HADOOP_HOME` (Windows) dan memulai `SparkSession` lokal multi-core.
- Membaca `data/raw/2019-Oct.csv` dan `data/raw/2019-Nov.csv` sekali saja, lalu menyimpannya ke `data/interim/events_parquet` (format Parquet + Snappy).
- Melakukan EDA (cek *missing values*, harga tidak valid `<= 0`, distribusi `event_type`, dan tren harian).
- Membersihkan data dan melakukan agregasi harian ke `data/processed/purchase_events.parquet`, `data/processed/daily_product.parquet`, dan `data/processed/daily_summary.parquet`.
- Menyimpan tabel & grafik EDA ke `outputs/tables/` dan `outputs/figures/`.

> **Tip:** Untuk uji coba cepat sebelum memproses seluruh 109,95 juta baris, Anda dapat mengubah `SAMPLE_ROWS = 2_000_000` pada Sel 2; biarkan `SAMPLE_ROWS = 0` untuk menjalankan dataset penuh.

### 2. `notebooks/01b_eda_market_demand.ipynb`
- Membaca langsung `data/processed/purchase_events.parquet` dan `data/processed/daily_product.parquet` menggunakan Pandas/PyArrow dengan path relatif.
- Menganalisis Top 10 kategori & Top 10 brand (selain `"unknown"`), pola musiman mingguan Senin–Minggu (dengan dan tanpa anomali `2019-11-17`), distribusi harga produk yang dibeli hingga persentil ke-99, serta kurva Pareto konsentrasi *long-tail* produk aktif.
- Menyimpan 4 grafik (`eda_top_categories_brands.png`, `eda_weekly_seasonality.png`, `eda_price_distribution.png`, `eda_product_concentration.png`) ke `outputs/figures/` dan 5 tabel ringkasan (`eda_top_categories.csv`, `eda_top_brands.csv`, `eda_weekly_seasonality.csv`, `eda_price_summary.csv`, `eda_product_concentration.csv`) ke `outputs/tables/`.

### 3. `notebooks/02_demand_forecast_lgbm.ipynb`
- Memuat `daily_summary.parquet` dan `daily_product.parquet` menggunakan path relatif (portabel antar perangkat).
- Menyaring **7.552 produk aktif** (`total_purchases >= 20` dan `purchase_days >= 5`) dan membangun grid harian lengkap (`460.672` baris).
- Membentuk fitur *lag*, *rolling*, rasio konversi, harga relatif, kalender, agregat kategori, dan momentum.
- Melakukan *time-based split* (validasi 14 hari terakhir: `2019-11-17` s.d. `2019-11-30`).
- Mengevaluasi 4 model (**Naive Baseline**, **Moving Average 7-Hari**, **LightGBM v1**, dan **LightGBM v2**) pada periode penuh serta skenario tanpa anomali `2019-11-17`.
- Menyimpan tabel perbandingan ke `outputs/tables/model_comparison.csv`, model terbaik ke `outputs/models/lgbm_best_model.joblib`, serta 3 grafik evaluasi (`model_comparison.png`, `actual_vs_predicted.png`, `feature_importance.png`) ke `outputs/figures/`.

---

## Ringkasan Hasil Evaluasi Model

Evaluasi dilakukan pada periode validasi `2019-11-17` s.d. `2019-11-30` (7.552 produk aktif). Karena terdapat anomali lonjakan transaksi ekstrem pada `2019-11-17` (~7x rata-rata hari normal), tabel berikut menampilkan performa **dengan** dan **tanpa** tanggal tersebut:

| Model | MAE (17–30 Nov) | RMSE (17–30 Nov) | Non-zero MAPE (17–30 Nov) | MAE (18–30 Nov) | RMSE (18–30 Nov) | Non-zero MAPE (18–30 Nov) | Penurunan RMSE Tanpa 17 Nov |
|---|---:|---:|---:|---:|---:|---:|---:|
| Naive Baseline (Lag-1) | 3,2902 | 30,1824 | 115,26% | 2,5357 | 25,3942 | 121,52% | -15,86% |
| Moving Average 7-Hari | 3,4328 | 28,0061 | 92,50% | 2,3460 | 12,2644 | 93,68% | -56,21% |
| LightGBM v1 (Raw Target) | 2,9080 | **25,4934** | 73,90% | 1,8730 | 8,7740 | 74,01% | -65,58% |
| **LightGBM v2 (`log1p` + Momentum)** | **2,7765** | 31,2379 | **64,33%** | **1,5568** | **8,4334** | **62,00%** | **-73,00%** |

**Kesimpulan utama:**
- **LightGBM v2 (`log1p` + fitur momentum & harga)** menjadi model terbaik secara keseluruhan: unggul di **MAE** dan **Non-zero MAPE** pada validasi penuh, serta unggul di **seluruh metrik (MAE, RMSE, dan Non-zero MAPE)** pada hari normal tanpa anomali `2019-11-17`.
- Fitur paling dominan berdasarkan *Total Gain Importance* adalah `purchases_roll_mean_7` (35,2%), `purchases_roll_mean_3` (29,0%), `purchases_roll_sum_3` (9,0%), `views_lag_1` (6,5%), dan `purchases_roll_mean_14` (5,3%).
