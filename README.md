# ☀️ Solar Energy Prediction Using Artificial Intelligence

## 👨‍🎓 Identitas Mahasiswa

- **Nama** : Roni Sugandi  
- **NIM** : 301240047  
- **Program Studi** : Teknik Informatika  
- **Mata Kuliah** : Praktikum Kecerdasan Buatan  
- **Dosen Pengampu** : Mohammad Bayu Anggara  
- **Semester** : 4

---

# 📌 Deskripsi Proyek

Proyek ini merupakan implementasi sistem prediksi produksi energi panel surya menggunakan teknologi Artificial Intelligence (AI) dan Machine Learning berbasis Python dan Flask. Sistem dibuat menggunakan dataset asli **Solar Power Generation Data** yang diperoleh dari Kaggle.

Tujuan utama proyek ini adalah melakukan analisis dan perbandingan performa beberapa algoritma AI dalam memprediksi produksi energi panel surya berdasarkan data historis.

Selain melakukan proses training model, proyek ini juga menyediakan dashboard web interaktif untuk melakukan prediksi secara real-time serta menampilkan visualisasi grafik dan hasil evaluasi model.

---

# 🤖 Algoritma yang Digunakan

Proyek ini mengimplementasikan 5 algoritma Artificial Intelligence yaitu:

1. **Linear Regression**  
   Digunakan sebagai baseline model untuk memprediksi hubungan linier antar fitur.

2. **Artificial Neural Network (ANN)**  
   Digunakan untuk mempelajari pola non-linear pada dataset.

3. **Long Short-Term Memory (LSTM)**  
   Digunakan untuk prediksi data time series karena mampu memahami pola temporal.

4. **K-Means Clustering**  
   Digunakan untuk segmentasi pola produksi energi panel surya.

5. **Backpropagation Neural Network**  
   Implementasi jaringan saraf menggunakan algoritma backpropagation secara manual.

---

# 📂 Dataset

Dataset yang digunakan adalah:

**Solar Power Generation Data**

Sumber Dataset:  
:contentReference[oaicite:0]{index=0}

Dataset berisi data produksi energi panel surya seperti:

- DC_POWER
- AC_POWER
- DAILY_YIELD
- TOTAL_YIELD
- DATE_TIME

---

# 🛠️ Teknologi yang Digunakan

- Python
- Flask
- TensorFlow / Keras
- Scikit-Learn
- Pandas
- NumPy
- Matplotlib
- Seaborn
- HTML
- CSS
- JavaScript
- Chart.js

---

# 📁 Struktur Folder

```bash
project/
│
├── app.py
├── train.py
├── requirements.txt
├── README.md
│
├── data/
│   └── Plant_1_Generation_Data.csv
│
├── models/
│
├── src/
│   ├── preprocessing.py
│   ├── evaluation.py
│   ├── visualization.py
│   │
│   └── models/
│       ├── linear_regression.py
│       ├── ann.py
│       ├── lstm.py
│       ├── kmeans.py
│       └── backpropagation.py
│
├── templates/
│   ├── index.html
│   ├── predict.html
│   ├── results.html
│   ├── comparison.html
│   └── about.html
│
└── static/
    ├── css/
    ├── js/
    └── images/
```

---

# ⚙️ Cara Instalasi

## 1. Clone Repository

```bash
git clone https://github.com/username/solar-energy-ai.git
```

## 2. Masuk ke Folder Project

```bash
cd solar-energy-ai
```

## 3. Install Library Python

```bash
pip install -r requirements.txt
```

---

# ▶️ Cara Menjalankan Training Model

Jalankan perintah berikut:

```bash
python train.py
```

Proses ini akan:

- Melakukan preprocessing data
- Melatih seluruh model AI
- Menyimpan model
- Membuat grafik visualisasi
- Menyimpan hasil evaluasi

---

# 🌐 Cara Menjalankan Website

Setelah training selesai jalankan:

```bash
python app.py
```

Lalu buka browser:

```bash
http://127.0.0.1:5000
```

---

# 📊 Fitur Website

Website memiliki beberapa fitur utama yaitu:

- Dashboard utama
- Form prediksi energi panel surya
- Grafik hasil prediksi
- Perbandingan performa model
- Visualisasi clustering K-Means
- API prediksi berbasis JSON

---

# 📈 Metrik Evaluasi

Model dievaluasi menggunakan:

- MAE (Mean Absolute Error)
- RMSE (Root Mean Squared Error)
- R² Score
- Silhouette Score

---

# 📸 Output Sistem

Sistem menghasilkan:

- Grafik Time Series
- Heatmap Korelasi
- Grafik Perbandingan Model
- Visualisasi Clustering K-Means
- Dashboard Prediksi Interaktif

---

# 🔗 Link Penting

## Dataset

:contentReference[oaicite:1]{index=1}

## TensorFlow

:contentReference[oaicite:2]{index=2}

## Scikit-Learn

:contentReference[oaicite:3]{index=3}

## Flask

:contentReference[oaicite:4]{index=4}

---

# ✅ Kesimpulan

Berdasarkan hasil implementasi, algoritma LSTM memberikan performa terbaik dalam memprediksi produksi energi panel surya karena mampu memahami pola temporal pada data time series dengan lebih baik dibandingkan algoritma lainnya.

Sistem berbasis web yang dibangun juga berhasil menampilkan hasil prediksi dan visualisasi secara interaktif sehingga mempermudah pengguna dalam melakukan monitoring energi panel surya.

---

# 👨‍💻 Author

**Roni Sugandi**  
Teknik Informatika — Praktikum Kecerdasan Buatan  
2025# uts_kecerdasan_buatan
