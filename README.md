# Dashboard Prediksi Risiko Kredit (Gradio + Logistic Regression)

Proyek UAS Lab Teknologi Keuangan — Universitas Diponegoro.

Dashboard interaktif untuk memprediksi peluang calon peminjam **gagal bayar** (default) memakai
Logistic Regression dan *Credit Risk Dataset* dari Kaggle
(https://www.kaggle.com/datasets/laotse/credit-risk-dataset).

## Fitur
1. **Eksplorasi Data**: komposisi status pinjaman, tingkat gagal bayar per kategori, sebaran fitur angka.
2. **Nilai Satu Pengajuan**: formulir pengajuan → peluang gagal bayar, rekomendasi, dan penjelasan faktor.
3. **Nilai Banyak Pengajuan (CSV)**: penilaian massal dan unduh hasil.
4. **Kinerja Model**: akurasi, presisi, recall, ROC-AUC, confusion matrix, kurva ROC, koefisien.

## Struktur folder
```
dashboard-risiko-kredit/
├── app.py                               # aplikasi Gradio (data, model, UI)
├── notebook_dashboard_risiko_kredit.ipynb  # versi Google Colab
├── requirements.txt
├── README.md
└── data/
    └── credit_risk_dataset.csv          # dataset Kaggle
```

## Cara menjalankan
**Lokal**
```bash
pip install -r requirements.txt
python app.py
```
Buka http://127.0.0.1:7860 di browser.

**Google Colab**: buka `notebook_dashboard_risiko_kredit.ipynb`, upload `credit_risk_dataset.csv`
ke panel Files, lalu *Runtime → Run all*.

## Hasil model (data uji 20%)
| Metrik | Nilai |
|---|---|
| Akurasi | 86,4% |
| Presisi (gagal bayar) | 75,7% |
| Recall (gagal bayar) | 55,7% |
| ROC-AUC | 0,870 |
