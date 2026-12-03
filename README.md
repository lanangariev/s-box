# ML-Based S-Box untuk Image Encryption

Web demo tugas Kriptografi: S-Box 8-bit hasil Machine Learning, enkripsi gambar PSD-v1,
dan evaluasi (entropy, histogram, chi-square, MBCR, UACI).

| Anggota | Bagian |
|---|---|
| Firzha | Pembuatan S-Box (ML) & 6 metrik S-Box |
| Faiz | Enkripsi/dekripsi, MBCR & UACI |
| Bila | Entropy, histogram, uji keseragaman |

## Menjalankan di laptop
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Struktur
```
app.py            # tampilan Streamlit
core.py           # algoritma enkripsi + metrik (dari notebook)
data/             # best_sbox.npy, inverse_sbox.npy, mandrill.png
results/          # CSV & grafik hasil eksperimen
notebooks/        # notebook Colab asli (opsional)
```
