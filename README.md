# Prediksi Harga Tiket Masuk Wisata Indonesia (KNN, SVR, Decision Tree)

## Menjalankan
```
pip install -r requirements.txt
cd src
python eda.py      # EDA -> outputs/eda/
python train.py    # tuning, evaluasi, simpan model -> models/, outputs/
cd .. && streamlit run app/app.py
```
Dataset ada di `dataset/` (4 CSV). Semua angka hasil berasal dari `python train.py`.

## Catatan metodologi
- Target `Price` sangat miring (137 gratis, maks Rp900.000). Model dilatih pada log1p(Price) lewat
  `TransformedTargetRegressor`; prediksi dikembalikan ke Rupiah.
- Imputasi, scaling, dan encoding berada di dalam Pipeline (hanya belajar dari data latih).
- Tuning: GridSearchCV 5-fold, skor RMSE pada skala log; model terbaik dipilih dari skor CV data latih.
- `Time_Minutes` kosong 53% -> imputasi median + indikator `Time_Missing`.
- Fitur rekayasa: jumlah/rata-rata rating pengguna dari `tourism_rating.csv`, panjang deskripsi.
