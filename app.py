"""Aplikasi Streamlit: estimasi harga tiket masuk destinasi wisata Indonesia."""
import json, sys
from pathlib import Path
import joblib, numpy as np, pandas as pd, streamlit as st

ROOT = Path(__file__).resolve().parents[1]
st.set_page_config(page_title="Estimasi Tiket Wisata", page_icon="🎟️", layout="wide")


@st.cache_resource
def load():
    return (joblib.load(ROOT / "models" / "best_model.joblib"),
            json.load(open(ROOT / "models" / "meta.json")))

model, meta = load()
rp = lambda v: "Rp {:,.0f}".format(v).replace(",", ".")
res = pd.DataFrame(meta["results"])

st.title("🎟️ Estimasi Harga Tiket Masuk Destinasi Wisata Indonesia")
st.caption("Perbandingan KNN, Support Vector Regression, dan Decision Tree Regression")
tab1, tab2, tab3, tab4 = st.tabs(["Prediksi", "Perbandingan Model", "Dataset & Algoritma", "Batasan"])

with tab1:
    st.subheader("Karakteristik destinasi")
    c1, c2 = st.columns(2)
    d = meta["defaults"]
    with c1:
        cat = st.selectbox("Kategori", meta["categories"])
        city = st.selectbox("Kota", meta["cities"])
        rating = st.slider("Rating destinasi", 1.0, 5.0, float(round(d["Rating"], 1)), 0.1)
        know_t = st.checkbox("Saya tahu perkiraan durasi kunjungan", value=False)
        tmin = st.number_input("Durasi kunjungan (menit)", 10, 480, 60, 5, disabled=not know_t)
    with c2:
        lat = st.number_input("Latitude", *meta["ranges"]["Lat"], round(d["Lat"], 4), format="%.4f")
        lon = st.number_input("Longitude", *meta["ranges"]["Long"], round(d["Long"], 4), format="%.4f")
        n_rev = st.number_input("Jumlah ulasan pengguna (dataset)", 1, 100, int(d["Jumlah_Ulasan"]))
        avg_rev = st.slider("Rata-rata rating pengguna", 1.0, 5.0, float(round(d["Rata_Rating_Pengguna"], 1)), 0.1)
        dlen = st.number_input("Panjang deskripsi (karakter)", 50, 10000, int(d["Panjang_Deskripsi"]))
    if st.button("Prediksi harga tiket", type="primary"):
        X = pd.DataFrame([{"Rating": rating, "Time_Minutes": tmin if know_t else np.nan,
                           "Time_Missing": 0 if know_t else 1, "Lat": lat, "Long": lon,
                           "Jumlah_Ulasan": n_rev, "Rata_Rating_Pengguna": avg_rev,
                           "Panjang_Deskripsi": dlen, "Category": cat, "City": city}])
        pred = float(model.predict(X)[0])
        st.metric("Estimasi harga tiket masuk", rp(max(pred, 0)))
        st.info(f"Model: **{meta['best_model']}**. Galat rata-rata (MAE) pada data uji ≈ "
                f"{rp(res.loc[res.Model == meta['best_model'], 'MAE'].iloc[0])}, nyaris setara baseline median "
                f"({rp(meta['mae_baseline'])}). Anggap hasil ini perkiraan kasar, bukan harga resmi.")

with tab2:
    st.subheader("Performa pada data uji")
    show = res.rename(columns={"RMSE_log": "RMSE (log)", "R2_log": "R² (log)"})
    st.dataframe(show.drop(columns=["CV_RMSE_log"]).round(3), use_container_width=True)
    st.write(f"Model terbaik berdasarkan RMSE log pada cross-validation data latih: **{meta['best_model']}**.")
    st.json(meta["tuning"], expanded=False)
    for f, cap in [("perbandingan_metrik.png", "MAE & RMSE"), ("actual_vs_pred.png", "Aktual vs Prediksi"),
                   ("residual.png", "Residual")]:
        p = ROOT / "outputs" / f
        if p.exists(): st.image(str(p), caption=cap)

with tab3:
    st.markdown(f"""**Dataset**: Indonesia Tourism Destination (Kaggle), {meta['n_train'] + meta['n_test']} destinasi di
5 kota. Target: `Price` (tiket masuk, Rupiah). Data dibagi 80:20 ({meta['n_train']} latih / {meta['n_test']} uji).

- **KNN**: rata-rata harga dari tetangga terdekat di ruang fitur.
- **SVR**: regresi berbasis support vector dengan margin ε.
- **Decision Tree**: pohon aturan yang membagi data berdasar fitur.""")

with tab4:
    st.markdown("""- Fitur yang tersedia (kategori, kota, koordinat, rating) hanya punya sinyal lemah terhadap harga.
- Pada skala Rupiah, ketiga model tidak jauh lebih baik dari menebak median; R² positif hanya pada skala log.
- Harga ekstrem (mis. ratusan ribu hingga Rp900.000) sulit diprediksi.
- Data hanya mencakup 5 kota dan harga bisa berubah; cek harga resmi sebelum berkunjung.""")
