"""Pemuatan data & feature engineering (hanya dari variabel yang tersedia)."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "dataset"

NUM_FEATURES = ["Rating", "Time_Minutes", "Time_Missing", "Lat", "Long",
                "Jumlah_Ulasan", "Rata_Rating_Pengguna", "Panjang_Deskripsi"]
CAT_FEATURES = ["Category", "City"]
TARGET = "Price"


def load_raw():
    place = pd.read_csv(DATA / "tourism_with_id.csv")
    rating = pd.read_csv(DATA / "tourism_rating.csv")
    user = pd.read_csv(DATA / "user.csv")
    package = pd.read_csv(DATA / "package_tourism.csv")
    return place, rating, user, package


def build_dataset():
    place, rating, _, _ = load_raw()
    # kolom 'Unnamed: 11' kosong seluruhnya, 'Unnamed: 12' hanya duplikat Place_Id
    place = place.drop(columns=["Unnamed: 11", "Unnamed: 12"])
    # rating duplikat (User_Id, Place_Id, Place_Ratings) dibuang sebelum agregasi
    rating = rating.drop_duplicates()
    agg = rating.groupby("Place_Id")["Place_Ratings"].agg(
        Jumlah_Ulasan="count", Rata_Rating_Pengguna="mean").reset_index()
    df = place.merge(agg, on="Place_Id", how="left")
    df["Time_Missing"] = df["Time_Minutes"].isna().astype(int)
    df["Panjang_Deskripsi"] = df["Description"].str.len()
    return df
