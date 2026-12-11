"""EDA: ringkasan data + visualisasi ke outputs/eda."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns, numpy as np, pandas as pd
from data import *

out = ROOT / "outputs" / "eda"; out.mkdir(parents=True, exist_ok=True)
place, rating, user, package = load_raw()
for n, d in [("tourism_with_id", place), ("tourism_rating", rating), ("user", user), ("package_tourism", package)]:
    print(f"\n=== {n} {d.shape} | duplikat: {d.duplicated().sum()}")
    print(d.isna().sum()[d.isna().sum() > 0].to_dict())
df = build_dataset()
print(df[[TARGET] + NUM_FEATURES].describe().T.to_string())

sns.set_theme(style="whitegrid")
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
sns.histplot(df.Price, bins=40, ax=ax[0]); ax[0].set_title("Distribusi Price (Rp)")
sns.histplot(np.log1p(df.Price), bins=40, ax=ax[1]); ax[1].set_title("Distribusi log(1+Price)")
plt.tight_layout(); plt.savefig(out / "dist_price.png", dpi=130); plt.close()

fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
sns.boxplot(data=df, x="Category", y="Price", ax=ax[0]); ax[0].set_yscale("symlog", linthresh=1000)
ax[0].tick_params(axis="x", rotation=30); ax[0].set_title("Price per Category (skala symlog)")
sns.boxplot(data=df, x="City", y="Price", ax=ax[1]); ax[1].set_yscale("symlog", linthresh=1000)
ax[1].set_title("Price per City (skala symlog)")
plt.tight_layout(); plt.savefig(out / "price_by_cat_city.png", dpi=130); plt.close()

plt.figure(figsize=(7, 5.5))
sns.heatmap(df[[TARGET] + NUM_FEATURES].corr(method="spearman"), annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Korelasi Spearman"); plt.tight_layout(); plt.savefig(out / "corr.png", dpi=130); plt.close()

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
df.Category.value_counts().plot.bar(ax=ax[0], title="Jumlah per Category")
df.City.value_counts().plot.bar(ax=ax[1], title="Jumlah per City")
plt.tight_layout(); plt.savefig(out / "counts.png", dpi=130); plt.close()

q1, q3 = df.Price.quantile([.25, .75]); up = q3 + 1.5 * (q3 - q1)
print(f"\nOutlier IQR (> {up:.0f}): {(df.Price > up).sum()} | Price=0: {(df.Price==0).sum()}")
