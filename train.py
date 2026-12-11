"""Training, tuning (GridSearchCV 5-fold), evaluasi, penyimpanan pipeline terbaik."""
import json, joblib, warnings
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, make_scorer
from sklearn.model_selection import GridSearchCV, KFold, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from sklearn.dummy import DummyRegressor
from data import *
warnings.filterwarnings("ignore")
SEED = 42
(ROOT / "models").mkdir(exist_ok=True); out = ROOT / "outputs"; out.mkdir(exist_ok=True)

df = build_dataset()
X, y = df[NUM_FEATURES + CAT_FEATURES], df[TARGET]
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=SEED,
                                          stratify=pd.qcut(y.rank(method="first"), 5, labels=False))
print("train/test:", X_tr.shape, X_te.shape)


def make_pipe(model, scale=True):
    num = [("imp", SimpleImputer(strategy="median"))] + ([("sc", StandardScaler())] if scale else [])
    pre = ColumnTransformer([("num", Pipeline(num), NUM_FEATURES),
                             ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_FEATURES)])
    # target di-log (log1p) agar distribusi miring tidak mendominasi; prediksi dikembalikan ke Rupiah
    return TransformedTargetRegressor(Pipeline([("pre", pre), ("model", model)]),
                                      func=np.log1p, inverse_func=np.expm1)

cfg = {
    "KNN": (make_pipe(KNeighborsRegressor()),
            {"regressor__model__n_neighbors": [3, 5, 7, 9, 11, 15, 21],
             "regressor__model__weights": ["uniform", "distance"],
             "regressor__model__p": [1, 2]}),
    "SVR": (make_pipe(SVR()),
            {"regressor__model__kernel": ["rbf", "linear"],
             "regressor__model__C": [0.1, 1, 10, 100],
             "regressor__model__epsilon": [0.01, 0.1, 0.5],
             "regressor__model__gamma": ["scale", 0.01, 0.1]}),
    "Decision Tree": (make_pipe(DecisionTreeRegressor(random_state=SEED), scale=False),
                      {"regressor__model__max_depth": [3, 5, 7, 10, None],
                       "regressor__model__min_samples_split": [2, 5, 10, 20],
                       "regressor__model__min_samples_leaf": [1, 2, 5, 10],
                       "regressor__model__criterion": ["squared_error", "absolute_error"]}),
}
cv = KFold(5, shuffle=True, random_state=SEED)


def rmse_log(yt, yp):
    return np.sqrt(mean_squared_error(np.log1p(yt), np.log1p(np.clip(yp, 0, None))))

# scorer tuning: RMSE pada skala log1p(Price) -> adil untuk target yang sangat miring
log_scorer = make_scorer(rmse_log, greater_is_better=False)


def metrics(yt, yp):
    mse = mean_squared_error(yt, yp)
    yp0 = np.clip(yp, 0, None)
    return {"MAE": mean_absolute_error(yt, yp), "MSE": mse, "RMSE": np.sqrt(mse), "R2": r2_score(yt, yp),
            "RMSE_log": rmse_log(yt, yp0), "R2_log": r2_score(np.log1p(yt), np.log1p(yp0))}

rows, best, preds, tuning = [], {}, {}, {}
base = make_pipe(DummyRegressor(strategy="median")).fit(X_tr, y_tr)
rows.append({"Model": "Baseline (median)", **metrics(y_te, base.predict(X_te)), "CV_RMSE_log": np.nan})

for name, (pipe, grid) in cfg.items():
    gs = GridSearchCV(pipe, grid, cv=cv, scoring=log_scorer, n_jobs=-1)
    # scoring CV = RMSE pada skala log1p(Price); metrik Rupiah tetap dilaporkan di data uji
    gs.fit(X_tr, y_tr)
    p = gs.best_estimator_.predict(X_te)
    best[name], preds[name] = gs.best_estimator_, p
    tuning[name] = {"best_params": {k.split("__")[-1]: (v if not isinstance(v, np.generic) else v.item())
                                    for k, v in gs.best_params_.items()},
                    "cv_rmse_log": float(-gs.best_score_), "n_kombinasi": len(gs.cv_results_["params"])}
    rows.append({"Model": name, **metrics(y_te, p), "CV_RMSE_log": -gs.best_score_})
    print(name, tuning[name])

res = pd.DataFrame(rows); res.to_csv(out / "perbandingan_model.csv", index=False)
print(res.round(3).to_string())
json.dump(tuning, open(out / "hasil_tuning.json", "w"), indent=2)

# pemilihan model memakai skor CV pada data TRAIN (bukan data uji) agar tidak bocor
best_name = min(tuning, key=lambda k: tuning[k]["cv_rmse_log"])
print("Model terbaik (CV RMSE log terendah):", best_name)

# --- final: refit model terbaik pada data train (sudah) -> simpan pipeline
joblib.dump(best[best_name], ROOT / "models" / "best_model.joblib")
meta = {"best_model": best_name, "features_num": NUM_FEATURES, "features_cat": CAT_FEATURES,
        "categories": sorted(df.Category.unique()), "cities": sorted(df.City.unique()),
        "defaults": {c: float(X_tr[c].median()) for c in NUM_FEATURES},
        "ranges": {"Lat": [float(df.Lat.min()), float(df.Lat.max())],
                   "Long": [float(df.Long.min()), float(df.Long.max())]},
        "n_train": len(X_tr), "n_test": len(X_te), "results": res.to_dict("records"),
        "tuning": tuning, "mae_baseline": float(res.iloc[0].MAE)}
json.dump(meta, open(ROOT / "models" / "meta.json", "w"), indent=2)
for n, m in best.items(): joblib.dump(m, ROOT / "models" / f"{n.lower().replace(' ', '_')}.joblib")

# --- visualisasi evaluasi
fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
for a, (n, p) in zip(ax, preds.items()):
    a.scatter(y_te, p, alpha=.6); m = max(y_te.max(), p.max())
    a.plot([0, m], [0, m], "r--"); a.set_title(f"{n}: Aktual vs Prediksi"); a.set_xlabel("Aktual (Rp)"); a.set_ylabel("Prediksi (Rp)")
plt.tight_layout(); plt.savefig(out / "actual_vs_pred.png", dpi=130); plt.close()
fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
for a, (n, p) in zip(ax, preds.items()):
    a.scatter(p, y_te - p, alpha=.6); a.axhline(0, color="r", ls="--"); a.set_title(f"{n}: Residual"); a.set_xlabel("Prediksi (Rp)"); a.set_ylabel("Residual (Rp)")
plt.tight_layout(); plt.savefig(out / "residual.png", dpi=130); plt.close()
r = res.set_index("Model")[["MAE", "RMSE"]]; r.plot.bar(figsize=(8, 4.5), rot=15, title="MAE & RMSE (Rp) pada data uji")
plt.tight_layout(); plt.savefig(out / "perbandingan_metrik.png", dpi=130); plt.close()
