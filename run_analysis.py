#!/usr/bin/env python3
"""
LDS7003M - Topic 1
Comparative Evaluation of Machine Learning Regression Algorithms for Predicting
Computer and Laptop Prices Based on Hardware Specifications

Full reproducible pipeline:
  1. Data audit, cleaning
  2. Exploratory data analysis (figures)
  3. Feature engineering + scaling / encoding
  4. Three regression models with 5-fold cross-validation
  5. Feature selection (RFECV + permutation importance)
  6. Hyper-parameter tuning (GridSearchCV)
  7. Final hold-out evaluation, residual and fairness-style error analysis

Usage:  python run_analysis.py [--data data/computer_prices_all.csv] [--fast]
Outputs: figures/*.png, results/*.json|csv, models/best_model.joblib
"""
import argparse
import json
import time
import warnings
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.feature_selection import RFECV
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import (mean_absolute_error, mean_absolute_percentage_error,
                             mean_squared_error, r2_score)
from sklearn.model_selection import GridSearchCV, KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")
SEED = 42
ROOT = Path(__file__).resolve().parent
FIG, RES, MOD = ROOT / "figures", ROOT / "results", ROOT / "models"
for d in (FIG, RES, MOD):
    d.mkdir(exist_ok=True)

# colour-blind-safe palette, one colour per model throughout the deck
C = {"Multiple Linear Regression": "#4C78A8", "Random Forest": "#59A14F",
     "Gradient Boosting": "#E15759", "neutral": "#6B7280", "accent": "#F28E2B"}
plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 200, "font.size": 11,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "axes.titleweight": "bold"})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, bbox_inches="tight")
    plt.close(fig)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ----------------------------------------------------------------------------
# 1. LOAD + AUDIT + CLEAN
# ----------------------------------------------------------------------------
def load_and_clean(path):
    raw = pd.read_csv(path)
    audit = {
        "rows": int(raw.shape[0]), "columns": int(raw.shape[1]),
        "missing_cells": int(raw.isna().sum().sum()),
        "duplicate_rows_excl_id": int(raw.drop(columns="ID").duplicated().sum()),
        "numeric_cols": int(raw.select_dtypes("number").shape[1]),
        "categorical_cols": int(raw.select_dtypes(exclude="number").shape[1]),
        "price_min": float(raw.price.min()), "price_max": float(raw.price.max()),
        "price_mean": float(raw.price.mean()), "price_median": float(raw.price.median()),
        "price_std": float(raw.price.std()), "price_skew": float(raw.price.skew()),
    }
    df = raw.drop(columns=["ID"]).drop_duplicates().reset_index(drop=True)
    audit["rows_after_dedup"] = int(len(df))

    # logical consistency checks
    audit["threads_lt_cores"] = int((df.cpu_threads < df.cpu_cores).sum())
    audit["boost_lt_base"] = int((df.cpu_boost_ghz < df.cpu_base_ghz).sum())
    audit["desktop_with_battery"] = int(((df.device_type == "Desktop") & (df.battery_wh > 0)).sum())
    audit["laptop_with_psu"] = int(((df.device_type == "Laptop") & (df.psu_watts > 0)).sum())
    audit["non_positive_price"] = int((df.price <= 0).sum())

    # outliers (IQR rule on price) - flagged and retained
    q1, q3 = df.price.quantile([.25, .75])
    hi = q3 + 1.5 * (q3 - q1)
    audit["iqr_upper_fence"] = float(hi)
    audit["price_outliers_iqr"] = int((df.price > hi).sum())
    audit["price_outliers_pct"] = float(100 * (df.price > hi).mean())
    audit["price_outliers_below"] = int((df.price < q1 - 1.5 * (q3 - q1)).sum())
    return raw, df, audit


# ----------------------------------------------------------------------------
# 2. FEATURE ENGINEERING
# ----------------------------------------------------------------------------
def engineer(df):
    d = df.copy()
    wh = d.resolution.str.split("x", expand=True).astype(int)
    d["res_width"], d["res_height"] = wh[0], wh[1]
    d["megapixels"] = d.res_width * d.res_height / 1e6
    d["ppi"] = np.sqrt(d.res_width ** 2 + d.res_height ** 2) / d.display_size_in
    d["device_age"] = 2025 - d.release_year
    d["cpu_compute"] = d.cpu_cores * d.cpu_boost_ghz
    d["threads_per_core"] = d.cpu_threads / d.cpu_cores
    d["ram_per_core"] = d.ram_gb / d.cpu_cores
    d["total_storage_gb"] = d.storage_gb * d.storage_drive_count
    d["is_laptop"] = (d.device_type == "Laptop").astype(int)
    d["gpu_score"] = d.gpu_tier * (d.vram_gb + 1)
    d["has_discrete_gpu"] = (d.vram_gb > 0).astype(int)
    d["pixel_rate"] = d.megapixels * d.refresh_hz
    # drop identifiers / high-cardinality text and raw columns replaced above
    d = d.drop(columns=["model", "cpu_model", "gpu_model", "resolution", "release_year", "storage_drive_count"])
    return d


CAT = ["device_type", "brand", "os", "form_factor", "cpu_brand", "gpu_brand",
       "storage_type", "display_type", "wifi"]


def build_pre(X):
    num = [c for c in X.columns if c not in CAT]
    return ColumnTransformer([
        ("num", StandardScaler(), num),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT),
    ])


def select_cols(X, mask):
    return X[:, mask]


from sklearn.preprocessing import FunctionTransformer  # noqa: E402


def make_model(est, pre, mask=None):
    steps = [("pre", clone(pre))]
    if mask is not None:
        steps.append(("sel", FunctionTransformer(select_cols, kw_args={"mask": mask})))
    steps.append(("model", est))
    return TransformedTargetRegressor(regressor=Pipeline(steps), func=np.log1p, inverse_func=np.expm1)


def metrics(y, p):
    return {"RMSE": float(np.sqrt(mean_squared_error(y, p))), "MAE": float(mean_absolute_error(y, p)),
            "R2": float(r2_score(y, p)), "MAPE": float(100 * mean_absolute_percentage_error(y, p))}


# ----------------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------------
def main(a):
    t0 = time.time()
    raw, df, audit = load_and_clean(a.data)
    log(f"loaded {audit['rows']} rows; missing={audit['missing_cells']}; dup={audit['duplicate_rows_excl_id']}")

    # ---------------- EDA ----------------
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    ax[0].hist(df.price, bins=80, color=C["Multiple Linear Regression"])
    ax[0].axvline(audit["iqr_upper_fence"], color=C["Gradient Boosting"], ls="--", lw=1.5)
    ax[0].text(audit["iqr_upper_fence"] + 150, ax[0].get_ylim()[1] * .85,
               f"IQR fence ${audit['iqr_upper_fence']:,.0f}\n{audit['price_outliers_pct']:.1f}% above", color=C["Gradient Boosting"], fontsize=9)
    ax[0].set(title="Price (skewed right)", xlabel="Price ($)", ylabel="Count")
    ax[1].hist(np.log1p(df.price), bins=80, color=C["Random Forest"])
    ax[1].set(title="log(1 + price) - near symmetric", xlabel="log price")
    ax[2].boxplot([df.price], vert=False, widths=.5, flierprops=dict(markersize=2, alpha=.3))
    ax[2].set(title="Price box-plot (outliers)", xlabel="Price ($)", yticks=[])
    save(fig, "f01_price_distribution.png")

    num_cols = df.select_dtypes("number").columns.tolist()
    corr = df[num_cols + []].assign(price=df.price).corr()["price"].drop("price").sort_values(ascending=False)
    audit["top_corr"] = corr.head(8).round(3).to_dict()
    fe_df = engineer(df)
    fe_num = fe_df.select_dtypes("number").columns.tolist()
    cm = fe_df[fe_num].corr()
    order = cm["price"].abs().sort_values(ascending=False).index[:16]
    fig, ax = plt.subplots(figsize=(9.5, 7.5))
    im = ax.imshow(cm.loc[order, order], cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(order)), order, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(order)), order, fontsize=8)
    for i in range(len(order)):
        for j in range(len(order)):
            ax.text(j, i, f"{cm.loc[order[i], order[j]]:.1f}", ha="center", va="center", fontsize=6.5)
    ax.grid(False)
    fig.colorbar(im, shrink=.8, label="Pearson r")
    ax.set_title("Correlation heat-map (top 16 numeric features by |r| with price)")
    save(fig, "f02_correlation_heatmap.png")
    audit["corr_with_price_engineered"] = cm["price"].drop("price").sort_values(ascending=False).round(3).head(12).to_dict()

    fig, ax = plt.subplots(1, 2, figsize=(14, 4.6), gridspec_kw={"width_ratios": [1, 2]})
    order_d = ["Desktop", "Laptop"]
    ax[0].boxplot([df[df.device_type == k].price for k in order_d], tick_labels=order_d, patch_artist=True,
                  boxprops=dict(facecolor="#BBD3EA"), flierprops=dict(markersize=2, alpha=.3))
    ax[0].set(title="Price by device type", ylabel="Price ($)")
    b = df.groupby("brand").price.median().sort_values().index
    ax[1].boxplot([df[df.brand == k].price for k in b], tick_labels=b, patch_artist=True,
                  boxprops=dict(facecolor="#BBD3EA"), flierprops=dict(markersize=2, alpha=.25))
    ax[1].tick_params(axis="x", rotation=30)
    ax[1].set(title="Price by brand (sorted by median)")
    save(fig, "f03_price_by_type_brand.png")
    audit["median_by_brand"] = df.groupby("brand").price.median().sort_values(ascending=False).round(0).to_dict()
    audit["mean_by_device"] = df.groupby("device_type").price.mean().round(0).to_dict()

    fig, ax = plt.subplots(2, 2, figsize=(11, 7))
    for a_, col, ttl in zip(ax.ravel(), ["ram_gb", "cpu_tier", "gpu_tier", "storage_gb"],
                            ["RAM (GB)", "CPU tier", "GPU tier", "Storage (GB)"]):
        g = df.groupby(col).price.agg(["mean", "std", "count"])
        g = g[g["count"] > 50]
        a_.errorbar(g.index.astype(str), g["mean"], yerr=g["std"] / 2, marker="o", capsize=3, color=C["Gradient Boosting"])
        a_.set(title=f"Mean price vs {ttl}", xlabel=ttl, ylabel="Mean price ($)")
    save(fig, "f04_price_vs_specs.png")
    audit["mean_price_by_ram"] = df.groupby("ram_gb").price.mean().round(0).to_dict()
    audit["mean_price_by_gpu_tier"] = df.groupby("gpu_tier").price.mean().round(0).to_dict()
    audit["mean_price_by_cpu_tier"] = df.groupby("cpu_tier").price.mean().round(0).to_dict()

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    y_ = df.groupby("release_year").price.mean()
    ax[0].plot(y_.index, y_.values, marker="o", color=C["Multiple Linear Regression"])
    ax[0].set(title="Mean price by release year", xlabel="Release year", ylabel="Mean price ($)")
    o_ = df.groupby("os").price.mean().sort_values()
    ax[1].barh(o_.index, o_.values, color=C["Random Forest"])
    ax[1].set(title="Mean price by operating system", xlabel="Mean price ($)")
    save(fig, "f05_year_os.png")
    audit["mean_price_by_year"] = y_.round(0).to_dict()
    audit["mean_price_by_os"] = o_.round(0).to_dict()

    # ---------------- Features / split ----------------
    X = fe_df.drop(columns="price")
    y = fe_df["price"]
    audit["n_features_after_fe"] = int(X.shape[1])
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=SEED)
    pre = build_pre(X)
    pre.fit(Xtr)
    feat_names = pre.get_feature_names_out()
    audit["n_features_encoded"] = int(len(feat_names))
    audit["train_rows"], audit["test_rows"] = int(len(Xtr)), int(len(Xte))
    log(f"features raw={X.shape[1]} encoded={len(feat_names)} train={len(Xtr)} test={len(Xte)}")

    n_jobs = 2
    rf_kw = dict(n_estimators=60 if a.fast else 100, min_samples_leaf=5, max_features=0.5, n_jobs=n_jobs, random_state=SEED)
    base = {
        "Multiple Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(**rf_kw),
        "Gradient Boosting": HistGradientBoostingRegressor(random_state=SEED),
    }

    # ---------------- 5-fold CV ----------------
    kf = KFold(5, shuffle=True, random_state=SEED)
    scoring = {"RMSE": "neg_root_mean_squared_error", "MAE": "neg_mean_absolute_error", "R2": "r2"}
    cv_rows, cv_folds = [], {}
    for name, est in base.items():
        t = time.time()
        r = cross_validate(make_model(est, pre), Xtr, ytr, cv=kf, scoring=scoring, return_train_score=True, n_jobs=1)
        cv_folds[name] = {k: [float(v) for v in r[f"test_{k}"] * (-1 if k != "R2" else 1)] for k in scoring}
        cv_rows.append({"Model": name,
                        "CV RMSE": -r["test_RMSE"].mean(), "CV RMSE sd": r["test_RMSE"].std(),
                        "CV MAE": -r["test_MAE"].mean(), "CV MAE sd": r["test_MAE"].std(),
                        "CV R2": r["test_R2"].mean(), "CV R2 sd": r["test_R2"].std(),
                        "Train R2": r["train_R2"].mean(), "Train RMSE": -r["train_RMSE"].mean(),
                        "Fit time (s/fold)": r["fit_time"].mean()})
        log(f"CV {name}: RMSE={-r['test_RMSE'].mean():.1f} MAE={-r['test_MAE'].mean():.1f} R2={r['test_R2'].mean():.4f} ({time.time()-t:.0f}s)")
    cv = pd.DataFrame(cv_rows)
    cv.to_csv(RES / "cv_results.csv", index=False)
    json.dump(cv_folds, open(RES / "cv_folds.json", "w"), indent=1)

    fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
    for a_, (m, lab, hib) in zip(ax, [("CV RMSE", "RMSE ($) - lower is better", 0), ("CV MAE", "MAE ($) - lower is better", 0), ("CV R2", "R² - higher is better", 1)]):
        bars = a_.bar(cv.Model.str.replace("Multiple ", "Multiple\n").str.replace(" Regression", "\nRegression").str.replace("Random Forest", "Random\nForest").str.replace("Gradient Boosting", "Gradient\nBoosting"),
                      cv[m], yerr=cv[m + " sd"], capsize=4, color=[C[k] for k in cv.Model])
        for b_, v in zip(bars, cv[m]):
            a_.text(b_.get_x() + b_.get_width() / 2, v, f"{v:.3f}" if hib else f"{v:,.0f}", ha="center", va="bottom", fontsize=9)
        a_.set(title=lab)
        a_.tick_params(axis="x", labelsize=8.5)
        if hib:
            a_.set_ylim(max(0, cv[m].min() - .1), 1.0)
    fig.suptitle("5-fold cross-validation on the training set (mean ± sd across folds)", fontweight="bold", y=1.02)
    save(fig, "f06_cv_comparison.png")

    # ---------------- RFECV (feature selection) ----------------
    rng = np.random.RandomState(SEED)
    idx = rng.choice(len(Xtr), size=min(20000, len(Xtr)), replace=False)
    Xt_sub = pre.transform(Xtr.iloc[idx])
    yt_sub = np.log1p(ytr.iloc[idx].values)
    t = time.time()
    rfecv = RFECV(LinearRegression(), step=1, cv=KFold(3, shuffle=True, random_state=SEED),
                  scoring="neg_root_mean_squared_error", min_features_to_select=5, n_jobs=n_jobs)
    rfecv.fit(Xt_sub, yt_sub)
    mask = rfecv.support_
    scores = -rfecv.cv_results_["mean_test_score"]
    nfs = np.arange(5, 5 + len(scores))
    best_n = int(rfecv.n_features_)
    log(f"RFECV optimal={best_n}/{len(feat_names)} ({time.time()-t:.0f}s)")
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    ax.plot(nfs, scores, color=C["Multiple Linear Regression"], lw=2)
    ax.axvline(best_n, color=C["Gradient Boosting"], ls="--")
    ax.text(best_n + .5, scores.max() * .9, f"optimum = {best_n}", color=C["Gradient Boosting"])
    ax.set(title="RFECV (linear regression, 3-fold, log-price RMSE)", xlabel="Number of encoded features kept", ylabel="CV RMSE (log scale)")
    save(fig, "f07_rfecv_curve.png")

    # ranking: full RFE with ranking (re-run rank on fitted) -> use rfecv.ranking_
    rank = pd.Series(rfecv.ranking_, index=feat_names).sort_values()
    rank.to_csv(RES / "rfe_ranking.csv", header=["rank"])
    dropped = [f for f, s in zip(feat_names, mask) if not s]
    kept_raw = sorted({f.split("__", 1)[1].split("_")[0] if f.startswith("cat") else f.split("__", 1)[1] for f, s in zip(feat_names, mask) if s})
    # coefficients of the linear model on selected features for slide
    lr_sel = LinearRegression().fit(Xt_sub[:, mask], yt_sub)
    coef = pd.Series(lr_sel.coef_, index=feat_names[mask]).sort_values(key=abs, ascending=False)
    coef.to_csv(RES / "rfe_selected_coefficients.csv", header=["coef_on_log_price"])
    fsel = {"n_encoded_features": int(len(feat_names)), "rfecv_optimal_n": best_n,
            "dropped_features": dropped, "top_coefficients": coef.head(12).round(4).to_dict()}

    # ---------------- Hyper-parameter tuning (GridSearchCV) ----------------
    sub = rng.choice(len(Xtr), size=min(40000, len(Xtr)), replace=False)
    Xg, yg = Xtr.iloc[sub], ytr.iloc[sub]
    grids = {
        "Multiple Linear Regression": (Ridge(), {"regressor__model__alpha": [0.1, 1, 10, 100, 1000]}),
        "Random Forest": (RandomForestRegressor(n_estimators=60, n_jobs=n_jobs, random_state=SEED),
                          {"regressor__model__max_depth": [20, None], "regressor__model__min_samples_leaf": [3, 5, 10],
                           "regressor__model__max_features": [0.5, 0.8]}),
        "Gradient Boosting": (HistGradientBoostingRegressor(random_state=SEED),
                              {"regressor__model__learning_rate": [0.05, 0.1, 0.2], "regressor__model__max_iter": [200, 400],
                               "regressor__model__max_leaf_nodes": [8, 15, 31]}),
    }
    if a.fast:
        grids["Random Forest"][1]["regressor__model__max_depth"] = [12]
    tuned, tune_rows, best_params = {}, [], {}
    for name, (est, grid) in grids.items():
        t = time.time()
        gs = GridSearchCV(make_model(est, pre), grid, cv=3, scoring="neg_root_mean_squared_error", n_jobs=1, refit=False)
        gs.fit(Xg, yg)
        bp = {k.split("__")[-1]: (None if v is None else (v.item() if hasattr(v, "item") else v)) for k, v in gs.best_params_.items()}
        best_params[name] = bp
        n_combo = len(gs.cv_results_["params"])
        tune_rows.append({"Model": name, "combos": n_combo, "best CV RMSE (3-fold, 40k)": -gs.best_score_, "best params": json.dumps(bp)})
        log(f"GridSearch {name}: best={bp} RMSE={-gs.best_score_:.1f} ({n_combo} combos, {time.time()-t:.0f}s)")
        pd.DataFrame(gs.cv_results_)[["params", "mean_test_score", "std_test_score", "rank_test_score"]].to_csv(
            RES / f"grid_{name.replace(' ', '_')}.csv", index=False)
    pd.DataFrame(tune_rows).to_csv(RES / "tuning_summary.csv", index=False)

    def tuned_est(name):
        bp = best_params[name]
        if name == "Multiple Linear Regression":
            return Ridge(**bp)
        if name == "Random Forest":
            return RandomForestRegressor(n_estimators=rf_kw["n_estimators"], n_jobs=n_jobs, random_state=SEED, **bp)
        return HistGradientBoostingRegressor(random_state=SEED, **bp)

    # ---------------- Final fits on full training set, test evaluation ----------------
    results, preds, fit_times = [], {}, {}
    mask_par = mask  # RFECV-optimal subset
    for name in base:
        for variant, est, m in [("Baseline (all features)", base[name], None),
                                ("Tuned (all features)", tuned_est(name), None),
                                ("Tuned + RFE features", tuned_est(name), mask_par)]:
            t = time.time()
            mdl = make_model(est, pre, m).fit(Xtr, ytr)
            p = mdl.predict(Xte)
            r = {"Model": name, "Variant": variant, **metrics(yte, p), "Fit time (s)": time.time() - t}
            results.append(r)
            preds[(name, variant)] = p
            if variant == "Tuned (all features)":
                tuned[name] = mdl
            log(f"TEST {name} | {variant}: RMSE={r['RMSE']:.1f} MAE={r['MAE']:.1f} R2={r['R2']:.4f}")
    res = pd.DataFrame(results)
    res.to_csv(RES / "test_results.csv", index=False)

    tun = res[res.Variant == "Tuned (all features)"].set_index("Model")
    best_name = tun.RMSE.idxmin()
    best_model = tuned[best_name]
    joblib.dump({"model": best_model, "name": best_name, "columns": list(X.columns)}, MOD / "best_model.joblib")
    log(f"best model: {best_name}")

    # figure: baseline vs tuned vs RFE
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.4))
    var = ["Baseline (all features)", "Tuned (all features)", "Tuned + RFE features"]
    w = .26
    for k, metric, ttl in [(0, "RMSE", "Hold-out RMSE ($)"), (1, "R2", "Hold-out R²")]:
        for i, v in enumerate(var):
            vals = [res[(res.Model == m) & (res.Variant == v)][metric].iloc[0] for m in base]
            bars = ax[k].bar(np.arange(3) + (i - 1) * w, vals, w, label=v, color=["#BDBDBD", "#4C78A8", "#F28E2B"][i])
            for b_, val in zip(bars, vals):
                ax[k].text(b_.get_x() + b_.get_width() / 2, val, f"{val:.3f}" if metric == "R2" else f"{val:,.0f}",
                           ha="center", va="bottom", fontsize=7.5)
        ax[k].set_xticks(range(3), ["Multiple\nLinear Reg.", "Random\nForest", "Gradient\nBoosting"])
        ax[k].set_title(ttl)
        if metric == "R2":
            ax[k].set_ylim(max(0, res.R2.min() - .08), 1.0)
    ax[0].legend(fontsize=8)
    save(fig, "f08_tuning_comparison.png")

    # figure: pred vs actual (3 panels, tuned)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.8), sharex=True, sharey=True)
    lim = [0, float(yte.quantile(.999))]
    for a_, name in zip(ax, base):
        p = preds[(name, "Tuned (all features)")]
        a_.scatter(yte, p, s=3, alpha=.15, color=C[name])
        a_.plot(lim, lim, color="k", lw=1, ls="--")
        a_.set(xlim=lim, ylim=lim, title=f"{name}\nR²={tun.loc[name, 'R2']:.3f}, RMSE=${tun.loc[name, 'RMSE']:,.0f}", xlabel="Actual price ($)")
    ax[0].set_ylabel("Predicted price ($)")
    save(fig, "f09_pred_vs_actual.png")

    # residual analysis for best model
    pb = preds[(best_name, "Tuned (all features)")]
    resid = yte.values - pb
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
    ax[0].hist(resid, bins=80, color=C[best_name])
    ax[0].axvline(0, color="k", lw=1)
    ax[0].set(title=f"Residual distribution - {best_name}", xlabel="Actual - predicted ($)")
    ax[1].scatter(pb, resid, s=3, alpha=.15, color=C[best_name])
    ax[1].axhline(0, color="k", lw=1)
    ax[1].set(title="Residuals vs predicted", xlabel="Predicted price ($)", ylabel="Residual ($)")
    from scipy import stats
    stats.probplot(resid, dist="norm", plot=ax[2])
    ax[2].set_title("Q-Q plot of residuals")
    ax[2].get_lines()[0].set(markersize=2, alpha=.3, color=C[best_name])
    save(fig, "f10_residuals_best.png")

    # permutation importance (raw features, grouped properly)
    sm = rng.choice(len(Xte), size=min(5000, len(Xte)), replace=False)
    pi = permutation_importance(best_model, Xte.iloc[sm], yte.iloc[sm], scoring="neg_root_mean_squared_error",
                                n_repeats=5, random_state=SEED, n_jobs=1)
    imp = pd.Series(pi.importances_mean, index=X.columns).sort_values(ascending=False)
    imp_sd = pd.Series(pi.importances_std, index=X.columns)[imp.index]
    imp.to_csv(RES / "permutation_importance.csv", header=["rmse_increase"])
    top = imp.head(15)[::-1]
    fig, ax = plt.subplots(figsize=(8.5, 5.4))
    ax.barh(top.index, top.values, xerr=imp_sd[top.index], color=C[best_name], capsize=2)
    ax.set(title=f"Permutation importance - {best_name}", xlabel="Increase in RMSE ($) when feature is shuffled")
    save(fig, "f11_permutation_importance.png")

    # error by group (ethics / fairness-style audit)
    ev = pd.DataFrame({"brand": Xte.brand.values, "device": Xte.device_type.values, "os": Xte.os.values,
                       "actual": yte.values, "pred": pb})
    ev["ape"] = 100 * (ev.actual - ev.pred).abs() / ev.actual
    ev["bias"] = ev.pred - ev.actual
    grp = ev.groupby("brand").agg(MAPE=("ape", "mean"), bias=("bias", "mean"), n=("ape", "size")).sort_values("MAPE")
    dgrp = ev.groupby("device").agg(MAPE=("ape", "mean"), bias=("bias", "mean"), n=("ape", "size"))
    ogrp = ev.groupby("os").agg(MAPE=("ape", "mean"), bias=("bias", "mean"), n=("ape", "size"))
    grp.to_csv(RES / "error_by_brand.csv")
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.4))
    ax[0].barh(grp.index, grp.MAPE, color=C[best_name])
    ax[0].set(title="Mean absolute % error by brand", xlabel="MAPE (%)")
    ax[1].barh(grp.index, grp.bias, color=np.where(grp.bias > 0, C["accent"], C["Multiple Linear Regression"]))
    ax[1].axvline(0, color="k", lw=1)
    ax[1].set(title="Mean signed error by brand (pred - actual)", xlabel="$ (positive = over-prediction)")
    save(fig, "f12_error_by_brand.png")
    # error by price band
    bands = pd.qcut(ev.actual, 5, labels=["Q1 (cheapest)", "Q2", "Q3", "Q4", "Q5 (priciest)"])
    band = ev.groupby(bands, observed=True).agg(MAPE=("ape", "mean"), bias=("bias", "mean"))
    band.to_csv(RES / "error_by_price_band.csv")

    # learning curve-ish: scaling of training size for best model (cheap)
    summary = {
        "audit": audit, "feature_selection": fsel, "best_params": best_params,
        "best_model": best_name,
        "error_by_device": dgrp.round(3).to_dict(), "error_by_os": ogrp.round(3).to_dict(),
        "error_by_price_band": band.round(3).to_dict(),
        "mape_by_brand": grp.MAPE.round(2).to_dict(), "bias_by_brand": grp.bias.round(1).to_dict(),
        "top_permutation_importance": imp.head(12).round(2).to_dict(),
        "feature_names_encoded": list(feat_names), "raw_features": list(X.columns),
        "runtime_min": (time.time() - t0) / 60,
    }
    json.dump(summary, open(RES / "summary.json", "w"), indent=1, default=str)
    log(f"DONE in {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "computer_prices_all.csv"))
    ap.add_argument("--fast", action="store_true", help="smaller forest / grid for a quick smoke test")
    main(ap.parse_args())
