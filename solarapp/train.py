"""
Offline training: leave-one-month-out evaluation of every model, then final models
on all 2025 data, saved to artifacts/ for the web app.

Run: python -m solarapp.train   (about 30 to 40 min on a laptop)
"""
from __future__ import annotations

import json
import os
import time

import joblib
import numpy as np
import pandas as pd

from . import lstm as L
from . import model as M
from . import zoo as Z


# =====================================================================
# 1. Config
# =====================================================================

MODEL_DIR = os.path.join(M.RES_DIR, "models")
ML = list(Z.MODELS)                                   # all ML models, LSTM included
M.MODELS = M.BASELINES + ML + ["oracle_weather"]      # columns scored by M.metrics
PERM_MONTHS = {1, 4, 7, 10}                           # importance: one month per season


# =====================================================================
# 2. Helpers
# =====================================================================

def permutation_importance(model, test: pd.DataFrame, feats: list[str], rng) -> pd.Series:
    """Permutation importance: RMSE increase per shuffled input."""
    X = test[feats].copy()
    cs, y = test["cs_tgt"].values, test["ghi_tgt"].values
    rmse = lambda X_: np.sqrt(np.mean((Z.predict_kc(model, X_) * cs - y) ** 2))
    base = rmse(X)
    out = {}
    for f in feats:
        Xp = X.copy()
        Xp[f] = rng.permutation(Xp[f].values)
        out[f] = max(rmse(Xp) - base, 0.0)
    return pd.Series(out)


def save_model(name: str, h: int, m) -> None:
    """Save: LightGBM txt, XGBoost json, others joblib."""
    if name == "lightgbm":
        m.booster_.save_model(os.path.join(MODEL_DIR, f"h{h}_point.txt"))
    elif name == "xgboost":
        m.save_model(os.path.join(MODEL_DIR, f"h{h}_xgboost.json"))
    else:
        joblib.dump(m, os.path.join(MODEL_DIR, f"h{h}_{name}.joblib"), compress=3)


# =====================================================================
# 3. Main
# =====================================================================

def main() -> None:
    # Setup: data, LSTM sequences, feature lists
    t0 = time.time()
    os.makedirs(MODEL_DIR, exist_ok=True)
    cities = M.load_all()
    seqs = L.city_sequences(cities)
    feats = M.NOW_FEATURES + M.TARGET_TIME_FEATURES
    oracle_feats = feats + M.ORACLE_FEATURES
    rng = np.random.default_rng(0)

    all_preds, by_h, by_city, coverage, resid_q = [], [], [], {}, {}
    importances = {k: {} for k in Z.SERVABLE}
    clim_table = None

    for h in M.HORIZONS:
        ds = M.build_dataset(cities, h)
        outs, perm = [], {k: [] for k in Z.SERVABLE}

        # --- Evaluation: leave-one-month-out ---
        for month in range(1, 13):
            # Split: test month, 3 day gap
            start = pd.Timestamp(2025, month, 1)
            end = start + pd.offsets.MonthBegin(1)
            is_test = (ds["issue_time"] >= start) & (ds["issue_time"] < end)
            lo, hi = start - pd.Timedelta(days=M.GAP_DAYS), end + pd.Timedelta(days=M.GAP_DAYS)
            touches = lambda s: (s >= lo) & (s < hi)
            is_train = ~touches(ds["issue_time"]) & ~touches(ds["target_time"])
            train, test = ds[is_train].copy(), ds[is_test].copy()

            # Climatology feature + baselines
            train["kc_clim"] = M.climatology_kc(train, train, leave_one_out=True)
            test["kc_clim"] = M.climatology_kc(train, test)
            test = M.add_baselines(test, train)

            # 6 sklearn-style models (+ permutation importance)
            for name in Z.SERVABLE:
                m = Z.fit(name, train, feats)
                test[f"pred_{name}"] = Z.predict_kc(m, test[feats]) * test["cs_tgt"].values
                if month in PERM_MONTHS:
                    perm[name].append(permutation_importance(m, test, feats, rng))

            # LSTM, oracle weather, LightGBM quantile band
            test["pred_lstm"] = L.fit_predict(train, test, seqs)
            _, test["pred_oracle_weather"] = M.fit_predict(train, test, oracle_feats)
            _, test["q10"] = M.fit_predict(train, test, feats, "quantile", 0.1)
            _, test["q90"] = M.fit_predict(train, test, feats, "quantile", 0.9)
            outs.append(test)
            print(f"h={h:>2} month={month:>2} ({time.time() - t0:.0f}s)", flush=True)
        preds = pd.concat(outs)

        # --- Results for this horizon ---
        # Importance: mean over months, normalised
        for name in Z.SERVABLE:
            imp = pd.concat(perm[name], axis=1).mean(axis=1)
            imp = imp / imp.sum() if imp.sum() > 0 else imp
            importances[name][str(h)] = {k: round(float(v), 5) for k, v in
                                         imp.sort_values(ascending=False).items()}
        # Metrics: all cities, per city
        by_h.append(M.metrics(preds).assign(horizon=h))
        by_city.append(M.city_metrics(preds).assign(horizon=h))
        # Band coverage: share of actuals inside q10 to q90
        inside = (preds["ghi_tgt"] >= preds["q10"]) & (preds["ghi_tgt"] <= preds["q90"])
        coverage[str(h)] = round(float(inside.mean()), 4)
        # Error quantiles (kc): band for non-LightGBM models
        for name in ML:
            r = (preds["ghi_tgt"] - preds[f"pred_{name}"]) / preds["cs_tgt"]
            resid_q.setdefault(name, {})[str(h)] = [round(float(r.quantile(0.1)), 4),
                                                   round(float(r.quantile(0.9)), 4)]
        all_preds.append(preds)

        # --- Final models: all 2025 data, for live forecasts ---
        ds = ds.copy()
        ds["kc_clim"] = M.climatology_kc(ds, ds, leave_one_out=True)
        if clim_table is None:
            clim_table = M.climatology_table(ds)
        for name in Z.SERVABLE:
            save_model(name, h, Z.fit(name, ds, feats))
        for kind, alpha in [("q10", 0.1), ("q90", 0.9)]:
            m, _ = M.fit_predict(ds, ds.iloc[:5], feats, "quantile", alpha)
            m.booster_.save_model(os.path.join(MODEL_DIR, f"h{h}_{kind}.txt"))
        print(f"h={h:>2} final models saved ({time.time() - t0:.0f}s)", flush=True)

    # --- Save outputs ---
    # Metrics CSVs
    mh = pd.concat(by_h).reset_index(names="model")
    mc = pd.concat(by_city).reset_index(names="model")
    mh.to_csv(os.path.join(M.RES_DIR, "metrics_by_horizon.csv"), index=False)
    mc.to_csv(os.path.join(M.RES_DIR, "metrics_by_city.csv"), index=False)

    # Out-of-sample predictions
    preds = pd.concat(all_preds)
    keep = ["issue_time", "target_time", "horizon", "city", "ghi_tgt", "cs_tgt",
            "q10", "q90"] + [f"pred_{m}" for m in M.MODELS]
    out = preds[keep].copy()
    num = out.select_dtypes("number").columns.drop("horizon")
    out[num] = out[num].round(1)
    out.to_csv(os.path.join(M.RES_DIR, "predictions.csv.gz"), index=False)

    # Importance, climatology, metadata
    with open(os.path.join(M.RES_DIR, "importance.json"), "w") as f:
        json.dump(importances, f)
    with open(os.path.join(M.RES_DIR, "climatology.json"), "w") as f:
        json.dump(clim_table, f)
    meta = dict(
        trained_at=pd.Timestamp.now("UTC").isoformat(timespec="seconds"),
        horizons=M.HORIZONS, cities={c: list(v) for c, v in M.CITIES.items()},
        models={k: dict(label=lbl, live=live) for k, (lbl, live) in Z.MODELS.items()},
        baselines=M.BASELINES, features=feats, band_coverage=coverage,
        residual_quantiles=resid_q,
        n_scored=int(len(preds)), data_period="2025-01-01 to 2025-12-31 (ERA5, hourly)",
    )
    with open(os.path.join(M.RES_DIR, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
