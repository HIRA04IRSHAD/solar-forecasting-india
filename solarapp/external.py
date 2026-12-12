"""
External comparison: same-input pvlib method, raw NWP (ECMWF IFS, GFS, ICON), hybrid ML.

Inputs: ERA5 city CSVs + data/external/<nwp>/<City>.csv (python -m solarapp.external_fetch)
Split: leave-one-month-out, 3 day gap (same as train.py)
Output: artifacts/external_metrics.csv, external_metrics_by_city.csv, external_meta.json
Run: python -m solarapp.external
"""
from __future__ import annotations

import json
import os

import lightgbm as lgb
import numpy as np
import pandas as pd
import pvlib

from . import model as M


# =====================================================================
# 1. Config
# =====================================================================

EXT_DIR = os.path.join(M.ROOT, "data", "external")
NWP = {"ecmwf_ifs025": "ifs", "gfs_global": "gfs", "icon_global": "icon"}
NWP_LABEL = {"ifs": "ECMWF IFS", "gfs": "NOAA GFS", "icon": "DWD ICON"}

# Lead day per horizon: run issued >= h + ~8 h (data delay) before the target hour
LEAD_DAY = {1: 1, 6: 1, 12: 1, 24: 2, 48: 3}

# pvlib cloud-cover method (Larson et al. 2016, pvlib "linear" cloud_cover_to_ghi)
PVLIB_OFFSET = 0.35

# Matched-input ML: exactly what pvlib sees (cloud cover + sun + time + place)
SAME_INPUT_BASE = ["cs_tgt", "cosz_tgt", "hour_sin", "hour_cos", "doy_sin", "doy_cos",
                   "lat", "lon", "city_code"]

LABELS = {
    "climatology": "Climatology",
    "smart_persistence": "Smart persistence",
    "lightgbm": "Our LightGBM (no NWP)",
    "pvlib_true_cloud": "pvlib, true cloud (same input)",
    "ml_true_cloud": "Our ML, true cloud (same input)",
    "pvlib_ifs_cloud": "pvlib, IFS cloud forecast (same input)",
    "ml_ifs_cloud": "Our ML, IFS cloud forecast (same input)",
    "nwp_ifs": "ECMWF IFS (raw)",
    "nwp_gfs": "NOAA GFS (raw)",
    "nwp_icon": "DWD ICON (raw)",
    "hybrid_ifs": "Hybrid: our features + IFS",
    "hybrid_all": "Hybrid: our features + IFS, GFS, ICON",
}


# =====================================================================
# 2. Load NWP forecasts
# =====================================================================

def load_nwp(city: str) -> pd.DataFrame:
    """All NWP models, one city -> columns <nwp>_sw_d<k>, <nwp>_cc_d<k> (UTC index)."""
    parts = []
    for folder, key in NWP.items():
        path = os.path.join(EXT_DIR, folder, f"{city}.csv")
        if not os.path.exists(path):
            continue
        d = pd.read_csv(path, parse_dates=["time"]).set_index("time")
        ren = {}
        for c in d.columns:                                    # shortwave_radiation_previous_day1
            var = "sw" if c.startswith("shortwave") else "cc"
            ren[c] = f"{key}_{var}_d{c[-1]}"
        d = d.rename(columns=ren)
        for c in d.columns:
            if "_cc_" in c:
                d[c] = d[c] / 100.0                            # % -> fraction (ERA5 units)
        parts.append(d)
    return pd.concat(parts, axis=1) if parts else pd.DataFrame()


def available_nwp() -> list[str]:
    """NWP keys with downloaded files."""
    return [k for f, k in NWP.items() if os.path.isdir(os.path.join(EXT_DIR, f))]


# =====================================================================
# 3. Features
# =====================================================================

def pvlib_clear_sky(times_utc: pd.DatetimeIndex, lat: float, lon: float) -> np.ndarray:
    """pvlib Ineichen clear-sky GHI, mid-interval sun position (ERA5 hourly means)."""
    loc = pvlib.location.Location(lat, lon, tz="UTC")
    mid = (times_utc - pd.Timedelta(minutes=30)).tz_localize("UTC")
    return loc.get_clearsky(mid, model="ineichen")["ghi"].values


def build(cities: dict, h: int, nwps: list[str]) -> pd.DataFrame:
    """Our standard features + NWP forecast for the target hour + pvlib clear sky."""
    k = LEAD_DAY[h]
    rows = []
    for name, d in cities.items():
        f = M.make_features(d, h)
        nwp = load_nwp(name)
        tgt = pd.DatetimeIndex(f["target_time"])
        lat, lon = M.CITIES[name]
        f["pvlib_cs"] = pvlib_clear_sky(tgt, lat, lon)
        for n in nwps:
            sw = nwp[f"{n}_sw_d{k}"].reindex(tgt).values
            cc = nwp[f"{n}_cc_d{k}"].reindex(tgt).values
            f[f"{n}_sw"] = sw
            f[f"{n}_cc"] = cc
            f[f"{n}_kc"] = np.clip(sw / f["cs_tgt"].values, 0, 1.5)
            # Neighbour hours: timing errors of the NWP
            prev = nwp[f"{n}_sw_d{k}"].reindex(tgt - pd.Timedelta(hours=1)).values
            nxt = nwp[f"{n}_sw_d{k}"].reindex(tgt + pd.Timedelta(hours=1)).values
            f[f"{n}_sw_3h"] = np.nanmean(np.vstack([prev, sw, nxt]), axis=0)
        rows.append(f)
    ds = pd.concat(rows).reset_index(names="issue_time")
    need = [f"{n}_{v}" for n in nwps for v in ("sw", "cc")]
    return ds.dropna(subset=need)                              # same rows for every method


def nwp_features(n: str) -> list[str]:
    return [f"{n}_sw", f"{n}_cc", f"{n}_kc", f"{n}_sw_3h"]


# =====================================================================
# 4. Models
# =====================================================================

def lgb_fit_predict(train, test, feats):
    """Same LightGBM setup as model.py: target kc, weight clear-sky^2."""
    m = lgb.LGBMRegressor(**M.LGB_PARAMS)
    m.fit(train[feats], train["kc_tgt"], sample_weight=train["cs_tgt"] ** 2 / 1e5,
          categorical_feature=["city_code"])
    return np.clip(m.predict(test[feats]), 0, 1.5) * test["cs_tgt"].values


def pvlib_ghi(cs: np.ndarray, cloud: np.ndarray) -> np.ndarray:
    """pvlib linear cloud cover -> GHI: cs x (offset + (1 - offset)(1 - cc))."""
    return cs * (PVLIB_OFFSET + (1 - PVLIB_OFFSET) * (1 - np.clip(cloud, 0, 1)))


# =====================================================================
# 5. Leave-one-month-out evaluation
# =====================================================================

def evaluate(ds: pd.DataFrame, nwps: list[str]) -> pd.DataFrame:
    base = M.NOW_FEATURES + M.TARGET_TIME_FEATURES
    outs = []
    for mo in range(1, 13):
        # Split: identical to model.monthly_cv
        start = pd.Timestamp(2025, mo, 1)
        end = start + pd.offsets.MonthBegin(1)
        is_test = (ds["issue_time"] >= start) & (ds["issue_time"] < end)
        lo, hi = start - pd.Timedelta(days=M.GAP_DAYS), end + pd.Timedelta(days=M.GAP_DAYS)
        touches = lambda s: (s >= lo) & (s < hi)
        is_train = ~touches(ds["issue_time"]) & ~touches(ds["target_time"])
        train, test = ds[is_train].copy(), ds[is_test].copy()
        if test.empty:
            continue

        # Baselines + our model without NWP
        train["kc_clim"] = M.climatology_kc(train, train, leave_one_out=True)
        test["kc_clim"] = M.climatology_kc(train, test)
        test = M.add_baselines(test, train)
        test["pred_lightgbm"] = lgb_fit_predict(train, test, base)

        # Same input, true cloud at target hour (perfect cloud forecast)
        test["pred_pvlib_true_cloud"] = pvlib_ghi(test["pvlib_cs"].values, test["cloud_tgt"].values)
        test["pred_ml_true_cloud"] = lgb_fit_predict(train, test, SAME_INPUT_BASE + ["cloud_tgt"])

        # Same input, IFS cloud forecast
        if "ifs" in nwps:
            test["pred_pvlib_ifs_cloud"] = pvlib_ghi(test["pvlib_cs"].values, test["ifs_cc"].values)
            test["pred_ml_ifs_cloud"] = lgb_fit_predict(train, test, SAME_INPUT_BASE + ["ifs_cc"])

        # Raw NWP GHI
        for n in nwps:
            test[f"pred_nwp_{n}"] = test[f"{n}_sw"].clip(lower=0)

        # Hybrid: our features + NWP
        if "ifs" in nwps:
            test["pred_hybrid_ifs"] = lgb_fit_predict(train, test, base + nwp_features("ifs"))
        if len(nwps) > 1:
            allf = base + [c for n in nwps for c in nwp_features(n)]
            test["pred_hybrid_all"] = lgb_fit_predict(train, test, allf)
        outs.append(test)
    return pd.concat(outs)


def score(df: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    """RMSE, MAE, MBE, R2, skill vs climatology and vs raw IFS."""
    y = df["ghi_tgt"].values
    rows = {}
    for m in models:
        e = df[f"pred_{m}"].values - y
        rmse = np.sqrt(np.mean(e ** 2))
        rows[m] = dict(RMSE=rmse, MAE=np.mean(np.abs(e)), MBE=np.mean(e),
                       nRMSE_pct=100 * rmse / y.mean(),
                       R2=1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2))
    t = pd.DataFrame(rows).T
    t["skill_vs_climatology"] = 1 - t["RMSE"] / t.loc["climatology", "RMSE"]
    if "nwp_ifs" in t.index:
        t["skill_vs_ifs"] = 1 - t["RMSE"] / t.loc["nwp_ifs", "RMSE"]
    t["n"] = len(df)
    return t


# =====================================================================
# 6. Main
# =====================================================================

def main() -> None:
    nwps = available_nwp()
    if not nwps:
        raise SystemExit("No NWP data: run python -m solarapp.external_fetch first")
    cities = M.load_all()
    models = [m for m in LABELS if m not in ("pvlib_ifs_cloud", "ml_ifs_cloud", "hybrid_ifs")
              or "ifs" in nwps]
    models = [m for m in models if not m.startswith("nwp_") or m[4:] in nwps]
    if len(nwps) < 2:
        models.remove("hybrid_all")

    by_h, by_city, preds = [], [], []
    for h in M.HORIZONS:
        print(f"h={h}: building", flush=True)
        ds = build(cities, h, nwps)
        out = evaluate(ds, nwps)
        by_h.append(score(out, models).assign(horizon=h))
        for c, g in out.groupby("city"):
            by_city.append(score(g, models).assign(horizon=h, city=c))
        keep = ["city", "issue_time", "target_time", "horizon", "ghi_tgt"] + [f"pred_{m}" for m in models]
        preds.append(out[keep])
        print(by_h[-1][["RMSE", "skill_vs_climatology"] +
                       (["skill_vs_ifs"] if "ifs" in nwps else [])].round(3), flush=True)

    pd.concat(by_h).rename_axis("model").reset_index().to_csv(
        os.path.join(M.RES_DIR, "external_metrics.csv"), index=False)
    pd.concat(by_city).rename_axis("model").reset_index().to_csv(
        os.path.join(M.RES_DIR, "external_metrics_by_city.csv"), index=False)
    pd.concat(preds).to_csv(os.path.join(M.RES_DIR, "external_predictions.csv.gz"),
                            index=False, compression="gzip")
    meta = dict(nwp=[NWP_LABEL[n] for n in nwps], lead_day=LEAD_DAY,
                labels={m: LABELS[m] for m in models}, pvlib_offset=PVLIB_OFFSET,
                source="Open-Meteo Previous Runs API (archived operational forecasts)")
    with open(os.path.join(M.RES_DIR, "external_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print("saved to", M.RES_DIR)


if __name__ == "__main__":
    main()
