"""
Solar GHI forecasting, 5 Indian cities, ERA5 hourly 2025. Standalone analysis script.

Setup (student-scale research version):
  * Stations: 5 city ERA5 point series
  * Satellite / IMERG stand-ins: ERA5 cloud cover + precipitation
  * Baselines: climatology, persistence, smart persistence
  * Model: LightGBM on clear-sky index
  * Upper bound: "oracle weather" (true target-hour weather, ECMWF IFS stand-in)

Run: python solar_forecast.py   (writes results/)
"""
from __future__ import annotations

import os

import lightgbm as lgb
import numpy as np
import pandas as pd


# =====================================================================
# 1. Config
# =====================================================================

# Paths
HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
RES_DIR = os.path.join(HERE, "results")
FIG_DIR = os.path.join(HERE, "figures")

# Cities: (lat, lon)
CITIES = {
    "Delhi": (28.61, 77.21),
    "Jaipur": (26.92, 75.79),
    "Kolkata": (22.57, 88.36),
    "Chennai": (13.08, 80.27),
    "Bangalore": (12.97, 77.59),
}

# Forecast settings
HORIZONS = [1, 6, 12, 24, 48]          # hours ahead
CS_MIN = 50.0                          # daytime cutoff: clear-sky GHI (W/m2)
GAP_DAYS = 3                           # train/test buffer (days)

# Season map: month -> season
SEASONS = {12: "Winter", 1: "Winter", 2: "Winter",
           3: "Pre-monsoon", 4: "Pre-monsoon", 5: "Pre-monsoon",
           6: "Monsoon", 7: "Monsoon", 8: "Monsoon", 9: "Monsoon",
           10: "Post-monsoon", 11: "Post-monsoon"}


# =====================================================================
# 2. Solar geometry
# =====================================================================

def solar_cos_zenith(times_utc: pd.DatetimeIndex, lat: float, lon: float) -> np.ndarray:
    """Cos(solar zenith), Spencer 1971."""
    doy = times_utc.dayofyear.values
    hour = times_utc.hour.values + times_utc.minute.values / 60.0
    g = 2 * np.pi / 365.0 * (doy - 1 + (hour - 12) / 24.0)
    # Declination
    decl = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g)
            - 0.006758 * np.cos(2 * g) + 0.000907 * np.sin(2 * g)
            - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))
    # Equation of time (min)
    eot = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g)
                    - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g))
    # Hour angle
    solar_time = hour * 60 + eot + 4 * lon                                   # minutes
    ha = np.deg2rad(solar_time / 4.0 - 180.0)
    phi = np.deg2rad(lat)
    return np.sin(phi) * np.sin(decl) + np.cos(phi) * np.cos(decl) * np.cos(ha)


def clear_sky_ghi(cosz: np.ndarray) -> np.ndarray:
    """Clear-sky GHI (W/m2), Haurwitz model."""
    cz = np.clip(cosz, 0, None)
    with np.errstate(divide="ignore", over="ignore"):
        cs = 1098.0 * cz * np.exp(-0.057 / np.where(cz > 0, cz, np.nan))
    return np.nan_to_num(cs, nan=0.0)


# =====================================================================
# 3. Data loading + cleaning
# =====================================================================

def load_city(name: str) -> pd.DataFrame:
    """One city CSV -> clean, model-ready frame."""
    lat, lon = CITIES[name]
    df = pd.read_csv(os.path.join(DATA_DIR, f"{name}_2025.csv"), parse_dates=["datetime"])

    # Cleaning: sort, hourly grid, small gap fill
    df = df.set_index("datetime").sort_index()
    df = df.asfreq("h")
    df = df.interpolate(limit=3)
    out = pd.DataFrame(index=df.index)

    # Radiation + clear-sky index
    out["ghi"] = df["solar_radiation_Wm2"].clip(lower=0)
    mid = df.index - pd.Timedelta(minutes=30)          # ERA5: mid-interval sun position
    out["cosz"] = solar_cos_zenith(mid, lat, lon)
    out["ghi_cs"] = clear_sky_ghi(out["cosz"].values)
    day = out["ghi_cs"] >= CS_MIN
    out["kc"] = np.where(day, (out["ghi"] / out["ghi_cs"].where(day)).clip(0, 1.5), np.nan)

    # Weather variables (unit conversion)
    out["cloud"] = df["cloud_cover_fraction"]
    out["precip_mm"] = df["total_precip_m"].clip(lower=0) * 1000
    out["temp_c"] = df["temperature_C"]
    td = df["dewpoint_K"] - 273.15
    out["dewdep"] = out["temp_c"] - td
    a, b = 17.625, 243.04                              # Relative humidity: Magnus formula
    out["rh"] = 100 * np.exp(a * td / (b + td) - a * out["temp_c"] / (b + out["temp_c"]))
    out["wind_u"] = df["wind_u_ms"]
    out["wind_v"] = df["wind_v_ms"]
    out["wind"] = df["wind_speed_ms"]
    out["pres_hpa"] = df["surface_pressure_Pa"] / 100

    # City info
    out["city"] = name
    out["lat"], out["lon"] = lat, lon
    return out


def load_all() -> dict[str, pd.DataFrame]:
    """All 5 cities."""
    return {c: load_city(c) for c in CITIES}


# =====================================================================
# 4. Feature engineering
# =====================================================================

# Feature groups
NOW_FEATURES = [                       # observed at issue time
    "kc_last", "kc_mean_day", "kc_trend", "ghi_now", "ghi_mean24",
    "cloud", "cloud_mean6", "cloud_mean24", "cloud_trend6",
    "precip_6h", "precip_24h", "temp_c", "dewdep", "rh",
    "wind", "wind_u", "wind_v", "pres_anom24", "pres_tend3", "pres_tend24",
]
TARGET_TIME_FEATURES = [               # known in advance: sun, calendar, climatology
    "cs_tgt", "cosz_tgt", "hour_sin", "hour_cos", "doy_sin", "doy_cos",
    "kc_same_hour_prev", "kc_clim", "lat", "lon", "city_code",
]
ORACLE_FEATURES = ["cloud_tgt", "precip_tgt", "rh_tgt", "temp_tgt", "dewdep_tgt"]  # perfect NWP


def make_features(d: pd.DataFrame, h: int) -> pd.DataFrame:
    """Feature table: one row per issue time t, target t+h."""
    f = pd.DataFrame(index=d.index)

    # Now features: clear-sky index + GHI
    kc_ff = d["kc"].ffill()
    f["kc_last"] = kc_ff
    f["kc_mean_day"] = d["kc"].rolling(24, min_periods=1).mean()
    f["kc_trend"] = kc_ff - kc_ff.shift(3)
    f["ghi_now"] = d["ghi"]
    f["ghi_mean24"] = d["ghi"].rolling(24).mean()

    # Now features: cloud + rain
    f["cloud"] = d["cloud"]
    f["cloud_mean6"] = d["cloud"].rolling(6).mean()
    f["cloud_mean24"] = d["cloud"].rolling(24).mean()
    f["cloud_trend6"] = d["cloud"] - d["cloud"].shift(6)
    f["precip_6h"] = d["precip_mm"].rolling(6).sum()
    f["precip_24h"] = d["precip_mm"].rolling(24).sum()

    # Now features: temperature, humidity, wind, pressure
    for c in ["temp_c", "dewdep", "rh", "wind", "wind_u", "wind_v"]:
        f[c] = d[c]
    f["pres_anom24"] = d["pres_hpa"] - d["pres_hpa"].rolling(24).mean()
    f["pres_tend3"] = d["pres_hpa"] - d["pres_hpa"].shift(3)
    f["pres_tend24"] = d["pres_hpa"] - d["pres_hpa"].shift(24)

    # Target-time features: sun + calendar (IST)
    tgt_time = d.index + pd.Timedelta(hours=h)
    ist = tgt_time + pd.Timedelta(hours=5, minutes=30)
    f["target_time"] = tgt_time
    f["cs_tgt"] = d["ghi_cs"].shift(-h)
    f["cosz_tgt"] = d["cosz"].shift(-h)
    hr = ist.hour + ist.minute / 60
    f["hour_sin"], f["hour_cos"] = np.sin(2 * np.pi * hr / 24), np.cos(2 * np.pi * hr / 24)
    f["doy_sin"] = np.sin(2 * np.pi * tgt_time.dayofyear / 365.25)
    f["doy_cos"] = np.cos(2 * np.pi * tgt_time.dayofyear / 365.25)
    f["hour_ist"] = ist.hour

    # Target-time features: same hour, last observed day
    back = 24 * int(np.ceil(h / 24))
    f["ghi_same_hour_prev"] = d["ghi"].shift(back - h)
    f["kc_same_hour_prev"] = d["kc"].shift(back - h)

    # City info
    f["lat"], f["lon"] = d["lat"], d["lon"]
    f["city"] = d["city"]
    f["city_code"] = list(CITIES).index(d["city"].iloc[0])

    # Oracle features: true weather at target hour (ECMWF IFS stand-in)
    f["cloud_tgt"] = d["cloud"].shift(-h)
    f["precip_tgt"] = d["precip_mm"].shift(-h)
    f["rh_tgt"] = d["rh"].shift(-h)
    f["temp_tgt"] = d["temp_c"].shift(-h)
    f["dewdep_tgt"] = d["dewdep"].shift(-h)

    # Target: GHI + clear-sky index
    f["ghi_tgt"] = d["ghi"].shift(-h)
    f["kc_tgt"] = (f["ghi_tgt"] / f["cs_tgt"]).clip(0, 1.5)
    f["horizon"] = h

    # Training: daytime targets only, drop incomplete rows
    f = f[(f["cs_tgt"] >= CS_MIN)]
    return f.dropna(subset=["ghi_tgt", "ghi_mean24", "pres_tend24"])


def build_dataset(cities: dict[str, pd.DataFrame], h: int) -> pd.DataFrame:
    """All cities stacked, one horizon."""
    return pd.concat([make_features(d, h) for d in cities.values()]).reset_index(names="issue_time")


# =====================================================================
# 5. Baselines
# =====================================================================

def climatology_kc(train: pd.DataFrame, df: pd.DataFrame, leave_one_out: bool = False) -> np.ndarray:
    """Climatology kc: city x IST hour, +/-45 day window. leave_one_out: no leakage."""
    tr = train.drop_duplicates(["city", "target_time"])
    win = np.r_[0:46, 320:366]                               # circular +/-45 days
    out = np.full(len(df), np.nan)
    doy = df["target_time"].dt.dayofyear.values - 1
    for (city, hr), g in tr.groupby(["city", "hour_ist"]):
        # Sum + count per day of year, then window
        s = np.bincount(g["target_time"].dt.dayofyear - 1, g["kc_tgt"], minlength=366)
        n = np.bincount(g["target_time"].dt.dayofyear - 1, minlength=366)
        S = sum(np.roll(s, k) for k in win)
        N = sum(np.roll(n, k) for k in win).astype(float)
        mask = (df["city"].values == city) & (df["hour_ist"].values == hr)
        Si, Ni = S[doy[mask]], N[doy[mask]]
        if leave_one_out:
            Si, Ni = Si - df["kc_tgt"].values[mask], Ni - 1
        out[mask] = np.where(Ni > 0, Si / np.maximum(Ni, 1), g["kc_tgt"].mean())
    return out


def add_baselines(test: pd.DataFrame, train: pd.DataFrame) -> pd.DataFrame:
    """Baseline forecasts: climatology, persistence, smart persistence."""
    test = test.copy()
    test["pred_climatology"] = test["kc_clim"] * test["cs_tgt"]            # typical kc x clear-sky
    test["pred_persistence"] = test["ghi_same_hour_prev"]                  # same hour, last day
    test["pred_smart_persistence"] = test["kc_last"] * test["cs_tgt"]      # latest kc x clear-sky
    return test


# =====================================================================
# 6. LightGBM model
# =====================================================================

LGB_PARAMS = dict(n_estimators=500, learning_rate=0.03, num_leaves=31, min_child_samples=40,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                  verbose=-1, random_state=0)


def fit_predict(train, test, features, objective="regression", alpha=None):
    """LightGBM fit + predict. Target: kc. Weight: clear-sky^2. Output: GHI."""
    params = dict(LGB_PARAMS, objective=objective)
    if alpha is not None:
        params["alpha"] = alpha                              # quantile level
    m = lgb.LGBMRegressor(**params)
    m.fit(train[features], train["kc_tgt"], sample_weight=train["cs_tgt"] ** 2 / 1e5,
          categorical_feature=["city_code"])
    return m, np.clip(m.predict(test[features]), 0, 1.5) * test["cs_tgt"].values


# =====================================================================
# 7. Validation: leave-one-month-out
# =====================================================================

def monthly_cv(ds: pd.DataFrame, with_quantiles: bool = True):
    """Leave-one-month-out CV, 3 day gap. Returns: out-of-fold predictions, importance."""
    feats = NOW_FEATURES + TARGET_TIME_FEATURES
    oracle_feats = feats + ORACLE_FEATURES
    outs, imps = [], []
    for m in range(1, 13):
        # Split: test month vs rest, minus gap
        start = pd.Timestamp(2025, m, 1)
        end = start + pd.offsets.MonthBegin(1)
        is_test = (ds["issue_time"] >= start) & (ds["issue_time"] < end)
        lo, hi = start - pd.Timedelta(days=GAP_DAYS), end + pd.Timedelta(days=GAP_DAYS)
        touches = lambda s: (s >= lo) & (s < hi)
        is_train = ~touches(ds["issue_time"]) & ~touches(ds["target_time"])
        train, test = ds[is_train].copy(), ds[is_test].copy()

        # Climatology feature + baselines
        train["kc_clim"] = climatology_kc(train, train, leave_one_out=True)
        test["kc_clim"] = climatology_kc(train, test)
        test = add_baselines(test, train)

        # Models: LightGBM, oracle, quantile band
        model, test["pred_lightgbm"] = fit_predict(train, test, feats)
        _, test["pred_oracle_weather"] = fit_predict(train, test, oracle_feats)
        if with_quantiles:
            _, test["q10"] = fit_predict(train, test, feats, "quantile", 0.1)
            _, test["q90"] = fit_predict(train, test, feats, "quantile", 0.9)
        imps.append(pd.Series(model.booster_.feature_importance("gain"), index=feats))
        outs.append(test)
    imp = pd.concat(imps, axis=1).mean(axis=1).sort_values(ascending=False)
    return pd.concat(outs), imp / imp.sum()


# =====================================================================
# 8. Metrics
# =====================================================================

MODELS = ["climatology", "persistence", "smart_persistence", "lightgbm", "oracle_weather"]
BASELINES = ["climatology", "persistence", "smart_persistence"]


def metrics(df: pd.DataFrame) -> pd.DataFrame:
    """RMSE, MAE, MBE, nRMSE, R2, skill vs each baseline."""
    y = df["ghi_tgt"].values
    rows = {}
    for m in MODELS:
        p = df[f"pred_{m}"].values
        e = p - y
        rmse = np.sqrt(np.mean(e ** 2))
        rows[m] = dict(RMSE=rmse, MAE=np.mean(np.abs(e)), MBE=np.mean(e),
                       nRMSE_pct=100 * rmse / y.mean(),
                       R2=1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2))
    t = pd.DataFrame(rows).T
    # Skill = 1 - RMSE(model) / RMSE(baseline)
    for b in BASELINES:
        t[f"skill_vs_{b}"] = 1 - t["RMSE"] / t.loc[b, "RMSE"]
    return t



# =====================================================================
# 9. Run: all horizons, save results
# =====================================================================

def run(verbose: bool = True):
    """Full run: CV per horizon, metrics, predictions, importance -> results/."""
    os.makedirs(RES_DIR, exist_ok=True)
    cities = load_all()
    all_preds, tables, importances = [], [], {}

    # Loop: one dataset + CV per horizon
    for h in HORIZONS:
        ds = build_dataset(cities, h)
        preds, imp = monthly_cv(ds)
        importances[h] = imp
        t = metrics(preds).assign(horizon=h)
        tables.append(t)
        all_preds.append(preds)
        # Print summary
        if verbose:
            pd.set_option("display.width", 200)
            print(f"\n=== horizon {h} h  (n={len(preds)} daytime targets) ===")
            print(t[["RMSE", "MAE", "nRMSE_pct", "skill_vs_climatology",
                     "skill_vs_persistence", "skill_vs_smart_persistence"]].round(3))

    # Save: metrics, predictions, importance
    preds = pd.concat(all_preds)
    summary = pd.concat(tables).reset_index(names="model")
    summary.to_csv(os.path.join(RES_DIR, "metrics_by_horizon.csv"), index=False)
    keep = ["issue_time", "target_time", "horizon", "city", "ghi_tgt", "cs_tgt",
            "q10", "q90"] + [f"pred_{m}" for m in MODELS]
    preds[keep].to_csv(os.path.join(RES_DIR, "predictions.csv.gz"), index=False)
    pd.DataFrame(importances).to_csv(os.path.join(RES_DIR, "feature_importance.csv"))
    return cities, preds, summary, importances


if __name__ == "__main__":
    run()
