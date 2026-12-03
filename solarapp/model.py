"""
Solar irradiance (GHI) forecasting for 5 Indian cities from hourly ERA5 data (2025).

Student-scale version of a research setup that uses ERA5/ERA5-Land, surface
stations, Meteosat-9 IODC, IMERG and ECMWF IFS. Here:
  * the 5 city ERA5 point series play the role of the "surface station" network,
  * ERA5 cloud cover and precipitation stand in for satellite (Meteosat) and IMERG,
  * climatology and (smart) persistence are the baselines to beat,
  * an "oracle weather" model that sees the true ERA5 weather at the target hour is
    a stand-in for having a good NWP forecast like ECMWF IFS (an upper bound).

Used by train.py (offline training and evaluation) and app.py (the web API).
"""
from __future__ import annotations

import os
import numpy as np
import pandas as pd
import lightgbm as lgb

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA_DIR = os.path.join(ROOT, "data", "csv")
RES_DIR = os.path.join(ROOT, "artifacts")

CITIES = {
    # name: (lat, lon)
    "Delhi": (28.61, 77.21),
    "Jaipur": (26.92, 75.79),
    "Kolkata": (22.57, 88.36),
    "Chennai": (13.08, 80.27),
    "Bangalore": (12.97, 77.59),
}
HORIZONS = [1, 6, 12, 24, 48]          # hours ahead
CS_MIN = 50.0                          # only score hours with clear-sky GHI >= 50 W/m2
GAP_DAYS = 3                           # buffer between train and test blocks
SEASONS = {12: "Winter", 1: "Winter", 2: "Winter",
           3: "Pre-monsoon", 4: "Pre-monsoon", 5: "Pre-monsoon",
           6: "Monsoon", 7: "Monsoon", 8: "Monsoon", 9: "Monsoon",
           10: "Post-monsoon", 11: "Post-monsoon"}


# ---------------------------------------------------------------- solar geometry
def solar_cos_zenith(times_utc: pd.DatetimeIndex, lat: float, lon: float) -> np.ndarray:
    """Cosine of solar zenith angle (Spencer 1971 approximations)."""
    doy = times_utc.dayofyear.values
    hour = times_utc.hour.values + times_utc.minute.values / 60.0
    g = 2 * np.pi / 365.0 * (doy - 1 + (hour - 12) / 24.0)
    decl = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g)
            - 0.006758 * np.cos(2 * g) + 0.000907 * np.sin(2 * g)
            - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))
    eot = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g)
                    - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g))  # minutes
    solar_time = hour * 60 + eot + 4 * lon                                   # minutes
    ha = np.deg2rad(solar_time / 4.0 - 180.0)
    phi = np.deg2rad(lat)
    return np.sin(phi) * np.sin(decl) + np.cos(phi) * np.cos(decl) * np.cos(ha)


def clear_sky_ghi(cosz: np.ndarray) -> np.ndarray:
    """Haurwitz clear-sky GHI model (W/m2). Simple, needs only solar geometry."""
    cz = np.clip(cosz, 0, None)
    with np.errstate(divide="ignore", over="ignore"):
        cs = 1098.0 * cz * np.exp(-0.057 / np.where(cz > 0, cz, np.nan))
    return np.nan_to_num(cs, nan=0.0)


# ---------------------------------------------------------------- loading
def load_city(name: str) -> pd.DataFrame:
    df = pd.read_csv(os.path.join(DATA_DIR, f"{name}_2025.csv"), parse_dates=["datetime"])
    return prepare_city(df.set_index("datetime"), name)


def prepare_city(df: pd.DataFrame, name: str) -> pd.DataFrame:
    """Raw hourly weather (CSV column names, UTC index) -> model-ready frame."""
    lat, lon = CITIES[name]
    df = df.sort_index()
    df = df.asfreq("h")                               # make gaps explicit (there are none)
    df = df.interpolate(limit=3)                      # fill small gaps if any appear
    out = pd.DataFrame(index=df.index)
    out["ghi"] = df["solar_radiation_Wm2"].clip(lower=0)
    # ERA5 radiation at time t is the accumulation over (t-1h, t]; use mid-interval geometry
    mid = df.index - pd.Timedelta(minutes=30)
    out["cosz"] = solar_cos_zenith(mid, lat, lon)
    out["ghi_cs"] = clear_sky_ghi(out["cosz"].values)
    day = out["ghi_cs"] >= CS_MIN
    out["kc"] = np.where(day, (out["ghi"] / out["ghi_cs"].where(day)).clip(0, 1.5), np.nan)
    out["cloud"] = df["cloud_cover_fraction"]
    out["precip_mm"] = df["total_precip_m"].clip(lower=0) * 1000
    out["temp_c"] = df["temperature_C"]
    td = df["dewpoint_K"] - 273.15
    out["dewdep"] = out["temp_c"] - td
    # relative humidity (Magnus formula)
    a, b = 17.625, 243.04
    out["rh"] = 100 * np.exp(a * td / (b + td) - a * out["temp_c"] / (b + out["temp_c"]))
    out["wind_u"] = df["wind_u_ms"]
    out["wind_v"] = df["wind_v_ms"]
    out["wind"] = df["wind_speed_ms"]
    out["pres_hpa"] = df["surface_pressure_Pa"] / 100
    out["city"] = name
    out["lat"], out["lon"] = lat, lon
    return out


def load_all() -> dict[str, pd.DataFrame]:
    return {c: load_city(c) for c in CITIES}


# ---------------------------------------------------------------- features
NOW_FEATURES = [
    "kc_last", "kc_mean_day", "kc_trend", "ghi_now", "ghi_mean24",
    "cloud", "cloud_mean6", "cloud_mean24", "cloud_trend6",
    "precip_6h", "precip_24h", "temp_c", "dewdep", "rh",
    "wind", "wind_u", "wind_v", "pres_anom24", "pres_tend3", "pres_tend24",
]
TARGET_TIME_FEATURES = [  # known in advance from astronomy and the calendar
    "cs_tgt", "cosz_tgt", "hour_sin", "hour_cos", "doy_sin", "doy_cos",
    "kc_same_hour_prev", "kc_clim", "lat", "lon", "city_code",
]
ORACLE_FEATURES = ["cloud_tgt", "precip_tgt", "rh_tgt", "temp_tgt", "dewdep_tgt"]


def make_features(d: pd.DataFrame, h: int, require_target: bool = True) -> pd.DataFrame:
    """One row per issue time t; columns are info available at t plus target t+h."""
    f = pd.DataFrame(index=d.index)
    kc_ff = d["kc"].ffill()                                   # last daytime clear-sky index
    f["kc_last"] = kc_ff
    f["kc_mean_day"] = d["kc"].rolling(24, min_periods=1).mean()
    f["kc_trend"] = kc_ff - kc_ff.shift(3)
    f["ghi_now"] = d["ghi"]
    f["ghi_mean24"] = d["ghi"].rolling(24).mean()
    f["cloud"] = d["cloud"]
    f["cloud_mean6"] = d["cloud"].rolling(6).mean()
    f["cloud_mean24"] = d["cloud"].rolling(24).mean()
    f["cloud_trend6"] = d["cloud"] - d["cloud"].shift(6)
    f["precip_6h"] = d["precip_mm"].rolling(6).sum()
    f["precip_24h"] = d["precip_mm"].rolling(24).sum()
    for c in ["temp_c", "dewdep", "rh", "wind", "wind_u", "wind_v"]:
        f[c] = d[c]
    f["pres_anom24"] = d["pres_hpa"] - d["pres_hpa"].rolling(24).mean()
    f["pres_tend3"] = d["pres_hpa"] - d["pres_hpa"].shift(3)
    f["pres_tend24"] = d["pres_hpa"] - d["pres_hpa"].shift(24)

    # target-time quantities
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
    back = 24 * int(np.ceil(h / 24))          # most recent same hour already observed at t
    f["ghi_same_hour_prev"] = d["ghi"].shift(back - h)
    f["kc_same_hour_prev"] = d["kc"].shift(back - h)
    f["lat"], f["lon"] = d["lat"], d["lon"]
    f["city"] = d["city"]
    f["city_code"] = list(CITIES).index(d["city"].iloc[0])

    # "perfect NWP" inputs: true ERA5 weather at the target hour (IFS stand-in)
    f["cloud_tgt"] = d["cloud"].shift(-h)
    f["precip_tgt"] = d["precip_mm"].shift(-h)
    f["rh_tgt"] = d["rh"].shift(-h)
    f["temp_tgt"] = d["temp_c"].shift(-h)
    f["dewdep_tgt"] = d["dewdep"].shift(-h)

    # target
    f["ghi_tgt"] = d["ghi"].shift(-h)
    f["kc_tgt"] = (f["ghi_tgt"] / f["cs_tgt"]).clip(0, 1.5)
    f["horizon"] = h
    if not require_target:                    # inference: keep every row, caller selects
        return f
    f = f[(f["cs_tgt"] >= CS_MIN)]            # only daytime targets are scored
    return f.dropna(subset=["ghi_tgt", "ghi_mean24", "pres_tend24"])


def build_dataset(cities: dict[str, pd.DataFrame], h: int) -> pd.DataFrame:
    return pd.concat([make_features(d, h) for d in cities.values()]).reset_index(names="issue_time")


# ---------------------------------------------------------------- baselines
def climatology_kc(train: pd.DataFrame, df: pd.DataFrame, leave_one_out: bool = False) -> np.ndarray:
    """Climatological clear-sky index per city and IST hour, averaged over training data
    within +/- 45 days of the target day of year (circular). With leave_one_out the row's
    own target is removed, so the value can be used as a training feature without leakage."""
    tr = train.drop_duplicates(["city", "target_time"])     # one value per hour
    win = np.r_[0:46, 320:366]                               # circular +/-45 day offsets
    out = np.full(len(df), np.nan)
    doy = df["target_time"].dt.dayofyear.values - 1
    for (city, hr), g in tr.groupby(["city", "hour_ist"]):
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


def climatology_table(train: pd.DataFrame) -> dict:
    """Same climatology as climatology_kc, stored as {city: {ist_hour: [366 values by doy]}}
    so it can be looked up for any future date at inference time."""
    tr = train.drop_duplicates(["city", "target_time"])
    win = np.r_[0:46, 320:366]
    table = {}
    for (city, hr), g in tr.groupby(["city", "hour_ist"]):
        s = np.bincount(g["target_time"].dt.dayofyear - 1, g["kc_tgt"], minlength=366)
        n = np.bincount(g["target_time"].dt.dayofyear - 1, minlength=366)
        S = sum(np.roll(s, k) for k in win)
        N = sum(np.roll(n, k) for k in win).astype(float)
        vals = np.where(N > 0, S / np.maximum(N, 1), g["kc_tgt"].mean())
        table.setdefault(city, {})[int(hr)] = [round(float(v), 4) for v in vals]
    return table


def add_baselines(test: pd.DataFrame, train: pd.DataFrame) -> pd.DataFrame:
    test = test.copy()
    # Climatology: typical clear-sky index for this city, hour and season x clear-sky GHI
    test["pred_climatology"] = test["kc_clim"] * test["cs_tgt"]
    # Persistence: GHI at the same clock hour on the latest observed day
    test["pred_persistence"] = test["ghi_same_hour_prev"]
    # Smart persistence: latest observed clear-sky index x clear-sky GHI at the target hour
    test["pred_smart_persistence"] = test["kc_last"] * test["cs_tgt"]
    return test


# ---------------------------------------------------------------- model
LGB_PARAMS = dict(n_estimators=500, learning_rate=0.03, num_leaves=31, min_child_samples=40,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                  verbose=-1, random_state=0)


def fit_predict(train, test, features, objective="regression", alpha=None):
    params = dict(LGB_PARAMS, objective=objective)
    if alpha is not None:
        params["alpha"] = alpha
    m = lgb.LGBMRegressor(**params)
    # predict clear-sky index; weight by cs^2 so squared error matches GHI squared error
    m.fit(train[features], train["kc_tgt"], sample_weight=train["cs_tgt"] ** 2 / 1e5,
          categorical_feature=["city_code"])
    return m, np.clip(m.predict(test[features]), 0, 1.5) * test["cs_tgt"].values


def monthly_cv(ds: pd.DataFrame, with_quantiles: bool = True):
    """Leave-one-month-out CV with a gap. Returns out-of-fold predictions and importances."""
    feats = NOW_FEATURES + TARGET_TIME_FEATURES
    oracle_feats = feats + ORACLE_FEATURES
    outs, imps = [], []
    for m in range(1, 13):
        start = pd.Timestamp(2025, m, 1)
        end = start + pd.offsets.MonthBegin(1)
        is_test = (ds["issue_time"] >= start) & (ds["issue_time"] < end)
        lo, hi = start - pd.Timedelta(days=GAP_DAYS), end + pd.Timedelta(days=GAP_DAYS)
        touches = lambda s: (s >= lo) & (s < hi)
        is_train = ~touches(ds["issue_time"]) & ~touches(ds["target_time"])
        train, test = ds[is_train].copy(), ds[is_test].copy()
        train["kc_clim"] = climatology_kc(train, train, leave_one_out=True)
        test["kc_clim"] = climatology_kc(train, test)
        test = add_baselines(test, train)
        model, test["pred_lightgbm"] = fit_predict(train, test, feats)
        _, test["pred_oracle_weather"] = fit_predict(train, test, oracle_feats)
        if with_quantiles:
            _, test["q10"] = fit_predict(train, test, feats, "quantile", 0.1)
            _, test["q90"] = fit_predict(train, test, feats, "quantile", 0.9)
        imps.append(pd.Series(model.booster_.feature_importance("gain"), index=feats))
        outs.append(test)
    imp = pd.concat(imps, axis=1).mean(axis=1).sort_values(ascending=False)
    return pd.concat(outs), imp / imp.sum()


# ---------------------------------------------------------------- metrics
MODELS = ["climatology", "persistence", "smart_persistence", "lightgbm", "oracle_weather"]
BASELINES = ["climatology", "persistence", "smart_persistence"]


def metrics(df: pd.DataFrame) -> pd.DataFrame:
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
    for b in BASELINES:
        t[f"skill_vs_{b}"] = 1 - t["RMSE"] / t.loc[b, "RMSE"]
    return t


def city_metrics(df: pd.DataFrame) -> pd.DataFrame:
    return pd.concat([metrics(g).assign(city=c) for c, g in df.groupby("city")])
