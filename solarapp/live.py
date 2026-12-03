"""
Live forecasts: pull the last few days of hourly weather for a city from Open-Meteo
(free, no API key), turn it into the same inputs the model was trained on, and run
the saved LightGBM models for every lead time from 1 to 48 hours.

Open-Meteo also returns the ECMWF IFS forecast of solar radiation, which we show
as the numerical weather prediction (NWP) comparison, like the IFS baseline in the
research setup.
"""
from __future__ import annotations

import json
import os
import time

import httpx
import joblib
import lightgbm as lgb
import xgboost as xgb
import numpy as np
import pandas as pd

from . import model as M
from . import zoo as Z

MODEL_DIR = os.path.join(M.RES_DIR, "models")
OPEN_METEO = "https://api.open-meteo.com/v1/forecast"
HOURLY = ("shortwave_radiation,cloud_cover,precipitation,temperature_2m,dew_point_2m,"
          "wind_speed_10m,wind_direction_10m,surface_pressure")
CACHE_SECONDS = 15 * 60
LEADS = list(range(1, 49))
FEATS = M.NOW_FEATURES + M.TARGET_TIME_FEATURES


def request_params(lat: float, lon: float, ifs: bool = False) -> dict:
    p = dict(latitude=lat, longitude=lon, timezone="GMT", wind_speed_unit="ms")
    if ifs:
        return dict(p, hourly="shortwave_radiation", forecast_days=3, models="ecmwf_ifs025")
    return dict(p, hourly=HOURLY, past_days=4, forecast_days=3)


def model_horizon(lead: int) -> int:
    """Each lead time uses the model trained for the nearest horizon at or above it."""
    return next(h for h in M.HORIZONS if h >= lead)


class LiveForecaster:
    def __init__(self) -> None:
        self._models: dict[tuple[str, int], object] = {}
        with open(os.path.join(M.RES_DIR, "climatology.json")) as f:
            self.clim = json.load(f)
        with open(os.path.join(M.RES_DIR, "meta.json")) as f:
            self.resid_q = json.load(f)["residual_quantiles"]
        self._cache: dict[str, tuple[float, dict]] = {}

    def model(self, name: str, h: int):
        """Load a saved model the first time it is needed, then keep it in memory."""
        key = (name, h)
        if key not in self._models:
            path = lambda f: os.path.join(MODEL_DIR, f)
            if name in ("lightgbm", "q10", "q90"):
                kind = "point" if name == "lightgbm" else name
                self._models[key] = lgb.Booster(model_file=path(f"h{h}_{kind}.txt"))
            elif name == "xgboost":
                m = xgb.XGBRegressor(n_jobs=1)
                m.load_model(path(f"h{h}_xgboost.json"))
                self._models[key] = m
            else:
                m = joblib.load(path(f"h{h}_{name}.joblib"))
                if hasattr(m, "n_jobs"):
                    m.n_jobs = 1          # a 48-row prediction is faster without threads
                self._models[key] = m
        return self._models[key]

    def load_all(self) -> None:
        for h in M.HORIZONS:
            for name in Z.SERVABLE + ["q10", "q90"]:
                self.model(name, h)

    def predict_kc(self, name: str, h: int, X: pd.DataFrame) -> np.ndarray:
        return np.clip(self.model(name, h).predict(X), 0, 1.5)

    # ------------------------------------------------------------ data
    def fetch(self, city: str) -> tuple[dict, dict | None]:
        """Server-side fetch of the raw Open-Meteo JSON (fallback when the browser can't)."""
        lat, lon = M.CITIES[city]
        with httpx.Client(timeout=20) as c:
            r = c.get(OPEN_METEO, params=request_params(lat, lon))
            r.raise_for_status()
            ifs = None
            try:
                r2 = c.get(OPEN_METEO, params=request_params(lat, lon, ifs=True))
                r2.raise_for_status()
                ifs = r2.json()["hourly"]
            except Exception:
                pass
        return r.json()["hourly"], ifs

    @staticmethod
    def to_frame(h: dict, ifs_h: dict | None) -> tuple[pd.DataFrame, pd.Series | None]:
        """Open-Meteo hourly JSON -> DataFrame with the same columns as the ERA5 CSVs."""
        t = pd.to_datetime(h["time"])
        col = lambda k: np.array([np.nan if v is None else v for v in h[k]], dtype=float)
        ws = col("wind_speed_10m")
        wd = np.deg2rad(col("wind_direction_10m"))
        raw = pd.DataFrame({
            "solar_radiation_Wm2": col("shortwave_radiation"),
            "cloud_cover_fraction": col("cloud_cover") / 100,
            "total_precip_m": col("precipitation") / 1000,
            "temperature_C": col("temperature_2m"),
            "dewpoint_K": col("dew_point_2m") + 273.15,
            "wind_speed_ms": ws,
            "wind_u_ms": -ws * np.sin(wd),
            "wind_v_ms": -ws * np.cos(wd),
            "surface_pressure_Pa": col("surface_pressure") * 100,
        }, index=t)
        ifs = None
        if ifs_h and ifs_h.get("time"):
            ifs = pd.Series([np.nan if v is None else v for v in ifs_h["shortwave_radiation"]],
                            index=pd.to_datetime(ifs_h["time"]), dtype=float)
        return raw, ifs

    # ------------------------------------------------------------ forecast
    def forecast(self, city: str, hourly: dict | None = None, ifs_hourly: dict | None = None) -> dict:
        """Forecast from raw Open-Meteo JSON sent by the browser, or fetched here if not given."""
        if hourly is None:
            hit = self._cache.get(city)
            if hit and time.time() - hit[0] < CACHE_SECONDS:
                return hit[1]
            hourly, ifs_hourly = self.fetch(city)
        raw, ifs = self.to_frame(hourly, ifs_hourly)
        now = pd.Timestamp.now("UTC").tz_localize(None).floor("h")
        issue = min(now, raw.index.max() - pd.Timedelta(hours=49))
        # everything after the issue time is unknown to our model: blank it out
        raw.loc[raw.index > issue] = np.nan
        d = M.prepare_city(raw, city)
        d.loc[d.index > issue, ["ghi", "kc", "cloud", "precip_mm", "temp_c", "dewdep", "rh",
                                "wind_u", "wind_v", "wind", "pres_hpa"]] = np.nan

        # one feature row per lead time (1 to 48 h), all made at the issue time
        # inputs known now are the same for every lead time: compute them once, then add
        # the target-time quantities (sun position, calendar, same hour yesterday) per lead
        base = M.make_features(d, 1, require_target=False).loc[issue]
        frames = []
        for lead in LEADS:
            tgt = issue + pd.Timedelta(hours=lead)
            ist = tgt + pd.Timedelta(hours=5, minutes=30)
            back = 24 * int(np.ceil(lead / 24))
            prev = issue + pd.Timedelta(hours=lead - back)
            hr = ist.hour + ist.minute / 60
            table = self.clim.get(city, {}).get(str(ist.hour))
            row = base.copy()
            row["target_time"] = tgt
            row["cs_tgt"], row["cosz_tgt"] = d.at[tgt, "ghi_cs"], d.at[tgt, "cosz"]
            row["hour_sin"], row["hour_cos"] = np.sin(2 * np.pi * hr / 24), np.cos(2 * np.pi * hr / 24)
            row["doy_sin"] = np.sin(2 * np.pi * tgt.dayofyear / 365.25)
            row["doy_cos"] = np.cos(2 * np.pi * tgt.dayofyear / 365.25)
            row["kc_same_hour_prev"] = d.at[prev, "kc"]
            row["ghi_same_hour_prev"] = d.at[prev, "ghi"]
            row["kc_clim"] = table[tgt.dayofyear - 1] if table else np.nan
            row["lead"], row["model_horizon"] = lead, model_horizon(lead)
            frames.append(row)
        F = pd.DataFrame(frames).reset_index(drop=True)
        for c in FEATS + ["cs_tgt", "kc_clim", "kc_last", "ghi_same_hour_prev"]:
            F[c] = pd.to_numeric(F[c])
        F["lead"] = F["lead"].astype(int)
        F["model_horizon"] = F["model_horizon"].astype(int)
        cs = F["cs_tgt"].values
        day = cs >= M.CS_MIN
        night_kc = F["kc_clim"].fillna(0.7).values        # model not trained at night/twilight

        preds = {}
        for name in Z.SERVABLE:
            kc = night_kc.copy()
            lo, hi = night_kc.copy(), night_kc.copy()
            for hm, idx in F[day].groupby("model_horizon").groups.items():
                X = F.loc[idx, FEATS]
                kc[idx] = self.predict_kc(name, hm, X)
                if name == "lightgbm":
                    q = np.sort(np.vstack([self.predict_kc("q10", hm, X),
                                           self.predict_kc("q90", hm, X)]), axis=0)
                    lo[idx], hi[idx] = q[0], q[1]
                else:  # band from this model's out-of-sample errors at that horizon
                    r10, r90 = self.resid_q[name][str(hm)]
                    lo[idx] = np.clip(kc[idx] + r10, 0, 1.5)
                    hi[idx] = np.clip(kc[idx] + r90, 0, 1.5)
            preds[name] = (kc * cs, lo * cs, hi * cs)

        rnd = lambda v: round(float(v), 1) if v is not None and np.isfinite(v) else None
        rows = []
        for i, f in F.iterrows():
            tgt = f["target_time"]
            ist = tgt + pd.Timedelta(hours=5, minutes=30)
            ifs_v = ifs.get(tgt, np.nan) if ifs is not None else np.nan
            rows.append(dict(
                lead=int(f["lead"]), model_horizon=int(f["model_horizon"]),
                time_utc=tgt.isoformat(), time_ist=ist.strftime("%Y-%m-%d %H:%M"),
                clear_sky=rnd(cs[i]),
                models={n: dict(pred=rnd(p[0][i]), q10=rnd(p[1][i]), q90=rnd(p[2][i]))
                        for n, p in preds.items()},
                climatology=rnd(f["kc_clim"] * cs[i]) if pd.notna(f["kc_clim"]) else None,
                persistence=rnd(f["ghi_same_hour_prev"]),
                smart_persistence=rnd(f["kc_last"] * cs[i]) if pd.notna(f["kc_last"]) else None,
                ifs=rnd(ifs_v),
            ))
        past = d.loc[(d.index > issue - pd.Timedelta(hours=48)) & (d.index <= issue)]
        obs = [dict(time_utc=t.isoformat(),
                    time_ist=(t + pd.Timedelta(hours=5, minutes=30)).strftime("%Y-%m-%d %H:%M"),
                    ghi=round(float(g), 1), clear_sky=round(float(c), 1))
               for t, g, c in zip(past.index, past["ghi"], past["ghi_cs"])]
        last = d.loc[issue]
        result = dict(
            city=city, issue_time_utc=issue.isoformat(),
            issue_time_ist=(issue + pd.Timedelta(hours=5, minutes=30)).strftime("%Y-%m-%d %H:%M"),
            now=dict(cloud_pct=round(float(last["cloud"]) * 100, 0),
                     temp_c=round(float(last["temp_c"]), 1), rh=round(float(last["rh"]), 0),
                     wind=round(float(last["wind"]), 1), ghi=round(float(last["ghi"]), 1)),
            forecast=rows, observed=obs,
            next24_kwh={n: round(float(p[0][:24].sum()) / 1000, 2) for n, p in preds.items()},
            source="Open-Meteo (inputs) and ECMWF IFS 0.25 via Open-Meteo (NWP comparison)",
        )
        self._cache[city] = (time.time(), result)
        return result
