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
import lightgbm as lgb
import numpy as np
import pandas as pd

from . import model as M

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
        self.boosters = {
            (h, kind): lgb.Booster(model_file=os.path.join(MODEL_DIR, f"h{h}_{kind}.txt"))
            for h in M.HORIZONS for kind in ("point", "q10", "q90")
        }
        with open(os.path.join(M.RES_DIR, "climatology.json")) as f:
            self.clim = json.load(f)
        self._cache: dict[str, tuple[float, dict]] = {}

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

        rows = []
        for lead in LEADS:
            f = M.make_features(d, lead, require_target=False).loc[[issue]].copy()
            tgt = f["target_time"].iloc[0]
            ist = tgt + pd.Timedelta(hours=5, minutes=30)
            table = self.clim.get(city, {}).get(str(ist.hour))
            f["kc_clim"] = table[tgt.dayofyear - 1] if table else np.nan
            cs = float(f["cs_tgt"].iloc[0])
            hm = model_horizon(lead)
            if cs >= M.CS_MIN:
                kc = {k: float(np.clip(self.boosters[(hm, k)].predict(f[FEATS])[0], 0, 1.5))
                      for k in ("point", "q10", "q90")}
            else:  # night and twilight: model is not trained here, use climatology
                v = float(f["kc_clim"].iloc[0]) if table else 0.7
                kc = dict(point=v, q10=v, q90=v)
            kc_last = float(f["kc_last"].iloc[0]) if pd.notna(f["kc_last"].iloc[0]) else np.nan
            clim = f["kc_clim"].iloc[0]
            pers = f["ghi_same_hour_prev"].iloc[0]
            rows.append(dict(
                lead=lead, model_horizon=hm,
                time_utc=tgt.isoformat(), time_ist=ist.strftime("%Y-%m-%d %H:%M"),
                clear_sky=round(cs, 1),
                lightgbm=round(kc["point"] * cs, 1),
                q10=round(min(kc["q10"], kc["q90"]) * cs, 1),
                q90=round(max(kc["q10"], kc["q90"]) * cs, 1),
                climatology=round(float(clim) * cs, 1) if pd.notna(clim) else None,
                persistence=round(float(pers), 1) if pd.notna(pers) else None,
                smart_persistence=round(kc_last * cs, 1) if np.isfinite(kc_last) else None,
                ifs=round(float(ifs.get(tgt, np.nan)), 1)
                if ifs is not None and pd.notna(ifs.get(tgt, np.nan)) else None,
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
            next24_kwh=round(sum(r["lightgbm"] for r in rows[:24]) / 1000, 2),
            source="Open-Meteo (inputs) and ECMWF IFS 0.25 via Open-Meteo (NWP comparison)",
        )
        self._cache[city] = (time.time(), result)
        return result
