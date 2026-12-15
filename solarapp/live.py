"""
Live forecasts: Open-Meteo weather (free, no key) -> same inputs as training ->
saved models, lead times 1 to 48 h.

NWP: ECMWF IFS, NOAA GFS, DWD ICON forecasts via Open-Meteo (comparison line + hybrid inputs).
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


# =====================================================================
# 1. Config
# =====================================================================

MODEL_DIR = os.path.join(M.RES_DIR, "models")
OPEN_METEO = "https://api.open-meteo.com/v1/forecast"
HOURLY = ("shortwave_radiation,cloud_cover,precipitation,temperature_2m,dew_point_2m,"
          "wind_speed_10m,wind_direction_10m,surface_pressure")
CACHE_SECONDS = 15 * 60                        # server-side cache
LEADS = list(range(1, 49))                     # lead times (h)
FEATS = M.NOW_FEATURES + M.TARGET_TIME_FEATURES
NWP_MODELS = {"ecmwf_ifs025": "ifs", "gfs_global": "gfs", "icon_global": "icon"}   # Open-Meteo name -> key
SCORE_BACK = (24, 18, 12, 6)                   # live score: re-issue forecasts this many hours back
SCORE_WINDOW = 24                              # live score: hours of past data scored
MASK_COLS = ["ghi", "kc", "cloud", "precip_mm", "temp_c", "dewdep", "rh",
             "wind_u", "wind_v", "wind", "pres_hpa"]


# =====================================================================
# 2. Helpers
# =====================================================================

def request_params(lat: float, lon: float, ifs: bool = False) -> dict:
    """Open-Meteo query: past 4 days + 3 day forecast, or NWP radiation + cloud (3 models)."""
    p = dict(latitude=lat, longitude=lon, timezone="GMT", wind_speed_unit="ms")
    if ifs:
        return dict(p, hourly="shortwave_radiation,cloud_cover", past_days=1, forecast_days=3,
                    models=",".join(NWP_MODELS))
    return dict(p, hourly=HOURLY, past_days=4, forecast_days=3)


def model_horizon(lead: int) -> int:
    """Lead time -> trained horizon (next one up)."""
    return next(h for h in M.HORIZONS if h >= lead)


# =====================================================================
# 3. Live forecaster
# =====================================================================

class LiveForecaster:
    """Loads saved models, builds live inputs, runs every model."""

    # ------------------------------------------------------------ models
    def __init__(self) -> None:
        # Model cache, climatology table, error quantiles, result cache
        self._models: dict[tuple[str, int], object] = {}
        with open(os.path.join(M.RES_DIR, "climatology.json")) as f:
            self.clim = json.load(f)
        with open(os.path.join(M.RES_DIR, "meta.json")) as f:
            self.resid_q = json.load(f)["residual_quantiles"]
        # Hybrid: band quantiles (optional file)
        ext = os.path.join(M.RES_DIR, "external_meta.json")
        self.hyb_q = json.load(open(ext)).get("hybrid_resid_q", {}) if os.path.exists(ext) else {}
        self._cache: dict[str, tuple[float, dict]] = {}

    def model(self, name: str, h: int):
        """Lazy model load + keep in memory."""
        key = (name, h)
        if key not in self._models:
            path = lambda f: os.path.join(MODEL_DIR, f)
            # LightGBM point + quantile models
            if name in ("lightgbm", "q10", "q90"):
                kind = "point" if name == "lightgbm" else name
                self._models[key] = lgb.Booster(model_file=path(f"h{h}_{kind}.txt"))
            # Hybrid: LightGBM + NWP inputs
            elif name.startswith("hybrid_"):
                self._models[key] = lgb.Booster(model_file=path(f"h{h}_{name}.txt"))
            # XGBoost
            elif name == "xgboost":
                m = xgb.XGBRegressor(n_jobs=1)
                m.load_model(path(f"h{h}_xgboost.json"))
                self._models[key] = m
            # Others: joblib
            else:
                m = joblib.load(path(f"h{h}_{name}.joblib"))
                if hasattr(m, "n_jobs"):
                    m.n_jobs = 1          # single thread: faster for 48 rows
                self._models[key] = m
        return self._models[key]

    def load_all(self) -> None:
        """Preload every model."""
        for h in M.HORIZONS:
            for name in Z.SERVABLE + ["q10", "q90"]:
                self.model(name, h)
            for kind in ("ifs", "all"):
                if self.has_hybrid(kind):
                    self.model(f"hybrid_{kind}", h)

    def has_hybrid(self, kind: str) -> bool:
        """Hybrid model files present for every horizon."""
        return all(os.path.exists(os.path.join(MODEL_DIR, f"h{h}_hybrid_{kind}.txt"))
                   for h in M.HORIZONS) and bool(self.hyb_q)

    def predict_hybrid(self, kind: str, h: int, X: pd.DataFrame) -> np.ndarray:
        """Hybrid kc: columns in the booster's own feature order."""
        b = self.model(f"hybrid_{kind}", h)
        return np.clip(b.predict(X[b.feature_name()].astype(float)), 0, 1.5)

    def predict_kc(self, name: str, h: int, X: pd.DataFrame) -> np.ndarray:
        """Predict clear-sky index, clipped."""
        return np.clip(self.model(name, h).predict(X), 0, 1.5)

    # ------------------------------------------------------------ data
    def fetch(self, city: str) -> tuple[dict, dict | None]:
        """Server-side Open-Meteo fetch (fallback)."""
        lat, lon = M.CITIES[city]
        with httpx.Client(timeout=20) as c:
            r = c.get(OPEN_METEO, params=request_params(lat, lon))
            r.raise_for_status()
            ifs = None
            try:                                   # IFS optional
                r2 = c.get(OPEN_METEO, params=request_params(lat, lon, ifs=True))
                r2.raise_for_status()
                ifs = r2.json()["hourly"]
            except Exception:
                pass
        return r.json()["hourly"], ifs

    @staticmethod
    def to_frame(h: dict, ifs_h: dict | None) -> tuple[pd.DataFrame, pd.DataFrame | None]:
        """Open-Meteo JSON -> ERA5-style columns (unit conversion)."""
        t = pd.to_datetime(h["time"])
        col = lambda k: np.array([np.nan if v is None else v for v in h[k]], dtype=float)
        # Wind: speed + direction -> u, v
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
        # NWP: <key>_sw (W/m2), <key>_cc (fraction); single-model reply = IFS
        nwp = None
        if ifs_h and ifs_h.get("time"):
            vals = lambda k: [np.nan if v is None else v for v in ifs_h[k]]
            nwp = pd.DataFrame(index=pd.to_datetime(ifs_h["time"]))
            for om, key in NWP_MODELS.items():
                for var, short, scale in (("shortwave_radiation", "sw", 1), ("cloud_cover", "cc", 100)):
                    k = f"{var}_{om}" if f"{var}_{om}" in ifs_h else (var if key == "ifs" else None)
                    if k and k in ifs_h:
                        nwp[f"{key}_{short}"] = np.array(vals(k), dtype=float) / scale
        return raw, nwp

    # ------------------------------------------------------------ forecast
    def forecast(self, city: str, hourly: dict | None = None, ifs_hourly: dict | None = None,
                 now: pd.Timestamp | None = None) -> dict:
        """48 h forecast, all models, plus a score of recent forecasts. Input: browser JSON or server fetch."""
        # Step 1: weather data (cache or fetch)
        if hourly is None:
            hit = self._cache.get(city)
            if hit and time.time() - hit[0] < CACHE_SECONDS:
                return hit[1]
            hourly, ifs_hourly = self.fetch(city)

        # Step 2: issue time, then forecasts made with only the data up to it
        raw, nwp = self.to_frame(hourly, ifs_hourly)
        ifs = nwp["ifs_sw"] if nwp is not None and "ifs_sw" in nwp else None
        now = (now or pd.Timestamp.now("UTC").tz_localize(None)).floor("h")
        issue = min(now, raw.index.max() - pd.Timedelta(hours=49))
        d, F, cs, preds, hybrid_kind = self._run(raw, nwp, city, issue)
        try:                                   # the score is extra: never block the forecast
            accuracy = self.recent_accuracy(raw, city, issue)
        except Exception:
            accuracy = None
        return self._result(city, issue, d, F, cs, preds, hybrid_kind, ifs, accuracy)

    def _run(self, raw_full: pd.DataFrame, nwp: pd.DataFrame | None, city: str,
             issue: pd.Timestamp, with_hybrid: bool = True):
        """Every model's 48 h forecast issued at `issue`, using only data up to that hour."""
        raw = raw_full.copy()
        raw.loc[raw.index > issue] = np.nan
        d = M.prepare_city(raw, city)
        d.loc[d.index > issue, MASK_COLS] = np.nan

        # Step 3: features, one row per lead time
        # Now features: once. Target-time features: per lead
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
            # NWP features for the target hour (hybrid inputs)
            for key in NWP_MODELS.values():
                if nwp is None or f"{key}_sw" not in nwp:
                    continue
                sw3 = nwp[f"{key}_sw"].reindex([tgt - pd.Timedelta(hours=1), tgt, tgt + pd.Timedelta(hours=1)])
                sw = sw3.iloc[1]
                row[f"{key}_sw"] = sw
                row[f"{key}_cc"] = nwp[f"{key}_cc"].get(tgt, np.nan) if f"{key}_cc" in nwp else np.nan
                cs_t = row["cs_tgt"]
                row[f"{key}_kc"] = np.clip(sw / cs_t, 0, 1.5) if cs_t > 0 else np.nan
                row[f"{key}_sw_3h"] = np.nanmean(sw3.values) if sw3.notna().any() else np.nan
            frames.append(row)
        # Step 4: feature table, numeric types
        F = pd.DataFrame(frames).reset_index(drop=True)
        for c in FEATS + ["cs_tgt", "kc_clim", "kc_last", "ghi_same_hour_prev"]:
            F[c] = pd.to_numeric(F[c])
        F["lead"] = F["lead"].astype(int)
        F["model_horizon"] = F["model_horizon"].astype(int)
        cs = F["cs_tgt"].values
        day = cs >= M.CS_MIN
        night_kc = F["kc_clim"].fillna(0.7).values        # night/twilight: climatology

        # Step 5: predictions + 10 to 90% band, every model
        preds = {}
        for name in Z.SERVABLE:
            kc = night_kc.copy()
            lo, hi = night_kc.copy(), night_kc.copy()
            for hm, idx in F[day].groupby("model_horizon").groups.items():
                X = F.loc[idx, FEATS]
                kc[idx] = self.predict_kc(name, hm, X)
                if name == "lightgbm":                    # band: quantile models
                    q = np.sort(np.vstack([self.predict_kc("q10", hm, X),
                                           self.predict_kc("q90", hm, X)]), axis=0)
                    lo[idx], hi[idx] = q[0], q[1]
                else:                                     # band: out-of-sample errors
                    r10, r90 = self.resid_q[name][str(hm)]
                    lo[idx] = np.clip(kc[idx] + r10, 0, 1.5)
                    hi[idx] = np.clip(kc[idx] + r90, 0, 1.5)
            preds[name] = (kc * cs, lo * cs, hi * cs)

        # Step 5b: hybrid (our features + NWP), all 3 models if complete, else IFS only
        hybrid_kind = None
        for kind, keys in ((("all", list(NWP_MODELS.values())), ("ifs", ["ifs"])) if with_hybrid else ()):
            cols = [f"{k}_{v}" for k in keys for v in ("sw", "cc")]
            if self.has_hybrid(kind) and all(c in F for c in cols) and F.loc[day, cols].notna().all().all():
                hybrid_kind = kind
                break
        if hybrid_kind:
            kc, lo, hi = night_kc.copy(), night_kc.copy(), night_kc.copy()
            for hm, idx in F[day].groupby("model_horizon").groups.items():
                kc[idx] = self.predict_hybrid(hybrid_kind, hm, F.loc[idx])
                r10, r90 = self.hyb_q[str(hm)][hybrid_kind]
                lo[idx] = np.clip(kc[idx] + r10, 0, 1.5)
                hi[idx] = np.clip(kc[idx] + r90, 0, 1.5)
            preds["hybrid"] = (kc * cs, lo * cs, hi * cs)
        return d, F, cs, preds, hybrid_kind

    def recent_accuracy(self, raw_full: pd.DataFrame, city: str, issue: pd.Timestamp) -> dict | None:
        """Score forecasts re-issued 6 to 24 h ago against what Open-Meteo reports for those hours.

        Each forecast sees only the data up to its own issue time. The hybrid and raw IFS are
        left out: Open-Meteo's past hours of the weather models come from runs made after those
        issue times, so scoring them would peek at the answer.
        """
        actual = M.prepare_city(raw_full.copy(), city)
        start = issue - pd.Timedelta(hours=SCORE_WINDOW)
        errs: dict[str, list[np.ndarray]] = {}
        issued = []
        for back in SCORE_BACK:
            t0 = issue - pd.Timedelta(hours=back)
            if t0 - pd.Timedelta(hours=26) < raw_full.index.min():   # needs 24 h of history
                continue
            d, F, cs, preds, _ = self._run(raw_full, None, city, t0, with_hybrid=False)
            tgt = pd.DatetimeIndex(F["target_time"])
            obs = actual["ghi"].reindex(tgt).to_numpy(dtype=float)
            ok = (cs >= M.CS_MIN) & (tgt > start) & (tgt <= issue) & np.isfinite(obs)
            if not ok.any():
                continue
            issued.append(t0)
            base = {"climatology": F["kc_clim"].to_numpy(dtype=float) * cs,
                    "persistence": F["ghi_same_hour_prev"].to_numpy(dtype=float),
                    "smart_persistence": F["kc_last"].to_numpy(dtype=float) * cs}
            for name, p in {**{n: v[0] for n, v in preds.items()}, **base}.items():
                e = p[ok] - obs[ok]
                errs.setdefault(name, []).append(e[np.isfinite(e)])
        if not errs:
            return None
        allerr = {n: np.concatenate(v) for n, v in errs.items()}
        n_scored = len(allerr[Z.SERVABLE[0]])
        if n_scored == 0:
            return None
        r1 = lambda v: round(float(v), 1)
        ist = lambda t: (t + pd.Timedelta(hours=5, minutes=30)).strftime("%Y-%m-%d %H:%M")
        return dict(
            window_hours=SCORE_WINDOW, n_forecasts=n_scored,
            issued_ist=[ist(t) for t in issued], hours_back=[int((issue - t) / pd.Timedelta(hours=1)) for t in issued],
            rmse={n: r1(np.sqrt(np.mean(e ** 2))) for n, e in allerr.items() if len(e)},
            mae={n: r1(np.mean(np.abs(e))) for n, e in allerr.items() if len(e)},
            bias={n: r1(np.mean(e)) for n, e in allerr.items() if len(e)},
            baselines=["climatology", "persistence", "smart_persistence"],
            source="Actual = Open-Meteo hourly shortwave radiation for the past hours (model analysis, not a ground sensor)",
        )

    def _result(self, city, issue, d, F, cs, preds, hybrid_kind, ifs, accuracy) -> dict:
        """Step 6: JSON response (forecast, last 48 h observed, now, daily energy, recent score)."""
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
            hybrid_kind=hybrid_kind,
            recent_accuracy=accuracy,
            source="Open-Meteo (inputs); ECMWF IFS 0.25, NOAA GFS and DWD ICON via Open-Meteo (hybrid inputs)",
        )
        self._cache[city] = (time.time(), result)
        return result
