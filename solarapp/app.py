"""
Web API and dashboard for the solar forecasting project.

Local run:  uvicorn solarapp.app:app --reload     then open http://localhost:8000
"""
from __future__ import annotations

import json
import os
from functools import lru_cache

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

from . import model as M
from .live import LiveForecaster

FRONTEND = os.path.join(M.ROOT, "frontend")
ART = M.RES_DIR

app = FastAPI(title="Solar Forecasting API",
              description="Hourly GHI forecasts for 5 Indian cities (LightGBM vs baselines)")


def _json(name: str):
    with open(os.path.join(ART, name)) as f:
        return json.load(f)


@lru_cache
def predictions() -> pd.DataFrame:
    p = pd.read_csv(os.path.join(ART, "predictions.csv.gz"),
                    parse_dates=["issue_time", "target_time"])
    return p


@lru_cache
def forecaster() -> LiveForecaster:
    return LiveForecaster()


def _records(df: pd.DataFrame) -> list[dict]:
    return json.loads(df.to_json(orient="records", date_format="iso"))


def _check(city: str | None, horizon: int | None):
    if city is not None and city not in M.CITIES:
        raise HTTPException(404, f"unknown city {city}; use one of {list(M.CITIES)}")
    if horizon is not None and horizon not in M.HORIZONS:
        raise HTTPException(404, f"unknown horizon {horizon}; use one of {M.HORIZONS}")


@app.on_event("startup")
def warm_up():
    """Load models and predictions once at start, so the first visitor doesn't wait."""
    predictions()
    forecaster().load_all()


# ------------------------------------------------------------------ API
@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/api/meta")
def meta():
    return _json("meta.json")


ML = ["lightgbm", "xgboost", "hist_gb", "random_forest", "ridge", "mlp", "lstm"]
SCORED = M.BASELINES + ML + ["oracle_weather"]


def _check_model(model: str):
    if model not in ML:
        raise HTTPException(404, f"unknown model {model}; use one of {ML}")


def _metrics_table(city: str | None) -> pd.DataFrame:
    if city:
        t = pd.read_csv(os.path.join(ART, "metrics_by_city.csv"))
        return t[t["city"] == city]
    return pd.read_csv(os.path.join(ART, "metrics_by_horizon.csv"))


def _rmse_rows(df: pd.DataFrame, by: str, cols: list[str]) -> pd.DataFrame:
    def f(g):
        y = g["ghi_tgt"].values
        out = {c: float(np.sqrt(np.mean((g[f"pred_{c}"].values - y) ** 2))) for c in cols}
        out["n"] = len(g)
        return pd.Series(out)
    return df.groupby(by).apply(f, include_groups=False).round(2).reset_index()


@app.get("/api/metrics")
def metrics(city: str | None = None):
    """Out-of-sample RMSE, MAE, nRMSE, R2 and skill scores for every model and horizon
    (all cities pooled, or one city)."""
    _check(city, None)
    return _records(_metrics_table(city).round(4))


@app.get("/api/skill_by_city")
def skill_by_city(horizon: int = 24, model: str = "lightgbm"):
    _check(None, horizon)
    _check_model(model)
    t = pd.read_csv(os.path.join(ART, "metrics_by_city.csv"))
    t = t[(t["horizon"] == horizon) & (t["model"] == model)]
    return _records(t.round(4))


@app.get("/api/importance")
def importance(horizon: int = 24, model: str = "lightgbm", top: int = 15):
    """Permutation importance: how much the GHI error grows when one input is shuffled."""
    _check(None, horizon)
    _check_model(model)
    imp = _json("importance.json").get(model, {}).get(str(horizon), {})
    items = sorted(imp.items(), key=lambda kv: -kv[1])[:top]
    return [dict(feature=k, importance=v) for k, v in items]


@app.get("/api/error_breakdown")
def error_breakdown(model: str = "lightgbm", horizon: int = 24, city: str | None = None,
                    by: str = Query("month", pattern="^(month|hour)$")):
    """RMSE by calendar month or by hour of day (IST), for the model and the baselines."""
    _check(city, horizon)
    _check_model(model)
    p = predictions()
    s = p[p["horizon"] == horizon]
    if city:
        s = s[s["city"] == city]
    ist = s["target_time"] + pd.Timedelta(hours=5, minutes=30)
    s = s.assign(month=ist.dt.month, hour=ist.dt.hour)
    return _records(_rmse_rows(s, by, [model] + M.BASELINES))


def _band(s: pd.DataFrame, model: str, horizon: int) -> tuple[pd.Series, pd.Series]:
    if model == "lightgbm":
        return s["q10"], s["q90"]
    r10, r90 = _json("meta.json")["residual_quantiles"][model][str(horizon)]
    kc = s[f"pred_{model}"] / s["cs_tgt"]
    return ((kc + r10).clip(0, 1.5) * s["cs_tgt"]).round(1),            ((kc + r90).clip(0, 1.5) * s["cs_tgt"]).round(1)


@app.get("/api/history")
def history(city: str = "Delhi", horizon: int = 24, model: str = "lightgbm",
            start: str = "2025-06-01", days: int = Query(7, ge=1, le=31)):
    """Out-of-sample hourly forecasts vs what ERA5 says actually happened."""
    _check(city, horizon)
    _check_model(model)
    p = predictions()
    t0 = pd.Timestamp(start)
    t1 = t0 + pd.Timedelta(days=days)
    s = p[(p["city"] == city) & (p["horizon"] == horizon)
          & (p["target_time"] >= t0) & (p["target_time"] < t1)].sort_values("target_time")
    out = s[["issue_time", "target_time", "ghi_tgt", "cs_tgt"]].copy()
    out["pred"] = s[f"pred_{model}"]
    out["q10"], out["q90"] = _band(s, model, horizon)
    for c in M.BASELINES + ["oracle_weather"]:
        out[f"pred_{c}"] = s[f"pred_{c}"]
    out["target_time_ist"] = (s["target_time"] + pd.Timedelta(hours=5, minutes=30))         .dt.strftime("%Y-%m-%d %H:%M")
    return _records(out)


@app.get("/api/daily")
def daily(city: str = "Delhi", horizon: int = 24, model: str = "lightgbm"):
    """Daily solar energy (kWh/m2/day) through 2025: actual vs the model and climatology."""
    _check(city, horizon)
    _check_model(model)
    p = predictions()
    s = p[(p["city"] == city) & (p["horizon"] == horizon)].copy()
    s["date"] = (s["target_time"] + pd.Timedelta(hours=5, minutes=30)).dt.date.astype(str)
    g = s.groupby("date")[["ghi_tgt", f"pred_{model}", "pred_climatology"]].sum() / 1000
    g = g.rename(columns={f"pred_{model}": "pred"}).round(3).reset_index()
    return _records(g)


@app.get("/api/scatter")
def scatter(model: str = "lightgbm", horizon: int = 24, city: str | None = None,
            n: int = Query(1500, ge=100, le=5000)):
    """A fixed random sample of (actual, predicted) pairs for a predicted-vs-actual plot."""
    _check(city, horizon)
    _check_model(model)
    p = predictions()
    s = p[p["horizon"] == horizon]
    if city:
        s = s[s["city"] == city]
    s = s.sample(min(n, len(s)), random_state=0)
    return [dict(x=float(a), y=float(b)) for a, b in zip(s["ghi_tgt"], s[f"pred_{model}"])]


# ------------------------------------------------------------------ downloads
def _csv(df: pd.DataFrame, filename: str) -> Response:
    return Response(df.to_csv(index=False), media_type="text/csv",
                    headers={"Content-Disposition": f'attachment; filename="{filename}"'})


@app.get("/api/download/metrics.csv")
def download_metrics(model: str = "lightgbm", city: str | None = None):
    """Metrics of the chosen model next to the baselines, every horizon."""
    _check(city, None)
    _check_model(model)
    t = _metrics_table(city)
    t = t[t["model"].isin(M.BASELINES + [model, "oracle_weather"])].round(4)
    return _csv(t, f"metrics_{model}_{city or 'all_cities'}.csv")


@app.get("/api/download/comparison.csv")
def download_comparison(city: str | None = None):
    """RMSE and skill of every model at every horizon."""
    _check(city, None)
    return _csv(_metrics_table(city).round(4), f"model_comparison_{city or 'all_cities'}.csv")


@app.get("/api/download/predictions.csv")
def download_predictions(model: str = "lightgbm", city: str = "Delhi", horizon: int = 24):
    """Every out-of-sample hourly forecast of 2025 for one city and horizon."""
    _check(city, horizon)
    _check_model(model)
    p = predictions()
    s = p[(p["city"] == city) & (p["horizon"] == horizon)].sort_values("target_time")
    out = s[["issue_time", "target_time", "ghi_tgt", "cs_tgt", f"pred_{model}"]
            + [f"pred_{c}" for c in M.BASELINES]].copy()
    out["q10"], out["q90"] = _band(s, model, horizon)
    out = out.rename(columns={"ghi_tgt": "actual_ghi", "cs_tgt": "clear_sky_ghi"})
    return _csv(out, f"predictions_{model}_{city}_{horizon}h.csv")


@app.get("/api/live")
def live(city: str = "Delhi"):
    """48 hour forecast from now, using live weather from Open-Meteo as model input."""
    _check(city, None)
    try:
        return forecaster().forecast(city)
    except Exception as e:  # network trouble upstream
        raise HTTPException(502, f"live weather source unavailable: {e}")


class LiveInput(BaseModel):
    city: str
    hourly: dict
    ifs_hourly: dict | None = None


@app.post("/api/live")
def live_from_browser(body: LiveInput):
    """Same as GET /api/live, but the browser sends the Open-Meteo data it fetched itself.
    Free weather APIs rate-limit shared cloud servers, so the dashboard uses this route."""
    _check(body.city, None)
    if len(body.hourly.get("time", [])) > 24 * 10:
        raise HTTPException(413, "too much data")
    try:
        return forecaster().forecast(body.city, body.hourly, body.ifs_hourly)
    except (KeyError, ValueError, TypeError) as e:
        raise HTTPException(422, f"could not read weather data: {e}")


# ------------------------------------------------------------------ frontend
app.mount("/static", StaticFiles(directory=FRONTEND), name="static")


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(os.path.join(FRONTEND, "index.html"))
