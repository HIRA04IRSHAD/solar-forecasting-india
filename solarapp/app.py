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
from fastapi.responses import FileResponse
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
    forecaster()


# ------------------------------------------------------------------ API
@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/api/meta")
def meta():
    return _json("meta.json")


@app.get("/api/metrics")
def metrics(city: str | None = None):
    """Out-of-sample RMSE, MAE, nRMSE, R2 and skill scores, by horizon (all cities or one)."""
    _check(city, None)
    if city:
        t = pd.read_csv(os.path.join(ART, "metrics_by_city.csv"))
        t = t[t["city"] == city]
    else:
        t = pd.read_csv(os.path.join(ART, "metrics_by_horizon.csv"))
    return _records(t.round(4))


@app.get("/api/skill_by_city")
def skill_by_city(horizon: int = 24):
    _check(None, horizon)
    t = pd.read_csv(os.path.join(ART, "metrics_by_city.csv"))
    t = t[(t["horizon"] == horizon) & (t["model"] == "lightgbm")]
    return _records(t.round(4))


@app.get("/api/importance")
def importance(horizon: int = 24, top: int = 15):
    _check(None, horizon)
    imp = _json("importance.json")[str(horizon)]
    items = sorted(imp.items(), key=lambda kv: -kv[1])[:top]
    return [dict(feature=k, importance=v) for k, v in items]


@app.get("/api/history")
def history(city: str = "Delhi", horizon: int = 24,
            start: str = "2025-06-01", days: int = Query(7, ge=1, le=31)):
    """Out-of-sample hourly forecasts vs what ERA5 says actually happened."""
    _check(city, horizon)
    p = predictions()
    t0 = pd.Timestamp(start)
    t1 = t0 + pd.Timedelta(days=days)
    s = p[(p["city"] == city) & (p["horizon"] == horizon)
          & (p["target_time"] >= t0) & (p["target_time"] < t1)].sort_values("target_time")
    s = s.drop(columns=["city", "horizon"])
    s["target_time_ist"] = (s["target_time"] + pd.Timedelta(hours=5, minutes=30)) \
        .dt.strftime("%Y-%m-%d %H:%M")
    return _records(s)


@app.get("/api/daily")
def daily(city: str = "Delhi", horizon: int = 24):
    """Daily solar energy (kWh/m2/day) through 2025: actual vs each model (daytime hours)."""
    _check(city, horizon)
    p = predictions()
    s = p[(p["city"] == city) & (p["horizon"] == horizon)].copy()
    s["date"] = (s["target_time"] + pd.Timedelta(hours=5, minutes=30)).dt.date.astype(str)
    cols = ["ghi_tgt", "pred_lightgbm", "pred_climatology", "pred_smart_persistence",
            "pred_oracle_weather"]
    g = (s.groupby("date")[cols].sum() / 1000).round(3).reset_index()
    return _records(g)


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
