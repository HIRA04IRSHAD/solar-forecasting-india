# Solar Forecasting for Indian Cities (web app)

Live at https://solar-forecast-738e.onrender.com

A working web app that forecasts hourly solar irradiance (GHI, W/m2) 1 to 48 hours ahead for Delhi, Jaipur, Kolkata, Chennai and Bangalore. A LightGBM model trained on hourly ERA5 data for 2025 is compared with climatology, persistence, smart persistence and numerical weather prediction (ECMWF IFS).

The dashboard has four tabs:

| Tab | What it shows |
|---|---|
| Live forecast | The next 48 hours from now. Live weather from Open-Meteo goes into the trained models; the ECMWF IFS radiation forecast and climatology are shown for comparison, with a 10 to 90% band |
| Model evaluation | Out-of-sample RMSE by horizon for every model, LightGBM skill scores, feature importance and a full metrics table, for all cities or one |
| Explore 2025 | Any week of 2025: hourly forecasts against actual GHI, and daily solar energy through the year |
| About | Method, baselines, data and limitations |

## Project layout

| Path | What it is |
|---|---|
| `solarapp/model.py` | Model code: loading, clear-sky model, features, baselines, LightGBM, metrics |
| `solarapp/train.py` | Leave-one-month-out evaluation, then trains the final models on all of 2025 |
| `solarapp/live.py` | Fetches live weather from Open-Meteo and runs the saved models |
| `solarapp/app.py` | FastAPI backend: JSON API under `/api`, serves the dashboard at `/` |
| `frontend/` | Dashboard (HTML, CSS, JavaScript with Chart.js) |
| `artifacts/` | Trained models (`models/*.txt`), metrics, out-of-sample predictions, climatology |
| `data/csv/*_2025.csv` | Hourly ERA5 data for each city |
| `model/` | The original analysis notebook and script |
| `render.yaml` | Deployment settings for Render |

## Run it on your computer

```
python -m venv .venv
.venv\Scripts\activate            (Windows)   or   source .venv/bin/activate
pip install -r requirements.txt
uvicorn solarapp.app:app --reload
```

Open http://localhost:8000. API documentation is at http://localhost:8000/docs.

The trained models are already in `artifacts/`. To retrain from the CSV files (about 5 minutes):

```
python -m solarapp.train
```

## API

| Endpoint | Returns |
|---|---|
| `GET /api/live?city=Delhi` | 48 hour forecast from now with band, baselines and IFS |
| `GET /api/metrics?city=Delhi` | RMSE, MAE, nRMSE, R2, skill scores by model and horizon (leave out `city` for all cities) |
| `GET /api/skill_by_city?horizon=24` | LightGBM metrics per city |
| `GET /api/importance?horizon=24` | Feature importance |
| `GET /api/history?city=Delhi&horizon=24&start=2025-06-01&days=7` | Hourly out-of-sample forecasts and actual GHI |
| `GET /api/daily?city=Delhi&horizon=24` | Daily solar energy, actual vs models |
| `GET /api/meta` | Cities, horizons, training info |

## Deploy (Render, free)

1. Push this folder to a GitHub repository.
2. On render.com, sign in with GitHub, choose New, then Blueprint, and pick the repository. Render reads `render.yaml`.
3. The app is served at `https://<service-name>.onrender.com`. On the free plan it sleeps after 15 minutes without visits, so the first visit after that takes about a minute.

## Method in short

The model predicts the clear-sky index (GHI divided by clear-sky GHI) from information available when the forecast is made: recent clear-sky index, cloud cover, rain, humidity, wind, pressure tendency, target hour and season, climatology and city. One model per horizon (1, 6, 12, 24, 48 h) plus 10% and 90% quantile models. Evaluation uses leave-one-month-out testing with a 3 day gap, scored on daytime hours. In the live tab, each lead time uses the model trained for the next horizon up. See `model/README.md` for the full write-up and results.
