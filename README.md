# Solar Forecasting for Indian Cities (web app)

Live at https://solar-forecast-738e.onrender.com

A working web app that forecasts hourly solar irradiance (GHI, W/m2) 1 to 48 hours ahead for Delhi, Jaipur, Kolkata, Chennai and Bangalore. Seven machine learning models trained on hourly ERA5 data for 2025 (LightGBM, XGBoost, HistGradientBoosting, Random Forest, linear regression, a neural network and an LSTM) are compared with climatology, persistence, smart persistence and numerical weather prediction (ECMWF IFS). A model selector in the app switches every chart, table and live forecast to the chosen model.

The dashboard has four tabs:

| Tab | What it shows |
|---|---|
| Live forecast | The next 48 hours from now. Live weather from Open-Meteo goes into the selected model, shown with a 10 to 90% band next to the ECMWF IFS forecast and climatology, plus every model side by side, and a score of how the models did over the last 24 hours |
| Model evaluation | All models compared, selected model vs baselines by horizon, skill by horizon and by city, error by month and by hour of day, permutation importance, predicted vs actual, full metrics tables. Download buttons: report (HTML, or PDF through the print dialog), metrics CSV, all-models CSV, predictions CSV |
| Explore 2025 | Any week of 2025: hourly forecasts against actual GHI, and daily solar energy through the year |
| About | Method, baselines, data and limitations |

## Project layout

| Path | What it is |
|---|---|
| `solarapp/model.py` | Data loading, clear-sky model, features, baselines, metrics |
| `solarapp/zoo.py` | The machine learning models (LightGBM, XGBoost, HistGradientBoosting, Random Forest, Ridge, MLP) |
| `solarapp/lstm.py` | LSTM in PyTorch (evaluation only: PyTorch is too large for the free server) |
| `solarapp/train.py` | Leave-one-month-out evaluation of every model, then trains the final models on all of 2025 |
| `solarapp/live.py` | Fetches live weather from Open-Meteo and runs the saved models |
| `solarapp/external_fetch.py` | Downloads archived ECMWF IFS, GFS and ICON forecasts for 2025 (Open-Meteo, free) into `data/external/` |
| `solarapp/external.py` | Outside comparison: pvlib with the same inputs, raw IFS/GFS/ICON, and the hybrid model, written to `artifacts/external_*` |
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

The trained models are already in `artifacts/`. To retrain every model from the CSV files (about 30 minutes, needs PyTorch for the LSTM):

```
pip install -r requirements-train.txt
python -m solarapp.train
```

## API

Model names: `lightgbm`, `xgboost`, `hist_gb`, `random_forest`, `ridge`, `mlp`, `lstm`.

| Endpoint | Returns |
|---|---|
| `GET /api/live?city=Delhi` (or `POST` with Open-Meteo data) | 48 hour forecast from now for every live model, with bands, baselines and IFS, plus `recent_accuracy` (RMSE, MAE and bias of forecasts re-issued 6 to 24 h ago) |
| `GET /api/metrics?city=Delhi` | RMSE, MAE, nRMSE, R2, skill scores for every model and horizon (leave out `city` for all cities) |
| `GET /api/skill_by_city?horizon=24&model=xgboost` | Metrics per city |
| `GET /api/importance?horizon=24&model=random_forest` | Permutation importance |
| `GET /api/error_breakdown?model=mlp&horizon=24&by=month` | RMSE by month or by hour of day, model and baselines |
| `GET /api/scatter?model=ridge&horizon=24` | Sample of actual vs predicted pairs |
| `GET /api/history?city=Delhi&horizon=24&model=lstm&start=2025-06-01&days=7` | Hourly out-of-sample forecasts, band and actual GHI |
| `GET /api/daily?city=Delhi&horizon=24&model=lightgbm` | Daily solar energy, actual vs model |
| `GET /api/download/metrics.csv?model=xgboost` | Metrics CSV of a model and the baselines |
| `GET /api/download/comparison.csv` | Metrics CSV of every model |
| `GET /api/download/predictions.csv?model=xgboost&city=Delhi&horizon=24` | All 2025 hourly forecasts for one city and horizon |
| `GET /api/meta` | Models, cities, horizons, training info |

## Deploy (Render, free)

1. Push this folder to a GitHub repository.
2. On render.com, sign in with GitHub, choose New, then Blueprint, and pick the repository. Render reads `render.yaml`.
3. The app is served at `https://<service-name>.onrender.com`. On the free plan it sleeps after 15 minutes without visits, so the first visit after that takes about a minute.

## Method in short

The model predicts the clear-sky index (GHI divided by clear-sky GHI) from information available when the forecast is made: recent clear-sky index, cloud cover, rain, humidity, wind, pressure tendency, target hour and season, climatology and city. One model per horizon (1, 6, 12, 24, 48 h). The 10 to 90% band comes from quantile models for LightGBM and from each model's own out-of-sample errors for the others. Evaluation uses leave-one-month-out testing with a 3 day gap, scored on daytime hours, identical for every model. Feature importance is permutation importance (extra error when one input is shuffled), so it is comparable across model types. In the live tab, each lead time uses the model trained for the next horizon up. See `model/README.md` for the full write-up and results.

## Outside comparison (vs IFS tab)

Run `python -m solarapp.external_fetch` once (needs internet), then `python -m solarapp.external` (needs `pvlib`, about 10 minutes).

- **Same inputs:** pvlib's cloud-cover method (clear-sky GHI x (0.35 + 0.65 x (1 - cloud cover))) and our LightGBM get exactly the same columns: cloud cover at the target hour, sun position, time and city. Done twice: with the true ERA5 cloud cover and with the IFS cloud forecast.
- **Raw weather models:** GHI forecast of ECMWF IFS 0.25, NOAA GFS and DWD ICON, archived runs from 2025.
- **Hybrid:** our usual inputs plus the weather-model GHI and cloud forecasts.
- **No look-ahead:** for each horizon only a run that was already published is used: the run from 1 day earlier for 1 to 12 h, 2 days for 24 h, 3 days for 48 h.
- Same leave-one-month-out split, daytime hours and ERA5 truth as the main evaluation.
