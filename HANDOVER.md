# Handover: Solar Forecasting for Indian Cities

## What it is

A web app that forecasts hourly solar irradiance (GHI, W/m2) 1, 6, 12, 24 and 48 hours ahead for Delhi, Jaipur, Kolkata, Chennai and Bangalore. Seven machine learning models are compared with climatology, persistence and smart persistence baselines, plus an "oracle weather" upper bound (stand-in for ECMWF IFS). A model selector in the app switches every chart, table and the live forecast to the chosen model.

| | |
|---|---|
| Live app | https://solar-forecast-738e.onrender.com |
| API docs | https://solar-forecast-738e.onrender.com/docs |
| Code | github.com/HIRA04IRSHAD/solar-forecasting-india (private) |
| Hosting | Render, free plan, account signed in with GitHub HIRA04IRSHAD |
| Project report | https://claude.ai/artifact/V9KX8V64ZbiaymhXtuKi6F |
| Local folder | `D:\Downloads D\project 4th year` |

## Data

| Source | Used for |
|---|---|
| `data/csv/<City>_2025.csv` (ERA5 reanalysis, hourly, 2025, from the Copernicus CDS) | Training and all evaluation. Columns: solar radiation, cloud cover, precipitation, temperature, dewpoint, wind, surface pressure |
| Open-Meteo forecast API (free, no key) | Live tab inputs: the last 4 days of hourly weather, fetched by the visitor's browser |
| ECMWF IFS 0.25 via Open-Meteo | Live tab NWP comparison line |

`data/raw_netcdf/` (1.6 GB) and the quarterly CSVs are not in the repo.

## Models

All models predict the clear-sky index (GHI divided by clear-sky GHI) from the same inputs available at forecast time, one model per horizon, trained on all 5 cities together, with the same sample weights.

| Key | Model | Live on the server |
|---|---|---|
| `lightgbm` | LightGBM (plus 10% and 90% quantile models for the band) | yes |
| `xgboost` | XGBoost | yes |
| `hist_gb` | scikit-learn HistGradientBoosting | yes |
| `random_forest` | Random Forest (150 trees, depth 14) | yes |
| `ridge` | Linear regression (Ridge) | yes |
| `mlp` | Neural network (MLP, 64 and 32 units) | yes |
| `lstm` | LSTM (PyTorch), reads the last 24 hours as a sequence | no: evaluation precomputed offline, PyTorch is too big for the free server |

Evaluation: leave-one-month-out (each month predicted by a model trained on the other 11, with a 3 day gap on each side), daytime hours only (clear-sky GHI at least 50 W/m2). Metrics: RMSE, MAE, nRMSE, R2, skill = 1 minus RMSE(model) / RMSE(baseline). Importance: permutation importance on one test month per season.

Results, all cities, daytime hours. Each cell: RMSE in W/m2 (skill vs the best baseline at that horizon). Best machine learning model per horizon in bold.

| Model | 1 h | 6 h | 12 h | 24 h | 48 h |
|---|---|---|---|---|---|
| LightGBM | **53.8 (+0.17)** | **86.2 (+0.25)** | 92.7 (+0.19) | 102.6 (+0.11) | 113.1 (+0.03) |
| XGBoost | 53.8 (+0.17) | 86.5 (+0.25) | **92.4 (+0.20)** | 101.6 (+0.12) | 113.1 (+0.03) |
| HistGradientBoosting | 54.0 (+0.17) | 87.6 (+0.24) | 93.7 (+0.19) | 104.6 (+0.09) | 116.0 (+0.00) |
| Random Forest | 54.3 (+0.16) | 86.5 (+0.25) | 92.5 (+0.20) | 98.7 (+0.14) | 109.6 (+0.06) |
| Linear (Ridge) | 56.5 (+0.13) | 89.5 (+0.22) | 94.1 (+0.18) | **98.5 (+0.14)** | **107.6 (+0.07)** |
| Neural network (MLP) | 58.8 (+0.09) | 97.4 (+0.15) | 107.8 (+0.06) | 117.4 (-0.02) | 132.4 (-0.14) |
| LSTM | 55.0 (+0.15) | 86.8 (+0.24) | 93.4 (+0.19) | 99.3 (+0.14) | 110.4 (+0.05) |
| Climatology | 114.5 (-0.77) | 114.7 (+0.00) | 115.1 (+0.00) | 115.1 (+0.00) | 116.1 (+0.00) |
| Persistence | 118.4 (-0.83) | 118.5 (-0.03) | 118.6 (-0.03) | 118.6 (-0.03) | 136.6 (-0.18) |
| Smart persistence | 64.8 (+0.00) | 140.8 (-0.23) | 146.3 (-0.27) | 118.5 (-0.03) | 136.5 (-0.18) |
| Oracle weather (upper bound) | 50.9 (+0.22) | 66.9 (+0.42) | 66.9 (+0.42) | 68.2 (+0.41) | 69.4 (+0.40) |

Best baseline: smart persistence at 1 h, climatology at 6 to 48 h. Tree models lead up to 12 h; at 24 and 48 h the simpler Ridge, Random Forest and LSTM do slightly better, and no model gets far past climatology without weather forecast inputs (compare the oracle row).

## Folder structure

| Path | Contents |
|---|---|
| `solarapp/model.py` | Loading, clear-sky model, features, baselines, metrics |
| `solarapp/zoo.py` | The six scikit-learn style models |
| `solarapp/lstm.py` | LSTM (training only) |
| `solarapp/train.py` | Runs the evaluation and trains the final models, writes `artifacts/` |
| `solarapp/live.py` | Turns Open-Meteo data into model inputs and runs every live model |
| `solarapp/app.py` | FastAPI: JSON API under `/api`, CSV downloads, serves the dashboard |
| `frontend/` | Dashboard: `index.html`, `style.css`, `app.js` (Chart.js). The HTML/PDF report is built in the browser |
| `artifacts/` | Trained models, metrics CSVs, out-of-sample predictions, importance, climatology, `meta.json` |
| `model/` | Original analysis notebook and script from the first version |
| `render.yaml` | Render Blueprint (build and start commands) |
| `requirements.txt` / `requirements-train.txt` | Packages for the app / extra for retraining (PyTorch) |

## Run locally

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
uvicorn solarapp.app:app --reload
```

Then open http://localhost:8000. A `.venv` with everything installed already exists in the local folder.

## Retrain

```
pip install -r requirements-train.txt
python -m solarapp.train
```

About 30 minutes on a laptop. It rewrites everything in `artifacts/`. Commit and push the new artifacts to update the live site.

## Deploy

Render deploys automatically on every push to `main` of the GitHub repo (blueprint `solar-forecast`, service `solar-forecast`). Build: `pip install -r requirements.txt`. Start: `uvicorn solarapp.app:app --host 0.0.0.0 --port $PORT`. Health check: `/api/health`.

The free plan sleeps after 15 minutes without visitors; the first visit after that takes about a minute. Open the site a minute before a demo. The free plan has 512 MB of memory: keep that in mind before adding large models.

## Known limitations

- One year of data, so climatology is built from 11 months and every test month has only 11 months of training.
- ERA5 GHI is model output on a ~28 km grid, not a pyranometer measurement; winter fog and haze are under-represented.
- The oracle weather model sees the true future weather: an upper bound, not a real forecast.
- Live inputs come from Open-Meteo, a different source than the ERA5 training data. The Live tab scores the last 24 hours by re-running each model as if issued 6, 12, 18 and 24 h ago and comparing with Open-Meteo's past radiation, which is model analysis rather than a ground sensor; the hybrid is not scored there because past NWP values come from later runs.
- Lead times between trained horizons (for example 3 h) use the model of the next horizon up.
- The 10 to 90% band covers about 70% of outcomes for LightGBM (a little too narrow). For the other models the band comes from out-of-sample error quantiles.
- Hyperparameters were fixed, not tuned.

## Next steps

1. Download ERA5 for 2015 to 2024 and train on past years, test on 2025 (proper climatology, more data for the LSTM).
2. Add real ECMWF IFS forecasts (ECMWF open data, or TIGGE for history) as inputs and as a baseline: the oracle model shows this is where most day-ahead skill is.
3. Add Meteosat-9 IODC cloud data (EUMETSAT) for 1 to 6 hour forecasts and IMERG rainfall (NASA GES DISC).
4. Score live forecasts once the actual values arrive, and show a running accuracy chart.
5. Tune hyperparameters with time-aware cross-validation.
