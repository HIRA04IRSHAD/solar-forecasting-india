# AI Solar Energy Forecasting for 5 Indian Cities

Forecasts hourly solar irradiance (GHI, W/m2) 1, 6, 12, 24 and 48 hours ahead for Delhi, Jaipur, Kolkata, Chennai and Bangalore, using hourly ERA5 data for 2025. A LightGBM model is compared against climatology, persistence and smart persistence baselines, following the evaluation idea of the research setup our teacher described.

## Files

| File | What it is |
|---|---|
| `solar_forecast.py` | All the code: loading, clear-sky model, features, baselines, model, testing, metrics |
| `solar_forecasting.ipynb` | Notebook that runs the code and shows tables and charts (already executed) |
| `data/*.csv` | The 5 city ERA5 files for 2025 |
| `results/metrics_by_horizon.csv` | RMSE, MAE, nRMSE, R2 and skill scores per model and horizon |
| `results/predictions.csv.gz` | Every out-of-sample forecast, with the 10% and 90% band |
| `results/feature_importance.csv` | Feature importance per horizon |
| `figures/*.png` | Charts used in the notebook |

Run it: `pip install -r requirements.txt`, then `python solar_forecast.py` (about 5 minutes on a laptop CPU) or open the notebook. Works on Google Colab too.

## Idea taken from the research setup

| Research setup | This project |
|---|---|
| ERA5 and ERA5-Land reanalysis | ERA5 point series for each city (temperature, dewpoint, wind, pressure, radiation) |
| About 100 surface stations | 5 cities pooled into one model, with city as an input |
| Meteosat-9 IODC satellite (clouds) | ERA5 total cloud cover as a proxy |
| IMERG Final V07 (rainfall) | ERA5 total precipitation as a proxy |
| ECMWF IFS forecasts as a baseline | "Oracle weather" model that is given the true weather at the target hour: an upper bound for what a good weather forecast can add |
| Climatology as a baseline | Climatology baseline (same city, same hour, +/- 45 days of season) |

## Method

1. **Clear-sky index.** GHI is divided by clear-sky GHI (Haurwitz model from the sun's position). The model predicts this index, so it only has to learn the effect of clouds and haze, not the daily sun cycle. Forecast GHI = predicted index x clear-sky GHI.
2. **Inputs** known at the moment the forecast is made: latest clear-sky index and its trend, last 24 h mean index, cloud cover now and its 6 and 24 h averages, rain in the last 6 and 24 h, temperature, humidity, dewpoint depression, wind, pressure anomaly and tendency, target hour and day of year, climatological index, city.
3. **Model.** One LightGBM model per horizon, trained on all 5 cities together. Two extra quantile models give a 10 to 90% uncertainty band.
4. **Baselines.**
   * Climatology: typical clear-sky index for that city, hour and season, times clear-sky GHI.
   * Persistence: GHI at the same clock hour on the last observed day.
   * Smart persistence: latest observed clear-sky index times clear-sky GHI at the target hour.
5. **Testing.** With one year of data we use leave-one-month-out testing: each month is forecast by a model trained on the other 11 months, with a 3 day gap on each side so nothing leaks. All numbers are out-of-sample. Only daytime hours are scored (clear-sky GHI at least 50 W/m2).
6. **Metrics.** RMSE, MAE, normalised RMSE, R2, and skill score = 1 - RMSE_model / RMSE_baseline.

## Results (all cities, daytime hours)

RMSE in W/m2 (lower is better):

| Model | 1 h | 6 h | 12 h | 24 h | 48 h |
|---|---|---|---|---|---|
| Climatology | 114.5 | 114.7 | 115.1 | 115.1 | 116.1 |
| Persistence | 118.4 | 118.5 | 118.6 | 118.6 | 136.6 |
| Smart persistence | 64.8 | 140.8 | 146.3 | 118.5 | 136.5 |
| **LightGBM (ours)** | **53.8** | **86.2** | **92.7** | **102.6** | **113.1** |
| Oracle weather (IFS stand-in) | 50.9 | 66.9 | 66.9 | 68.2 | 69.4 |

Skill score of LightGBM against the **best** baseline at each horizon: 0.17 (1 h), 0.25 (6 h), 0.19 (12 h), 0.11 (24 h), 0.03 (48 h). It is positive against all three baselines at every horizon. Against simple persistence the 24 h skill is 0.13 and the 48 h skill is 0.17.

24 hour ahead skill against the best baseline by city: Jaipur 0.17, Delhi 0.15, Kolkata 0.07, Chennai 0.08, Bangalore 0.07. The dry northern cities are easier; the coastal and southern cities with convective clouds are harder.

The 10 to 90% band holds 66 to 73% of actual values (ideal 80%), so the uncertainty band is a little too narrow.

## What we learned

1. Machine learning clearly beats the baselines for the next few hours, because current clouds, humidity and recent sunshine still say a lot about the near future.
2. For day-ahead and two-day-ahead forecasts, knowing only today's weather is not enough: the model ends up only a little better than climatology.
3. The oracle weather model cuts the 24 h error from 103 to 68 W/m2 (skill 0.41 vs best baseline). This shows that **day-ahead skill comes from weather forecast inputs** like ECMWF IFS, satellite clouds and satellite rainfall. That is why the research setup uses them, and it is the most valuable next step for this project.

## Limitations (be honest about these in the report)

* Only one year of data. Climatology is built from 11 months, not 30 years.
* ERA5 is itself a model (about 28 km grid), so "actual" GHI is reanalysis, not a pyranometer measurement. ERA5 under-represents winter fog and haze, which is why the Delhi December example looks clear.
* The oracle model uses the true future weather, so it is an upper bound, not a real forecast.
* Hyperparameters were fixed, not tuned, to keep testing clean.

## How to add the teacher's datasets later

| Dataset | Where to get it | How to use it here |
|---|---|---|
| **ERA5 multi-year** (2015 to 2024) | Copernicus CDS, `reanalysis-era5-single-levels`, free account and `pip install cdsapi` (download script is in our project plan) | Proper 10 year climatology baseline, and train on past years and test on 2025 instead of month-by-month testing |
| **ERA5-Land** | CDS, `reanalysis-era5-land` (about 9 km grid) | Finer temperature, humidity and radiation near each city |
| **Surface stations** | IMD (India Meteorological Department) data portal, or NSRDB India from NREL, or the NOAA ISD hourly station archive | Real measured radiation or cloud observations as targets and inputs; more locations for the pooled model |
| **Meteosat-9 IODC** | EUMETSAT Data Store (free account), for example the cloud mask or SEVIRI channels, every 15 minutes | Cloud fraction around each city in the last hour; strongest gain expected for 1 to 6 h ahead |
| **IMERG Final V07** | NASA GES DISC (`GPM_3IMERGHH`), free Earthdata login | Satellite rain in the last 6 and 24 h in place of the ERA5 precipitation proxy |
| **ECMWF IFS forecasts** | ECMWF open data (`pip install ecmwf-opendata`), free, recent runs only; older archive via ECMWF or the TIGGE archive | Add forecast cloud cover and radiation for the target hour as inputs (this replaces the "oracle weather" stand-in with a real forecast), and use IFS radiation directly as a baseline |

Suggested order: ERA5 multi-year first (easiest, same format), then ECMWF IFS (biggest day-ahead gain), then Meteosat and IMERG.
