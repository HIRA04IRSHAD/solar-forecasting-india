"""
Download archived NWP forecasts (Open-Meteo Previous Runs API, free, no key).

Models: ECMWF IFS 0.25, NOAA GFS, DWD ICON
Leads: previous_day1/2/3 = run issued 1/2/3 days before the target hour
Output: data/external/<model>/<City>.csv (UTC, hourly, 2025)
Run: python -m solarapp.external_fetch   (stdlib only)
"""
import csv
import json
import os
import time
import urllib.request

# ===== 1. Config =====
HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(os.path.dirname(HERE), "data", "external")
CITIES = {"Delhi": (28.61, 77.21), "Jaipur": (26.92, 75.79), "Kolkata": (22.57, 88.36),
          "Chennai": (13.08, 80.27), "Bangalore": (12.97, 77.59)}
NWP_MODELS = ["ecmwf_ifs025", "gfs_global", "icon_global"]
VARS = ["shortwave_radiation", "cloud_cover"]
LEADS = [1, 2, 3]                                   # days
URL = "https://previous-runs-api.open-meteo.com/v1/forecast"


# ===== 2. Download =====
def fetch(model, lat, lon):
    """One city, one model, full year."""
    hourly = [f"{v}_previous_day{d}" for v in VARS for d in LEADS]
    q = (f"{URL}?latitude={lat}&longitude={lon}&hourly={','.join(hourly)}&models={model}"
         f"&start_date=2025-01-01&end_date=2025-12-31&timezone=GMT")
    for attempt in range(4):
        try:
            with urllib.request.urlopen(q, timeout=120) as r:
                return json.load(r)["hourly"]
        except Exception as e:                       # retry: rate limit / network
            print("  retry", attempt + 1, e)
            time.sleep(10 * (attempt + 1))
    raise RuntimeError(f"failed: {model} {lat},{lon}")


# ===== 3. Save =====
def main():
    for model in NWP_MODELS:
        os.makedirs(os.path.join(OUT_DIR, model), exist_ok=True)
        for city, (lat, lon) in CITIES.items():
            print(model, city)
            h = fetch(model, lat, lon)
            cols = list(h.keys())
            with open(os.path.join(OUT_DIR, model, f"{city}.csv"), "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(cols)
                w.writerows(zip(*[h[c] for c in cols]))
            time.sleep(2)
    print("done:", OUT_DIR)


if __name__ == "__main__":
    main()
