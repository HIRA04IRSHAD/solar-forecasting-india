"""
Offline step: evaluate the model with leave-one-month-out testing, then train the
final models on all of 2025 and save everything the web app needs into artifacts/.

Run from the project folder:  python -m solarapp.train   (about 5 to 10 minutes)
"""
from __future__ import annotations

import json
import os
import time

import numpy as np
import pandas as pd

from . import model as M

MODEL_DIR = os.path.join(M.RES_DIR, "models")


def main() -> None:
    t0 = time.time()
    os.makedirs(MODEL_DIR, exist_ok=True)
    cities = M.load_all()
    feats = M.NOW_FEATURES + M.TARGET_TIME_FEATURES

    all_preds, by_h, by_city, importances, coverage = [], [], [], {}, {}
    clim_table = None
    for h in M.HORIZONS:
        ds = M.build_dataset(cities, h)

        # 1) honest out-of-sample evaluation
        preds, imp = M.monthly_cv(ds)
        importances[str(h)] = {k: round(float(v), 5) for k, v in imp.items()}
        by_h.append(M.metrics(preds).assign(horizon=h))
        by_city.append(M.city_metrics(preds).assign(horizon=h))
        inside = (preds["ghi_tgt"] >= preds["q10"]) & (preds["ghi_tgt"] <= preds["q90"])
        coverage[str(h)] = round(float(inside.mean()), 4)
        all_preds.append(preds)
        print(f"h={h:>2}  CV done  ({time.time() - t0:.0f}s)", flush=True)

        # 2) final models on all data, used for live forecasts
        ds = ds.copy()
        ds["kc_clim"] = M.climatology_kc(ds, ds, leave_one_out=True)
        if clim_table is None:
            clim_table = M.climatology_table(ds)
        for name, obj, alpha in [("point", "regression", None),
                                 ("q10", "quantile", 0.1), ("q90", "quantile", 0.9)]:
            m, _ = M.fit_predict(ds, ds.iloc[:5], feats, obj, alpha)
            m.booster_.save_model(os.path.join(MODEL_DIR, f"h{h}_{name}.txt"))
        print(f"h={h:>2}  final models saved  ({time.time() - t0:.0f}s)", flush=True)

    # metrics tables
    mh = pd.concat(by_h).reset_index(names="model")
    mc = pd.concat(by_city).reset_index(names="model")
    mh.to_csv(os.path.join(M.RES_DIR, "metrics_by_horizon.csv"), index=False)
    mc.to_csv(os.path.join(M.RES_DIR, "metrics_by_city.csv"), index=False)

    # out-of-sample predictions, rounded to keep the file small
    preds = pd.concat(all_preds)
    keep = ["issue_time", "target_time", "horizon", "city", "ghi_tgt", "cs_tgt",
            "q10", "q90"] + [f"pred_{m}" for m in M.MODELS]
    out = preds[keep].copy()
    num = out.select_dtypes("number").columns.drop("horizon")
    out[num] = out[num].round(1)
    out.to_csv(os.path.join(M.RES_DIR, "predictions.csv.gz"), index=False)

    with open(os.path.join(M.RES_DIR, "importance.json"), "w") as f:
        json.dump(importances, f)
    with open(os.path.join(M.RES_DIR, "climatology.json"), "w") as f:
        json.dump(clim_table, f)
    meta = dict(
        trained_at=pd.Timestamp.now("UTC").isoformat(timespec="seconds"),
        horizons=M.HORIZONS, cities={c: list(v) for c, v in M.CITIES.items()},
        features=feats, band_coverage=coverage,
        n_scored=int(len(preds)), data_period="2025-01-01 to 2025-12-31 (ERA5, hourly)",
    )
    with open(os.path.join(M.RES_DIR, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
