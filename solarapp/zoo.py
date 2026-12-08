"""
Model zoo: 6 scikit-learn style models, same inputs, same target, same weights.

Target: clear-sky index
Weight: clear-sky GHI^2 (loss = squared error in W/m2)
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import model as M


# =====================================================================
# 1. Model list
# =====================================================================

# key -> (display name, live on free server?)
MODELS = {
    "lightgbm": ("LightGBM", True),
    "xgboost": ("XGBoost", True),
    "hist_gb": ("HistGradientBoosting", True),
    "random_forest": ("Random Forest", True),
    "ridge": ("Linear regression (Ridge)", True),
    "mlp": ("Neural network (MLP)", True),
    "lstm": ("LSTM (evaluation only)", False),
}
SERVABLE = [k for k, (_, live) in MODELS.items() if live]


# =====================================================================
# 2. Preprocessing (Ridge + MLP only)
# =====================================================================

def _preprocess(features: list[str]) -> ColumnTransformer:
    """Preprocessing: impute + scale numbers, one-hot city."""
    num = [f for f in features if f != "city_code"]
    return ColumnTransformer([
        # Pipeline: missing values -> median, then standard scaling
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num),
        # City: one-hot
        ("city", OneHotEncoder(handle_unknown="ignore"), ["city_code"]),
    ])


# =====================================================================
# 3. Model builders
# =====================================================================

def build(name: str, features: list[str]):
    """Untrained model by key."""
    # Gradient boosting: LightGBM
    if name == "lightgbm":
        return lgb.LGBMRegressor(**dict(M.LGB_PARAMS, objective="regression"))
    # Gradient boosting: XGBoost
    if name == "xgboost":
        return xgb.XGBRegressor(n_estimators=500, learning_rate=0.03, max_depth=6,
                                min_child_weight=5, subsample=0.8, colsample_bytree=0.8,
                                reg_lambda=1.0, tree_method="hist", n_jobs=-1,
                                importance_type="gain", random_state=0)
    # Gradient boosting: scikit-learn HistGradientBoosting
    if name == "hist_gb":
        return HistGradientBoostingRegressor(max_iter=500, learning_rate=0.05,
                                             max_leaf_nodes=31, min_samples_leaf=40,
                                             l2_regularization=1.0,
                                             categorical_features=["city_code"],
                                             random_state=0)
    # Bagging: Random Forest
    if name == "random_forest":
        return RandomForestRegressor(n_estimators=150, max_depth=14, min_samples_leaf=20,
                                     max_features=0.5, n_jobs=-1, random_state=0)
    # Pipeline: preprocessing + linear model (Ridge)
    if name == "ridge":
        return Pipeline([("prep", _preprocess(features)), ("model", Ridge(alpha=1.0))])
    # Pipeline: preprocessing + neural network (MLP 64-32)
    if name == "mlp":
        return Pipeline([("prep", _preprocess(features)),
                         ("model", MLPRegressor(hidden_layer_sizes=(64, 32), alpha=1e-3,
                                                learning_rate_init=2e-3, max_iter=200,
                                                early_stopping=True, n_iter_no_change=8,
                                                random_state=0))])
    raise ValueError(name)


# =====================================================================
# 4. Train + predict
# =====================================================================

def fit(name: str, train: pd.DataFrame, features: list[str]):
    """Train one model."""
    m = build(name, features)
    X = train[features]
    y = train["kc_tgt"].values
    w = train["cs_tgt"].values ** 2 / 1e5                  # sample weight
    # Fit: weight passed per model type
    if name == "lightgbm":
        m.fit(X, y, sample_weight=w, categorical_feature=["city_code"])
    elif isinstance(m, Pipeline):
        m.fit(X, y, model__sample_weight=w)
    else:
        m.fit(X, y, sample_weight=w)
    return m


def predict_kc(m, X: pd.DataFrame) -> np.ndarray:
    """Predict clear-sky index, clipped 0 to 1.5."""
    return np.clip(m.predict(X), 0, 1.5)
