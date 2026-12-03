"""
The machine learning models compared in this project. Every model predicts the
clear-sky index from the same inputs and is trained with the same sample weights
(clear-sky GHI squared, so the loss matches squared error in W/m2).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import model as M

# key -> (display name, can it run live on the small free server?)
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


def _preprocess(features: list[str]) -> ColumnTransformer:
    num = [f for f in features if f != "city_code"]
    return ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num),
        ("city", OneHotEncoder(handle_unknown="ignore"), ["city_code"]),
    ])


def build(name: str, features: list[str]):
    if name == "lightgbm":
        return lgb.LGBMRegressor(**dict(M.LGB_PARAMS, objective="regression"))
    if name == "xgboost":
        return xgb.XGBRegressor(n_estimators=500, learning_rate=0.03, max_depth=6,
                                min_child_weight=5, subsample=0.8, colsample_bytree=0.8,
                                reg_lambda=1.0, tree_method="hist", n_jobs=-1,
                                importance_type="gain", random_state=0)
    if name == "hist_gb":
        return HistGradientBoostingRegressor(max_iter=500, learning_rate=0.05,
                                             max_leaf_nodes=31, min_samples_leaf=40,
                                             l2_regularization=1.0,
                                             categorical_features=["city_code"],
                                             random_state=0)
    if name == "random_forest":
        return RandomForestRegressor(n_estimators=150, max_depth=14, min_samples_leaf=20,
                                     max_features=0.5, n_jobs=-1, random_state=0)
    if name == "ridge":
        return Pipeline([("prep", _preprocess(features)), ("model", Ridge(alpha=1.0))])
    if name == "mlp":
        return Pipeline([("prep", _preprocess(features)),
                         ("model", MLPRegressor(hidden_layer_sizes=(64, 32), alpha=1e-3,
                                                learning_rate_init=2e-3, max_iter=200,
                                                early_stopping=True, n_iter_no_change=8,
                                                random_state=0))])
    raise ValueError(name)


def fit(name: str, train: pd.DataFrame, features: list[str]):
    m = build(name, features)
    X = train[features]
    y = train["kc_tgt"].values
    w = train["cs_tgt"].values ** 2 / 1e5
    if name == "lightgbm":
        m.fit(X, y, sample_weight=w, categorical_feature=["city_code"])
    elif isinstance(m, Pipeline):
        m.fit(X, y, model__sample_weight=w)
    else:
        m.fit(X, y, sample_weight=w)
    return m


def predict_kc(m, X: pd.DataFrame) -> np.ndarray:
    return np.clip(m.predict(X), 0, 1.5)
