"""
LSTM model (PyTorch): last 24 h weather sequence + target-time inputs -> clear-sky index.

Offline evaluation only (PyTorch too large for free server).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch import nn

from . import model as M


# =====================================================================
# 1. Config
# =====================================================================

SEQ_LEN = 24                                   # hours of history
STATIC = ["cs_tgt", "cosz_tgt", "hour_sin", "hour_cos", "doy_sin", "doy_cos",
          "kc_same_hour_prev", "kc_clim"]      # target-time inputs


# =====================================================================
# 2. Sequence inputs
# =====================================================================

def city_sequences(cities: dict[str, pd.DataFrame]) -> dict[str, tuple[pd.DatetimeIndex, np.ndarray]]:
    """Per city: hourly input matrix (rough scaling)."""
    out = {}
    for name, d in cities.items():
        f = pd.DataFrame({
            "kc": d["kc"].ffill().fillna(0.7),
            "ghi": d["ghi"] / 1000,
            "cosz": d["cosz"].clip(lower=0),
            "cloud": d["cloud"],
            "precip": np.log1p(d["precip_mm"]),
            "rh": d["rh"] / 100,
            "temp": d["temp_c"] / 40,
            "dewdep": d["dewdep"] / 20,
            "wind": d["wind"] / 10,
            "pres": (d["pres_hpa"] - d["pres_hpa"].rolling(24, min_periods=1).mean()),
        }).fillna(0)
        out[name] = (d.index, f.values.astype(np.float32))
    return out


def gather(rows: pd.DataFrame, seqs) -> np.ndarray:
    """Windows: last 24 h before each issue time -> (rows, 24, inputs)."""
    X = np.zeros((len(rows), SEQ_LEN, next(iter(seqs.values()))[1].shape[1]), np.float32)
    for city, idx in rows.groupby("city").indices.items():
        times, F = seqs[city]
        pos = times.get_indexer(rows["issue_time"].values[idx])
        win = pos[:, None] + np.arange(-SEQ_LEN + 1, 1)[None, :]
        X[idx] = F[np.clip(win, 0, len(F) - 1)]
    return X


def _static(rows: pd.DataFrame) -> np.ndarray:
    """Static inputs: target-time features + one-hot city."""
    s = rows[STATIC].copy()
    s["cs_tgt"] = s["cs_tgt"] / 1000
    s = s.fillna(s.median(numeric_only=True)).fillna(0).values.astype(np.float32)
    city = np.eye(len(M.CITIES), dtype=np.float32)[rows["city_code"].values.astype(int)]
    return np.hstack([s, city])


# =====================================================================
# 3. Network
# =====================================================================

class Net(nn.Module):
    """LSTM (32) + dense head (64) -> kc."""

    def __init__(self, n_seq: int, n_static: int, hidden: int = 32):
        super().__init__()
        self.lstm = nn.LSTM(n_seq, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden + n_static, 64), nn.ReLU(),
                                  nn.Linear(64, 1))

    def forward(self, seq, static):
        _, (h, _) = self.lstm(seq)                     # last hidden state
        return self.head(torch.cat([h[-1], static], dim=1)).squeeze(1)


# =====================================================================
# 4. Train + predict
# =====================================================================

def fit_predict(train: pd.DataFrame, test: pd.DataFrame, seqs, epochs: int = 8,
                seed: int = 0) -> np.ndarray:
    """Train LSTM, predict test GHI."""
    # Seed
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Inputs + standardisation (train stats)
    Xs_tr, Xs_te = gather(train, seqs), gather(test, seqs)
    St_tr, St_te = _static(train), _static(test)
    mu, sd = Xs_tr.reshape(-1, Xs_tr.shape[2]).mean(0), Xs_tr.reshape(-1, Xs_tr.shape[2]).std(0) + 1e-6
    Xs_tr, Xs_te = (Xs_tr - mu) / sd, (Xs_te - mu) / sd

    # Target + weights (clear-sky^2)
    y = train["kc_tgt"].values.astype(np.float32)
    w = (train["cs_tgt"].values ** 2).astype(np.float32)
    w = w / w.mean()

    # Model + optimiser
    net = Net(Xs_tr.shape[2], St_tr.shape[1])
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    t = lambda a: torch.from_numpy(a)
    Xs, St, Y, W = t(Xs_tr), t(St_tr), t(y), t(w)
    n = len(Y)

    # Training loop: mini-batch 256, weighted MSE
    net.train()
    for _ in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n, 256):
            b = perm[i:i + 256]
            loss = (W[b] * (net(Xs[b], St[b]) - Y[b]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()

    # Prediction: kc -> GHI
    net.eval()
    with torch.no_grad():
        kc = net(t(Xs_te), t(St_te)).numpy()
    return np.clip(kc, 0, 1.5) * test["cs_tgt"].values
