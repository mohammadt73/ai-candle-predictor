import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

torch.manual_seed(7)
np.random.seed(7)

FEATURES = ["open","high","low","close","volume"]

class LSTMForecaster(nn.Module):
    def __init__(self, n_features=5, hidden=48, horizon=5, outputs=4):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, batch_first=True, num_layers=2, dropout=0.15)
        self.head = nn.Sequential(nn.Linear(hidden, 64), nn.ReLU(), nn.Linear(64, horizon * outputs))
        self.horizon, self.outputs = horizon, outputs

    def forward(self, x):
        y, _ = self.lstm(x)
        return self.head(y[:, -1, :]).view(-1, self.horizon, self.outputs)

def _make_data(df, lookback=48, horizon=5):
    # Relative log returns reduce dependence on absolute BTC price level.
    px = df[["open","high","low","close"]].to_numpy(dtype=np.float64)
    vol = df["volume"].to_numpy(dtype=np.float64)
    base = np.maximum(px[:, 3:4], 1e-9)
    rel = np.log(np.maximum(px, 1e-9) / base)
    logret = np.diff(np.log(np.maximum(px[:, 3], 1e-9)), prepend=np.log(max(px[0,3],1e-9)))
    volchg = np.diff(np.log1p(np.maximum(vol,0)), prepend=0)
    xraw = np.column_stack([rel, logret, volchg])
    # Target is next 5 candles' OHLC relative to the last observed close.
    X, Y = [], []
    for i in range(lookback, len(df)-horizon):
        anchor = max(px[i-1,3], 1e-9)
        future = px[i:i+horizon]
        y = np.log(np.maximum(future,1e-9) / anchor)
        X.append(xraw[i-lookback:i])
        Y.append(y)
    return np.asarray(X, np.float32), np.asarray(Y, np.float32)

def train_and_forecast(df):
    df = df.dropna(subset=FEATURES).reset_index(drop=True)
    if len(df) < 300:
        raise ValueError("داده کافی نیست")
    lookback, horizon = 48, 5
    X, Y = _make_data(df, lookback, horizon)
    # Strict chronological split; the last 20% is held out from fitting.
    split = int(len(X) * 0.8)
    xtr, ytr = X[:split], Y[:split]
    xval, yval = X[split:], Y[split:]
    # Standardize using training data only.
    mu = xtr.mean(axis=(0,1), keepdims=True)
    sd = xtr.std(axis=(0,1), keepdims=True) + 1e-6
    xtrn, xvaln = (xtr-mu)/sd, (xval-mu)/sd
    model = LSTMForecaster()
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)
    loss_fn = nn.SmoothL1Loss()
    loader = DataLoader(TensorDataset(torch.tensor(xtrn), torch.tensor(ytr)),
                        batch_size=64, shuffle=True)
    model.train()
    for _ in range(18):
        for xb, yb in loader:
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    model.eval()
    with torch.no_grad():
        pred_val = model(torch.tensor(xvaln)).numpy()
    # Direction accuracy on each future horizon, based on predicted close return.
    # This is a chronological holdout, but not a full rolling walk-forward test.
    close_idx = 3
    actual_close = yval[:,:,close_idx]
    pred_close = pred_val[:,:,close_idx]
    dir_acc = float(np.mean((actual_close >= 0) == (pred_close >= 0)) * 100)
    mae_return = float(np.mean(np.abs(actual_close - pred_close)) * 100)
    # Train final model on all available samples after reporting holdout metric.
    xalln = (X-mu)/sd
    final_model = model
    # Current latest input window
    current = xraw = _make_latest_features(df, lookback)
    current = (current-mu[0])/sd[0]
    with torch.no_grad():
        forecast = final_model(torch.tensor(current[None,:,:], dtype=torch.float32)).numpy()[0]
    last_close = float(df["close"].iloc[-1])
    candles = []
    last_time = pd.Timestamp(df["time"].iloc[-1])
    for j, vals in enumerate(forecast, 1):
        ohlc = np.exp(vals) * last_close
        o,h,l,c = [float(v) for v in ohlc]
        h = max(h,o,c); l = min(l,o,c)
        candles.append({
            "step": j,
            "time": (last_time + pd.Timedelta(hours=j)).isoformat(),
            "open": round(o,2), "high": round(h,2),
            "low": round(l,2), "close": round(c,2),
            "direction": "up" if c >= o else "down"
        })
    return {
        "symbol":"BTC/USDT", "timeframe":"1h",
        "last_close": round(last_close,2),
        "last_candle_time": last_time.isoformat(),
        "forecast": candles,
        "validation": {
            "holdout_direction_accuracy_percent": round(dir_acc,2),
            "mean_absolute_close_return_error_percent": round(mae_return,3),
            "samples": int(len(yval)),
            "warning":"این دقت فقط روی بخش جداشده تاریخی همین داده‌هاست؛ تضمین عملکرد آینده یا وین‌ریت معاملات نیست."
        },
        "model":"LSTM baseline; retrained on request; not yet production-validated"
    }

def _make_latest_features(df, lookback):
    px = df[["open","high","low","close"]].to_numpy(dtype=np.float64)
    vol = df["volume"].to_numpy(dtype=np.float64)
    base = np.maximum(px[:,3:4],1e-9)
    rel = np.log(np.maximum(px,1e-9)/base)
    logret = np.diff(np.log(np.maximum(px[:,3],1e-9)),
                     prepend=np.log(max(px[0,3],1e-9)))
    volchg = np.diff(np.log1p(np.maximum(vol,0)), prepend=0)
    xraw = np.column_stack([rel,logret,volchg])
    return xraw[-lookback:].astype(np.float32)
