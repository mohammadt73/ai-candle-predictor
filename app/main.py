from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pathlib import Path
import requests, pandas as pd, numpy as np
from .model import train_and_forecast

app = FastAPI(title="AI Candle Predictor")
BINANCE_URL = "https://api.binance.com/api/v3/klines"

@app.get("/", response_class=HTMLResponse)
def home():
    return (Path(__file__).parent / "index.html").read_text(encoding="utf-8")

@app.get("/api/forecast")
def forecast():
    try:
        r = requests.get(BINANCE_URL, params={
            "symbol": "BTCUSDT", "interval": "1h", "limit": 1000
        }, timeout=20)
        r.raise_for_status()
        raw = r.json()
        df = pd.DataFrame(raw, columns=[
            "open_time","open","high","low","close","volume","close_time",
            "quote_volume","trades","taker_buy_base","taker_buy_quote","ignore"
        ])
        for c in ["open","high","low","close","volume"]:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        df["time"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
        result = train_and_forecast(df)
        return result
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"دریافت داده یا پیش‌بینی ناموفق بود: {e}")

@app.get("/api/health")
def health():
    return {"status": "ok"}
