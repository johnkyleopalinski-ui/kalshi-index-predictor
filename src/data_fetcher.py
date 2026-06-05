"""
data_fetcher.py
---------------
Live + historical market data retrieval and feature engineering for the
Kalshi Index Predictor.

Indices:
    ^DJI  -> Dow Jones Industrial Average
    ^GSPC -> S&P 500
    ^NDX  -> Nasdaq-100

All timestamps are normalized to US/Eastern (EDT/EST) because Kalshi index
markets and the prediction targets (11:00, 12:00, 16:00) are defined in ET.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import pandas as pd

try:
    import yfinance as yf
except Exception:  # pragma: no cover
    yf = None

import pytz

ET = pytz.timezone("US/Eastern")

# Canonical tickers for the three target indices
INDEX_TICKERS: Dict[str, str] = {
    "DOW": "^DJI",
    "S&P 500": "^GSPC",
    "Nasdaq-100": "^NDX",
}

# Target prediction times (Eastern). 4 PM = regular session close.
TARGET_TIMES = {
    "11:00 AM ET": dt.time(11, 0),
    "12:00 PM ET": dt.time(12, 0),
    "4:00 PM ET": dt.time(16, 0),
}


@dataclass
class MarketSnapshot:
    """A single point-in-time view of an index."""
    name: str
    ticker: str
    last_price: float
    prev_close: float
    day_open: float
    day_high: float
    day_low: float
    timestamp: pd.Timestamp

    @property
    def change(self) -> float:
        return self.last_price - self.prev_close

    @property
    def change_pct(self) -> float:
        if self.prev_close == 0:
            return 0.0
        return (self.last_price - self.prev_close) / self.prev_close * 100.0


def _ensure_et(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize a DataFrame's tz-aware DatetimeIndex to US/Eastern."""
    if df.empty:
        return df
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC").tz_convert(ET)
    else:
        df.index = df.index.tz_convert(ET)
    return df


def get_intraday(ticker: str, days: int = 1, interval: str = "5m") -> pd.DataFrame:
    """Fetch intraday OHLCV data for a ticker, indexed in US/Eastern."""
    if yf is None:
        raise RuntimeError("yfinance is not installed.")
    data = yf.download(
        ticker,
        period=f"{days}d",
        interval=interval,
        progress=False,
        auto_adjust=False,
    )
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    data = _ensure_et(data)
    data = data.dropna(how="all")
    return data


def get_history(ticker: str, period: str = "180d", interval: str = "1d") -> pd.DataFrame:
    """Fetch daily historical OHLCV data for model training."""
    if yf is None:
        raise RuntimeError("yfinance is not installed.")
    data = yf.download(
        ticker,
        period=period,
        interval=interval,
        progress=False,
        auto_adjust=False,
    )
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    data = data.dropna(how="all")
    return data


def get_snapshot(name: str, ticker: str) -> Optional[MarketSnapshot]:
    """Build a current snapshot for an index using the latest intraday bar."""
    try:
        intraday = get_intraday(ticker, days=2, interval="5m")
        daily = get_history(ticker, period="5d", interval="1d")
        if intraday.empty or daily.empty:
            return None

        last_price = float(intraday["Close"].dropna().iloc[-1])
        last_ts = intraday.index[-1]

        # previous close = the close of the prior trading day
        prev_close = float(daily["Close"].iloc[-2])

        # today's session figures
        today = last_ts.date()
        today_bars = intraday[intraday.index.date == today]
        if today_bars.empty:
            today_bars = intraday

        day_open = float(today_bars["Open"].dropna().iloc[0])
        day_high = float(today_bars["High"].max())
        day_low = float(today_bars["Low"].min())

        return MarketSnapshot(
            name=name,
            ticker=ticker,
            last_price=last_price,
            prev_close=prev_close,
            day_open=day_open,
            day_high=day_high,
            day_low=day_low,
            timestamp=last_ts,
        )
    except Exception:
        return None


def build_features(daily: pd.DataFrame) -> pd.DataFrame:
    """
    Engineer predictive features from daily OHLCV data.

    Features capture momentum, volatility, range, and lagged returns —
    the standard ingredients of an intraday/close regression model.
    """
    df = daily.copy()
    df = df.rename(columns=str.title)
    out = pd.DataFrame(index=df.index)

    out["open"] = df["Open"]
    out["high"] = df["High"]
    out["low"] = df["Low"]
    out["close"] = df["Close"]
    out["volume"] = df.get("Volume", pd.Series(index=df.index, dtype=float))

    # Returns
    out["ret_1d"] = df["Close"].pct_change()
    out["ret_2d"] = df["Close"].pct_change(2)
    out["ret_5d"] = df["Close"].pct_change(5)

    # Gap (open vs prior close)
    out["gap"] = (df["Open"] - df["Close"].shift(1)) / df["Close"].shift(1)

    # Intraday range
    out["range_pct"] = (df["High"] - df["Low"]) / df["Close"].shift(1)

    # Momentum
    out["mom_3"] = df["Close"] - df["Close"].shift(3)
    out["mom_10"] = df["Close"] - df["Close"].shift(10)

    # Moving averages and distance from them
    out["sma_5"] = df["Close"].rolling(5).mean()
    out["sma_10"] = df["Close"].rolling(10).mean()
    out["sma_20"] = df["Close"].rolling(20).mean()
    out["dist_sma5"] = (df["Close"] - out["sma_5"]) / out["sma_5"]
    out["dist_sma20"] = (df["Close"] - out["sma_20"]) / out["sma_20"]

    # Volatility (rolling std of returns)
    out["vol_5"] = out["ret_1d"].rolling(5).std()
    out["vol_10"] = out["ret_1d"].rolling(10).std()

    # Lagged closes
    out["close_lag1"] = df["Close"].shift(1)
    out["close_lag2"] = df["Close"].shift(2)

    # Day of week (calendar effect)
    out["dow"] = out.index.dayofweek

    return out


if __name__ == "__main__":
    for nm, tk in INDEX_TICKERS.items():
        snap = get_snapshot(nm, tk)
        if snap:
            print(f"{nm:12s} {snap.last_price:,.2f}  ({snap.change_pct:+.2f}%)")
        else:
            print(f"{nm:12s} -- no data --")
