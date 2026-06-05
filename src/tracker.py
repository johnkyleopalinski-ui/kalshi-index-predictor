"""
tracker.py
----------
Persistent accuracy tracker for the Kalshi Index Predictor.

Logs each prediction (index, target time, predicted price, prev close) to a
CSV store. Later, when the actual price for that target time is known, the
record is updated with the realized value. Metrics computed:

    * MAE / RMSE / MAPE  (price-level accuracy)
    * Directional accuracy (did we get up/down vs prev close right?)
    * Kalshi hit-rate     (did the predicted side of a strike resolve correctly?)

This is intentionally file-based (CSV) so it works out-of-the-box on
Streamlit Community Cloud without external databases. For multi-user or
durable storage, swap PREDICTIONS_PATH for a database connection.
"""

from __future__ import annotations

import os
import datetime as dt
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import pytz

ET = pytz.timezone("US/Eastern")

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
PREDICTIONS_PATH = os.path.join(DATA_DIR, "predictions_log.csv")

COLUMNS = [
    "logged_at", "trade_date", "index_name", "target_label",
    "prev_close", "predicted_price", "actual_price",
    "abs_error", "pct_error", "pred_direction", "actual_direction",
    "direction_correct", "model_detail",
]


def _ensure_store() -> None:
    os.makedirs(DATA_DIR, exist_ok=True)
    if not os.path.exists(PREDICTIONS_PATH):
        pd.DataFrame(columns=COLUMNS).to_csv(PREDICTIONS_PATH, index=False)


def load_log() -> pd.DataFrame:
    _ensure_store()
    try:
        df = pd.read_csv(PREDICTIONS_PATH)
    except Exception:
        df = pd.DataFrame(columns=COLUMNS)
    for c in COLUMNS:
        if c not in df.columns:
            df[c] = np.nan
    return df[COLUMNS]


def log_prediction(index_name: str,
                   target_label: str,
                   prev_close: float,
                   predicted_price: float,
                   trade_date: Optional[str] = None,
                   model_detail: str = "ensemble") -> None:
    """Record a new prediction (actuals filled in later)."""
    _ensure_store()
    now = dt.datetime.now(ET)
    trade_date = trade_date or now.strftime("%Y-%m-%d")

    df = load_log()

    # Avoid duplicate prediction rows for same date/index/target/model
    mask = (
        (df["trade_date"] == trade_date)
        & (df["index_name"] == index_name)
        & (df["target_label"] == target_label)
        & (df["model_detail"] == model_detail)
    )
    pred_dir = "UP" if predicted_price >= prev_close else "DOWN"

    row = {
        "logged_at": now.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "trade_date": trade_date,
        "index_name": index_name,
        "target_label": target_label,
        "prev_close": prev_close,
        "predicted_price": predicted_price,
        "actual_price": np.nan,
        "abs_error": np.nan,
        "pct_error": np.nan,
        "pred_direction": pred_dir,
        "actual_direction": np.nan,
        "direction_correct": np.nan,
        "model_detail": model_detail,
    }

    if mask.any():
        df.loc[mask, list(row.keys())] = list(row.values())
    else:
        df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)

    df.to_csv(PREDICTIONS_PATH, index=False)


def update_actual(index_name: str,
                  target_label: str,
                  actual_price: float,
                  trade_date: Optional[str] = None) -> int:
    """Fill in the realized actual price and compute per-row metrics."""
    df = load_log()
    trade_date = trade_date or dt.datetime.now(ET).strftime("%Y-%m-%d")

    mask = (
        (df["trade_date"] == trade_date)
        & (df["index_name"] == index_name)
        & (df["target_label"] == target_label)
    )
    if not mask.any():
        return 0

    df.loc[mask, "actual_price"] = actual_price
    df.loc[mask, "abs_error"] = (df.loc[mask, "predicted_price"] - actual_price).abs()
    df.loc[mask, "pct_error"] = (
        (df.loc[mask, "predicted_price"] - actual_price).abs()
        / actual_price * 100.0
    )
    # Force object dtype so string labels can be stored even if the column
    # was inferred as float64 from an empty store.
    df["actual_direction"] = df["actual_direction"].astype(object)
    df["direction_correct"] = df["direction_correct"].astype(object)
    actual_dir = "UP" if actual_price >= 0 else "DOWN"  # placeholder, set per row below
    for i in df.index[mask]:
        a_dir = "UP" if actual_price >= df.at[i, "prev_close"] else "DOWN"
        df.at[i, "actual_direction"] = a_dir
        df.at[i, "direction_correct"] = bool(df.at[i, "pred_direction"] == a_dir)
    df.to_csv(PREDICTIONS_PATH, index=False)
    return int(mask.sum())


def _as_bool(series: pd.Series) -> pd.Series:
    """Coerce a direction_correct column (bool / 'True' / 'False') to float 0/1."""
    return series.map(lambda v: 1.0 if str(v).strip().lower() in ("true", "1", "1.0") else 0.0)


def compute_metrics(df: Optional[pd.DataFrame] = None) -> Dict:
    """Aggregate accuracy metrics over all resolved predictions."""
    if df is None:
        df = load_log()
    resolved = df.dropna(subset=["actual_price"])
    if resolved.empty:
        return {
            "n": 0, "mae": None, "rmse": None, "mape": None,
            "directional_accuracy": None,
        }

    mae = float(resolved["abs_error"].mean())
    rmse = float(np.sqrt((resolved["abs_error"] ** 2).mean()))
    mape = float(resolved["pct_error"].mean())
    dir_acc = float(_as_bool(resolved["direction_correct"]).mean() * 100.0)

    return {
        "n": int(len(resolved)),
        "mae": mae,
        "rmse": rmse,
        "mape": mape,
        "directional_accuracy": dir_acc,
    }


def metrics_by_group(df: Optional[pd.DataFrame] = None,
                     group_cols: List[str] = ["index_name", "target_label"]) -> pd.DataFrame:
    """Per-index / per-target breakdown of accuracy."""
    if df is None:
        df = load_log()
    resolved = df.dropna(subset=["actual_price"]).copy()
    if resolved.empty:
        return pd.DataFrame(columns=group_cols + ["n", "MAE", "MAPE", "Directional %"])

    resolved["_dc"] = _as_bool(resolved["direction_correct"])
    grp = resolved.groupby(group_cols).agg(
        n=("abs_error", "size"),
        MAE=("abs_error", "mean"),
        MAPE=("pct_error", "mean"),
    ).reset_index()
    dir_acc = resolved.groupby(group_cols)["_dc"].mean().reset_index()
    dir_acc["Directional %"] = dir_acc["_dc"] * 100.0
    grp = grp.merge(dir_acc[group_cols + ["Directional %"]], on=group_cols)
    return grp


def kalshi_hit_rate(df: Optional[pd.DataFrame] = None) -> Dict:
    """
    Kalshi-style evaluation: for each resolved prediction, did the model
    correctly call the side of the previous close (the simplest binary
    market)? This proxies above/below-strike resolution accuracy.
    """
    if df is None:
        df = load_log()
    resolved = df.dropna(subset=["actual_price"])
    resolved = resolved[resolved["direction_correct"].notna()]
    if resolved.empty:
        return {"n": 0, "hit_rate": None}
    hits = _as_bool(resolved["direction_correct"]).sum()
    return {"n": int(len(resolved)), "hit_rate": float(hits / len(resolved) * 100.0)}


def last_n_days_summary(n_days: int = 10, df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """
    Per-day correctness summary for the most recent `n_days` trading days that
    have at least one resolved prediction.

    Returns columns:
        Date, Correct, Total, Accuracy %
    sorted with the most recent day first.
    """
    if df is None:
        df = load_log()
    resolved = df.dropna(subset=["actual_price"]).copy()
    if resolved.empty:
        return pd.DataFrame(columns=["Date", "Correct", "Total", "Accuracy %"])

    resolved["_dc"] = _as_bool(resolved["direction_correct"])
    grp = resolved.groupby("trade_date").agg(
        Correct=("_dc", "sum"),
        Total=("_dc", "size"),
    ).reset_index()
    grp["Correct"] = grp["Correct"].astype(int)
    grp["Total"] = grp["Total"].astype(int)
    grp["Accuracy %"] = (grp["Correct"] / grp["Total"] * 100.0).round(1)
    grp = grp.rename(columns={"trade_date": "Date"})
    grp = grp.sort_values("Date", ascending=False).head(n_days).reset_index(drop=True)
    return grp


def simulate_investment(
    starting_capital: float = 1000.0,
    stake_fraction: float = 0.10,
    kalshi_price: float = 0.50,
    payout: float = 1.00,
    n_days: int = 10,
    df: Optional[pd.DataFrame] = None,
) -> Dict:
    """
    Simulate the growth of an investment that places a Kalshi-style binary bet
    on every resolved prediction, sized as a fixed fraction of current capital.

    Model
    -----
    For each resolved prediction we assume one binary contract priced at
    `kalshi_price` (cost per contract, in dollars; 0.50 = a coin-flip market)
    paying out `payout` (=$1.00) if correct, $0 if wrong.

    Each trading day we risk `stake_fraction` of the current bankroll, split
    evenly across that day's predictions. A correct call returns
    (payout / kalshi_price) x stake; a wrong call loses the stake. Capital
    compounds day over day.

    Returns a dict with the per-day equity curve and summary stats.
    """
    if df is None:
        df = load_log()
    resolved = df.dropna(subset=["actual_price"]).copy()
    if resolved.empty:
        return {
            "curve": pd.DataFrame(columns=["Date", "Capital", "Daily P/L", "Return %"]),
            "starting_capital": starting_capital,
            "ending_capital": starting_capital,
            "total_return_pct": 0.0,
            "n_days": 0,
            "n_trades": 0,
            "win_rate": None,
            "assumptions": {
                "stake_fraction": stake_fraction,
                "kalshi_price": kalshi_price,
                "payout": payout,
            },
        }

    resolved["_dc"] = _as_bool(resolved["direction_correct"])
    # restrict to most recent n_days with activity
    recent_days = sorted(resolved["trade_date"].unique())[-n_days:]
    resolved = resolved[resolved["trade_date"].isin(recent_days)]

    # gross multiple earned per winning contract relative to its cost
    win_multiple = (payout / kalshi_price) if kalshi_price > 0 else 1.0

    capital = float(starting_capital)
    rows = []
    total_trades = 0
    total_wins = 0

    for day in sorted(resolved["trade_date"].unique()):
        day_df = resolved[resolved["trade_date"] == day]
        n_trades = len(day_df)
        if n_trades == 0:
            continue
        day_stake_total = capital * stake_fraction
        stake_each = day_stake_total / n_trades

        day_pl = 0.0
        for _, r in day_df.iterrows():
            total_trades += 1
            if r["_dc"] >= 0.5:  # correct
                total_wins += 1
                day_pl += stake_each * (win_multiple - 1.0)  # net gain
            else:  # wrong -> lose the stake
                day_pl -= stake_each

        start_cap = capital
        capital += day_pl
        rows.append({
            "Date": day,
            "Capital": round(capital, 2),
            "Daily P/L": round(day_pl, 2),
            "Return %": round((capital / start_cap - 1.0) * 100.0, 2) if start_cap else 0.0,
        })

    curve = pd.DataFrame(rows)
    total_return = (capital / starting_capital - 1.0) * 100.0 if starting_capital else 0.0
    win_rate = (total_wins / total_trades * 100.0) if total_trades else None

    return {
        "curve": curve,
        "starting_capital": starting_capital,
        "ending_capital": round(capital, 2),
        "total_return_pct": round(total_return, 2),
        "n_days": len(rows),
        "n_trades": total_trades,
        "win_rate": round(win_rate, 1) if win_rate is not None else None,
        "assumptions": {
            "stake_fraction": stake_fraction,
            "kalshi_price": kalshi_price,
            "payout": payout,
        },
    }
