"""
app.py — Kalshi Index Predictor Dashboard
==========================================

A Streamlit dashboard that pulls live market data for the DOW, S&P 500, and
Nasdaq-100 and predicts each index's price at 11:00 AM, 12:00 PM, and 4:00 PM
ET using a suite of statistical and ML models (Linear, Multivariate OLS,
Ridge/Lasso, Random Forest, Gradient Boosting) blended into an ensemble.
ANOVA is used to rank feature significance. A built-in accuracy tracker logs
every prediction and scores it against the realized price.

Run locally:   streamlit run app.py
Deploy:        push to GitHub, then "New app" on streamlit.io
"""

import os
import sys
import datetime as dt

import numpy as np
import pandas as pd
import pytz
import streamlit as st
import plotly.graph_objects as go

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from data_fetcher import (  # noqa: E402
    INDEX_TICKERS, TARGET_TIMES, get_snapshot, get_history,
    get_intraday, build_features,
)
from models import build_prediction, INTRADAY_COMPLETION  # noqa: E402
import tracker  # noqa: E402

ET = pytz.timezone("US/Eastern")

st.set_page_config(
    page_title="Kalshi Index Predictor",
    page_icon="📈",
    layout="wide",
)

# ----------------------------------------------------------------------------
# Cached data + model layer (TTL keeps it live but rate-limit friendly)
# ----------------------------------------------------------------------------

@st.cache_data(ttl=300, show_spinner=False)
def load_index(name: str, ticker: str):
    snap = get_snapshot(name, ticker)
    hist = get_history(ticker, period="365d", interval="1d")
    intraday = get_intraday(ticker, days=2, interval="5m")
    return snap, hist, intraday


@st.cache_data(ttl=300, show_spinner=False)
def predict_index(name: str, ticker: str):
    snap, hist, intraday = load_index(name, ticker)
    if snap is None or hist is None or hist.empty:
        return None
    feats = build_features(hist)
    bundle = build_prediction(name, feats, snap.prev_close, snap.last_price)
    return {"snap": snap, "hist": hist, "intraday": intraday,
            "features": feats, "bundle": bundle}


def fmt(x, dec=2):
    return f"{x:,.{dec}f}" if x is not None and not (isinstance(x, float) and np.isnan(x)) else "—"


# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------
now_et = dt.datetime.now(ET)
st.sidebar.title("📈 Kalshi Index Predictor")
st.sidebar.caption(f"Current time: **{now_et.strftime('%Y-%m-%d %H:%M:%S %Z')}**")
st.sidebar.markdown(
    "Predicts the **DOW**, **S&P 500**, and **Nasdaq-100** at "
    "**11 AM**, **12 PM**, and **4 PM ET** using an ensemble of "
    "regression and ML models."
)

if st.sidebar.button("🔄 Refresh live data"):
    st.cache_data.clear()
    st.rerun()

page = st.sidebar.radio(
    "View",
    ["🎯 Predictions", "🔬 Model Diagnostics", "📊 Accuracy Tracker", "📜 Prediction Log", "ℹ️ How it works"],
)

st.sidebar.markdown("---")
st.sidebar.caption(
    "⚠️ For research/education only. Not financial advice. "
    "Index daily returns are near-random; treat probabilities accordingly."
)

# Preload all three indices
DATA = {name: predict_index(name, ticker) for name, ticker in INDEX_TICKERS.items()}


# ============================================================================
# PAGE: PREDICTIONS
# ============================================================================
if page == "🎯 Predictions":
    st.title("🎯 Index Spot-Price Predictions")
    st.caption("Live ensemble forecasts for 11 AM, 12 PM, and 4 PM ET.")

    cols = st.columns(3)
    for col, (name, payload) in zip(cols, DATA.items()):
        with col:
            if payload is None:
                st.error(f"{name}: data unavailable")
                continue
            snap = payload["snap"]
            bundle = payload["bundle"]
            st.subheader(name)
            st.metric(
                label=f"Last ({snap.timestamp.strftime('%H:%M %Z')})",
                value=fmt(snap.last_price),
                delta=f"{snap.change_pct:+.2f}%",
            )
            st.caption(f"Prev close: {fmt(snap.prev_close)} • Open: {fmt(snap.day_open)}")

            if bundle:
                st.markdown("**Predicted prices**")
                for label in TARGET_TIMES:
                    pred = bundle.targets.get(label)
                    move = pred - snap.prev_close
                    side = "🟢 ABOVE" if move >= 0 else "🔴 BELOW"
                    st.write(f"`{label}` → **{fmt(pred)}** ({move:+,.1f}) {side}")

    st.markdown("---")
    st.subheader("Kalshi Trade Signals (vs. previous close)")
    st.caption(
        "Directional signal for each index/time. 'YES' = predicted to settle "
        "above the prior close, 'NO' = below. Confidence scales with the "
        "predicted move relative to typical daily volatility."
    )

    rows = []
    for name, payload in DATA.items():
        if payload is None or payload["bundle"] is None:
            continue
        snap = payload["snap"]
        bundle = payload["bundle"]
        feats = payload["features"]
        daily_vol = feats["ret_1d"].std() * snap.prev_close  # ~1σ price move
        for label in TARGET_TIMES:
            pred = bundle.targets[label]
            move = pred - snap.prev_close
            conf = min(99, max(50, 50 + abs(move) / (daily_vol + 1e-9) * 25))
            rows.append({
                "Index": name,
                "Target": label,
                "Prev Close": round(snap.prev_close, 2),
                "Predicted": round(pred, 2),
                "Move": round(move, 1),
                "Signal": "YES (above)" if move >= 0 else "NO (below)",
                "Confidence %": round(conf, 0),
            })
    sig_df = pd.DataFrame(rows)
    st.dataframe(sig_df, use_container_width=True, hide_index=True)

    # Log button
    if st.button("💾 Log current predictions to accuracy tracker"):
        n = 0
        for name, payload in DATA.items():
            if payload is None or payload["bundle"] is None:
                continue
            snap = payload["snap"]
            for label, pred in payload["bundle"].targets.items():
                tracker.log_prediction(name, label, snap.prev_close, pred)
                n += 1
        st.success(f"Logged {n} predictions for {now_et.strftime('%Y-%m-%d')}.")

    # Intraday chart with predicted targets overlaid
    st.markdown("---")
    st.subheader("Intraday price with predicted targets")
    sel = st.selectbox("Index", list(INDEX_TICKERS.keys()))
    payload = DATA[sel]
    if payload and not payload["intraday"].empty:
        intr = payload["intraday"]
        today = intr.index[-1].date()
        intr = intr[intr.index.date == today]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=intr.index, y=intr["Close"], name="Price", line=dict(width=2)))
        fig.add_hline(y=payload["snap"].prev_close, line_dash="dot",
                      annotation_text="Prev close", line_color="gray")
        colors = {"11:00 AM ET": "#2ca02c", "12:00 PM ET": "#ff7f0e", "4:00 PM ET": "#d62728"}
        for label, pred in payload["bundle"].targets.items():
            fig.add_hline(y=pred, line_dash="dash", line_color=colors.get(label, "blue"),
                          annotation_text=f"{label}: {fmt(pred)}")
        fig.update_layout(height=420, margin=dict(l=10, r=10, t=30, b=10),
                          yaxis_title="Price", xaxis_title="Time (ET)")
        st.plotly_chart(fig, use_container_width=True)


# ============================================================================
# PAGE: MODEL DIAGNOSTICS
# ============================================================================
elif page == "🔬 Model Diagnostics":
    st.title("🔬 Model Diagnostics")
    sel = st.selectbox("Select index", list(INDEX_TICKERS.keys()))
    payload = DATA[sel]
    if payload is None or payload["bundle"] is None:
        st.error("No model output available.")
    else:
        bundle = payload["bundle"]
        st.subheader("Per-model comparison")
        st.caption(
            "MAE/RMSE are time-series cross-validated, in **price units**. "
            "R² near/below 0 is expected — daily index returns are close to a "
            "random walk, so honest models barely beat 'no change'."
        )
        mdf = pd.DataFrame([{
            "Model": r.name,
            "Predicted Close": round(r.prediction, 2),
            "CV MAE": round(r.mae, 2),
            "CV RMSE": round(r.rmse, 2),
            "CV R²": round(r.r2, 4),
        } for r in bundle.per_model])
        st.dataframe(mdf, use_container_width=True, hide_index=True)

        # Ensemble weights
        st.subheader("Ensemble weights (inverse-MAE)")
        w = bundle.diagnostics["ensemble_weights"]
        wfig = go.Figure(go.Bar(x=list(w.keys()), y=list(w.values())))
        wfig.update_layout(height=300, margin=dict(l=10, r=10, t=10, b=10), yaxis_title="Weight")
        st.plotly_chart(wfig, use_container_width=True)
        st.info(f"**Ensemble predicted close: {fmt(bundle.ensemble_close)}**")

        # ANOVA
        st.subheader("ANOVA — feature significance (Type II)")
        st.caption("Ranks which engineered features significantly explain next-day returns. Lower PR(>F) = more significant.")
        if bundle.anova_table is not None:
            atab = bundle.anova_table.copy()
            atab = atab.sort_values("F", ascending=False)
            atab = atab.rename(columns={"PR(>F)": "p-value"})
            atab_display = atab[["sum_sq", "df", "F", "p-value"]].round(4)
            st.dataframe(atab_display, use_container_width=True)
        else:
            st.warning("Not enough data for ANOVA.")

        # Feature importances from Random Forest
        rf_res = next((r for r in bundle.per_model if r.name == "Random Forest"), None)
        if rf_res and "importances" in rf_res.extra:
            st.subheader("Random Forest feature importances")
            imp = rf_res.extra["importances"]
            imp_sorted = dict(sorted(imp.items(), key=lambda x: x[1], reverse=True))
            ifig = go.Figure(go.Bar(x=list(imp_sorted.values()), y=list(imp_sorted.keys()),
                                    orientation="h"))
            ifig.update_layout(height=400, margin=dict(l=10, r=10, t=10, b=10),
                               xaxis_title="Importance")
            st.plotly_chart(ifig, use_container_width=True)


# ============================================================================
# PAGE: ACCURACY TRACKER
# ============================================================================
elif page == "📊 Accuracy Tracker":
    st.title("📊 Accuracy Tracker")
    st.caption("How accurate have the predictions been once actual prices resolved?")

    # Resolve outstanding predictions against current actuals
    with st.expander("🔁 Resolve past predictions with latest actuals", expanded=False):
        st.write(
            "Use the latest available price as the realized 'actual' for any "
            "logged prediction whose target time has passed today. For prior "
            "days, the daily close is used."
        )
        if st.button("Resolve now"):
            updated = 0
            log = tracker.load_log()
            for name, payload in DATA.items():
                if payload is None:
                    continue
                snap = payload["snap"]
                hist = payload["hist"]
                today_str = now_et.strftime("%Y-%m-%d")
                for label, ttime in TARGET_TIMES.items():
                    # only resolve if that target time has passed
                    if now_et.time() >= ttime:
                        if label == "4:00 PM ET":
                            actual = float(hist["Close"].iloc[-1])
                        else:
                            actual = snap.last_price
                        updated += tracker.update_actual(name, label, actual, today_str)
            st.success(f"Resolved {updated} prediction rows.")

    metrics = tracker.compute_metrics()
    kalshi = tracker.kalshi_hit_rate()

    if metrics["n"] == 0:
        st.info(
            "No resolved predictions yet. Go to **Predictions → Log current "
            "predictions**, then come back after a target time has passed and "
            "click **Resolve now**."
        )
    else:
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Resolved", metrics["n"])
        c2.metric("MAE (pts)", fmt(metrics["mae"]))
        c3.metric("RMSE (pts)", fmt(metrics["rmse"]))
        c4.metric("MAPE %", fmt(metrics["mape"], 3))
        c5.metric("Directional %", fmt(metrics["directional_accuracy"], 1))

        st.markdown("---")
        st.subheader("🎯 Kalshi-style hit rate")
        st.metric("Correct side of prev close",
                  f"{fmt(kalshi['hit_rate'], 1)}%  (n={kalshi['n']})")

        st.markdown("---")
        st.subheader("Breakdown by index & target time")
        grp = tracker.metrics_by_group()
        if not grp.empty:
            grp["MAE"] = grp["MAE"].round(2)
            grp["MAPE"] = grp["MAPE"].round(3)
            grp["Directional %"] = grp["Directional %"].round(1)
            st.dataframe(grp, use_container_width=True, hide_index=True)

        st.markdown("---")
        st.subheader("📅 Last 10 days — correct vs. total predictions")
        st.caption(
            "Daily directional accuracy (did we call the correct side of the "
            "prior close?) for the 10 most recent days with resolved predictions."
        )
        last10 = tracker.last_n_days_summary(n_days=10)
        if last10.empty:
            st.info("No resolved predictions in the last 10 days yet.")
        else:
            overall_correct = int(last10["Correct"].sum())
            overall_total = int(last10["Total"].sum())
            overall_acc = overall_correct / overall_total * 100.0 if overall_total else 0.0

            lc1, lc2 = st.columns([1, 2])
            with lc1:
                st.metric(
                    "10-day accuracy",
                    f"{overall_acc:.1f}%",
                    f"{overall_correct}/{overall_total} correct",
                )
                disp = last10.copy()
                disp["Correct / Total"] = disp["Correct"].astype(str) + " / " + disp["Total"].astype(str)
                st.dataframe(
                    disp[["Date", "Correct / Total", "Accuracy %"]],
                    use_container_width=True, hide_index=True,
                )
            with lc2:
                bfig = go.Figure(go.Bar(
                    x=last10["Date"], y=last10["Accuracy %"],
                    text=last10["Correct"].astype(str) + "/" + last10["Total"].astype(str),
                    textposition="outside",
                    marker_color=["#2ca02c" if a >= 50 else "#d62728" for a in last10["Accuracy %"]],
                ))
                bfig.add_hline(y=50, line_dash="dot", line_color="gray",
                               annotation_text="coin-flip (50%)")
                bfig.update_layout(height=340, margin=dict(l=10, r=10, t=10, b=10),
                                   yaxis_title="Daily accuracy %", yaxis_range=[0, 105])
                st.plotly_chart(bfig, use_container_width=True)

        st.markdown("---")
        st.subheader("💰 Projected investment value (if you traded the predictions)")
        st.caption(
            "Simulates a Kalshi-style binary bankroll: each resolved prediction "
            "is one contract; a fixed fraction of capital is risked per day and "
            "compounds. Adjust the assumptions to match your actual sizing."
        )

        sc1, sc2, sc3, sc4 = st.columns(4)
        start_cap = sc1.number_input("Starting capital ($)", min_value=10.0,
                                     value=1000.0, step=100.0)
        stake_pct = sc2.slider("Stake per day (% of bankroll)", min_value=1, max_value=100,
                               value=10) / 100.0
        kalshi_px = sc3.slider("Avg contract price ($)", min_value=0.05, max_value=0.95,
                               value=0.50, step=0.05,
                               help="Cost per Kalshi contract. 0.50 = even-odds market.")
        payout = sc4.number_input("Payout if correct ($)", min_value=0.10, value=1.00, step=0.10)

        sim = tracker.simulate_investment(
            starting_capital=start_cap, stake_fraction=stake_pct,
            kalshi_price=kalshi_px, payout=payout, n_days=10,
        )

        if sim["n_days"] == 0:
            st.info("No resolved predictions to simulate yet.")
        else:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Starting", f"${sim['starting_capital']:,.2f}")
            m2.metric("Ending (projected)", f"${sim['ending_capital']:,.2f}",
                      f"{sim['total_return_pct']:+.1f}%")
            m3.metric("Trades", sim["n_trades"])
            m4.metric("Win rate", f"{fmt(sim['win_rate'], 1)}%")

            curve = sim["curve"]
            efig = go.Figure()
            efig.add_trace(go.Scatter(
                x=curve["Date"], y=curve["Capital"],
                mode="lines+markers", name="Capital",
                line=dict(width=2, color="#2ca02c"), fill="tozeroy",
            ))
            efig.add_hline(y=sim["starting_capital"], line_dash="dot", line_color="gray",
                           annotation_text="starting capital")
            efig.update_layout(height=360, margin=dict(l=10, r=10, t=10, b=10),
                               yaxis_title="Projected value ($)", xaxis_title="Date")
            st.plotly_chart(efig, use_container_width=True)

            with st.expander("Per-day equity table"):
                st.dataframe(curve, use_container_width=True, hide_index=True)

            st.caption(
                "⚠️ Projection only. Assumes you could fill every contract at the "
                "chosen price with the shown payout. Real Kalshi prices move with "
                "market probability and include fees/slippage — actual results "
                "will differ. Past accuracy does not guarantee future returns."
            )

        # Accuracy over time
        st.markdown("---")
        st.subheader("Error over time")
        log = tracker.load_log().dropna(subset=["actual_price"])
        if not log.empty:
            log["trade_date"] = pd.to_datetime(log["trade_date"])
            ts = log.groupby("trade_date")["pct_error"].mean().reset_index()
            tfig = go.Figure(go.Scatter(x=ts["trade_date"], y=ts["pct_error"],
                                        mode="lines+markers"))
            tfig.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10),
                               yaxis_title="Mean abs % error", xaxis_title="Date")
            st.plotly_chart(tfig, use_container_width=True)


# ============================================================================
# PAGE: PREDICTION LOG
# ============================================================================
elif page == "📜 Prediction Log":
    st.title("📜 Prediction Log")
    log = tracker.load_log()
    st.caption(f"{len(log)} total records. Newest first.")
    st.dataframe(log.iloc[::-1], use_container_width=True, hide_index=True)
    if not log.empty:
        st.download_button("⬇️ Download CSV", log.to_csv(index=False),
                           "predictions_log.csv", "text/csv")


# ============================================================================
# PAGE: HOW IT WORKS
# ============================================================================
else:
    st.title("ℹ️ How it works")
    st.markdown(
        """
### Data
Live and historical OHLCV data is pulled from Yahoo Finance via `yfinance`
for `^DJI` (DOW), `^GSPC` (S&P 500), and `^NDX` (Nasdaq-100). All timestamps
are normalized to **US/Eastern** because the prediction targets and Kalshi
index markets are defined in ET.

### Features
From daily data we engineer momentum (`mom_3`, `mom_10`), lagged returns
(`ret_1d`, `ret_2d`, `ret_5d`), the overnight **gap**, intraday range,
distance from moving averages, rolling **volatility**, and a day-of-week
calendar effect.

### Models
We fit and cross-validate (time-series split) a suite of models, **all
predicting the next-day log return** (a stationary target) which is then
converted back to a price using the latest close as the anchor:

- **Linear Regression** — single strongest predictor (baseline)
- **Multivariate Regression (OLS)** — full feature set via `statsmodels`
- **ANOVA** — Type-II F-tests ranking feature significance
- **Ridge / Lasso** — regularized linear models (reduce overfitting)
- **Random Forest** & **Gradient Boosting** — nonlinear, best-fit ML
- **Ensemble** — inverse-MAE weighted blend of all the above

The 4 PM target is the predicted **daily close**. The 11 AM and 12 PM targets
combine the model's expected move scaled by the empirical intraday-completion
ratio with the move already realized in the live session.

### Honesty about predictability
Daily index returns are very close to a **random walk**. You should expect
R² near or slightly below zero and MAEs around a typical daily move. The real
edge for Kalshi-style markets comes from **directional accuracy** and
**calibration**, which the Accuracy Tracker measures over time.

### Kalshi use
The **Trade Signals** table maps each prediction to a YES/NO above/below the
previous close with a confidence derived from the predicted move relative to
typical daily volatility. Log predictions daily, resolve them after the target
times, and watch the directional hit rate to judge real-world edge.
"""
    )
