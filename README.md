# 📈 Kalshi Index Predictor

A live market-prediction dashboard for the **Dow Jones (DOW)**, **S&P 500**,
and **Nasdaq-100** that forecasts each index's spot price at **11:00 AM**,
**12:00 PM**, and **4:00 PM ET** using a suite of statistical and machine-
learning models. Built to support daily **Kalshi** index trades, with a
built-in **accuracy tracker** that scores every prediction against reality.

![status](https://img.shields.io/badge/streamlit-ready-brightgreen) ![license](https://img.shields.io/badge/license-MIT-blue)

---

## ✨ Features

- **Live data** for `^DJI`, `^GSPC`, `^NDX` via Yahoo Finance (`yfinance`), normalized to US/Eastern.
- **Multiple models**, all cross-validated on stationary log-returns:
  - Linear Regression (baseline)
  - **Multivariate / Multiple Regression** (statsmodels OLS)
  - **ANOVA** feature-significance testing (Type-II F-tests)
  - Ridge & Lasso (regularized)
  - Random Forest & Gradient Boosting (nonlinear best-fit)
  - **Inverse-MAE weighted ensemble**
- **11 AM / 12 PM / 4 PM ET** spot-price targets per index.
- **Kalshi trade signals** — YES/NO above/below prior close with confidence.
- **Accuracy tracker** — MAE, RMSE, MAPE, **directional accuracy**, and a
  Kalshi-style **hit rate**, broken down by index and target time, with
  error-over-time charts.
- **Last-10-days view** — daily correct/total prediction ratio with an
  accuracy bar chart vs. the 50% coin-flip line.
- **Investment projector** — simulates a compounding Kalshi-style bankroll
  (adjustable starting capital, daily stake %, contract price, payout) and
  charts the projected equity curve based on your historical hit rate.
- **Prediction log** with CSV export.

---

## 🗂️ Project structure

```
kalshi-index-predictor/
├── app.py                  # Streamlit dashboard (entry point)
├── requirements.txt
├── README.md
├── LICENSE
├── .gitignore
├── .streamlit/
│   └── config.toml         # theme + server config
├── src/
│   ├── data_fetcher.py     # live + historical data, feature engineering
│   ├── models.py           # all models, ANOVA, ensemble, target logic
│   └── tracker.py          # prediction logging + accuracy metrics
└── data/
    └── predictions_log.csv # generated at runtime (gitignored)
```

---

## 🚀 Run locally

```bash
git clone https://github.com/<your-username>/kalshi-index-predictor.git
cd kalshi-index-predictor
python -m venv .venv && source .venv/bin/activate   # optional
pip install -r requirements.txt
streamlit run app.py
```

Open http://localhost:8501.

> **Want to preview the tracker with sample data?** Run
> `python seed_demo.py` once to populate 10 days of synthetic predictions
> (~63% accuracy) so the **Last 10 days** and **Investment projector**
> sections are populated immediately. Delete `data/predictions_log.csv` to
> reset to a clean slate.

---

## ☁️ Deploy on Streamlit Community Cloud

1. Push this repo to **GitHub** (public or private).
2. Go to [share.streamlit.io](https://share.streamlit.io) → **New app**.
3. Pick your repo/branch and set **Main file path** to `app.py`.
4. Click **Deploy**. Streamlit installs `requirements.txt` automatically.

> **Note on persistence:** the accuracy log is a CSV inside the container, so
> it resets on redeploy/restart. For durable history, point
> `tracker.PREDICTIONS_PATH` at an external store (e.g. a Google Sheet,
> Supabase, or S3) — the tracker functions are isolated to make this swap easy.

---

## 🧠 How predictions work

1. Daily OHLCV → engineered features (returns, gap, momentum, volatility,
   MA distance, day-of-week).
2. Each model predicts the **next-day log return** (a stationary target),
   which is converted back to a price using the latest close as the anchor.
   *(Predicting the raw price level directly is non-stationary and unreliable —
   this design choice is deliberate.)*
3. The **4 PM** target is the predicted daily close. **11 AM / 12 PM** targets
   blend the model's expected move (scaled by an empirical intraday-completion
   ratio) with the move already realized in the live session.
4. **ANOVA** ranks which features significantly drive returns.
5. The **ensemble** blends all models, weighted by inverse cross-validated MAE.

---

## 📊 Using it for Kalshi

- Open **🎯 Predictions** each morning and click **Log current predictions**.
- After 11 AM / 12 PM / 4 PM ET, open **📊 Accuracy Tracker → Resolve now**.
- Watch **Directional %** and the **Kalshi hit rate** accumulate — these tell
  you whether the model has real edge on the above/below markets.
- Use the **Last 10 days** table and the **Investment projector** to see your
  daily correct/total ratio and a projected bankroll curve if you had traded
  every signal. Tune the stake %, contract price, and payout to match how you
  actually size Kalshi positions.

> The projector is a back-of-envelope simulation: it assumes you can fill every
> contract at the chosen price/payout and ignores fees and slippage. Treat it
> as directional intuition, not a guaranteed return.

---

## ⚠️ Disclaimer

This project is for **research and educational purposes only** and is **not
financial advice**. Daily index returns are close to a random walk; expect
modest predictability. Trade at your own risk.

## 📄 License

MIT — see [LICENSE](LICENSE).
