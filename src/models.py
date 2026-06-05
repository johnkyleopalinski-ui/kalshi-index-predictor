"""
models.py
---------
Statistical and machine-learning models for predicting index spot prices
at specific intraday target times (11:00, 12:00, 16:00 ET).

Models implemented (as requested):
    * Linear Regression          (single-feature OLS baseline)
    * Multivariate Regression    (statsmodels OLS, multi-feature)
    * ANOVA                       (feature significance F-tests)
    * Ridge / Lasso              (regularized linear models)
    * Random Forest + Gradient Boosting (best-fit nonlinear ML)
    * Ensemble                    (blended prediction)

Prediction approach
--------------------
For each target time we model the *return from the previous close to the
price at that target time*, learned from historical daily features. The
intraday session is mapped to a fraction-of-day feature so the same feature
matrix can produce 11AM / 12PM / 4PM forecasts. The 4PM target is the daily
close (the fullest, most learnable signal); 11AM and 12PM are derived by
scaling the predicted close-move by the empirical intraday completion ratio,
then refined with live intraday data when available.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import TimeSeriesSplit

import statsmodels.api as sm
from statsmodels.formula.api import ols
from statsmodels.stats.anova import anova_lm

# Empirically, by ~11:00 ET roughly 45% of the day's net move is realized,
# by ~12:00 ET roughly 60%, and 100% by the 16:00 close. These are used as
# priors and are continuously corrected by live intraday data in the app.
INTRADAY_COMPLETION = {
    "11:00 AM ET": 0.45,
    "12:00 PM ET": 0.60,
    "4:00 PM ET": 1.00,
}

FEATURE_COLS = [
    "ret_1d", "ret_2d", "ret_5d", "gap", "range_pct",
    "mom_3", "mom_10", "dist_sma5", "dist_sma20",
    "vol_5", "vol_10", "dow",
]


@dataclass
class ModelResult:
    name: str
    prediction: float            # predicted close price
    mae: float                   # cross-validated MAE (price units)
    rmse: float
    r2: float
    extra: Dict = field(default_factory=dict)


@dataclass
class PredictionBundle:
    index_name: str
    prev_close: float
    last_price: float
    per_model: List[ModelResult]
    ensemble_close: float
    targets: Dict[str, float]    # time-label -> predicted price
    anova_table: Optional[pd.DataFrame] = None
    diagnostics: Dict = field(default_factory=dict)


def _prepare_training(features: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """
    Build supervised dataset.

    IMPORTANT (stationarity): we do NOT predict the absolute price level —
    that is non-stationary and unlearnable from return/volatility features.
    Instead the target is the NEXT-DAY *log return* (close-to-close). The
    predicted return is converted back to a price level at inference time
    using the current/previous close as the anchor. This keeps the target
    stationary and the model well-conditioned.
    """
    df = features.copy()
    df["next_close"] = df["close"].shift(-1)
    df["target_ret"] = np.log(df["next_close"] / df["close"])
    df = df.dropna(subset=FEATURE_COLS + ["target_ret"])
    X = df[FEATURE_COLS]
    y = df["target_ret"]
    return X, y


def _cv_score(model, X: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """Time-series cross-validation -> (MAE, RMSE, R2)."""
    if len(X) < 30:
        model.fit(X, y)
        pred = model.predict(X)
        mae = mean_absolute_error(y, pred)
        rmse = float(np.sqrt(mean_squared_error(y, pred)))
        ss_res = np.sum((y - pred) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        r2 = 1 - ss_res / ss_tot if ss_tot else 0.0
        return mae, rmse, r2

    tscv = TimeSeriesSplit(n_splits=5)
    maes, rmses, r2s = [], [], []
    for tr, te in tscv.split(X):
        model.fit(X[tr], y[tr])
        pred = model.predict(X[te])
        maes.append(mean_absolute_error(y[te], pred))
        rmses.append(np.sqrt(mean_squared_error(y[te], pred)))
        ss_res = np.sum((y[te] - pred) ** 2)
        ss_tot = np.sum((y[te] - np.mean(y[te])) ** 2)
        r2s.append(1 - ss_res / ss_tot if ss_tot else 0.0)
    return float(np.mean(maes)), float(np.mean(rmses)), float(np.mean(r2s))


def run_anova(features: pd.DataFrame) -> Optional[pd.DataFrame]:
    """
    ANOVA on the multivariate OLS model to rank feature significance.
    Returns the Type-II ANOVA table (sum_sq, df, F, PR(>F)).
    """
    X, y = _prepare_training(features)
    if len(X) < 20:
        return None
    data = X.copy()
    data["y"] = y.values  # y is next-day log return
    formula = "y ~ " + " + ".join(FEATURE_COLS)
    try:
        model = ols(formula, data=data).fit()
        table = anova_lm(model, typ=2)
        return table
    except Exception:
        return None


def _ret_to_price(pred_ret: float, anchor: float) -> float:
    """Convert a predicted log-return back to a price level."""
    return float(anchor * np.exp(pred_ret))


def _price_metrics_from_ret(mae_ret: float, rmse_ret: float, anchor: float) -> tuple[float, float]:
    """Approximate price-unit MAE/RMSE from return-unit errors (× anchor)."""
    return mae_ret * anchor, rmse_ret * anchor


def fit_all_models(features: pd.DataFrame, anchor_price: float) -> List[ModelResult]:
    """
    Fit every model on stationary log-returns and return cross-validated
    metrics plus a price prediction (return converted back to a level using
    `anchor_price`, which is the most recent/previous close).
    """
    X, y = _prepare_training(features)
    if len(X) < 20:
        return []

    Xv = X.values
    yv = y.values

    scaler = StandardScaler().fit(Xv)
    Xs = scaler.transform(Xv)

    # The "live" feature row = most recent fully-formed feature vector
    live_feat = features[FEATURE_COLS].dropna().iloc[[-1]].values
    live_scaled = scaler.transform(live_feat)

    results: List[ModelResult] = []

    def finalize(name, model, X_train, x_live, mae_r, rmse_r, r2, extra=None):
        pred_ret = float(model.predict(x_live)[0])
        price = _ret_to_price(pred_ret, anchor_price)
        mae_p, rmse_p = _price_metrics_from_ret(mae_r, rmse_r, anchor_price)
        return ModelResult(name, price, mae_p, rmse_p, r2, extra=extra or {})

    # 1) Simple Linear Regression (strongest single predictor: ret_1d)
    lr_simple = LinearRegression()
    idx = FEATURE_COLS.index("ret_1d")
    mae, rmse, r2 = _cv_score(lr_simple, Xv[:, [idx]], yv)
    lr_simple.fit(Xv[:, [idx]], yv)
    results.append(finalize("Linear Regression", lr_simple, Xv[:, [idx]], live_feat[:, [idx]], mae, rmse, r2))

    # 2) Multivariate / Multiple Regression (statsmodels OLS, all features)
    Xc = sm.add_constant(Xv)
    ols_model = sm.OLS(yv, Xc).fit()
    live_c = sm.add_constant(live_feat, has_constant="add")
    pred_ret_ols = float(ols_model.predict(live_c)[0])
    mae, rmse, r2 = _cv_score(LinearRegression(), Xv, yv)
    mae_p, rmse_p = _price_metrics_from_ret(mae, rmse, anchor_price)
    results.append(ModelResult(
        "Multivariate Regression (OLS)", _ret_to_price(pred_ret_ols, anchor_price),
        mae_p, rmse_p, r2,
        extra={"adj_r2": float(ols_model.rsquared_adj),
               "fvalue": float(ols_model.fvalue),
               "f_pvalue": float(ols_model.f_pvalue)},
    ))

    # 3) Ridge
    ridge = Ridge(alpha=1.0)
    mae, rmse, r2 = _cv_score(ridge, Xs, yv)
    ridge.fit(Xs, yv)
    results.append(finalize("Ridge Regression", ridge, Xs, live_scaled, mae, rmse, r2))

    # 4) Lasso
    lasso = Lasso(alpha=0.001, max_iter=10000)
    mae, rmse, r2 = _cv_score(lasso, Xs, yv)
    lasso.fit(Xs, yv)
    results.append(finalize("Lasso Regression", lasso, Xs, live_scaled, mae, rmse, r2))

    # 5) Random Forest
    rf = RandomForestRegressor(n_estimators=300, max_depth=6, random_state=42, n_jobs=-1)
    mae, rmse, r2 = _cv_score(rf, Xv, yv)
    rf.fit(Xv, yv)
    importances = dict(zip(FEATURE_COLS, rf.feature_importances_.tolist()))
    results.append(finalize("Random Forest", rf, Xv, live_feat, mae, rmse, r2,
                            extra={"importances": importances}))

    # 6) Gradient Boosting
    gb = GradientBoostingRegressor(n_estimators=200, max_depth=3, learning_rate=0.03, random_state=42)
    mae, rmse, r2 = _cv_score(gb, Xv, yv)
    gb.fit(Xv, yv)
    results.append(finalize("Gradient Boosting", gb, Xv, live_feat, mae, rmse, r2))

    return results


def build_prediction(index_name: str,
                     features: pd.DataFrame,
                     prev_close: float,
                     last_price: float) -> Optional[PredictionBundle]:
    """
    Full pipeline: fit models, blend, derive intraday targets, run ANOVA.
    Ensemble weights models inversely by their cross-validated MAE.
    """
    results = fit_all_models(features, anchor_price=last_price)
    if not results:
        return None

    # Inverse-MAE weighting (more accurate models get more weight)
    weights = np.array([1.0 / (r.mae + 1e-9) for r in results])
    weights /= weights.sum()
    ensemble_close = float(np.sum(weights * np.array([r.prediction for r in results])))

    # Predicted full-day net move (from previous close to predicted close)
    full_move = ensemble_close - prev_close

    # Intraday targets. The ensemble close anchors the 4PM target. For the
    # 11AM / 12PM targets we combine: (a) the model's expected net move scaled
    # by the empirical intraday completion ratio, and (b) the move already
    # realized this session (last_price - prev_close), which carries real
    # information once the session is underway.
    realized_move = last_price - prev_close
    targets: Dict[str, float] = {}
    for label, ratio in INTRADAY_COMPLETION.items():
        if label == "4:00 PM ET":
            targets[label] = ensemble_close
        else:
            model_expect = prev_close + full_move * ratio
            realized_expect = prev_close + realized_move
            # Early in the day trust the model more; later trust realized move.
            w_real = min(0.7, max(0.3, ratio))
            blend = (1 - w_real) * model_expect + w_real * realized_expect
            targets[label] = float(blend)

    anova_table = run_anova(features)

    diagnostics = {
        "ensemble_weights": dict(zip([r.name for r in results], weights.tolist())),
        "full_day_move": full_move,
        "realized_move": realized_move,
    }

    return PredictionBundle(
        index_name=index_name,
        prev_close=prev_close,
        last_price=last_price,
        per_model=results,
        ensemble_close=ensemble_close,
        targets=targets,
        anova_table=anova_table,
        diagnostics=diagnostics,
    )
