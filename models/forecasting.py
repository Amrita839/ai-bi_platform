"""Time-series forecasting with lag features + XGBoost.

Old version predicted the *same row* five times, so every "future" value was
identical. This version builds a real series (aggregated by a date column if
one exists, otherwise in row order) and forecasts recursively.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, r2_score
from xgboost import XGBRegressor

from core.theme import ACCENT, MUTED, style_fig

FREQS = {"Daily": "D", "Weekly": "W", "Monthly": "MS", "Quarterly": "QS"}


def build_series(df: pd.DataFrame, target: str, date_col: str | None, freq: str, agg: str) -> pd.Series:
    if date_col:
        d = df[[date_col, target]].copy()
        d[date_col] = pd.to_datetime(d[date_col], errors="coerce", format="mixed")
        d = d.dropna(subset=[date_col])
        s = d.set_index(date_col)[target].resample(FREQS[freq]).agg(agg)
        return s.fillna(0) if agg in ("sum", "count") else s.interpolate()
    s = df[target].reset_index(drop=True).astype(float).interpolate()
    s.index = pd.RangeIndex(1, len(s) + 1, name="Period")
    return s


def _features(values: np.ndarray, n_lags: int):
    X, y = [], []
    for i in range(n_lags, len(values)):
        X.append(np.r_[values[i - n_lags:i], i])
        y.append(values[i])
    return np.array(X), np.array(y)


def run_forecasting(series: pd.Series, horizon: int = 6) -> dict:
    values = series.astype(float).values
    n = len(values)
    if n < 8:
        return {"success": False, "error": f"Need at least 8 periods to forecast, found {n}. "
                                              "Try a finer frequency (e.g. weekly instead of monthly)."}

    n_lags = int(min(6, max(2, n // 4)))
    X, y = _features(values, n_lags)
    test_size = max(2, min(horizon, len(y) // 4))

    model = XGBRegressor(n_estimators=300, max_depth=3, learning_rate=0.05, random_state=42)
    model.fit(X[:-test_size], y[:-test_size])
    pred_test = model.predict(X[-test_size:])
    mae = float(mean_absolute_error(y[-test_size:], pred_test))
    mape = float(mean_absolute_percentage_error(y[-test_size:], pred_test)) if np.all(y[-test_size:] != 0) else None

    # baseline: repeat last value. Tells the user whether the model adds anything.
    naive_mae = float(mean_absolute_error(y[-test_size:], values[n - test_size - 1:n - 1]))

    # refit on everything and roll forward
    model.fit(X, y)
    hist = list(values)
    future = []
    for step in range(horizon):
        x = np.r_[hist[-n_lags:], len(hist)]
        p = float(model.predict(x.reshape(1, -1))[0])
        future.append(p)
        hist.append(p)

    # residual-based band
    resid_sd = float(np.std(y[-test_size:] - pred_test)) or float(np.std(values)) * 0.1
    band = [resid_sd * 1.28 * np.sqrt(i + 1) for i in range(horizon)]

    if isinstance(series.index, pd.DatetimeIndex):
        freq = pd.infer_freq(series.index) or series.index.freqstr or "MS"
        future_idx = pd.date_range(series.index[-1], periods=horizon + 1, freq=freq)[1:]
    else:
        future_idx = pd.RangeIndex(n + 1, n + horizon + 1)

    return {
        "success": True,
        "history": series,
        "forecast": pd.Series(future, index=future_idx),
        "lower": pd.Series(np.array(future) - band, index=future_idx),
        "upper": pd.Series(np.array(future) + band, index=future_idx),
        "test_index": series.index[-test_size:],
        "test_pred": pred_test,
        "mae": round(mae, 2),
        "r2": round(float(r2_score(y[-test_size:], pred_test)), 3),
        "mape": None if mape is None else round(mape * 100, 1),
        "naive_mae": round(naive_mae, 2),
        "n_lags": n_lags,
    }


def get_forecast_fig(r: dict, label: str) -> go.Figure:
    h, f = r["history"], r["forecast"]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=list(r["upper"].index) + list(r["lower"].index[::-1]),
                             y=list(r["upper"].values) + list(r["lower"].values[::-1]),
                             fill="toself", fillcolor="rgba(47,75,110,0.10)", line=dict(width=0), mode="lines",
                             hoverinfo="skip", name="80% range"))
    fig.add_trace(go.Scatter(x=h.index, y=h.values, name="Actual", mode="lines",
                             line=dict(color="#1C1B19", width=1.8)))
    fig.add_trace(go.Scatter(x=r["test_index"], y=r["test_pred"], name="Back-test", mode="lines",
                             line=dict(color=MUTED, width=1.4, dash="dot")))
    fig.add_trace(go.Scatter(x=[h.index[-1], *f.index], y=[h.values[-1], *f.values], name="Forecast",
                             mode="lines+markers", line=dict(color=ACCENT, width=2.2), marker=dict(size=5)))
    fig.update_yaxes(title_text=label)
    return style_fig(fig, height=400)


def driver_importance(df: pd.DataFrame, target: str) -> pd.DataFrame | None:
    """Which other numeric columns move with the target (for context)."""
    num = df.select_dtypes(include=[np.number])
    feats = [c for c in num.columns if c != target and num[c].nunique() > 1]
    if not feats or len(df) < 20:
        return None
    model = XGBRegressor(n_estimators=200, max_depth=3, random_state=42)
    model.fit(num[feats].fillna(0), num[target].fillna(0))
    return (pd.DataFrame({"Feature": feats, "Importance": model.feature_importances_})
            .sort_values("Importance", ascending=True))
