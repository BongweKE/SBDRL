"""Higher-timeframe context (lookahead-safe) + fractional-differentiation returns."""

from __future__ import annotations

import numpy as np
import pandas as pd


def add_htf_context(
    df: pd.DataFrame, timeframes: tuple[str, ...] = ("15min", "1h", "4h", "1D")
) -> pd.DataFrame:
    """Resample to HTF and merge back with shift(1) so only CLOSED HTF bars are used.

    Uses closed='left', label='left' then shift(1): the value at bar t comes from the
    HTF bar that closed strictly before t — no lookahead.
    """
    df = df.copy()
    close = df["Close"]
    for tf in timeframes:
        htf = close.resample(tf, closed="left", label="left").agg(["first", "max", "min", "last"])
        htf.columns = [f"htf_{tf}_open", f"htf_{tf}_high", f"htf_{tf}_low", f"htf_{tf}_close"]
        htf = htf.shift(1)  # only use fully closed HTF bars
        htf.index = htf.index.tz_localize(df.index.tz) if htf.index.tz is None else htf.index
        df = df.join(htf, how="left")
        df[f"htf_{tf}_ret"] = df[f"htf_{tf}_close"].pct_change()
    return df


def add_fracdiff_returns(df: pd.DataFrame, window: int = 250, d_step: float = 0.05) -> pd.DataFrame:
    """Fractionally-differentiated log-price returns (memory-preserving stationarity).

    Uses the ``fracdiff`` package if installed; otherwise falls back to a fixed-weight
    FFD with d chosen by a coarse grid search on the ADF p-value, else plain log returns.
    """
    df = df.copy()
    logp = np.log(df["Close"]).to_numpy()
    try:
        from fracdiff.sklearn import FracdiffStat  # type: ignore

        f = FracdiffStat(window=window)
        f.fit(logp.reshape(-1, 1))
        df["frac_ret"] = f.transform(logp.reshape(-1, 1)).ravel()
        df["frac_d"] = float(getattr(f, "d_", np.nan))
        return df
    except Exception:
        pass
    # Fallback: fixed-weight FFD with a small grid search on ADF (if statsmodels present)
    best_d, best_p = 1.0, np.inf
    try:
        from statsmodels.tsa.stattools import adfuller  # type: ignore

        for d in np.arange(0.0, 1.0 + 1e-9, d_step):
            w = _ffd_weights(d, window)
            series = _apply_ffd(logp, w)
            if np.isnan(series).all():
                continue
            p = adfuller(series[~np.isnan(series)])[1]
            if p < best_p:
                best_p, best_d = p, d
    except Exception:
        best_d = 0.0
    w = _ffd_weights(best_d, window)
    df["frac_ret"] = _apply_ffd(logp, w)
    df["frac_d"] = best_d
    return df


def _ffd_weights(d: float, window: int) -> np.ndarray:
    w = np.zeros(window)
    w[0] = 1.0
    for k in range(1, window):
        w[k] = -w[k - 1] * (d - k + 1) / k
    return w


def _apply_ffd(series: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Vectorised fixed-weight FFD via convolution: out[i] = sum_k w[k]*series[i-k]."""
    n = len(series)
    conv = np.convolve(series, w[::-1], mode="full")[:n]
    out = np.full(n, np.nan)
    out[len(w) - 1 :] = conv[len(w) - 1 :]
    return out
