"""Higher-timeframe context (lookahead-safe) + fractional-differentiation returns."""

from __future__ import annotations

import numpy as np
import pandas as pd


def add_htf_context(
    df: pd.DataFrame, timeframes: tuple[str, ...] = ("15min", "1h", "4h", "1D")
) -> pd.DataFrame:
    """Resample to HTF and merge back with ``merge_asof`` so only CLOSED HTF bars are used.

    Uses closed='left', label='left' then shift(1): the value at bar t comes from the HTF
    bar that closed at or strictly before t — no lookahead. The merge is ``merge_asof``
    (direction='backward') on the shifted HTF frame, so HTF columns are populated on ~100%
    of 1-min bars (the old exact-index ``join`` left them NaN except on HTF boundary bars,
    ~93-99% NaN — ROUND5 P0-1).
    """
    df = df.copy()
    close = df["Close"]
    ts_col = "_sbdrl_ts"
    base = df.reset_index()
    base = base.rename(columns={base.columns[0]: ts_col})
    base = base.sort_values(ts_col).reset_index(drop=True)
    for tf in timeframes:
        htf = close.resample(tf, closed="left", label="left").agg(["first", "max", "min", "last"])
        htf.columns = [f"htf_{tf}_open", f"htf_{tf}_high", f"htf_{tf}_low", f"htf_{tf}_close"]
        htf = htf.shift(1)  # only use fully closed HTF bars
        # drop HTF bins that contain no 1-min bars (overnight/weekend gaps): they carry
        # no information and would otherwise propagate NaN through the asof merge
        htf = htf.dropna(subset=[f"htf_{tf}_close"])
        if htf.index.tz is None and df.index.tz is not None:
            htf.index = htf.index.tz_localize(df.index.tz)
        elif htf.index.tz is not None and df.index.tz is None:
            htf.index = htf.index.tz_localize("UTC").tz_localize(None)
        h = htf.reset_index()
        h_ts = f"_sbdrl_htf_ts_{tf}"
        h = h.rename(columns={h.columns[0]: h_ts})
        h = h.sort_values(h_ts)
        base = pd.merge_asof(base, h, left_on=ts_col, right_on=h_ts, direction="backward")
        base = base.drop(columns=[h_ts])
        base[f"htf_{tf}_ret"] = base[f"htf_{tf}_close"].pct_change()
    out = base.set_index(ts_col)
    out.index.name = df.index.name
    return out[list(df.columns) + [c for c in out.columns if c not in df.columns]]


def add_fracdiff_returns(df: pd.DataFrame, window: int = 250, d: float = 0.4) -> pd.DataFrame:
    """Fractionally-differentiated log-price returns (memory-preserving stationarity).

    Fixed-weight FFD with the order ``d`` pinned by config (default 0.4). The previous
    version grid-searched ``d`` by ADF over the FULL sample (mild cross-time leakage) and
    the ``fracdiff`` package did the same; now ``d`` is a config constant (ROUND5 P0-1).
    """
    df = df.copy()
    logp = np.log(df["Close"]).to_numpy()
    w = _ffd_weights(d, window)
    df["frac_ret"] = _apply_ffd(logp, w)
    df["frac_d"] = float(d)
    return df


def add_overnight_features(df: pd.DataFrame) -> pd.DataFrame:
    """Overnight range / gap in ATR units vs the PREVIOUS session (W15-a4, item 3).

    Previous-session high/low/close come from segment-level aggregates shifted by one
    segment (``session_segments`` from microstructure.py — Session_Asian/London/NY
    flags, fallback UTC date), so at bar t only COMPLETED prior segments contribute —
    strictly causal. Emits ``prev_sess_high/low/close`` (raw levels — add to
    ``train.DROP_COLS``) plus the scale-free ``overnight_range_atr``,
    ``gap_open_atr = (open - prev_sess_close)/ATR``, ``dist_onh_atr`` (distance to the
    overnight high) and ``dist_onl_atr`` (distance to the overnight low). When no ATR
    column is present the raw-point versions are emitted instead.
    """
    from sbdrl.features.microstructure import session_segments

    df = df.copy()
    seg = session_segments(df)
    h, l, c, o = df["High"], df["Low"], df["Close"], df["Open"]
    # segment-level aggregates, then shifted by ONE segment = previous (completed) session
    prev_h = h.groupby(seg).max().shift(1)
    prev_l = l.groupby(seg).min().shift(1)
    prev_c = c.groupby(seg).last().shift(1)
    df["prev_sess_high"] = seg.map(prev_h)
    df["prev_sess_low"] = seg.map(prev_l)
    df["prev_sess_close"] = seg.map(prev_c)
    if "ATR" in df.columns:
        atr = df["ATR"].replace(0, np.nan)
        df["overnight_range_atr"] = (df["prev_sess_high"] - df["prev_sess_low"]) / atr
        df["gap_open_atr"] = (o - df["prev_sess_close"]) / atr
        df["dist_onh_atr"] = (df["prev_sess_high"] - c) / atr
        df["dist_onl_atr"] = (c - df["prev_sess_low"]) / atr
    else:
        df["overnight_range_atr"] = df["prev_sess_high"] - df["prev_sess_low"]
        df["gap_open_atr"] = o - df["prev_sess_close"]
        df["dist_onh_atr"] = df["prev_sess_high"] - c
        df["dist_onl_atr"] = c - df["prev_sess_low"]
    return df


def _ffd_weights(d: float, window: int) -> np.ndarray:
    """FFD weights w[0]=1, w[k] = -w[k-1]*(d-k+1)/k. w[0] loads the CURRENT bar and the
    weights decay into the past (|w[k]| decreasing for 0 < d < 1)."""
    w = np.zeros(window)
    w[0] = 1.0
    for k in range(1, window):
        w[k] = -w[k - 1] * (d - k + 1) / k
    return w


def _apply_ffd(series: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Vectorised fixed-weight FFD: out[i] = sum_k w[k]*series[i-k] (causal — past only).

    np.convolve(series, w, 'full')[i] == sum_k w[k]*series[i-k]; the old code convolved
    with w[::-1], which time-mirrored the weights (ROUND5 P0-1, review B2).
    """
    n = len(series)
    conv = np.convolve(series, w, mode="full")[:n]
    out = np.full(n, np.nan)
    out[len(w) - 1 :] = conv[len(w) - 1 :]
    return out
