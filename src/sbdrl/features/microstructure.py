"""Microstructure / price-action features on 1-minute bars (no lookahead)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _atr(df: pd.DataFrame, window: int = 14) -> pd.Series:
    h, l, c = df["High"], df["Low"], df["Close"]
    prev_c = c.shift(1)
    tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    return tr.rolling(window).mean()


def add_microstructure_features(
    df: pd.DataFrame, atr_window: int = 14, enable_volume: bool | str = "auto"
) -> pd.DataFrame:
    """ATR, range, body/wick ratios, returns, rolling vol, Roll spread, + volume block.

    The volume block (``illiq_amihud``, ``ofi``, ``vwap_dev``) is only computed when
    ``enable_volume`` resolves to true. ``"auto"`` (config default
    ``FeatureConfig.enable_volume_features``, ROUND11 W9) turns it ON iff the frame
    actually has nonzero volume — ES/NQ futures yes; SPX CFD (Volume=0 on every bar
    of h0d4r1/SPX) no, where the block would be NaN everywhere — dead features
    (ROUND5 P0-6). Explicit True/False override "auto".
    """
    df = df.copy()
    o, h, l, c, v = df["Open"], df["High"], df["Low"], df["Close"], df["Volume"]

    df["ATR"] = _atr(df, atr_window)
    df["range"] = h - l
    df["range_atr_ratio"] = df["range"] / df["ATR"].replace(0, np.nan)
    body = (c - o).abs()
    df["body"] = body
    df["body_ratio"] = body / df["range"].replace(0, np.nan)
    df["upper_wick"] = h - pd.concat([o, c], axis=1).max(axis=1)
    df["lower_wick"] = pd.concat([o, c], axis=1).min(axis=1) - l
    df["wick_ratio"] = (df["upper_wick"] + df["lower_wick"]) / df["range"].replace(0, np.nan)

    df["ret_1"] = c.pct_change(1)
    df["ret_5"] = c.pct_change(5)
    df["ret_15"] = c.pct_change(15)
    df["ret_60"] = c.pct_change(60)
    df["vol_20"] = df["ret_1"].rolling(20).std()
    df["vol_60"] = df["ret_1"].rolling(60).std()

    # Roll implied spread (serial covariance of returns) — price-based, always available
    r = df["ret_1"]
    cov = r.rolling(20).cov(r.shift(1))
    df["roll_spread"] = 2 * np.sqrt((-cov).clip(lower=0))

    if enable_volume == "auto":
        # auto: enable iff the ingested frame carries real (nonzero) volume —
        # ES/NQ futures yes, SPX CFD (Volume=0 everywhere) no (ROUND11 W9).
        enable_volume = bool((df["Volume"] > 0).any())
    if enable_volume:
        # Amihud illiquidity: |ret| / (price * volume)
        dollar_vol = c * v.replace(0, np.nan)
        df["illiq_amihud"] = df["ret_1"].abs() / dollar_vol.replace(0, np.nan)

        # Order-flow imbalance proxy: sign of close-open weighted by volume
        sign = np.sign(c - o)
        df["ofi"] = (sign * v).rolling(20).sum() / v.rolling(20).sum().replace(0, np.nan)

        # VWAP deviation (intraday; resets per CFD day would be a week-2 refinement)
        tp = (h + l + c) / 3
        df["vwap_dev"] = c - (tp * v).cumsum() / v.cumsum().replace(0, np.nan)
    return df
