"""Microstructure / price-action features on 1-minute bars (no lookahead)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _atr(df: pd.DataFrame, window: int = 14) -> pd.Series:
    h, l, c = df["High"], df["Low"], df["Close"]
    prev_c = c.shift(1)
    tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    return tr.rolling(window).mean()


def add_microstructure_features(df: pd.DataFrame, atr_window: int = 14) -> pd.DataFrame:
    """ATR, range, body/wick ratios, returns, rolling vol, Amihud illiquidity, Roll spread, OFI proxy."""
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

    # Amihud illiquidity: |ret| / (price * volume)
    dollar_vol = c * v.replace(0, np.nan)
    df["illiq_amihud"] = df["ret_1"].abs() / dollar_vol.replace(0, np.nan)

    # Roll implied spread (serial covariance of returns)
    r = df["ret_1"]
    cov = r.rolling(20).cov(r.shift(1))
    df["roll_spread"] = 2 * np.sqrt((-cov).clip(lower=0))

    # Order-flow imbalance proxy: sign of close-open weighted by volume
    sign = np.sign(c - o)
    df["ofi"] = (sign * v).rolling(20).sum() / v.rolling(20).sum().replace(0, np.nan)

    # VWAP deviation (intraday)
    tp = (h + l + c) / 3
    df["vwap_dev"] = c - (tp * v).cumsum() / v.cumsum().replace(0, np.nan)
    return df
