"""Microstructure / price-action features on 1-minute bars (no lookahead)."""

from __future__ import annotations

import numpy as np
import pandas as pd

_SESSION_FLAG_COLS = ("Session_Asian", "Session_London", "Session_NY")


def _atr(df: pd.DataFrame, window: int = 14) -> pd.Series:
    h, l, c = df["High"], df["Low"], df["Close"]
    prev_c = c.shift(1)
    tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    return tr.rolling(window).mean()


def session_segments(df: pd.DataFrame) -> pd.Series:
    """Integer segment id per bar, incremented whenever the session-flag tuple changes.

    With the ``Session_Asian/London/NY`` flags present (added by
    ``data/sessions.py`` before this module runs in ``pipeline.build_features``) a new
    segment starts at each session open (Asian 20:00, London 03:00, NY 10:00 NY time —
    the flags are functions of the bar's OWN time only, so this is causal). Without the
    flags, fall back to the UTC calendar date. Used for session-resetting VWAP / volume
    profile and the overnight (previous-segment) range/gap features (W15-a4).
    """
    flags = [c for c in _SESSION_FLAG_COLS if c in df.columns]
    if flags:
        key = np.zeros(len(df), dtype=np.int64)
        for i, col in enumerate(flags):
            key |= df[col].to_numpy(dtype=np.int64) << i
        change = np.r_[True, key[1:] != key[:-1]]
        return pd.Series(np.cumsum(change) - 1, index=df.index, name="_session_seg")
    return pd.Series(pd.Index(df.index.date).astype(str), index=df.index, name="_session_seg")


def _session_vwap(df: pd.DataFrame, seg: pd.Series, tp: pd.Series, use_volume: bool) -> pd.Series:
    """Session-anchored VWAP: cumulative within each segment (resets at session open).

    Volume-weighted when ``use_volume`` (real volume present — ES/NQ futures); typical-
    price VWAP otherwise (price-only fallback for SPX CFD Volume=0). Both are row-wise
    cumulative within the segment -> causal (only bars <= t contribute).
    """
    v = df["Volume"]
    if use_volume:
        num = (tp * v).groupby(seg).cumsum()
        den = v.groupby(seg).cumsum().replace(0, np.nan)
        return num / den
    cnt = pd.Series(np.arange(len(df)), index=df.index).groupby(seg).cumcount() + 1
    return tp.groupby(seg).cumsum() / cnt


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

    W15-a4 (docs/plans/W15.md §7) adds, all strictly causal (rolling windows / within-
    segment cumulative sums over bars <= t only):
    - always on: ``vwap_session_dev_atr`` (session-anchored VWAP distance in ATR units;
      volume-weighted session VWAP when the volume block is on, typical-price fallback
      when Volume=0), ``parkinson_vol_20`` / ``gk_vol_20`` (range volatilities),
      ``ret_skew_60`` / ``ret_kurt_60``;
    - volume block only (auto-skipped when Volume=0, the SPX case):
      ``poc_dist_atr`` (distance to the session volume-profile POC in ATR),
      ``vol_pctile_session`` (causal percentile rank of bar volume within its session),
      ``ofi_slope_20`` (OLS slope of ``ofi`` over 20 bars), ``signed_vol_20``.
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

    # W15-a4: Parkinson range vol (~6x more efficient than close-close vol_20) and
    # Garman-Klass (Yang-Zhang-lite: overnight + Rogers-Satchell terms) — always on.
    hl = np.log(h / l.replace(0, np.nan))
    df["parkinson_vol_20"] = np.sqrt((hl**2).rolling(20).mean() / (4.0 * np.log(2.0)))
    co = np.log(c / o.replace(0, np.nan))
    rs = 0.5 * hl**2 - (2.0 * np.log(2.0) - 1.0) * co**2
    df["gk_vol_20"] = np.sqrt(rs.rolling(20).mean().clip(lower=0.0))

    # W15-a4: higher moments of returns (always on)
    df["ret_skew_60"] = df["ret_1"].rolling(60).skew()
    df["ret_kurt_60"] = df["ret_1"].rolling(60).kurt()

    # Roll implied spread (serial covariance of returns) — price-based, always available
    r = df["ret_1"]
    cov = r.rolling(20).cov(r.shift(1))
    df["roll_spread"] = 2 * np.sqrt((-cov).clip(lower=0))

    if enable_volume == "auto":
        # auto: enable iff the ingested frame carries real (nonzero) volume —
        # ES/NQ futures yes, SPX CFD (Volume=0 everywhere) no (ROUND11 W9).
        enable_volume = bool((df["Volume"] > 0).any())

    # W15-a4: session-anchored VWAP distance in ATR units — always on (the old
    # ``vwap_dev`` was a never-resetting cumulative VWAP in price units). Volume-
    # weighted session VWAP when the volume block is on; typical-price fallback else.
    tp = (h + l + c) / 3
    seg = session_segments(df)
    svwap = _session_vwap(df, seg, tp, use_volume=bool(enable_volume))
    df["vwap_session_dev_atr"] = (c - svwap) / df["ATR"].replace(0, np.nan)

    if enable_volume:
        # Amihud illiquidity: |ret| / (price * volume)
        dollar_vol = c * v.replace(0, np.nan)
        df["illiq_amihud"] = df["ret_1"].abs() / dollar_vol.replace(0, np.nan)

        # Order-flow imbalance proxy: sign of close-open weighted by volume
        sign = np.sign(c - o)
        df["ofi"] = (sign * v).rolling(20).sum() / v.rolling(20).sum().replace(0, np.nan)

        # VWAP deviation (intraday; resets per CFD day would be a week-2 refinement)
        df["vwap_dev"] = c - (tp * v).cumsum() / v.cumsum().replace(0, np.nan)

        # W15-a4 volume-profile + flow-persistence features (volume block only):
        # POC = volume-weighted price level with max volume, typical price quantized to
        # 0.25-pt buckets, volume cumulated per (session, bucket); the POC at bar t is
        # the argmax bucket of the cumulative volume so far IN THE SESSION (causal —
        # groupby cumsum/cummax use only bars <= t, ffill carries the last argmax).
        bucket = (tp / 0.25).round().astype("int64")
        vol_cum = v.groupby([seg, bucket]).cumsum()
        best = vol_cum.groupby(seg).cummax()
        is_poc = (vol_cum == best) & (vol_cum > 0)
        poc_price = pd.Series(
            np.where(is_poc.to_numpy(), bucket.to_numpy() * 0.25, np.nan), index=df.index
        )
        session_poc = poc_price.groupby(seg).ffill()
        df["poc_dist_atr"] = (c - session_poc) / df["ATR"].replace(0, np.nan)
        # causal percentile rank of bar volume within its session (expanding rank)
        df["vol_pctile_session"] = v.groupby(seg, group_keys=False).apply(
            lambda s: s.expanding().rank(pct=True)
        )
        # OLS slope of ofi over the last 20 bars (rolling cov with time / var of time)
        t = pd.Series(np.arange(len(df), dtype=float), index=df.index)
        cov_ot = df["ofi"].rolling(20).cov(t)
        df["ofi_slope_20"] = cov_ot / ((20.0**2 - 1.0) / 12.0)
        # signed volume: buy/sell volume balance over 20 bars
        df["signed_vol_20"] = (np.sign(df["ret_1"]) * v).rolling(20).sum() / v.rolling(
            20
        ).sum().replace(0, np.nan)
    return df
