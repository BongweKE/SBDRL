"""ICT / Smart-Money-Concepts detectors on OHLC bars (v1, vectorised).

Definitions (closed bars only — no lookahead):
- FVG (fair value gap): 3-candle imbalance. Bullish FVG when ``Low[i] > High[i-2]``;
  zone = [High[i-2], Low[i]]. Bearish when ``High[i] < Low[i-2]``; zone = [Low[i-2], High[i]].
- Swing pivots: rolling ``swing_n``-bar fractal highs/lows.
- MSS (market structure shift): close breaks the most recent counter-trend swing
  (up: close > last swing high; down: close < last swing low) with displacement
  (|close - open| > k * ATR).
- Liquidity sweep: wick beyond a liquidity pool (equal highs/lows / session extreme)
  with close back inside the range.
- Order block: last opposite-colour candle before a strong displacement move.

These are starting detectors to be refined per docs/research-plan.md; borrow
proven logic from smc-engine / smart-money-concepts (docs/research/inbox/ml-research.md §1).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def detect_fvg(df: pd.DataFrame) -> pd.DataFrame:
    """Return FVG zones: columns fvg_bull_top/bot, fvg_bear_top/bot, fvg_bull, fvg_bear."""
    h, l = df["High"].to_numpy(), df["Low"].to_numpy()
    n = len(df)
    out = pd.DataFrame(index=df.index)
    bull_top = np.full(n, np.nan)
    bull_bot = np.full(n, np.nan)
    bear_top = np.full(n, np.nan)
    bear_bot = np.full(n, np.nan)
    for i in range(2, n):
        if l[i] > h[i - 2]:  # bullish gap
            bull_bot[i], bull_top[i] = h[i - 2], l[i]
        if h[i] < l[i - 2]:  # bearish gap
            bear_bot[i], bear_top[i] = h[i], l[i - 2]
    out["fvg_bull"] = (~np.isnan(bull_top)).astype("int8")
    out["fvg_bear"] = (~np.isnan(bear_top)).astype("int8")
    out["fvg_bull_bot"], out["fvg_bull_top"] = bull_bot, bull_top
    out["fvg_bear_bot"], out["fvg_bear_top"] = bear_bot, bear_top
    out["fvg_size"] = np.where(
        out["fvg_bull"] == 1,
        bull_top - bull_bot,
        np.where(out["fvg_bear"] == 1, bear_top - bear_bot, np.nan),
    )
    return out


def detect_swings(df: pd.DataFrame, swing_n: int = 5) -> pd.DataFrame:
    """Rolling fractal swing highs/lows (pivot points)."""
    h, l = df["High"].to_numpy(), df["Low"].to_numpy()
    n = len(df)
    swing_high = pd.Series(np.nan, index=df.index)
    swing_low = pd.Series(np.nan, index=df.index)
    for i in range(swing_n, n - swing_n):
        if h[i] == h[i - swing_n : i + swing_n + 1].max():
            swing_high.iloc[i] = h[i]
        if l[i] == l[i - swing_n : i + swing_n + 1].min():
            swing_low.iloc[i] = l[i]
    return pd.DataFrame({"swing_high": swing_high, "swing_low": swing_low})


def detect_mss(
    df: pd.DataFrame, swings: pd.DataFrame, atr: pd.Series, k: float = 1.0
) -> pd.DataFrame:
    """Market structure shift: close beyond last swing + displacement > k*ATR."""
    close = df["Close"]
    body = (df["Close"] - df["Open"]).abs()
    last_high = swings["swing_high"].ffill()
    last_low = swings["swing_low"].ffill()
    disp = body > k * atr
    mss_up = ((close > last_high) & disp).astype("int8")
    mss_down = ((close < last_low) & disp).astype("int8")
    return pd.DataFrame(
        {
            "MSS_up": mss_up,
            "MSS_down": mss_down,
            "MSS": np.where(mss_up == 1, 1, np.where(mss_down == 1, -1, 0)).astype("int8"),
        }
    )


def liquidity_pool_levels(df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Liquidity pools = **previous day's high/low** (NY session dates), the ICT "draw on liquidity".

    A sweep fires when price wicks beyond the prior day's extreme and closes back inside. Using
    prior-day levels (not all-time running extremes) is essential — an all-time cummin/cummax pool
    almost never gets swept in a trend, which starves one direction of events (found in ROUND3).
    Week-2 refinement: add prior-session and prior-week highs/lows and equal-highs/lows as pools.
    """
    ny = df.index.tz_convert("America/New_York")
    date = pd.Series(ny.date, index=df.index)
    daily = df.groupby(date).agg(dh=("High", "max"), dl=("Low", "min"))
    daily["prev_dh"] = daily["dh"].shift(1)
    daily["prev_dl"] = daily["dl"].shift(1)
    pool_high = date.map(daily["prev_dh"]).astype(float)
    pool_low = date.map(daily["prev_dl"]).astype(float)
    return pool_high, pool_low


def detect_liquidity_sweeps(
    df: pd.DataFrame, pool_high: pd.Series, pool_low: pd.Series
) -> pd.DataFrame:
    """Sweep of buy-side (pool_high) or sell-side (pool_low) liquidity: wick beyond pool, close back inside."""
    h, l, c = df["High"].to_numpy(), df["Low"].to_numpy(), df["Close"].to_numpy()
    ph, pl = pool_high.to_numpy(), pool_low.to_numpy()
    sweep_bsl = ((h > ph) & (c < ph)).astype("int8")  # swept buy-side, closed back below
    sweep_ssl = ((l < pl) & (c > pl)).astype("int8")  # swept sell-side, closed back above
    return pd.DataFrame({"sweep_BSL": sweep_bsl, "sweep_SSL": sweep_ssl}, index=df.index)


def detect_order_blocks(df: pd.DataFrame, atr: pd.Series, k: float = 2.0) -> pd.DataFrame:
    """Simplified order blocks: last down candle before a strong up displacement (bullish OB),
    and last up candle before a strong down displacement (bearish OB)."""
    body = (df["Close"] - df["Open"]).abs()
    up = df["Close"] > df["Open"]
    strong_up = up & (body > k * atr)
    strong_dn = (~up) & (body > k * atr)
    ob_bull = (~up).where(strong_up.shift(-1, fill_value=False), other=False).astype("int8")
    ob_bear = (up).where(strong_dn.shift(-1, fill_value=False), other=False).astype("int8")
    return pd.DataFrame({"OB_bull": ob_bull, "OB_bear": ob_bear}, index=df.index)
