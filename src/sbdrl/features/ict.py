"""ICT / Smart-Money-Concepts detectors on OHLC bars (v2, vectorised, causal).

Definitions (closed bars only — **no lookahead**, enforced by future-mutation tests):
- FVG (fair value gap): 3-candle imbalance. Bullish FVG when ``Low[i] > High[i-2]``;
  zone = [High[i-2], Low[i]]. Bearish when ``High[i] < Low[i-2]``; zone = [Low[i-2], High[i]].
- Swing pivots: ``detect_swings`` computes the centered fractal pivot at bar ``i``
  (window ``[i-swing_n, i+swing_n]``) but returns it ``shift(swing_n)``: a pivot at
  bar ``i`` is only CONFIRMED (and usable) at ``t >= i + swing_n``. ``detect_mss``
  ffills only these confirmed pivots, so no future bar can influence any MSS/confluence
  event (ROUND5 P0-1).
- MSS (market structure shift) with trend state: trend from the last two confirmed swing
  pivots (HH+HL -> +1, LL+LH -> -1, carried forward). MSS = counter-trend break with
  displacement (CHoCH); BOS = with-trend break (continuation). Raw pivot breaks without
  trend state over-fire (ROUND5 P0-5).
- Liquidity sweep: wick beyond a liquidity pool (prev-day extreme) with close back inside.
- Draw on liquidity (DoL): opposing pool = min/max of prev-day, prev-week and current
  session H/L (see ``draw_on_liquidity_levels``).
- Order block: last opposite-colour candle before a strong displacement move, flagged at
  the displacement bar via ``shift(1)`` — never ``shift(-1)`` (ROUND5 P0-1, review F1).

See ADR-0009 (leak fixes + confluence spec) and docs/features.md.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def detect_fvg(df: pd.DataFrame) -> pd.DataFrame:
    """Return FVG zones: columns fvg_bull_top/bot, fvg_bear_top/bot, fvg_bull, fvg_bear, fvg_size."""
    h, l = df["High"].to_numpy(), df["Low"].to_numpy()
    n = len(df)
    bull = np.zeros(n, dtype=bool)
    bear = np.zeros(n, dtype=bool)
    bull[2:] = l[2:] > h[:-2]  # Low[i] > High[i-2]
    bear[2:] = h[2:] < l[:-2]  # High[i] < Low[i-2]
    bull_bot = np.where(bull, np.concatenate([np.full(2, np.nan), h[:-2]]), np.nan)
    bull_top = np.where(bull, l, np.nan)
    bear_bot = np.where(bear, h, np.nan)
    bear_top = np.where(bear, np.concatenate([np.full(2, np.nan), l[:-2]]), np.nan)
    out = pd.DataFrame(index=df.index)
    out["fvg_bull"] = bull.astype("int8")
    out["fvg_bear"] = bear.astype("int8")
    out["fvg_bull_bot"], out["fvg_bull_top"] = bull_bot, bull_top
    out["fvg_bear_bot"], out["fvg_bear_top"] = bear_bot, bear_top
    out["fvg_size"] = np.where(
        out["fvg_bull"] == 1,
        bull_top - bull_bot,
        np.where(out["fvg_bear"] == 1, bear_top - bear_bot, np.nan),
    )
    return out


def detect_swings(df: pd.DataFrame, swing_n: int = 5) -> pd.DataFrame:
    """Causal swing pivots (no lookahead).

    Raw fractal pivot at bar ``i`` = ``High[i] == max(High[i-swing_n .. i+swing_n])``
    (centered window). Such a pivot is only CONFIRMED once its right shoulder has
    printed, i.e. at ``i + swing_n`` — so the returned series is
    ``raw.shift(swing_n)``: a pivot at bar ``i`` is usable only at ``t >= i + swing_n``
    and depends only on bars ``<= t``. ``detect_mss`` ffills exactly these confirmed
    pivots (ROUND5 P0-1: previously the un-shifted centered pivots leaked up to
    ``swing_n`` future bars into every MSS/confluence event).
    """
    h, l = df["High"], df["Low"]
    win = 2 * swing_n + 1
    m_high = h.rolling(win, center=True, min_periods=win).max()
    m_low = l.rolling(win, center=True, min_periods=win).min()
    raw_high = h.where(h == m_high)
    raw_low = l.where(l == m_low)
    return pd.DataFrame(
        {"swing_high": raw_high.shift(swing_n), "swing_low": raw_low.shift(swing_n)}
    )


def detect_mss(
    df: pd.DataFrame, swings: pd.DataFrame, atr: pd.Series, k: float = 1.0
) -> pd.DataFrame:
    """Market structure shift with a trend state machine (BOS/CHoCH), causal.

    ``swings`` must contain CONFIRMED pivots only (as returned by ``detect_swings``), so
    ``ffill()`` here never propagates a future bar. Trend state from the last two
    confirmed pivot pairs: HH+HL -> +1, LL+LH -> -1, carried forward (0 = neutral).
    - ``MSS_up``   = counter-trend break up:   close > last confirmed swing high, trend == -1, body > k*ATR (CHoCH)
    - ``BOS_up``   = with-trend break up:      close > last confirmed swing high, trend == +1, body > k*ATR
    (mirrored for down). ``MSS`` = +1/-1 on MSS_up/MSS_down.
    """
    close = df["Close"]
    body = (df["Close"] - df["Open"]).abs()
    last_high = swings["swing_high"].ffill()  # confirmed pivots only
    last_low = swings["swing_low"].ffill()
    # value of the confirmed pivot BEFORE the last one (to get HH/HL vs LL/LH)
    prev_high = swings["swing_high"].dropna().shift(1).reindex(df.index).ffill()
    prev_low = swings["swing_low"].dropna().shift(1).reindex(df.index).ffill()
    up = (last_high > prev_high) & (last_low > prev_low)
    dn = (last_high < prev_high) & (last_low < prev_low)
    trend = pd.Series(np.where(up, 1, np.where(dn, -1, 0)), index=df.index)
    trend = trend.replace(0, np.nan).ffill().fillna(0).astype("int8")
    disp = body > k * atr
    brk_up = close > last_high
    brk_dn = close < last_low
    mss_up = (disp & brk_up & (trend == -1)).astype("int8")
    mss_dn = (disp & brk_dn & (trend == 1)).astype("int8")
    bos_up = (disp & brk_up & (trend == 1)).astype("int8")
    bos_dn = (disp & brk_dn & (trend == -1)).astype("int8")
    mss = np.where(mss_up == 1, 1, np.where(mss_dn == 1, -1, 0)).astype("int8")
    return pd.DataFrame(
        {
            "MSS_up": mss_up,
            "MSS_down": mss_dn,
            "MSS": mss,
            "BOS_up": bos_up,
            "BOS_down": bos_dn,
            "trend": trend,
        }
    )


def liquidity_pool_levels(df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Liquidity pools = **previous day's high/low** (NY session dates), the ICT "draw on liquidity".

    A sweep fires when price wicks beyond the prior day's extreme and closes back inside. Using
    prior-day levels (not all-time running extremes) is essential — an all-time cummin/cummax pool
    almost never gets swept in a trend, which starves one direction of events (found in ROUND3).
    Richer DoL pools (prev-week, session, equal highs/lows, NWOG, HTF FVGs) live in
    ``draw_on_liquidity_levels`` (ROUND5 P0-5 / week-2 refinements in docs/features.md).
    """
    idx = df.index if df.index.tz is not None else df.index.tz_localize("UTC")
    ny = idx.tz_convert("America/New_York")
    date = pd.Series(ny.date, index=df.index)
    daily = df.groupby(date).agg(dh=("High", "max"), dl=("Low", "min"))
    daily["prev_dh"] = daily["dh"].shift(1)
    daily["prev_dl"] = daily["dl"].shift(1)
    pool_high = date.map(daily["prev_dh"]).astype(float)
    pool_low = date.map(daily["prev_dl"]).astype(float)
    return pool_high, pool_low


def draw_on_liquidity_levels(df: pd.DataFrame) -> pd.DataFrame:
    """Opposing draw-on-liquidity (DoL) levels per bar — causal (closed bars only).

    Buy-side pool candidates (TP for longs): previous NY-day high, previous ISO-week high,
    current session high so far (up to the previous bar). Sell-side mirrored with lows.
      dol_buy[t]  = min{ buy-side candidates strictly above Close[t] }  (nearest BSL above)
      dol_sell[t] = max{ sell-side candidates strictly below Close[t] }  (nearest SSL below)
    NaN when no candidate exists on that side. Sessions: Asian 20:00-03:00, London 03:00-10:00,
    NY 10:00-17:00+ (NY local, from config.SESSIONS hours). Equal-high/low clusters, NWOG/NDOG
    and HTF-FVG pools are week-2 refinements (docs/features.md §3).
    """
    idx = df.index if df.index.tz is not None else df.index.tz_localize("UTC")
    ny = idx.tz_convert("America/New_York")
    date = pd.Series(ny.date, index=df.index)
    hour = ny.hour.to_numpy()
    wk = ny.isocalendar()
    week_key = pd.Series(
        wk["year"].astype(str).to_numpy() + "-W" + wk["week"].astype(str).to_numpy(), index=df.index
    )
    sess = pd.Series(
        np.select([(hour >= 20) | (hour < 3), hour < 10], ["Asian", "London"], default="NY"),
        index=df.index,
    )
    close = df["Close"]

    daily = df.groupby(date).agg(dh=("High", "max"), dl=("Low", "min"))
    weekly = df.groupby(week_key).agg(wh=("High", "max"), wl=("Low", "min"))
    prev_dh = date.map(daily["dh"].shift(1)).astype(float)
    prev_dl = date.map(daily["dl"].shift(1)).astype(float)
    prev_wh = week_key.map(weekly["wh"].shift(1)).astype(float)
    prev_wl = week_key.map(weekly["wl"].shift(1)).astype(float)
    # current session extreme up to the previous bar (shift within session group)
    keys = pd.DataFrame({"date": date, "sess": sess}, index=df.index)
    sess_high = (
        df.groupby([keys["date"], keys["sess"]])["High"]
        .cummax()
        .groupby([keys["date"], keys["sess"]])
        .shift(1)
    )
    sess_low = (
        df.groupby([keys["date"], keys["sess"]])["Low"]
        .cummin()
        .groupby([keys["date"], keys["sess"]])
        .shift(1)
    )

    buy_cand = pd.concat([prev_dh, prev_wh, sess_high], axis=1)
    sell_cand = pd.concat([prev_dl, prev_wl, sess_low], axis=1)
    dol_buy = buy_cand.where(buy_cand.gt(close, axis=0)).min(axis=1)
    dol_sell = sell_cand.where(sell_cand.lt(close, axis=0)).max(axis=1)
    return pd.DataFrame({"dol_buy": dol_buy, "dol_sell": dol_sell}, index=df.index)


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
    """Simplified order blocks, causal: flag at the DISPLACEMENT bar, using shift(1).

    Bullish OB = the last down candle before a strong up displacement; we mark bar ``i``
    when bar ``i`` is a strong up move and bar ``i-1`` was a down candle
    (``strong_up & ~up.shift(1)``). Never ``shift(-1)`` — that leaks bar ``i+1`` (ROUND5 P0-1).
    """
    body = (df["Close"] - df["Open"]).abs()
    up = df["Close"] > df["Open"]
    strong_up = up & (body > k * atr)
    strong_dn = (~up) & (body > k * atr)
    ob_bull = (strong_up & (~up).shift(1, fill_value=False)).astype("int8")
    ob_bear = (strong_dn & up.shift(1, fill_value=False)).astype("int8")
    return pd.DataFrame({"OB_bull": ob_bull, "OB_bear": ob_bear}, index=df.index)
