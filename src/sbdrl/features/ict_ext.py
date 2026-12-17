"""Week-5 ICT Silver Bullet feature layer (ROUND6 diagnosis item 3) — all causal.

Every function here uses **closed bars <= t only** (no lookahead), enforced by
future-mutation tests in tests/test_features.py (mutate all bars after T; every feature
at bars <= T must be bit-identical). Groups:

1. ``add_dol_map`` — draw-on-liquidity map BEYOND prev-day H/L: prev-ISO-week H/L and
   current-session H/L (via ``draw_on_liquidity_levels``), equal-high/equal-low clusters
   (confirmed swing highs/lows within ``dol_equal_tol_atr * ATR`` of each other inside
   ``dol_equal_lookback`` bars), and HTF FVG levels (FVG zones of the last
   ``htf_fvg_lookback`` closed HTF bars, pulled with a backward asof on the *shifted*
   HTF frame — same pattern as ``temporal.add_htf_context``). Emits the enriched
   ``dol_buy``/``dol_sell`` levels (same names as before, so train.DROP_COLS still drops
   them) plus scale-free distances: ``dist_dol_buy_R``/``dist_dol_sell_R``/``dist_dol_R``
   (= (nearest opposing DoL - close)/ATR; with the default SL=1xATR, ATR == R) and
   ``has_dol_within_2R`` (TP feasibility given the 2R label).
   W20 (ADR-0015, spec 2.2) additionally emits the DOL **pool range** columns
   ``dol_range_day_pts`` (prior NY session high-low, in price points) and
   ``dol_range_week_pts`` (prior ISO-week high-low) — both from completed periods only
   (``shift(1)`` on the daily/weekly frame), so a bar at ``t`` only sees pools of
   sessions/weeks that closed strictly before ``t``. These feed the ``dolrange``
   label filter (``ConfluenceConfig.min_dol_range_pts``): the ICT minimum-trade
   framework is the size of the pool's RANGE (>= 10 pts / 40 ticks on index futures),
   NOT the distance from entry to the DoL (the W16 ``mindol`` axis tested the wrong
   quantity and failed).
2. ``add_premium_discount`` — ``pd_pos = (close - rolling_low)/(rolling_high -
   rolling_low)`` vs 0.5 over the current-session range (``pd_pos``), the NY-day range
   (``pd_pos_day``) and a rolling N-bar range (``pd_pos_roll``), plus premium/discount
   flags.
3. ``add_fvg_metrics`` — per-direction and last-FVG: ``fvg_size_atr``, ``fvg_age`` (bars
   since formation, capped at ``fvg_max_age``), ``fvg_mitigated`` (price retraced into the
   zone since formation), ``fvg_bars_to_return`` (bars from formation to the first retrace
   into the zone — the true ICT entry).
4. ``add_mss_features`` — ``mss_disp_atr`` = (close_at_mss - broken_swing)/ATR carried
   forward from the most recent MSS, ``bars_since_mss``, ``n_disp_bars_since_mss``
   (count of causal displacement bars, body > k*ATR, after the MSS), ``mss_dir``.
5. ``add_sweep_features`` — ``sweep_wick_atr`` (wick beyond the pool / ATR),
   ``sweep_close_back_atr`` (close-back-inside fraction / ATR), carried ``last_*``, and
   ``both_sides_swept`` (BSL & SSL both swept inside the last ``sweep_window`` bars).
6. ``add_htf_alignment`` — HTF close slopes in ATR (``slope_<tf>_atr``), alignment flags
   (``align_15m_1h``, ``align_15m_1h_4h`` in {-1,0,+1}), ``htf_trend_1h``,
   ``bars_since_kz_open`` (bars since the current killzone's opening bar),
   ``atr_pctile_<N>d`` (percentile of the last completed session's mean ATR within the
   prior N sessions — daily frame, so completed days only, causal).

``add_week5_layer`` composes 2-6 and is what ``pipeline.build_features`` calls after the
base detectors + HTF context + DoL map.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from sbdrl.config import FeatureConfig
from sbdrl.features.ict import detect_fvg, draw_on_liquidity_levels

__all__ = [
    "add_dol_map",
    "add_premium_discount",
    "add_fvg_metrics",
    "add_mss_features",
    "add_sweep_features",
    "add_htf_alignment",
    "add_week5_layer",
]


def _ny_parts(df: pd.DataFrame) -> tuple[pd.Series, np.ndarray, pd.Series]:
    """NY date, NY hour and session name per bar (same convention as ict.py)."""
    idx = df.index if df.index.tz is not None else df.index.tz_localize("UTC")
    ny = idx.tz_convert("America/New_York")
    date = pd.Series(ny.date, index=df.index)
    hour = ny.hour.to_numpy()
    sess = pd.Series(
        np.select([(hour >= 20) | (hour < 3), hour < 10], ["Asian", "London"], default="NY"),
        index=df.index,
    )
    return date, hour, sess


def _last_pos(flag: np.ndarray, pos: np.ndarray) -> np.ndarray:
    """Position of the most recent True in ``flag`` at or before each bar (-1 if none)."""
    return np.maximum.accumulate(np.where(flag, pos, -1))


def _htf_fvg_levels(df: pd.DataFrame, tf: str, lookback: int) -> tuple[np.ndarray, np.ndarray]:
    """HTF FVG zone edges pulled onto the 1-min index, causal.

    Resamples OHLC to ``tf`` (closed='left', label='left'), runs ``detect_fvg`` on the HTF
    frame, then shifts by k HTF rows (k = 1..lookback) BEFORE dropping empty bins, and
    pulls each shifted frame onto the 1-min index with a backward asof
    (``searchsorted(side='right')-1``) — so a 1-min bar t only ever sees HTF FVGs from HTF
    bars that closed strictly before the HTF bin containing t. Returns
    (bull_top_levels, bear_bot_levels), each (n_bars, lookback), NaN where absent.
    """
    ohlc = (
        df[["Open", "High", "Low", "Close"]]
        .resample(tf, closed="left", label="left")
        .agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"})
    )
    zones = detect_fvg(ohlc)
    bull_top = zones["fvg_bull_top"].where(zones["fvg_bull"] == 1)
    bear_bot = zones["fvg_bear_bot"].where(zones["fvg_bear"] == 1)
    n = len(df)
    buy = np.full((n, lookback), np.nan)
    sell = np.full((n, lookback), np.nan)
    htf_idx = bull_top.index
    if htf_idx.tz is None and df.index.tz is not None:
        htf_idx = htf_idx.tz_localize(df.index.tz)
    pos = htf_idx.searchsorted(df.index, side="right") - 1
    ok = pos >= 0
    for k in range(1, lookback + 1):
        bt = bull_top.shift(k).to_numpy(dtype=float)
        bb = bear_bot.shift(k).to_numpy(dtype=float)
        buy[ok, k - 1] = bt[pos[ok]]
        sell[ok, k - 1] = bb[pos[ok]]
    return buy, sell


def add_dol_map(df: pd.DataFrame, atr: pd.Series, fcfg: FeatureConfig) -> pd.DataFrame:
    """Enriched draw-on-liquidity map + scale-free DoL distance features (causal).

    Buy-side candidates (above close): prev-NY-day high, prev-ISO-week high, current
    session high so far, equal-high cluster level, HTF FVG tops of the last
    ``htf_fvg_lookback`` closed HTF bars. ``dol_buy`` = min of those strictly above
    close (mirrored ``dol_sell``). Distances are in ATR = R units (default SL is 1xATR):
    ``dist_dol_R`` = distance to the NEAREST DoL on either side, ``has_dol_within_2R`` =
    that distance <= 2 (TP feasibility under the 2R label).
    """
    base = draw_on_liquidity_levels(df)
    close = df["Close"]
    a = atr.to_numpy(dtype=float)
    a = np.where(np.isfinite(a) & (a > 0), a, np.nan)  # ATR==0 -> NaN, never inf
    c = close.to_numpy(dtype=float)

    # ---- W20 (ADR-0015, spec 2.2): DOL pool RANGE columns (causal, completed periods) ----
    # dol_range_day_pts[t]  = prior NY session high - low   (the "10 pts / 40 ticks" pool)
    # dol_range_week_pts[t] = prior ISO week high - low
    # Both use shift(1) on the period frame, so only periods closed strictly before the
    # current one are visible at t (same causal pattern as prev_dh/prev_dl above).
    date, _hour, _sess = _ny_parts(df)
    daily = df.groupby(date).agg(dh=("High", "max"), dl=("Low", "min"))
    day_range = (daily["dh"] - daily["dl"]).shift(1)
    dol_range_day = date.map(day_range).astype(float)
    ny_idx = df.index if df.index.tz is not None else df.index.tz_localize("UTC")
    wk = ny_idx.tz_convert("America/New_York").isocalendar()
    week_key = pd.Series(
        wk["year"].astype(str).to_numpy() + "-W" + wk["week"].astype(str).to_numpy(), index=df.index
    )
    weekly = df.groupby(week_key).agg(wh=("High", "max"), wl=("Low", "min"))
    week_range = (weekly["wh"] - weekly["wl"]).shift(1)
    dol_range_week = week_key.map(week_range).astype(float)

    # ---- equal high/low clusters (confirmed swing pivots only — causal) ----
    lb = fcfg.dol_equal_lookback
    tol = fcfg.dol_equal_tol_atr * atr
    sh, sl = df["swing_high"], df["swing_low"]
    m_hi = sh.rolling(lb, min_periods=1).max()
    cnt_hi = (sh >= m_hi - tol).rolling(lb, min_periods=1).sum()
    eq_high = m_hi.where(cnt_hi >= 2)
    m_lo = sl.rolling(lb, min_periods=1).min()
    cnt_lo = (sl <= m_lo + tol).rolling(lb, min_periods=1).sum()
    eq_low = m_lo.where(cnt_lo >= 2)

    # ---- HTF FVG levels ----
    htf_buy = np.full(len(df), np.nan)
    htf_sell = np.full(len(df), np.nan)
    for tf in fcfg.htf_fvg_timeframes:
        buy_lv, sell_lv = _htf_fvg_levels(df, tf, fcfg.htf_fvg_lookback)
        buy_ok = buy_lv > c[:, None]
        sell_ok = sell_lv < c[:, None]
        with np.errstate(invalid="ignore"):
            b = pd.DataFrame(np.where(buy_ok, buy_lv, np.nan)).min(axis=1).to_numpy()
            s = pd.DataFrame(np.where(sell_ok, sell_lv, np.nan)).max(axis=1).to_numpy()
        htf_buy = np.fmin(htf_buy, b)
        htf_sell = np.fmax(htf_sell, s)

    # ---- enriched nearest opposing DoL ----
    buy_cand = pd.concat([base["dol_buy"], eq_high, pd.Series(htf_buy, index=df.index)], axis=1)
    buy_cand = buy_cand.where(buy_cand.gt(close, axis=0))
    dol_buy = buy_cand.min(axis=1)
    sell_cand = pd.concat([base["dol_sell"], eq_low, pd.Series(htf_sell, index=df.index)], axis=1)
    sell_cand = sell_cand.where(sell_cand.lt(close, axis=0))
    dol_sell = sell_cand.max(axis=1)

    out = pd.DataFrame({"dol_buy": dol_buy, "dol_sell": dol_sell}, index=df.index)
    out["dol_range_day_pts"] = dol_range_day.to_numpy(dtype=float)  # W20 dolrange (spec 2.2)
    out["dol_range_week_pts"] = dol_range_week.to_numpy(dtype=float)  # W20 dolrange (week pool)
    dist_buy = (dol_buy.to_numpy(dtype=float) - c) / a
    dist_sell = (c - dol_sell.to_numpy(dtype=float)) / a
    out["dist_dol_buy_R"] = dist_buy
    out["dist_dol_sell_R"] = dist_sell
    out["dist_dol_R"] = np.fmin(dist_buy, dist_sell)  # nearest DoL either side, in R
    out["has_dol_within_2R"] = (out["dist_dol_R"] <= 2.0).astype("int8")
    out["eq_high_count"] = cnt_hi.to_numpy(dtype=float)
    out["eq_low_count"] = cnt_lo.to_numpy(dtype=float)
    eq_h = eq_high.to_numpy(dtype=float)
    eq_l = eq_low.to_numpy(dtype=float)
    out["dist_eq_high_atr"] = np.where(eq_h > c, (eq_h - c) / a, np.nan)
    out["dist_eq_low_atr"] = np.where(eq_l < c, (c - eq_l) / a, np.nan)
    out["htf_fvg_dist_buy_atr"] = np.where(htf_buy > c, (htf_buy - c) / a, np.nan)
    out["htf_fvg_dist_sell_atr"] = np.where(htf_sell < c, (c - htf_sell) / a, np.nan)
    return out


def add_premium_discount(df: pd.DataFrame, roll_window: int = 20) -> pd.DataFrame:
    """Premium/discount position ``pd_pos`` vs 0.5 over session / day / rolling ranges.

    ``pd_pos = (close - range_low) / (range_high - range_low)``; > 0.5 = premium,
    < 0.5 = discount (ICT: longs only in discount). Ranges are running maxima/minima
    over bars <= t (causal). Degenerate (zero-width) ranges map to 0.5 (mid).
    """
    date, _hour, sess = _ny_parts(df)
    keys = pd.DataFrame({"date": date, "sess": sess}, index=df.index)
    sess_high = df.groupby([keys["date"], keys["sess"]])["High"].cummax()
    sess_low = df.groupby([keys["date"], keys["sess"]])["Low"].cummin()
    day_high = df.groupby(date)["High"].cummax()
    day_low = df.groupby(date)["Low"].cummin()
    roll_high = df["High"].rolling(roll_window, min_periods=1).max()
    roll_low = df["Low"].rolling(roll_window, min_periods=1).min()
    c = df["Close"].to_numpy(dtype=float)

    def _pd(high: pd.Series, low: pd.Series) -> np.ndarray:
        rng = (high - low).to_numpy(dtype=float)
        return np.where(rng > 0, (c - low.to_numpy(dtype=float)) / np.where(rng > 0, rng, 1.0), 0.5)

    out = pd.DataFrame(index=df.index)
    out["pd_pos"] = _pd(sess_high, sess_low)  # current-session dealing range
    out["pd_pos_day"] = _pd(day_high, day_low)  # current NY-day dealing range
    out["pd_pos_roll"] = _pd(roll_high, roll_low)  # rolling N-bar dealing range
    out["pd_premium"] = (out["pd_pos"] > 0.5).astype("int8")
    out["pd_discount"] = (out["pd_pos"] < 0.5).astype("int8")
    return out


def add_fvg_metrics(df: pd.DataFrame, atr: pd.Series, max_age: int = 200) -> pd.DataFrame:
    """FVG size/age/mitigation/bars-to-retrace for the most recent FVG, per direction.

    For each side (bull/bear) the "current" FVG at bar t is the last FVG bar f <= t.
    Mitigation (causal): any bar j in (f, t] whose wick enters the zone
    (``Low[j] <= top`` bull / ``High[j] >= bot`` bear) — computed as a groupby-cummin/
    cummax over the segment since f. ``fvg_bars_to_return`` = first such j minus f.
    ``fvg_age`` is capped at ``max_age`` (older FVGs -> NaN age). ``fvg_<side>_size_atr``
    = zone size / ATR. The unsuffixed ``fvg_*`` columns track the most recent FVG of
    EITHER direction.
    """
    pos = np.arange(len(df))
    a = atr.to_numpy(dtype=float)
    a = np.where(np.isfinite(a) & (a > 0), a, np.nan)  # ATR==0 -> NaN, never inf
    out = pd.DataFrame(index=df.index)
    last_f: dict[str, np.ndarray] = {}
    sides = [
        ("bull", "fvg_bull", "fvg_bull_bot", "fvg_bull_top", True),
        ("bear", "fvg_bear", "fvg_bear_bot", "fvg_bear_top", False),
    ]
    for name, flag_col, bot_col, top_col, is_bull in sides:
        flag = df[flag_col].to_numpy() == 1
        f = _last_pos(flag, pos)
        top_l = df[top_col].where(flag).ffill().to_numpy(dtype=float)
        bot_l = df[bot_col].where(flag).ffill().to_numpy(dtype=float)
        if is_bull:
            touch = df["Low"].to_numpy(dtype=float)
            m = pd.Series(np.where(pos > f, touch, np.inf), index=df.index).groupby(f).cummin()
            mitigated = (f >= 0) & (m.to_numpy() <= top_l)
            fr = (
                (f >= 0)
                & (pos > f)
                & (touch <= top_l)
                & (m.shift(1).to_numpy() > pd.Series(top_l, index=df.index).shift(1).to_numpy())
            )
        else:
            touch = df["High"].to_numpy(dtype=float)
            m = pd.Series(np.where(pos > f, touch, -np.inf), index=df.index).groupby(f).cummax()
            mitigated = (f >= 0) & (m.to_numpy() >= bot_l)
            fr = (
                (f >= 0)
                & (pos > f)
                & (touch >= bot_l)
                & (m.shift(1).to_numpy() < pd.Series(bot_l, index=df.index).shift(1).to_numpy())
            )
        rp = pd.Series(np.where(fr, pos, np.nan), index=df.index).groupby(f).ffill()
        age = np.where(f >= 0, pos - f, np.nan).astype(float)
        stale = (f >= 0) & (age > max_age)
        out[f"fvg_{name}_age"] = np.where(stale, np.nan, age)
        out[f"fvg_{name}_size_atr"] = (top_l - bot_l) / a
        out[f"fvg_{name}_mitigated"] = mitigated.astype("int8")
        out[f"fvg_{name}_bars_to_return"] = np.where(np.isnan(rp), np.nan, rp.to_numpy() - f)
        last_f[name] = f
    fb, fr_ = last_f["bull"], last_f["bear"]
    use_bull = fb >= fr_
    for col in ("age", "size_atr", "mitigated", "bars_to_return"):
        b = out[f"fvg_bull_{col}"].to_numpy()
        r = out[f"fvg_bear_{col}"].to_numpy()
        out[f"fvg_{col}"] = np.where(use_bull, b, r)
    return out


def add_mss_features(df: pd.DataFrame, atr: pd.Series, k: float = 1.0) -> pd.DataFrame:
    """MSS displacement in ATR + causal displacement-bar count (carried to each bar).

    At an MSS bar, ``disp = (Close - broken_swing)/ATR`` (broken swing = last CONFIRMED
    swing high/low, same series ``detect_mss`` uses — causal). ``mss_disp_atr`` carries
    the most recent MSS's displacement forward; ``bars_since_mss`` = bars since that MSS;
    ``n_disp_bars_since_mss`` = count of bars after the MSS with body > k*ATR (the causal
    displacement bars); ``mss_dir`` = direction of the most recent MSS.
    """
    pos = np.arange(len(df))
    a = atr.to_numpy(dtype=float)
    a = np.where(np.isfinite(a) & (a > 0), a, np.nan)  # ATR==0 -> NaN, never inf
    close = df["Close"].to_numpy(dtype=float)
    last_high = df["swing_high"].ffill().to_numpy(dtype=float)
    last_low = df["swing_low"].ffill().to_numpy(dtype=float)
    mss_up = df["MSS_up"].to_numpy() == 1
    mss_dn = df["MSS_down"].to_numpy() == 1
    mss_any = mss_up | mss_dn
    disp = np.where(
        mss_up,
        (close - last_high) / a,
        np.where(mss_dn, (last_low - close) / a, np.nan),
    )
    disp_s = pd.Series(disp, index=df.index).where(mss_any)
    f = _last_pos(mss_any, pos)
    body = (df["Close"] - df["Open"]).abs().to_numpy(dtype=float)
    d = (body > k * a) & (pos > f)
    n_disp = pd.Series(d.astype(float), index=df.index).groupby(f).cumsum().where(f >= 0)
    out = pd.DataFrame(index=df.index)
    out["mss_disp_atr"] = disp_s.ffill()
    out["bars_since_mss"] = np.where(f >= 0, pos - f, np.nan)
    out["n_disp_bars_since_mss"] = n_disp
    out["mss_dir"] = (
        pd.Series(np.where(mss_up, 1, np.where(mss_dn, -1, 0)), index=df.index)
        .where(mss_any)
        .ffill()
        .fillna(0)
        .astype("int8")
    )
    return out


def add_sweep_features(
    df: pd.DataFrame,
    pool_high: pd.Series,
    pool_low: pd.Series,
    atr: pd.Series,
    window: int = 30,
) -> pd.DataFrame:
    """Sweep quality: wick beyond pool / ATR, close-back-inside / ATR, both-sides flag.

    ``sweep_wick_atr`` (at sweep bars) = (High - pool_high)/ATR on a BSL sweep,
    (pool_low - Low)/ATR on an SSL sweep. ``sweep_close_back_atr`` = how far the close is
    back inside the pool, in ATR. ``last_*`` carry the most recent sweep's values.
    ``both_sides_swept`` = both a BSL and an SSL sweep occurred within the last
    ``window`` bars (classic reversal context).
    """
    bsl = df["sweep_BSL"].to_numpy() == 1
    ssl = df["sweep_SSL"].to_numpy() == 1
    h = df["High"].to_numpy(dtype=float)
    l = df["Low"].to_numpy(dtype=float)
    c = df["Close"].to_numpy(dtype=float)
    ph = pool_high.to_numpy(dtype=float)
    pl = pool_low.to_numpy(dtype=float)
    a = atr.to_numpy(dtype=float)
    a = np.where(np.isfinite(a) & (a > 0), a, np.nan)  # ATR==0 -> NaN, never inf
    wick = np.where(bsl, (h - ph) / a, np.where(ssl, (pl - l) / a, np.nan))
    close_back = np.where(bsl, (ph - c) / a, np.where(ssl, (c - pl) / a, np.nan))
    out = pd.DataFrame(index=df.index)
    out["sweep_wick_atr"] = pd.Series(wick, index=df.index).where(bsl | ssl)
    out["sweep_close_back_atr"] = pd.Series(close_back, index=df.index).where(bsl | ssl)
    out["last_sweep_wick_atr"] = out["sweep_wick_atr"].ffill()
    out["last_sweep_close_back_atr"] = out["sweep_close_back_atr"].ffill()
    b = pd.Series(bsl.astype(float), index=df.index).rolling(window, min_periods=1).sum() > 0
    s = pd.Series(ssl.astype(float), index=df.index).rolling(window, min_periods=1).sum() > 0
    out["both_sides_swept"] = (b & s).astype("int8")
    return out


def add_htf_alignment(
    df: pd.DataFrame,
    atr: pd.Series,
    atr_pctile_days: int = 20,
    slope_bars: tuple[tuple[str, int], ...] = (("15min", 4), ("1h", 12), ("4h", 6)),
) -> pd.DataFrame:
    """HTF alignment + time-in-killzone + vol regime (all causal).

    ``slope_<tf>_atr`` = (htf close now - htf close k HTF-bars ago)/ATR (the HTF columns
    are already asof-merged on closed HTF bars only, see temporal.add_htf_context).
    ``align_15m_1h`` / ``align_15m_1h_4h`` = product of the slope signs in {-1, 0, +1}.
    ``bars_since_kz_open`` = bars since the current killzone's opening bar (NaN outside
    any killzone). ``atr_pctile_<N>d`` = percentile rank of the last COMPLETED session's
    mean ATR within the prior N sessions (daily frame — no same-day lookahead).
    """
    atr_safe = atr.where(atr > 0)
    out = pd.DataFrame(index=df.index)
    signs: dict[str, np.ndarray] = {}
    for tf, k in slope_bars:
        col = f"htf_{tf}_close"
        if col not in df.columns:
            continue
        s = (df[col] - df[col].shift(k)) / atr_safe
        out[f"slope_{tf}_atr"] = s
        sg = np.sign(s.to_numpy(dtype=float))
        signs[tf] = np.where(np.isnan(sg), 0.0, sg)
    if "15min" in signs and "1h" in signs:
        out["align_15m_1h"] = (signs["15min"] * signs["1h"]).astype("int8")
        out["htf_trend_1h"] = signs["1h"].astype("int8")
        if "4h" in signs:
            out["align_15m_1h_4h"] = (signs["15min"] * signs["1h"] * signs["4h"]).astype("int8")
    # bars since killzone open
    date, _hour, _sess = _ny_parts(df)
    kz_name = np.full(len(df), "", dtype=object)
    for col in ("SB_London", "SB_AM", "SB_PM"):
        if col in df.columns:
            kz_name[df[col].to_numpy() == 1] = col
    key = date.astype(str) + "|" + pd.Series(kz_name, index=df.index)
    grp = pd.Series(np.arange(len(df)), index=df.index).groupby(key).cumcount()
    if "In_SB_Window" in df.columns:
        in_kz = df["In_SB_Window"].to_numpy() == 1
    else:
        in_kz = np.zeros(len(df), dtype=bool)
    out["bars_since_kz_open"] = np.where(in_kz, grp.to_numpy(), np.nan)
    # ATR percentile over prior completed sessions
    daily = df["ATR"].groupby(date).mean()
    pct = daily.shift(1).rolling(atr_pctile_days, min_periods=5).rank(pct=True)
    out[f"atr_pctile_{atr_pctile_days}d"] = date.map(pct)
    return out


def add_week5_layer(
    df: pd.DataFrame, fcfg: FeatureConfig, pool_high: pd.Series, pool_low: pd.Series
) -> pd.DataFrame:
    """Compose the week-5 feature groups (FVG metrics, MSS, sweep, PD, HTF alignment)."""
    parts = [
        add_fvg_metrics(df, df["ATR"], fcfg.fvg_max_age),
        add_mss_features(df, df["ATR"], fcfg.mss_disp_k),
        add_sweep_features(df, pool_high, pool_low, df["ATR"], fcfg.sweep_window),
        add_premium_discount(df, fcfg.pd_roll_window),
        add_htf_alignment(df, df["ATR"], fcfg.atr_pctile_days, fcfg.htf_slope_bars),
    ]
    return pd.concat(parts, axis=1)
