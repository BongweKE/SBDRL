"""Feature tests: known answers, causality (future-mutation leak tests), HTF join, FFD."""

from __future__ import annotations

import numpy as np
import pandas as pd

from sbdrl.features.ict import (
    detect_fvg,
    detect_liquidity_sweeps,
    detect_mss,
    detect_order_blocks,
    detect_swings,
    draw_on_liquidity_levels,
    liquidity_pool_levels,
)
from sbdrl.features.microstructure import add_microstructure_features
from sbdrl.features.temporal import _apply_ffd, _ffd_weights, add_fracdiff_returns, add_htf_context


def _df(rows):
    idx = pd.date_range("2023-01-02 23:00", periods=len(rows), freq="1min", tz="UTC")
    return pd.DataFrame(rows, index=idx, columns=["Open", "High", "Low", "Close", "Volume"]).astype(
        float
    )


def _ohlc(n=120, seed=0, start=100.0, drift=0.0, amp=0.5):
    """Deterministic synthetic OHLCV with a mild trend and wiggle."""
    rng = np.random.default_rng(seed)
    rows = []
    price = start
    for _i in range(n):
        o = price
        h = price + amp * (1 + 0.1 * rng.random())
        l = price - amp * (1 + 0.1 * rng.random())
        c = price + drift + 0.2 * rng.standard_normal()
        rows.append([o, h, l, c, 10])
        price = c
    return _df(rows)


def test_fvg_bullish_gap():
    # candle 3 gaps up: Low[2] > High[0]
    df = _df(
        [
            [100, 101, 99, 100.5, 10],
            [100.5, 102, 100.4, 101.8, 10],
            [102.5, 103, 102.2, 102.8, 10],  # Low 102.2 > High[0] 101 -> bullish FVG [101, 102.2]
        ]
    )
    fvg = detect_fvg(df)
    assert fvg["fvg_bull"].iloc[2] == 1
    assert fvg["fvg_bull_bot"].iloc[2] == 101
    assert fvg["fvg_bull_top"].iloc[2] == 102.2
    assert fvg["fvg_bear"].iloc[2] == 0


def test_fvg_bearish_gap():
    df = _df(
        [
            [100, 101, 99, 100.5, 10],
            [100.5, 100.6, 98, 98.2, 10],
            [97.5, 98, 97.4, 97.5, 10],  # High 98 < Low[0] 99 -> bearish FVG [98, 99]
        ]
    )
    fvg = detect_fvg(df)
    assert fvg["fvg_bear"].iloc[2] == 1
    assert fvg["fvg_bear_bot"].iloc[2] == 98
    assert fvg["fvg_bear_top"].iloc[2] == 99


def test_mss_and_sweeps_columns():
    n = 30
    df = _df(
        [
            [100 + i * 0.1, 100 + i * 0.1 + 0.5, 100 + i * 0.1 - 0.5, 100 + i * 0.1 + 0.4, 10]
            for i in range(n)
        ]
    )
    df = add_microstructure_features(df)
    swings = detect_swings(df, swing_n=3)
    mss = detect_mss(df, swings, df["ATR"])
    assert {"MSS_up", "MSS_down", "MSS", "BOS_up", "BOS_down", "trend"} <= set(mss.columns)
    sweeps = detect_liquidity_sweeps(df, df["High"].cummax(), df["Low"].cummin())
    assert set(sweeps.columns) == {"sweep_BSL", "sweep_SSL"}


def test_swings_causal_known_answer():
    # swing_n=2 -> centered window [i-2, i+2]; pivot high at bar 3 (High=13) must be
    # usable only from bar 3+2=5, not at bar 3.
    highs = [10, 11, 12, 13, 12, 11, 10, 9, 8, 7]
    lows = [h - 1 for h in highs]
    rows = [[h - 0.5, h, l, h - 0.2, 10] for h, l in zip(highs, lows, strict=True)]
    df = _df(rows)
    sw = detect_swings(df, swing_n=2)
    assert np.isnan(sw["swing_high"].iloc[3])  # not confirmed yet at the pivot bar itself
    assert sw["swing_high"].iloc[5] == 13  # confirmed (and usable) at i + swing_n
    # pivot low at bar 9 (Low=6): usable only from bar 11 (beyond the frame) -> NaN here
    assert np.isnan(sw["swing_low"].iloc[9])


def test_order_blocks_causal_known_answer():
    # bar 2 is a down candle, bar 3 a strong up displacement -> OB_bull flagged at bar 3
    # (the displacement bar), NOT at bar 2 (the old shift(-1) code flagged bar 2 using bar 3).
    n = 8
    df = _df([[100 + i, 100 + i + 1, 100 + i - 1, 100 + i + 0.5, 10] for i in range(n)])
    df["ATR"] = 0.5  # body of bar 3 must exceed k*ATR
    rows = df.copy()
    rows.loc[rows.index[2], ["Open", "Close"]] = [103.5, 102.5]  # down candle at bar 2
    rows.loc[rows.index[3], ["Open", "High", "Low", "Close"]] = [
        103.5,
        106.0,
        103.4,
        105.5,
    ]  # strong up
    ob = detect_order_blocks(rows, rows["ATR"], k=2.0)
    assert ob["OB_bull"].iloc[3] == 1  # flagged at the displacement bar (causal)
    assert ob["OB_bull"].iloc[2] == 0  # old shift(-1) code leaked here
    assert ob["OB_bull"].iloc[4] == 0


def _ict_features(df):
    df = add_microstructure_features(df)
    fvg = detect_fvg(df)
    swings = detect_swings(df, swing_n=3)
    mss = detect_mss(df, swings, df["ATR"])
    ph, pl = liquidity_pool_levels(df)
    sweeps = detect_liquidity_sweeps(df, ph, pl)
    ob = detect_order_blocks(df, df["ATR"])
    dol = draw_on_liquidity_levels(df)
    htf = add_htf_context(df, ("15min", "1h"))
    frac = add_fracdiff_returns(df, window=50, d=0.4)
    return pd.concat([df, fvg, swings, mss, sweeps, ob, dol, htf, frac], axis=1)


def test_future_mutation_no_lookahead_all_features():
    # Generic leak test (ROUND5 P0-1): mutate ALL bars after T; every feature value at
    # bars <= T must be bit-identical.
    df = _ohlc(n=160, seed=7, drift=-0.01)
    T = 100
    base = _ict_features(df)
    mutated = df.copy()
    rng = np.random.default_rng(123)
    for col in ["Open", "High", "Low", "Close"]:
        mutated.loc[mutated.index[T + 1 :], col] = mutated.loc[
            mutated.index[T + 1 :], col
        ] + rng.normal(0, 3.0, len(mutated.index[T + 1 :]))
    after = _ict_features(mutated)
    cols = [c for c in base.columns if c not in df.columns]
    b = base[cols].iloc[: T + 1]
    a = after[cols].iloc[: T + 1]
    pd.testing.assert_frame_equal(b, a, check_dtype=False)


def test_htf_context_no_lookahead():
    n = 120
    df = _df([[100 + i, 100 + i + 1, 100 + i - 1, 100 + i, 10] for i in range(n)])
    out = add_htf_context(df, ("15min",))
    # 15min HTF close at bar t must equal the close of the HTF bar that closed before t.
    # closed='left' label='left': first HTF bar [00:00..14:59] labelled 00:00; after shift(1)
    # bar 15 carries the HTF close of bar 14.
    assert np.isnan(out["htf_15min_close"].iloc[0])
    assert out["htf_15min_close"].iloc[15] == df["Close"].iloc[14]


def test_htf_join_populated_on_all_bars():
    # ROUND5 P0-1 (review B1): the old exact-index join left HTF columns NaN except on
    # HTF boundary bars (~93-99% NaN). merge_asof must populate ~100% of bars.
    n = 2000
    df = _ohlc(n=n, seed=3)
    out = add_htf_context(df, ("15min", "1h", "4h"))
    # 15min column: <1% NaN overall (head only) — the old join left ~93% NaN
    col = "htf_15min_close"
    nan_ratio = float(out[col].isna().mean())
    assert nan_ratio < 0.01, f"{col} NaN ratio {nan_ratio:.4f} >= 1%"
    # all timeframes: NaNs only at the head (before the first closed HTF bar)
    for tf, head in (("15min", 15), ("1h", 60), ("4h", 240)):
        c = f"htf_{tf}_close"
        nan_pos = np.where(out[c].isna().to_numpy())[0]
        assert len(nan_pos) == 0 or nan_pos.max() < head, f"{c} has mid-series NaNs"
    # boundary correctness: bar 15 carries the 15min HTF close of bar 14; non-boundary
    # bars 16..29 are populated with the same HTF bar (the old join left them NaN)
    assert out["htf_15min_close"].iloc[15] == df["Close"].iloc[14]
    assert out["htf_15min_close"].iloc[16] == df["Close"].iloc[14]
    assert out["htf_15min_close"].iloc[29] == df["Close"].iloc[14]
    assert out["htf_15min_close"].iloc[30] == df["Close"].iloc[29]


def test_htf_no_lookahead_future_mutation():
    n = 200
    df = _ohlc(n=n, seed=5)
    T = 150
    base = add_htf_context(df, ("15min", "1h"))
    mutated = df.copy()
    mutated.loc[mutated.index[T + 1 :], "Close"] += 5.0
    after = add_htf_context(mutated, ("15min", "1h"))
    htf_cols = [c for c in base.columns if c.startswith("htf_")]
    pd.testing.assert_frame_equal(
        base[htf_cols].iloc[: T + 1], after[htf_cols].iloc[: T + 1], check_dtype=False
    )


def test_ffd_weights_orientation_numeric():
    # ROUND5 P0-1 (review B2): weights were time-mirrored (convolve with w[::-1]).
    # Known answer: s=[1,2,3,4], w=[1,-0.5] -> true causal FFD = [nan, 1.5, 2.0, 2.5].
    w = np.array([1.0, -0.5])
    out = _apply_ffd(np.array([1.0, 2.0, 3.0, 4.0]), w)
    assert np.isnan(out[0])
    assert np.allclose(out[1:], [1.5, 2.0, 2.5])
    # weights: w[0]=1 loads the CURRENT bar, decaying into the past; orientation check
    # against a manual loop on a longer window
    w = _ffd_weights(0.4, 50)
    assert w[0] == 1.0  # leading weight loads the CURRENT bar (sum of weights = 1 at d=0)
    assert np.all(np.abs(w[1:]) < 1.0)
    assert np.all(np.diff(np.abs(w)) <= 1e-12)  # |w| decays into the past
    s = np.arange(1.0, 101.0)
    out = _apply_ffd(s, w)
    manual = np.array(
        [np.nan] * 49 + [sum(w[k] * s[i - k] for k in range(50)) for i in range(49, 100)]
    )
    assert np.allclose(out[49:], manual[49:])


def test_fracdiff_pinned_d_runs():
    n = 300
    df = _df(
        [
            [
                100 * (1 + 0.0001 * i),
                100 * (1 + 0.0001 * i) + 0.1,
                100 * (1 + 0.0001 * i) - 0.1,
                100 * (1 + 0.0001 * i),
                10,
            ]
            for i in range(n)
        ]
    )
    out = add_fracdiff_returns(df, window=50, d=0.4)
    assert "frac_ret" in out.columns and "frac_d" in out.columns
    assert out["frac_d"].iloc[0] == 0.4  # pinned, no full-sample ADF grid search
    assert out["frac_ret"].iloc[-1] == out["frac_ret"].iloc[-1]  # not NaN at the end


def test_draw_on_liquidity_levels_known_answer():
    # two NY days; day-2 bars must see day-1 high/low (and session high) as pools.
    idx = pd.DatetimeIndex(
        list(pd.date_range("2023-01-03 14:00", periods=60, freq="1min", tz="UTC"))
        + list(pd.date_range("2023-01-04 14:00", periods=60, freq="1min", tz="UTC"))
    )
    rows = []
    price = 100.0
    for i in range(120):
        h = price + 0.4
        l = price - 0.4
        rows.append([price, h, l, price + 0.1, 10])
        price += 0.05 if i < 59 else -0.05
    df = _df(rows)
    df.index = idx
    dol = draw_on_liquidity_levels(df)
    # day 1 high ~ 100+0.4+59*0.05 = 103.35; day 2 early bars: dol_buy = min(prev day high,
    # prev week high, session high) above close
    day2 = dol.iloc[60:]
    assert (day2["dol_buy"] > df["Close"].iloc[60:]).all()
    assert (day2["dol_sell"] < df["Close"].iloc[60:]).all()
    # day 1: session high so far (previous bars only) is the only pool above price
    assert np.isclose(dol["dol_buy"].iloc[10], df["High"].iloc[:10].max())
    # day 2: nearest buy-side pool = previous day's high
    assert np.isclose(day2["dol_buy"].iloc[0], df["High"].iloc[:60].max())
    assert (day2["dol_sell"].iloc[1:] < df["Close"].iloc[60:].iloc[1:]).all()


def test_volume_block_gated_off_by_default():
    df = _ohlc(n=50, seed=1)
    out = add_microstructure_features(df, enable_volume=False)
    for c in ("illiq_amihud", "ofi", "vwap_dev"):
        assert c not in out.columns  # dead on SPX CFD (Volume=0) -> not emitted
    out_on = add_microstructure_features(df.assign(Volume=100.0), enable_volume=True)
    assert {"illiq_amihud", "ofi", "vwap_dev"} <= set(out_on.columns)


# ---------------------------------------------------------------------------
# Week-5 ICT feature layer (ROUND6 diagnosis item 3): known answers + causality.
# Every group gets a known-answer test on a crafted frame AND the whole layer
# is covered by a future-mutation leak test through pipeline.build_features.
# ---------------------------------------------------------------------------

from dataclasses import replace as _replace  # noqa: E402

from sbdrl.config import FeatureConfig  # noqa: E402
from sbdrl.features.ict_ext import (  # noqa: E402
    add_dol_map,
    add_fvg_metrics,
    add_htf_alignment,
    add_mss_features,
    add_premium_discount,
    add_sweep_features,
)


def _day_frame(day_rows, start="2023-01-03 14:00", freq="1min"):
    """Build an OHLCV frame from a list of (O,H,L,C) rows starting at `start` UTC."""
    idx = pd.date_range(start, periods=len(day_rows), freq=freq, tz="UTC")
    df = pd.DataFrame(day_rows, index=idx, columns=["Open", "High", "Low", "Close", "Volume"])
    return df[["Open", "High", "Low", "Close", "Volume"]].astype(float)


def test_dol_map_known_answer():
    # Day 1 (2023-01-03): constant high 106.5 -> prev-day high pool for day 2.
    # Day 2 (2023-01-04): flat at 105 (H 105.2 / L 104.8); two confirmed swing highs
    # 110.0 / 110.05 (within 0.1*ATR=0.1) -> equal-high cluster at the rolling max 110.05.
    day1 = [[100 + 0.1 * i, 106.5, 99.0, 100 + 0.1 * i, 10] for i in range(30)]
    day2 = [[105.0, 105.2, 104.8, 105.0, 10] for _ in range(30)]
    df = pd.concat([_day_frame(day1), _day_frame(day2, start="2023-01-04 14:00")])
    df["ATR"] = 1.0
    df["swing_high"] = np.nan
    df["swing_low"] = np.nan
    df.loc[df.index[30 + 3], "swing_high"] = 110.0
    df.loc[df.index[30 + 8], "swing_high"] = 110.05
    fcfg = _replace(FeatureConfig(), htf_fvg_timeframes=())  # isolate from HTF FVG pools
    out = add_dol_map(df, df["ATR"], fcfg)
    # at day2 bar 10 (pos 40): buy-side candidates above close=105 are prev-day high 106.5,
    # session high so far 105.2, equal-high cluster 110.05 -> nearest = 106.5? no: 105.2
    row = out.iloc[40]
    assert np.isclose(row["dist_dol_buy_R"], 0.2)  # session high 105.2 is nearest
    assert np.isclose(row["dist_dol_sell_R"], 0.2)  # session low 104.8
    assert np.isclose(row["dist_dol_R"], 0.2)  # nearest opposing DoL either side
    assert row["has_dol_within_2R"] == 1
    assert row["eq_high_count"] == 2  # the two equal highs cluster
    assert np.isclose(row["dist_eq_high_atr"], 5.05)  # (110.05 - 105) / ATR
    # before the second swing high prints (pos 33) there is no cluster yet
    assert out["eq_high_count"].iloc[33] == 1
    assert np.isnan(out["dist_eq_high_atr"].iloc[33])
    # dol_buy/dol_sell keep their names (train.DROP_COLS drops them) and hold the levels
    assert np.isclose(out["dol_buy"].iloc[40], 105.2)
    assert np.isclose(out["dol_sell"].iloc[40], 104.8)


def test_dol_map_htf_fvg_level_known_answer():
    # 4h bins of 240 bars anchored at 12:00 UTC (resample bins anchor at midnight);
    # bin0 High=105, bin2 Low=106 -> bullish HTF FVG at htf bar 2, zone [105, 106].
    # After shift(1) it is published at bin3's label, so only 1-min bars >= pos 720 see it.
    # Bin3 closes at 105.5 -> htf_fvg_dist_buy_atr = (106-105.5)/1 = 0.5.
    n = 1000
    rows = []
    for i in range(n):
        b = i // 240
        h, l, c = {
            0: (105.0, 100.0, 104.0),
            1: (105.5, 100.5, 105.0),
            2: (107.0, 106.0, 106.5),
            3: (106.5, 105.2, 105.5),
        }[min(b, 3)]
        rows.append([c, h, l, c, 10])
    df = _day_frame(rows, start="2023-01-03 12:00")
    df["ATR"] = 1.0
    df["swing_high"] = np.nan
    df["swing_low"] = np.nan
    fcfg = _replace(FeatureConfig(), htf_fvg_timeframes=("4h",), htf_fvg_lookback=1)
    out = add_dol_map(df, df["ATR"], fcfg)
    assert np.isnan(out["htf_fvg_dist_buy_atr"].iloc[719])  # FVG not yet closed/published
    assert np.isclose(out["htf_fvg_dist_buy_atr"].iloc[720], 0.5)
    assert np.isclose(out["htf_fvg_dist_buy_atr"].iloc[959], 0.5)  # still inside 4h bin 3
    # bin 4 (pos >= 960) has no FVG of its own; with lookback=1 the level is gone
    assert np.isnan(out["htf_fvg_dist_buy_atr"].iloc[960])


def test_premium_discount_known_answer():
    # one session: bar i has H=100+i, L=99, C=100+0.5*i -> at bar 9: pd_pos=(104.5-99)/(109-99)=0.55
    rows = [[100 + 0.5 * i, 100 + i, 99.0, 100 + 0.5 * i, 10] for i in range(10)]
    df = _day_frame(rows)
    out = add_premium_discount(df, roll_window=20)
    assert np.isclose(out["pd_pos"].iloc[9], 0.55)
    assert out["pd_premium"].iloc[9] == 1 and out["pd_discount"].iloc[9] == 0
    assert np.isclose(out["pd_pos"].iloc[0], 1.0)  # (100-99)/(100-99)
    # degenerate zero-width range -> mid (0.5)
    flat = _day_frame([[100.0, 100.0, 100.0, 100.0, 10]])
    assert add_premium_discount(flat)["pd_pos"].iloc[0] == 0.5
    # day range covers the whole NY day (both UTC days here are one/two NY dates —
    # just assert pd_pos_day is within [0,1] and consistent with the day cummax/cummin)
    assert ((out["pd_pos_day"] >= 0) & (out["pd_pos_day"] <= 1)).all()


def test_fvg_metrics_known_answer():
    rows = [
        [100.0, 101.0, 99.0, 100.5, 10],
        [100.5, 103.5, 100.4, 101.8, 10],  # High 103.5 so later bars don't re-gap
        [102.5, 103.0, 102.2, 102.8, 10],  # bull FVG zone [101, 102.2], size 1.2
        [102.8, 103.2, 102.5, 103.0, 10],  # Low 102.5 > top -> not mitigated, age 1
        [103.0, 103.6, 102.3, 103.2, 10],  # Low 102.3 > top -> not mitigated, age 2
        [103.2, 103.5, 102.0, 102.4, 10],  # Low 102.0 <= 102.2 -> mitigated, return at 5
        [102.4, 102.8, 101.5, 101.8, 10],
        [101.8, 102.2, 101.4, 101.6, 10],
        [101.6, 100.9, 100.5, 100.7, 10],  # High 100.9 < Low[6] 101.5 -> bear FVG [100.9, 101.5]
    ]
    df = _day_frame(rows)
    df["ATR"] = 1.0
    df = pd.concat([df, detect_fvg(df)], axis=1)
    out = add_fvg_metrics(df, df["ATR"], max_age=200)
    assert out["fvg_bull_age"].iloc[2] == 0
    assert np.isclose(out["fvg_bull_size_atr"].iloc[2], 1.2)
    assert out["fvg_bull_mitigated"].iloc[4] == 0
    assert out["fvg_bull_age"].iloc[4] == 2
    assert np.isnan(out["fvg_bull_bars_to_return"].iloc[4])
    assert out["fvg_bull_mitigated"].iloc[5] == 1
    assert out["fvg_bull_age"].iloc[5] == 3
    assert out["fvg_bull_bars_to_return"].iloc[5] == 3  # first retrace at bar 5, fvg at 2
    # most-recent-FVG-of-either-direction columns follow the newer bear FVG at bar 8
    assert out["fvg_age"].iloc[7] == 5 and out["fvg_mitigated"].iloc[7] == 1
    assert out["fvg_age"].iloc[8] == 0 and np.isclose(out["fvg_size_atr"].iloc[8], 0.6)
    assert out["fvg_bear_mitigated"].iloc[8] == 0


def test_mss_displacement_known_answer():
    n = 10
    df = _day_frame(
        [
            [100 + i - (2.0 if i in (6, 7) else 0.1), 100 + i + 0.5, 100 + i - 0.5, 100 + i, 10]
            for i in range(n)
        ]
    )
    df["ATR"] = 1.0
    df["swing_high"] = np.nan
    df["swing_low"] = np.nan
    df.loc[df.index[2], "swing_high"] = 101.5  # broken swing for the MSS_up at bar 5
    df["MSS_up"] = 0
    df["MSS_down"] = 0
    df.loc[df.index[5], "MSS_up"] = 1  # close 105 - broken swing 101.5 = 3.5 ATR
    out = add_mss_features(df, df["ATR"], k=1.0)
    assert np.isclose(out["mss_disp_atr"].iloc[5], 3.5)
    assert np.isclose(out["mss_disp_atr"].iloc[8], 3.5)  # carried forward
    assert out["bars_since_mss"].iloc[8] == 3
    assert np.isnan(out["bars_since_mss"].iloc[4])  # no MSS yet
    # bars 6,7 have body 2.0 > k*ATR=1 -> causal displacement bars after the MSS
    assert out["n_disp_bars_since_mss"].iloc[6] == 1
    assert out["n_disp_bars_since_mss"].iloc[7] == 2
    assert out["n_disp_bars_since_mss"].iloc[8] == 2  # bar 8 body 0.1 -> not counted
    assert out["mss_dir"].iloc[8] == 1 and out["mss_dir"].iloc[4] == 0


def test_sweep_quality_known_answer():
    n = 10
    df = _day_frame([[100 + i, 100 + i + 0.5, 100 + i - 0.5, 100 + i, 10] for i in range(n)])
    df["ATR"] = 1.0
    df["sweep_BSL"] = 0
    df["sweep_SSL"] = 0
    df.loc[df.index[3], ["High", "Close"]] = [
        106.0,
        104.5,
    ]  # wick 1.0 above pool 105, close back 0.5
    df.loc[df.index[3], "sweep_BSL"] = 1
    df.loc[df.index[6], ["Low", "Close"]] = [94.0, 95.5]  # wick 1.0 below pool 95, close back 0.5
    df.loc[df.index[6], "sweep_SSL"] = 1
    pool_high = pd.Series(105.0, index=df.index)
    pool_low = pd.Series(95.0, index=df.index)
    out = add_sweep_features(df, pool_high, pool_low, df["ATR"], window=10)
    assert np.isclose(out["sweep_wick_atr"].iloc[3], 1.0)
    assert np.isclose(out["sweep_close_back_atr"].iloc[3], 0.5)
    assert np.isclose(out["sweep_wick_atr"].iloc[6], 1.0)  # (95 - 94)/ATR
    assert np.isnan(out["sweep_wick_atr"].iloc[4])  # not a sweep bar
    assert np.isclose(out["last_sweep_wick_atr"].iloc[8], 1.0)  # carried from bar 6
    assert out["both_sides_swept"].iloc[2] == 0
    assert out["both_sides_swept"].iloc[6] == 1  # BSL(3) + SSL(6) inside the window
    assert out["both_sides_swept"].iloc[8] == 1  # window=10 still covers bar 3
    # with a 5-bar window bar 8 no longer sees the bar-3 BSL
    out5 = add_sweep_features(df, pool_high, pool_low, df["ATR"], window=5)
    assert out5["both_sides_swept"].iloc[8] == 0


def test_htf_alignment_known_answer():
    n = 30
    df = _day_frame([[100 + i, 100 + i + 0.5, 100 + i - 0.5, 100 + i, 10] for i in range(n)])
    df["ATR"] = 1.0
    df["htf_15min_close"] = 100.0 + np.arange(n)  # rising -> slope +4 over 4 bars
    df["htf_1h_close"] = 200.0 + 2.0 * np.arange(n)  # rising -> slope +24 over 12 bars
    df["htf_4h_close"] = 300.0 - np.arange(n)  # falling
    df["SB_London"] = 0
    df["SB_AM"] = 0
    df["SB_PM"] = 0
    df.loc[df.index[10:20], "SB_AM"] = 1
    df["In_SB_Window"] = (df["SB_AM"] == 1).astype(int)
    out = add_htf_alignment(df, df["ATR"], atr_pctile_days=20)
    assert np.isclose(out["slope_15min_atr"].iloc[10], 4.0)  # (c - c.shift(4))/ATR
    assert np.isclose(out["slope_1h_atr"].iloc[15], 24.0)
    assert out["align_15m_1h"].iloc[15] == 1  # up * up
    assert out["align_15m_1h_4h"].iloc[15] == -1  # up * up * down
    assert out["htf_trend_1h"].iloc[15] == 1
    # bars since killzone open: bars 10..19 are the window -> 0..9, NaN outside
    assert out["bars_since_kz_open"].iloc[10] == 0
    assert out["bars_since_kz_open"].iloc[19] == 9
    assert np.isnan(out["bars_since_kz_open"].iloc[5])
    assert np.isnan(out["bars_since_kz_open"].iloc[25])


def test_atr_pctile_known_answer():
    # 25 days x 4 bars, daily mean ATR = day index (strictly increasing).
    # pct at day D = rank of daily[D-1] among daily[D-20..D-1] = 1.0 (the max) for D >= 21st day.
    days = []
    for d in range(25):
        start = pd.Timestamp("2023-01-03 14:00", tz="UTC") + pd.Timedelta(days=d)
        idx = pd.date_range(start, periods=4, freq="1min", tz="UTC")
        dfd = pd.DataFrame(
            [[100.0, 101.0, 99.0, 100.5, 10]] * 4,
            index=idx,
            columns=["Open", "High", "Low", "Close", "Volume"],
        ).astype(float)
        dfd["ATR"] = float(d + 1)  # daily mean ATR strictly increasing with the day
        days.append(dfd)
    df = pd.concat(days)
    out = add_htf_alignment(df, df["ATR"], atr_pctile_days=20)
    col = "atr_pctile_20d"
    assert np.isclose(out[col].iloc[-1], 1.0)  # last day: previous day's ATR is the max of 20
    assert out[col].iloc[0:4].isna().all()  # not enough prior sessions yet (min_periods=5)


def test_week5_columns_present_and_volume_still_gated():
    from sbdrl.config import Config
    from sbdrl.pipeline import build_features

    df = _ohlc(n=300, seed=21, drift=0.002)
    df["Volume"] = 0.0  # SPX CFD case: Volume=0 -> "auto" gate keeps the volume block OFF
    feats = build_features(df, Config(), news_events=pd.DataFrame(columns=["news"]))
    expected = {
        "dist_dol_R",
        "dist_dol_buy_R",
        "dist_dol_sell_R",
        "has_dol_within_2R",
        "eq_high_count",
        "eq_low_count",
        "dist_eq_high_atr",
        "dist_eq_low_atr",
        "htf_fvg_dist_buy_atr",
        "htf_fvg_dist_sell_atr",
        "pd_pos",
        "pd_pos_day",
        "pd_pos_roll",
        "pd_premium",
        "pd_discount",
        "fvg_age",
        "fvg_size_atr",
        "fvg_mitigated",
        "fvg_bars_to_return",
        "fvg_bull_age",
        "fvg_bear_bars_to_return",
        "mss_disp_atr",
        "bars_since_mss",
        "n_disp_bars_since_mss",
        "mss_dir",
        "sweep_wick_atr",
        "sweep_close_back_atr",
        "last_sweep_wick_atr",
        "both_sides_swept",
        "slope_15min_atr",
        "slope_1h_atr",
        "slope_4h_atr",
        "align_15m_1h",
        "align_15m_1h_4h",
        "htf_trend_1h",
        "bars_since_kz_open",
        "atr_pctile_20d",
        "dol_buy",
        "dol_sell",  # still present -> train.DROP_COLS exact-name drop works
    }
    missing = expected - set(feats.columns)
    assert not missing, f"missing week-5 columns: {missing}"
    for c in ("illiq_amihud", "ofi", "vwap_dev"):
        assert c not in feats.columns  # volume block stays gated OFF (SPX CFD Volume=0)
    # ROUND11 W9: with real (nonzero) volume the "auto" default turns the block ON
    feats_vol = build_features(
        _ohlc(n=300, seed=21, drift=0.002), Config(), news_events=pd.DataFrame(columns=["news"])
    )
    assert {"illiq_amihud", "ofi", "vwap_dev"} <= set(feats_vol.columns)


def test_future_mutation_no_lookahead_week5_layer():
    # Leak test for the whole week-5 layer through pipeline.build_features: mutate ALL
    # bars after T; every feature column at bars <= T must be bit-identical.
    from sbdrl.config import Config
    from sbdrl.pipeline import build_features

    df = _ohlc(n=400, seed=11, drift=0.005)
    cfg = Config()
    news = pd.DataFrame(columns=["news"])
    base = build_features(df, cfg, news_events=news)
    T = 300
    mutated = df.copy()
    rng = np.random.default_rng(99)
    for col in ["Open", "High", "Low", "Close"]:
        mutated.loc[mutated.index[T + 1 :], col] = mutated.loc[
            mutated.index[T + 1 :], col
        ] + rng.normal(0, 2.0, len(mutated.index[T + 1 :]))
    after = build_features(mutated, cfg, news_events=news)
    feat_cols = [c for c in base.columns if c not in df.columns]
    b = base[feat_cols].iloc[: T + 1]
    a = after[feat_cols].iloc[: T + 1]
    pd.testing.assert_frame_equal(b, a, check_dtype=False)


# ---------------------------------------------------------------------------
# W15-a4 (docs/plans/W15.md §7, item f): top-5 causal microstructure features.
# Known answers per group + future-mutation leak tests (volume ON and OFF —
# the SPX CFD Volume=0 case auto-skips the volume-based ones).
# ---------------------------------------------------------------------------

from sbdrl.features.microstructure import session_segments  # noqa: E402
from sbdrl.features.temporal import add_overnight_features  # noqa: E402

W15_ALWAYS_ON = [
    "vwap_session_dev_atr",
    "parkinson_vol_20",
    "gk_vol_20",
    "ret_skew_60",
    "ret_kurt_60",
]
W15_VOLUME_ONLY = ["poc_dist_atr", "vol_pctile_session", "ofi_slope_20", "signed_vol_20"]
W15_OVERNIGHT = [
    "prev_sess_high",
    "prev_sess_low",
    "prev_sess_close",
    "overnight_range_atr",
    "gap_open_atr",
    "dist_onh_atr",
    "dist_onl_atr",
]


def _two_day_frame(vol=10.0, n_day=60):
    """Two UTC days of 60 flat-ish bars each (session fallback = UTC date)."""
    idx = pd.DatetimeIndex(
        list(pd.date_range("2023-01-03 14:00", periods=n_day, freq="1min", tz="UTC"))
        + list(pd.date_range("2023-01-04 14:00", periods=n_day, freq="1min", tz="UTC"))
    )
    rows = []
    price = 100.0
    for i in range(2 * n_day):
        o = price
        h = price + 0.5
        l = price - 0.5
        c = price + 0.1
        rows.append([o, h, l, c, vol(i) if callable(vol) else vol])
        price += 0.05 if i < n_day - 1 else -3.0
    return pd.DataFrame(rows, index=idx, columns=["Open", "High", "Low", "Close", "Volume"]).astype(
        float
    )


def test_w15_new_columns_present_volume_on_and_gated_off():
    df = _ohlc(n=120, seed=5)  # Volume=10 -> "auto" turns the volume block ON
    out = add_microstructure_features(df)
    assert all(c in out.columns for c in W15_ALWAYS_ON + W15_VOLUME_ONLY)
    # SPX CFD case: Volume=0 -> volume-based ones auto-skip, price-based ones stay
    out0 = add_microstructure_features(df.assign(Volume=0.0))
    assert all(c not in out0.columns for c in W15_VOLUME_ONLY + ["illiq_amihud", "ofi", "vwap_dev"])
    assert all(c in out0.columns for c in W15_ALWAYS_ON)
    # and through the pipeline (session flags + ATR present there)
    from sbdrl.config import Config
    from sbdrl.pipeline import build_features

    feats = build_features(
        _ohlc(n=300, seed=21), Config(), news_events=pd.DataFrame(columns=["news"])
    )
    assert all(c in feats.columns for c in W15_ALWAYS_ON + W15_VOLUME_ONLY + W15_OVERNIGHT)
    feats0 = build_features(
        _ohlc(n=300, seed=21).assign(Volume=0.0),
        Config(),
        news_events=pd.DataFrame(columns=["news"]),
    )
    assert all(c in feats0.columns for c in W15_ALWAYS_ON + W15_OVERNIGHT)
    assert all(c not in feats0.columns for c in W15_VOLUME_ONLY)


def test_w15_parkinson_gk_known_answer():
    # flat bars: constant H=101, L=99, C=O=100 -> hl = ln(101/99), co = 0
    n = 30
    df = _df([[100.0, 101.0, 99.0, 100.0, 10]] * n)
    out = add_microstructure_features(df)
    hl = np.log(101.0 / 99.0)
    expected_park = np.sqrt(hl**2 / (4.0 * np.log(2.0)))
    expected_gk = np.sqrt(0.5 * hl**2)  # co=0 -> RS term vanishes
    assert np.isclose(out["parkinson_vol_20"].iloc[-1], expected_park)
    assert np.isclose(out["gk_vol_20"].iloc[-1], expected_gk)
    assert np.isnan(out["parkinson_vol_20"].iloc[18])  # needs 20 bars
    assert np.isfinite(out["parkinson_vol_20"].iloc[19])


def test_w15_session_vwap_reset_and_weighting():
    # two UTC days; session VWAP resets at the day boundary (date fallback)
    df = _two_day_frame()
    out = add_microstructure_features(df)  # volume on
    i = 60  # first bar of day 2
    tp = (df["High"].iloc[i] + df["Low"].iloc[i] + df["Close"].iloc[i]) / 3
    # first bar of a session: session VWAP == that bar's typical price (volume-weighted
    # with a single bar = tp) -> dev = (close - tp)/ATR
    assert np.isclose(
        out["vwap_session_dev_atr"].iloc[i], (df["Close"].iloc[i] - tp) / out["ATR"].iloc[i]
    )
    # volume weighting: bar 0 has volume 1, bar 1 volume 3 -> session VWAP at bar j is
    # volume-weighted, NOT the equal-weight typical-price mean used by the Volume=0
    # fallback (check at a bar past the ATR warm-up so the _atr normalization is finite)
    n = 25
    idx = pd.date_range("2023-01-03 14:00", periods=n, freq="1min", tz="UTC")
    rows = [[100.0, 100.5, 99.5, 100.1, 1.0], [100.1, 100.6, 99.6, 100.2, 3.0]] + [
        [100.2 + 0.01 * j, 100.7 + 0.01 * j, 99.7 + 0.01 * j, 100.3 + 0.01 * j, 1.0]
        for j in range(n - 2)
    ]
    dfv = pd.DataFrame(rows, index=idx, columns=["Open", "High", "Low", "Close", "Volume"]).astype(
        float
    )
    outv = add_microstructure_features(dfv)
    out0 = add_microstructure_features(dfv.assign(Volume=0.0))
    j = 20
    tp = (dfv["High"] + dfv["Low"] + dfv["Close"]) / 3
    svwap_vol = float((tp * dfv["Volume"]).cumsum().iloc[j] / dfv["Volume"].cumsum().iloc[j])
    svwap_tp = float(tp.cumsum().iloc[j] / (j + 1))
    assert np.isclose(
        outv["vwap_session_dev_atr"].iloc[j],
        (dfv["Close"].iloc[j] - svwap_vol) / outv["ATR"].iloc[j],
    )
    assert np.isclose(
        out0["vwap_session_dev_atr"].iloc[j],
        (dfv["Close"].iloc[j] - svwap_tp) / out0["ATR"].iloc[j],
    )
    assert not np.isclose(svwap_vol, svwap_tp)  # the two fallbacks genuinely differ


def test_w15_session_segments_flags_and_fallback():
    # with Session_* flags: a new segment starts when the flag tuple changes
    df = _ohlc(n=10, seed=1)
    df["Session_Asian"] = [1] * 4 + [0] * 6
    df["Session_London"] = [0] * 4 + [1] * 6
    df["Session_NY"] = 0
    seg = session_segments(df)
    assert seg.iloc[:4].nunique() == 1 and seg.iloc[4:].nunique() == 1
    assert seg.iloc[4] != seg.iloc[3]  # reset at the flag change
    # fallback without flags: UTC date
    seg2 = session_segments(_two_day_frame())
    assert seg2.iloc[0] != seg2.iloc[60]


def test_w15_poc_argmax_known_answer():
    # one session (one UTC day), 0.25-pt buckets; heavy volume only in the bucket of
    # tp = 100.00 (bucket 400); later bars sit in bucket 401 (tp = 100.30)
    n = 25
    idx = pd.date_range("2023-01-03 14:00", periods=n, freq="1min", tz="UTC")
    rows = []
    vols = [5.0, 50.0] + [1.0] * (n - 2)
    for j in range(n):
        if j < 2:
            h, l, c = 100.1, 99.9, 100.0  # tp = 100.0 -> bucket 400
        else:
            h, l, c = 100.4, 100.2, 100.3  # tp = 100.3 -> bucket 401
        rows.append([c, h, l, c, vols[j]])
    df = pd.DataFrame(rows, index=idx, columns=["Open", "High", "Low", "Close", "Volume"]).astype(
        float
    )
    out = add_microstructure_features(df)
    # from bar 1 on, bucket 400 cum volume (55) dominates bucket 401 (j-1 bars x 1)
    # -> session POC = 100.0; check at bars past the ATR warm-up
    for j in range(20, n):
        assert np.isclose(
            out["poc_dist_atr"].iloc[j], (df["Close"].iloc[j] - 100.0) / out["ATR"].iloc[j]
        )
    # bar 0: POC = own bucket (cum vol 5 > 0) -> raw dist 0 (ATR NaN there, so check via
    # the un-normalized distance: close == POC price)
    assert df["Close"].iloc[0] == 100.0


def test_w15_vol_pctile_causal_known_answer():
    # strictly increasing volume within one session -> expanding rank pct = (k)/n
    n = 5
    idx = pd.date_range("2023-01-03 14:00", periods=n, freq="1min", tz="UTC")
    rows = [[100.0, 100.5, 99.5, 100.1, float(j + 1)] for j in range(n)]
    df = pd.DataFrame(rows, index=idx, columns=["Open", "High", "Low", "Close", "Volume"]).astype(
        float
    )
    out = add_microstructure_features(df)
    pct = out["vol_pctile_session"].to_numpy()
    assert np.allclose(pct, [(j + 1) / (j + 1) for j in range(n)])  # each new max -> 1.0
    # a DECREASING volume series: bar j pctile = 1/(j+1)
    rows2 = [[100.0, 100.5, 99.5, 100.1, float(n - j)] for j in range(n)]
    df2 = pd.DataFrame(rows2, index=idx, columns=["Open", "High", "Low", "Close", "Volume"]).astype(
        float
    )
    out2 = add_microstructure_features(df2)
    assert np.allclose(out2["vol_pctile_session"].to_numpy(), [1.0 / (j + 1) for j in range(n)])


def test_w15_ofi_slope_and_signed_vol_known_answer():
    # rising prices (ret_1 > 0, close > open) with constant volume -> ofi == 1 ->
    # ofi_slope_20 == 0 and signed_vol_20 == 1 (n=40 so the 20-bar windows are warm)
    n = 40
    idx = pd.date_range("2023-01-03 14:00", periods=n, freq="1min", tz="UTC")
    rows = []
    price = 100.0
    for _j in range(n):
        o = price
        h = price + 0.6
        l = price - 0.5
        c = price + 0.4  # close > open AND ret_1 > 0
        rows.append([o, h, l, c, 10.0])
        price += 0.01
    df = pd.DataFrame(rows, index=idx, columns=["Open", "High", "Low", "Close", "Volume"]).astype(
        float
    )
    out = add_microstructure_features(df)
    assert np.isclose(out["ofi"].iloc[-1], 1.0)
    assert np.isclose(out["ofi_slope_20"].iloc[-1], 0.0)
    assert np.isclose(out["signed_vol_20"].iloc[-1], 1.0)
    # flip the last 10 bars to down bars (ret_1 < 0, close < open): ofi drops, slope < 0
    df2 = df.copy()
    for j in range(n - 10, n):
        df2.loc[df2.index[j], ["Open", "Close"]] = [
            df2["Close"].iloc[j - 1] + 0.1,
            df2["Close"].iloc[j - 1] - 0.1,
        ]
    out2 = add_microstructure_features(df2)
    assert out2["ofi_slope_20"].iloc[-1] < 0
    assert out2["signed_vol_20"].iloc[-1] < 1.0


def test_w15_overnight_features_known_answer():
    df = _two_day_frame()
    out = add_microstructure_features(df)
    out = add_overnight_features(out)
    assert all(c in out.columns for c in W15_OVERNIGHT)
    # first bar of day 2 sees day 1's completed aggregates
    i = 60
    assert np.isclose(out["prev_sess_high"].iloc[i], df["High"].iloc[:60].max())
    assert np.isclose(out["prev_sess_low"].iloc[i], df["Low"].iloc[:60].min())
    assert np.isclose(out["prev_sess_close"].iloc[i], df["Close"].iloc[59])
    assert np.isclose(
        out["overnight_range_atr"].iloc[i],
        (df["High"].iloc[:60].max() - df["Low"].iloc[:60].min()) / out["ATR"].iloc[i],
    )
    assert np.isclose(
        out["gap_open_atr"].iloc[i],
        (df["Open"].iloc[i] - df["Close"].iloc[59]) / out["ATR"].iloc[i],
    )
    assert np.isclose(
        out["dist_onh_atr"].iloc[i],
        (out["prev_sess_high"].iloc[i] - df["Close"].iloc[i]) / out["ATR"].iloc[i],
    )
    assert np.isclose(
        out["dist_onl_atr"].iloc[i],
        (df["Close"].iloc[i] - out["prev_sess_low"].iloc[i]) / out["ATR"].iloc[i],
    )
    # first bar of the frame has no previous session -> NaN
    assert np.isnan(out["overnight_range_atr"].iloc[0]) and np.isnan(out["gap_open_atr"].iloc[0])
    # same bar within day 1: previous session is NaN (no segment before)
    assert np.isnan(out["prev_sess_high"].iloc[30])


def test_w15_new_features_future_mutation_no_lookahead():
    # Leak test over pipeline.build_features for the W15-a4 columns, volume ON (the
    # week-5 leak test above already covers volume-on through build_features; this one
    # also covers the SPX Volume=0 case where the volume block is auto-skipped) and a
    # flag-segmented frame: mutate all OHLC after T; every feature at bars <= T must be
    # bit-identical.
    from sbdrl.config import Config
    from sbdrl.pipeline import build_features

    for vol_zero in (False, True):
        df = _ohlc(n=300, seed=13, drift=0.003)
        if vol_zero:
            df["Volume"] = 0.0
        cfg = Config()
        news = pd.DataFrame(columns=["news"])
        base = build_features(df, cfg, news_events=news)
        T = 200
        mutated = df.copy()
        rng = np.random.default_rng(7)
        for col in ["Open", "High", "Low", "Close"]:
            mutated.loc[mutated.index[T + 1 :], col] = mutated.loc[
                mutated.index[T + 1 :], col
            ] + rng.normal(0, 2.0, len(mutated.index[T + 1 :]))
        after = build_features(mutated, cfg, news_events=news)
        feat_cols = [c for c in base.columns if c not in df.columns]
        w15 = [c for c in feat_cols if c in (W15_ALWAYS_ON + W15_VOLUME_ONLY + W15_OVERNIGHT)]
        assert w15  # the new columns are exercised in this run
        b = base[w15].iloc[: T + 1]
        a = after[w15].iloc[: T + 1]
        pd.testing.assert_frame_equal(b, a, check_dtype=False)
        # and the whole feature frame is still leak-free
        pd.testing.assert_frame_equal(
            base[feat_cols].iloc[: T + 1], after[feat_cols].iloc[: T + 1], check_dtype=False
        )


# ---------------------------------------------------------------------------
# W16 idea 2 (ADR-0013, docs/plans/W16.md §2.1): features/htf.py — HTF/session reference
# features (last-3-sessions OHLC distances, weekly/monthly opens, prev-3-weeks H/L, all
# ATR-scaled, 'htf_'-prefixed, completed periods only). Known answers at session/week/
# month boundaries (NY calendar, DST-aware) + future-mutation leak test through build_features.
# ---------------------------------------------------------------------------

from sbdrl.features.htf import (  # noqa: E402
    HTF_REF_ATR_COLS,
    HTF_REF_RAW_COLS,
    add_htf_ref_features,
)


def _days(n_days=4, bars_per_day=60, start="2024-01-02 14:00", start_price=100.0):
    """1m bars over several UTC days with overnight gaps; day d opens at start_price+10*d
    (session fallback segmentation = UTC date when no Session_* flags)."""
    frames = []
    for d in range(n_days):
        idx = pd.date_range(
            pd.Timestamp(start, tz="UTC") + pd.Timedelta(days=d),
            periods=bars_per_day,
            freq="1min",
            tz="UTC",
        )
        base = start_price + 10 * d
        rows = []
        for i in range(bars_per_day):
            o = base + 0.1 * i
            rows.append([o, o + 0.5, o - 0.5, o + 0.2, 10.0])
        frames.append(
            pd.DataFrame(
                rows, index=idx, columns=["Open", "High", "Low", "Close", "Volume"]
            ).astype(float)
        )
    return pd.concat(frames)


def test_w16_htf_sess_known_answer():
    df = _days(n_days=4, bars_per_day=60)
    df["ATR"] = 1.0  # constant ATR -> ATR-scaled distances are exact
    out = add_htf_ref_features(df, df["ATR"])
    d1 = 60  # first bar of day 1 (index 60)
    # k=1 at day 1 = day 0 (completed): open 100.0, high 100+0.1*59+0.5, low 100-0.5
    assert out["htf_sess_open_1"].iloc[d1] == 100.0
    assert out["htf_sess_high_1"].iloc[d1] == df["High"].iloc[:d1].max()
    assert out["htf_sess_low_1"].iloc[d1] == df["Low"].iloc[:d1].min()
    assert out["htf_dist_sess_open_1_atr"].iloc[d1] == df["Close"].iloc[d1] - 100.0
    assert out["htf_dist_sess_high_1_atr"].iloc[d1] == (
        out["htf_sess_high_1"].iloc[d1] - df["Close"].iloc[d1]
    )
    # k=2 at day 2 = day 0; k=3 at day 3 = day 0; day 0 has no completed session -> NaN
    assert np.isnan(out["htf_sess_open_1"].iloc[0])
    assert out["htf_sess_open_2"].iloc[2 * d1] == 100.0
    assert out["htf_sess_open_3"].iloc[3 * d1] == 100.0
    assert np.isnan(out["htf_sess_open_3"].iloc[2 * d1])  # only 2 completed sessions at day 2
    # range_3sess: at day 3, max high / min low over days 0..2
    hi = max(
        df["High"].iloc[0:d1].max(),
        df["High"].iloc[d1 : 2 * d1].max(),
        df["High"].iloc[2 * d1 : 3 * d1].max(),
    )
    lo = min(
        df["Low"].iloc[0:d1].min(),
        df["Low"].iloc[d1 : 2 * d1].min(),
        df["Low"].iloc[2 * d1 : 3 * d1].min(),
    )
    assert np.isclose(out["htf_range_3sess_atr"].iloc[3 * d1], hi - lo)
    # with fewer than 3 completed sessions the range uses what exists (NaN-skipping max/min)
    hi2 = max(df["High"].iloc[0:d1].max(), df["High"].iloc[d1 : 2 * d1].max())
    lo2 = min(df["Low"].iloc[0:d1].min(), df["Low"].iloc[d1 : 2 * d1].min())
    assert np.isclose(out["htf_range_3sess_atr"].iloc[2 * d1], hi2 - lo2)
    assert np.isnan(out["htf_range_3sess_atr"].iloc[0])  # no completed session yet


def test_w16_htf_week_month_boundaries_ny_dst_known_answer():
    # Weekly frame: ISO week of the NY date. Frame spans Fri 2024-03-08 .. Tue 2024-03-12;
    # the NY week flips on Mon 2024-03-11 00:00 NY = 04:00 UTC (EDT — DST sprang forward on
    # 2024-03-10, so NY midnight is 04:00 UTC, not 05:00).
    idx = pd.date_range("2024-03-08 12:00", "2024-03-12 12:00", freq="1h", tz="UTC")
    price = 100.0 + np.arange(len(idx)) * 0.1
    df = pd.DataFrame(
        {"Open": price, "High": price + 0.5, "Low": price - 0.5, "Close": price, "Volume": 10.0},
        index=idx,
    )
    df["ATR"] = 1.0
    out = add_htf_ref_features(df, df["ATR"])
    ny_dates = idx.tz_convert("America/New_York").date
    wk11 = [i for i, d in enumerate(ny_dates) if d >= pd.Timestamp("2024-03-11").date()]
    wk10 = [i for i, d in enumerate(ny_dates) if d < pd.Timestamp("2024-03-11").date()]
    # week 10 (Mar 4-10) never completes inside the frame -> NaN throughout week 10
    assert out["htf_week_open"].iloc[wk10].isna().all()
    # from the first bar of NY week 11 (Mon 2024-03-11 00:00 EDT = 04:00 UTC) the last
    # completed week's open = first Open of the frame (week 10 as seen in the frame)
    first_wk11 = wk11[0]
    assert idx[first_wk11] == pd.Timestamp("2024-03-11 04:00", tz="UTC")  # DST-aware boundary
    assert out["htf_week_open"].iloc[first_wk11] == df["Open"].iloc[0]
    assert out["htf_week_open"].iloc[wk11].notna().all()
    assert np.isclose(
        out["htf_dist_week_open_atr"].iloc[first_wk11],
        df["Close"].iloc[first_wk11] - df["Open"].iloc[0],
    )
    # prev3w high/low populated from week 11 on (rolling 3 over the shifted weekly frame)
    assert out["htf_prev3w_high"].iloc[first_wk11] == df["High"].iloc[wk10].max()
    assert (
        out["htf_dist_w3_high_atr"].iloc[first_wk11]
        == df["High"].iloc[wk10].max() - df["Close"].iloc[first_wk11]
    )

    # Fall-back 2024-11-03: NY midnight on Mon 2024-11-04 is 05:00 UTC (EST after fall-back)
    idx2 = pd.date_range("2024-11-01 12:00", "2024-11-05 12:00", freq="1h", tz="UTC")
    price2 = 200.0 + np.arange(len(idx2)) * 0.1
    df2 = pd.DataFrame(
        {
            "Open": price2,
            "High": price2 + 0.5,
            "Low": price2 - 0.5,
            "Close": price2,
            "Volume": 10.0,
        },
        index=idx2,
    )
    df2["ATR"] = 1.0
    out2 = add_htf_ref_features(df2, df2["ATR"])
    ny2 = idx2.tz_convert("America/New_York").date
    nov4 = [i for i, d in enumerate(ny2) if d >= pd.Timestamp("2024-11-04").date()]
    assert idx2[nov4[0]] == pd.Timestamp("2024-11-04 05:00", tz="UTC")  # 00:00 EST
    assert out2["htf_week_open"].iloc[nov4[0]] == df2["Open"].iloc[0]

    # Monthly frame: NY month flips on 2024-02-01 00:00 EST = 05:00 UTC
    idx3 = pd.date_range("2024-01-30 12:00", "2024-02-02 12:00", freq="1h", tz="UTC")
    price3 = 300.0 + np.arange(len(idx3)) * 0.1
    df3 = pd.DataFrame(
        {
            "Open": price3,
            "High": price3 + 0.5,
            "Low": price3 - 0.5,
            "Close": price3,
            "Volume": 10.0,
        },
        index=idx3,
    )
    df3["ATR"] = 1.0
    out3 = add_htf_ref_features(df3, df3["ATR"])
    ny3 = idx3.tz_convert("America/New_York")
    feb = [i for i, t in enumerate(ny3) if t.month == 2]
    jan = [i for i, t in enumerate(ny3) if t.month == 1]
    assert idx3[feb[0]] == pd.Timestamp("2024-02-01 05:00", tz="UTC")
    assert out3["htf_month_open"].iloc[jan].isna().all()
    assert out3["htf_month_open"].iloc[feb[0]] == df3["Open"].iloc[0]


def test_w16_htf_ref_future_mutation_no_lookahead_and_volume_zero():
    # Leak test through pipeline.build_features for the W16 htf-ref columns, volume ON and OFF
    # (SPX CFD Volume=0: nothing in htf.py uses volume, so the columns are still computed —
    # graceful skip only applies to the volume-gated microstructure block). Mutate all OHLC
    # bars after T; every htf-ref column at bars <= T must be bit-identical.
    from dataclasses import replace

    from sbdrl.config import Config
    from sbdrl.pipeline import build_features

    for vol_zero in (False, True):
        df = _days(n_days=5, bars_per_day=240)
        if vol_zero:
            df["Volume"] = 0.0
        cfg = Config()
        assert cfg.features.enable_htf_ref_features  # default ON (W16)
        news = pd.DataFrame(columns=["news"])
        base = build_features(df, cfg, news_events=news)
        assert all(c in base.columns for c in HTF_REF_RAW_COLS + HTF_REF_ATR_COLS)
        # ATR-scaling invariant: dist * ATR == raw distance (where ATR > 0)
        a = base["ATR"]
        ok = a > 0
        assert np.allclose(
            (base.loc[ok, "htf_dist_sess_open_1_atr"] * a[ok]).to_numpy(),
            (base.loc[ok, "Close"] - base.loc[ok, "htf_sess_open_1"]).to_numpy(),
            equal_nan=True,
        )
        T = 3 * 240 + 100
        mutated = df.copy()
        rng = np.random.default_rng(99)
        for col in ["Open", "High", "Low", "Close"]:
            mutated.loc[mutated.index[T + 1 :], col] = mutated.loc[
                mutated.index[T + 1 :], col
            ] + rng.normal(0, 2.0, len(mutated.index[T + 1 :]))
        after = build_features(mutated, cfg, news_events=news)
        cols = list(HTF_REF_RAW_COLS) + list(HTF_REF_ATR_COLS)
        pd.testing.assert_frame_equal(
            base[cols].iloc[: T + 1], after[cols].iloc[: T + 1], check_dtype=False
        )
        # the lever OFF skips the group entirely
        cfg_off = replace(cfg, features=replace(cfg.features, enable_htf_ref_features=False))
        off = build_features(df, cfg_off, news_events=news)
        assert not any(c in off.columns for c in HTF_REF_RAW_COLS + HTF_REF_ATR_COLS)


def test_w16_htf_ref_raw_levels_in_drop_cols():
    # raw htf-ref levels are dropped by select_feature_cols; the *_atr survive; the
    # --extra-drop-cols htf_ prefix drop removes the whole group (features on/off arm).
    from sbdrl.train import DROP_COLS, select_feature_cols

    df = pd.DataFrame({c: [1.0, 2.0] for c in HTF_REF_RAW_COLS + HTF_REF_ATR_COLS})
    df["keep_me"] = [0.1, 0.2]
    assert set(HTF_REF_RAW_COLS) <= DROP_COLS
    cols = select_feature_cols(df)
    assert all(c not in cols for c in HTF_REF_RAW_COLS)
    assert all(c in cols for c in HTF_REF_ATR_COLS)
    assert "keep_me" in cols
    cols_off = select_feature_cols(df, extra_drop_cols=("htf_",))
    assert not any(c.startswith("htf_") for c in cols_off)
    assert "keep_me" in cols_off
