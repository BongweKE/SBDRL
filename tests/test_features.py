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
