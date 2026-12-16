"""Feature tests: FVG known-answer, MSS, microstructure, HTF no-lookahead, fracdiff fallback."""

from __future__ import annotations

import numpy as np
import pandas as pd

from sbdrl.features.ict import detect_fvg, detect_liquidity_sweeps, detect_mss, detect_swings
from sbdrl.features.microstructure import add_microstructure_features
from sbdrl.features.temporal import add_fracdiff_returns, add_htf_context


def _df(rows):
    idx = pd.date_range("2023-01-02 23:00", periods=len(rows), freq="1min", tz="UTC")
    return pd.DataFrame(rows, index=idx, columns=["Open", "High", "Low", "Close", "Volume"]).astype(
        float
    )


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
    assert set(mss.columns) == {"MSS_up", "MSS_down", "MSS"}
    sweeps = detect_liquidity_sweeps(df, df["High"].cummax(), df["Low"].cummin())
    assert set(sweeps.columns) == {"sweep_BSL", "sweep_SSL"}


def test_htf_context_no_lookahead():
    n = 120
    df = _df([[100 + i, 100 + i + 1, 100 + i - 1, 100 + i, 10] for i in range(n)])
    out = add_htf_context(df, ("15min",))
    # 15min HTF close at bar t must equal the close of the HTF bar that closed before t.
    # bar 0..14 -> HTF bar closing at 14:59? closed='left' label='left': first HTF bar [00:00..14:59] labelled 00:00.
    # After shift(1), bar 15 should carry HTF close of bar 14.
    assert np.isnan(out["htf_15min_close"].iloc[0])
    assert out["htf_15min_close"].iloc[15] == df["Close"].iloc[14]


def test_fracdiff_fallback_runs():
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
    out = add_fracdiff_returns(df, window=50)
    assert "frac_ret" in out.columns
    assert "frac_d" in out.columns
    assert out["frac_ret"].iloc[-1] == out["frac_ret"].iloc[-1]  # not NaN at the end
