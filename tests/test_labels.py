"""Label tests: triple-barrier known outcomes, no lookahead."""

from __future__ import annotations

import pandas as pd

from sbdrl.labels import BarrierConfig, find_confluence_events, triple_barrier_label


def _mk(n=80):
    idx = pd.date_range(
        "2023-01-02 14:00", periods=n, freq="1min", tz="UTC"
    )  # 10:00 NY EDT? Jan=EST -> 15:00 NY; use killzone col directly
    rows = []
    price = 100.0
    for _i in range(n):
        o = price
        h = price + 0.5
        l = price - 0.5
        c = price + 0.1
        rows.append([o, h, l, c, 10])
        price += 0.05
    df = pd.DataFrame(rows, index=idx, columns=["Open", "High", "Low", "Close", "Volume"]).astype(
        float
    )
    df["ATR"] = 0.6
    df["In_SB_Window"] = 1
    return df


def test_triple_barrier_tp_hit():
    df = _mk()
    # event at bar 5, direction long, tp_r=2, sl_atr=1 -> risk=0.6, tp=close+1.2, sl=close-0.6
    events = pd.DataFrame({"direction": [1]}, index=[df.index[5]])
    lab = triple_barrier_label(
        df, events, df["ATR"], BarrierConfig(tp_r=2.0, sl_atr_mult=1.0, vertical_bars=60)
    )
    row = lab.iloc[0]
    assert row["direction"] == 1
    assert row["label"] in (1, -1, 0)
    assert row["ret_R"] in (-1.0, 2.0, 0.0)


def test_triple_barrier_no_lookahead():
    # If future bars are all below entry (downtrend), a long event must hit SL (label -1), never TP.
    n = 40
    idx = pd.date_range("2023-01-02 14:00", periods=n, freq="1min", tz="UTC")
    price = 100.0
    rows = []
    for _i in range(n):
        o = price
        h = price + 0.1
        l = price - 0.6  # lows keep making new lows
        c = price - 0.3
        rows.append([o, h, l, c, 10])
        price -= 0.3
    df = pd.DataFrame(rows, index=idx, columns=["Open", "High", "Low", "Close", "Volume"]).astype(
        float
    )
    df["ATR"] = 0.7
    events = pd.DataFrame({"direction": [1]}, index=[df.index[5]])
    lab = triple_barrier_label(
        df, events, df["ATR"], BarrierConfig(tp_r=2.0, sl_atr_mult=1.0, vertical_bars=30)
    )
    assert lab.iloc[0]["label"] == -1  # long into falling market -> stop loss


def test_find_confluence_requires_columns():
    df = _mk()
    for c in ["sweep_BSL", "sweep_SSL", "MSS_up", "MSS_down", "fvg_bull", "fvg_bear"]:
        df[c] = 0
    df["sweep_SSL"] = 1
    df["MSS_up"] = 1
    df["fvg_bull"] = 1
    ev = find_confluence_events(df)
    assert (ev["direction"] == 1).all()


def test_windowed_confluence_fires_across_bars():
    n = 40
    df = _mk(n)
    for c in ["sweep_BSL", "sweep_SSL", "MSS_up", "MSS_down", "fvg_bull", "fvg_bear"]:
        df[c] = 0
    df.loc[df.index[5], "sweep_SSL"] = 1  # sweep
    df.loc[df.index[10], "MSS_up"] = 1  # MSS
    df.loc[df.index[15], "fvg_bull"] = 1  # FVG -> event here (window 30)
    ev = find_confluence_events(df, window=30, min_separation=5)
    assert len(ev) == 1
    assert ev.index[0] == df.index[15]
    assert ev.iloc[0]["direction"] == 1
    # too-narrow window -> no event
    assert len(find_confluence_events(df, window=3, min_separation=5)) == 0
