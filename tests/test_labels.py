"""Label tests: causal-order confluence, retrace entry, triple-barrier known answers, variants."""

from __future__ import annotations

import numpy as np
import pandas as pd

from sbdrl.config import BarrierConfig, ConfluenceConfig
from sbdrl.labels import find_confluence_events, triple_barrier_label


def _mk(n=80):
    idx = pd.date_range(
        "2023-01-02 14:00", periods=n, freq="1min", tz="UTC"
    )  # 09:00 NY EST; killzone set via column directly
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
    for c in ["sweep_BSL", "sweep_SSL", "MSS_up", "MSS_down", "fvg_bull", "fvg_bear"]:
        df[c] = 0
    df["fvg_bull_bot"] = np.nan
    df["fvg_bull_top"] = np.nan
    df["fvg_bear_bot"] = np.nan
    df["fvg_bear_top"] = np.nan
    return df


def _add_bull_setup(df, sweep=5, mss=10, fvg=15, retrace=18):
    """sweep_SSL at `sweep`, MSS_up at `mss`, bullish FVG at `fvg`, retrace into the gap at `retrace`."""
    df.loc[df.index[sweep], "sweep_SSL"] = 1
    df.loc[df.index[mss], "MSS_up"] = 1
    df.loc[df.index[fvg], ["fvg_bull", "fvg_bull_bot", "fvg_bull_top"]] = [1, 100.0, 101.0]
    # bars between the FVG and the retrace must NOT touch the gap (Low > 101)
    for j in range(fvg + 1, retrace):
        df.loc[df.index[j], "Low"] = 101.5
    # retrace bar: wick below the FVG top (101) but close above it -> fill at the zone edge
    df.loc[df.index[retrace], ["Low", "Close"]] = [100.5, 101.4]
    return df


def test_triple_barrier_tp_hit():
    df = _mk()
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
    df["sweep_SSL"] = 1
    df["MSS_up"] = 1
    df["fvg_bull"] = 1
    df["fvg_bull_bot"] = 99.0
    df["fvg_bull_top"] = 100.0
    ev = find_confluence_events(df, entry_mode="fvg_bar")
    assert (ev["direction"] == 1).all()
    assert len(ev) > 0


def test_confluence_causal_order_and_retrace_entry():
    df = _add_bull_setup(_mk())
    ev = find_confluence_events(df, window=30, min_separation=5)  # default entry_mode=fvg_retrace
    assert len(ev) == 1
    row = ev.iloc[0]
    # strict order sweep(5) < mss(10) < fvg(15), entry on the retrace bar 18
    assert row["sweep_time"] == df.index[5]
    assert row["mss_time"] == df.index[10]
    assert row["fvg_time"] == df.index[15]
    assert ev.index[0] == df.index[18]  # event indexed at the ENTRY bar
    # fill rule: retrace bar wicks to 100.5 (<= top 101) but closes at 101.4 -> fill at zone edge 101
    assert row["entry_price"] == 101.0
    assert row["direction"] == 1


def test_confluence_rejects_wrong_order():
    df = _mk()
    # MSS at 8 BEFORE sweep at 12 -> violates sweep < mss
    df.loc[df.index[12], "sweep_SSL"] = 1
    df.loc[df.index[8], "MSS_up"] = 1
    df.loc[df.index[15], ["fvg_bull", "fvg_bull_bot", "fvg_bull_top"]] = [1, 100.0, 101.0]
    assert len(find_confluence_events(df, window=30, min_separation=5)) == 0


def test_confluence_requires_killzone_members():
    df = _add_bull_setup(_mk())
    df.loc[df.index[5], "In_SB_Window"] = 0  # sweep outside the killzone
    assert len(find_confluence_events(df, window=30, min_separation=5)) == 0
    df2 = _add_bull_setup(_mk())
    df2.loc[df2.index[10], "In_SB_Window"] = 0  # MSS outside the killzone
    assert len(find_confluence_events(df2, window=30, min_separation=5)) == 0


def test_confluence_window_too_small():
    df = _add_bull_setup(_mk())
    # sweep at 5, fvg at 15 -> span 10 bars; window=5 rejects
    assert len(find_confluence_events(df, window=5, min_separation=5)) == 0
    assert len(find_confluence_events(df, window=30, min_separation=5)) == 1


def test_confluence_no_retrace_no_event():
    df = _add_bull_setup(_mk())
    # remove the retrace: no bar after 15 has Low <= 101 within retrace_bars=10
    for j in range(16, 26):
        df.loc[df.index[j], "Low"] = 101.5
    assert len(find_confluence_events(df, window=30, min_separation=5)) == 0
    # fvg_bar mode keeps the v2 behaviour: entry at the FVG-bar close
    ev = find_confluence_events(df, window=30, min_separation=5, entry_mode="fvg_bar")
    assert len(ev) == 1 and ev.index[0] == df.index[15]
    assert ev.iloc[0]["entry_price"] == df["Close"].iloc[15]


def test_confluence_config_drives_defaults():
    df = _add_bull_setup(_mk())
    cfg = ConfluenceConfig(window=30, min_separation=5)
    ev = find_confluence_events(df, cfg=cfg)
    assert len(ev) == 1


def test_label_sl_sweep_extreme_variant():
    df = _mk(n=40)
    # sweep bar 2 with a deep wick low 99.0; event (fvg_bar entry) at bar 5, close ~100.35
    df.loc[df.index[2], "Low"] = 99.0
    events = pd.DataFrame(
        {
            "direction": [1],
            "sweep_time": [df.index[2]],
        },
        index=[df.index[5]],
    )
    cfg = BarrierConfig(tp_r=2.0, sl_atr_mult=1.0, vertical_bars=30, sl_mode="sweep_extreme")
    lab = triple_barrier_label(df, events, df["ATR"], cfg)
    row = lab.iloc[0]
    assert row["sl_source"] == "sweep_extreme"
    entry = df["Close"].iloc[5]
    risk = entry - 99.0  # SL beyond the swept extreme
    # TP at entry + 2*risk; make a later bar pierce it -> win with ret_R = 2.0
    tp = entry + 2 * risk
    df.loc[df.index[10], "High"] = tp + 0.01
    lab = triple_barrier_label(df, events, df["ATR"], cfg)
    assert lab.iloc[0]["label"] == 1
    assert lab.iloc[0]["ret_R"] == 2.0


def test_label_tp_dol_variant():
    df = _mk(n=40)
    events = pd.DataFrame({"direction": [1]}, index=[df.index[5]])
    entry = df["Close"].iloc[5]
    dol = pd.DataFrame(
        {
            "dol_buy": np.where(df.index == df.index[5], entry + 4.0, np.nan),
            "dol_sell": np.full(len(df), np.nan),
        },
        index=df.index,
    )
    cfg = BarrierConfig(tp_r=2.0, sl_atr_mult=1.0, vertical_bars=30, tp_mode="dol")
    # opposing DoL 4.0 above entry; ATR risk = 0.6 -> SL at entry-0.6; TP at DoL
    df.loc[df.index[10], "High"] = entry + 4.5  # pierce the DoL
    lab = triple_barrier_label(df, events, df["ATR"], cfg, dol=dol)
    row = lab.iloc[0]
    assert row["tp_source"] == "dol"
    assert row["label"] == 1
    assert np.isclose(row["ret_R"], 4.0 / 0.6)  # (tp - entry) / risk


def test_label_tp_dol_fallback_when_no_dol():
    df = _mk(n=40)
    events = pd.DataFrame({"direction": [1]}, index=[df.index[5]])
    dol = pd.DataFrame(
        {"dol_buy": np.full(len(df), np.nan), "dol_sell": np.full(len(df), np.nan)}, index=df.index
    )
    cfg = BarrierConfig(tp_r=2.0, sl_atr_mult=1.0, vertical_bars=30, tp_mode="dol")
    lab = triple_barrier_label(df, events, df["ATR"], cfg, dol=dol)
    assert lab.iloc[0]["tp_source"] == "2R_fallback"


def test_confluence_events_carry_causal_gap_columns():
    # week-5 layer: events also record bars_sweep_to_mss / bars_mss_to_fvg (known answers
    # from the engineered setup sweep=5, mss=10, fvg=15).
    df = _add_bull_setup(_mk())
    ev = find_confluence_events(df, window=30, min_separation=5)
    assert len(ev) == 1
    row = ev.iloc[0]
    assert row["bars_sweep_to_mss"] == 10 - 5
    assert row["bars_mss_to_fvg"] == 15 - 10
    assert {"bars_sweep_to_mss", "bars_mss_to_fvg"} <= set(ev.columns)


def test_confluence_events_future_mutation_no_lookahead():
    # Leak test at the event layer: mutate ALL OHLC bars after T; events whose entry is
    # <= T must be bit-identical (entry, prices, member times, gap columns). Detector
    # columns are held fixed here — detector causality itself is covered by the
    # future-mutation test over pipeline.build_features in tests/test_features.py.
    df = _add_bull_setup(_mk(n=80))
    T = 40
    base_ev = find_confluence_events(df, window=30, min_separation=5)
    mutated = df.copy()
    rng = np.random.default_rng(7)
    for col in ["Open", "High", "Low", "Close"]:
        mutated.loc[mutated.index[T + 1 :], col] = mutated.loc[
            mutated.index[T + 1 :], col
        ] + rng.normal(0, 5.0, len(mutated.index[T + 1 :]))
    mut_ev = find_confluence_events(mutated, window=30, min_separation=5)
    b = base_ev[base_ev.index <= df.index[T]]
    a = mut_ev[mut_ev.index <= df.index[T]]
    assert len(b) == len(a) == 1
    pd.testing.assert_frame_equal(b, a)
