"""W20 tests (ADR-0015, owner spec docs/research/inbox/ict-sb-validation-spec-2026-12-17.md).

Covers the W20 levers:
- label variant axes: ``kzall`` (all-day, killzone=None — the kz-control arms),
  ``dr<pts>``/``drw<pts>`` (dolrange: DOL pool RANGE >= k points, spec 2.2),
  ``etick<n>`` (limit entry at FVG edge + n ticks, spec Part A), ``ote62``/``ote705``/
  ``ote79`` (fib retracement entries in the 08:30-11:00 NY window, spec 2.4),
  ``fvgbody``/``fvgwick`` (FVG invalidation on body close vs wick, spec 2.3);
- suffix round-trips + matrix gating (filter lever for dr cells);
- future-mutation (no-lookahead) for every new axis;
- fill-probability haircut ``p_fill`` in ``sbdrl.eval.costs`` (default 1.0 =
  byte-identical) + the gate's ``--fill-prob`` on the ``--oos`` recompute path;
- ``sbdrl.eval.kz_control.run_kz_control`` (inside/outside SB-window arms);
- ``sbdrl.eval.gap930`` (9:30 gap CE-by-10:00 claim, Wilson CIs, JSON out);
- ``features/ict_ext.add_dol_map`` pool-range columns (causal);
- Modal wiring: ``--job kz-control`` / ``--job gap930`` present in modal_app/app.py.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sbdrl.config import Config, FeatureConfig
from sbdrl.eval.costs import apply_cost_R, cost_sweep, cost_sweep_with_ci
from sbdrl.eval.gap930 import gap930_analysis, gap930_table, run_gap930, wilson_ci
from sbdrl.eval.kz_control import in_sb_window_mask, run_kz_control
from sbdrl.features.ict_ext import add_dol_map
from sbdrl.labels import (
    find_confluence_events,
    label_variant_sets,
    suffix_for_spec,
    variant_spec,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

W20_DR_KEYS = {"dr10", "drw10", "w45_slsweep_tpdol_dr10", "w60_slsweep_tpdol_dr10"}
W20_AXIS_KEYS = {"kzall", "etick1", "ote62", "ote79", "fvgbody"}


# ---------------------------------------------------------------------------
# synthetic frames
# ---------------------------------------------------------------------------


def _mk(n=80, start="2023-01-02 14:00", in_sb=1, kz_cols=True):
    """1m frame starting at `start` UTC (2023-01-02 14:00 UTC = 09:00 NY EST)."""
    idx = pd.date_range(start, periods=n, freq="1min", tz="UTC")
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
    df["In_SB_Window"] = in_sb
    if kz_cols:
        for c in ("SB_London", "SB_AM", "SB_PM"):
            df[c] = 0
        if in_sb:
            df["SB_AM"] = 1
    for c in ["sweep_BSL", "sweep_SSL", "MSS_up", "MSS_down", "fvg_bull", "fvg_bear"]:
        df[c] = 0
    df["fvg_bull_bot"] = np.nan
    df["fvg_bull_top"] = np.nan
    df["fvg_bear_bot"] = np.nan
    df["fvg_bear_top"] = np.nan
    # DoL distance columns (add_dol_map output) so the W16 mdol filter combos can run
    df["dist_dol_buy_R"] = 5.0
    df["dist_dol_sell_R"] = 5.0
    return df


def _bull(df, sweep=5, mss=10, fvg=15, retrace=18, bot=100.0, top=101.0):
    """Bull confluence: sweep_SSL at `sweep`, MSS_up at `mss`, bull FVG [bot, top] at
    `fvg`, retrace (wick into the gap) at `retrace`."""
    df.loc[df.index[sweep], "sweep_SSL"] = 1
    df.loc[df.index[mss], "MSS_up"] = 1
    df.loc[df.index[fvg], ["fvg_bull", "fvg_bull_bot", "fvg_bull_top"]] = [1, bot, top]
    for j in range(fvg + 1, retrace):
        df.loc[df.index[j], "Low"] = top + 0.5  # no retrace into the gap before `retrace`
    df.loc[df.index[retrace], ["Low", "Close"]] = [bot + 0.5, top + 0.4]  # fill at zone edge
    return df


def _variants_cfg(**kw) -> Config:
    flags = dict(
        enable_window_variants=True,
        enable_barrier_variants=True,
        enable_entry_variants=True,
        enable_filter_variants=True,
    )
    flags.update(kw)
    cfg = Config()
    return replace(cfg, variants=replace(cfg.variants, **flags))


# ---------------------------------------------------------------------------
# 1. suffix round-trips + matrix gating
# ---------------------------------------------------------------------------


def test_w20_suffix_roundtrips():
    cfg = Config()
    for suf, check in [
        ("kzall", lambda s: s.all_day),
        ("dr10", lambda s: s.min_dol_range_pts == 10.0 and s.dol_range_pool == "day"),
        ("drw10", lambda s: s.min_dol_range_pts == 10.0 and s.dol_range_pool == "week"),
        ("etick1", lambda s: s.entry_mode == "tick1"),
        ("etick3", lambda s: s.entry_mode == "tick3"),
        ("ote62", lambda s: s.entry_mode == "ote62"),
        ("ote705", lambda s: s.entry_mode == "ote705"),
        ("ote79", lambda s: s.entry_mode == "ote79"),
        ("fvgbody", lambda s: s.fvg_invalidate == "bodyclose"),
        ("fvgwick", lambda s: s.fvg_invalidate == "wick"),
        ("w45_slsweep_tpdol_dr10", lambda s: s.window == 45 and s.min_dol_range_pts == 10.0),
        ("w60_slsweep_tpdol_dr10", lambda s: s.window == 60 and s.min_dol_range_pts == 10.0),
        (
            "kzall_etick1_dr10",
            lambda s: s.all_day and s.min_dol_range_pts == 10.0 and s.entry_mode == "tick1",
        ),
    ]:
        spec = variant_spec(suf, cfg, 30)
        assert check(spec), suf
        assert suffix_for_spec(spec, cfg, 30) == suf, suf  # round-trip
    for bad in ("etickx", "ote99", "drx", "fvgbogus", "kzallx"):
        with pytest.raises(ValueError):
            variant_spec(bad, cfg, 30)


def test_w20_default_run_byte_compatible_and_dr_gating():
    # all levers off (default) -> only the default set, no W20 keys (labels_<sym>.parquet
    # contract unchanged)
    df = _bull(_mk())
    assert set(label_variant_sets(df, Config(), window=30)) == {""}
    # filter lever off -> no dr cells; on -> the 4 W20 dr cells appear and round-trip
    from sbdrl.labels import _variant_specs

    df = _bull(_mk())
    df["dol_range_day_pts"] = 50.0
    df["dol_range_week_pts"] = 80.0
    off = _variant_specs(_variants_cfg(enable_filter_variants=False), 30)
    assert not (W20_DR_KEYS & set(off))
    on = _variant_specs(_variants_cfg(), 30)
    assert W20_DR_KEYS <= set(on)
    for suf in W20_DR_KEYS:
        assert suffix_for_spec(variant_spec(suf, Config(), 30), Config(), 30) == suf
    # the W20 axis keys ride the window/entry levers (no filter needed)
    assert W20_AXIS_KEYS <= set(on)


# ---------------------------------------------------------------------------
# 2. kzall (all-day, killzone=None) — the kz-control label variant
# ---------------------------------------------------------------------------


def test_kzall_all_day_events_outside_window():
    # all bars OUTSIDE every killzone: the default (killzone) set is empty, the all-day
    # kzall set fires (killzone=None; members constraint lifted too)
    df = _bull(_mk(n=80, in_sb=0, kz_cols=True))  # In_SB_Window=0, SB_* all 0
    assert len(find_confluence_events(df, window=30, min_separation=5)) == 0
    ev = find_confluence_events(df, window=30, min_separation=5, all_day=True)
    assert len(ev) == 1
    assert ev.iloc[0]["killzone"] == ""  # outside every window
    # via the variant matrix: the "kzall" suffix
    sets = label_variant_sets(df, _variants_cfg(enable_filter_variants=False), window=30)
    assert "kzall" in sets
    assert len(sets["kzall"][0]) == 1 and len(sets[""][0]) == 0
    # inside-window event keeps its killzone name in the kzall set
    df2 = _bull(_mk(n=80, in_sb=1))
    sets2 = label_variant_sets(df2, _variants_cfg(enable_filter_variants=False), window=30)
    assert len(sets2["kzall"][0]) == 1
    assert sets2["kzall"][0].iloc[0]["killzone"] == "SB_AM"


# ---------------------------------------------------------------------------
# 3. dolrange filter (spec 2.2): pool RANGE >= k points, day/week pools
# ---------------------------------------------------------------------------


def test_dolrange_filter_known_answers():
    df = _bull(_mk())
    df["dol_range_day_pts"] = 5.0  # prior session range 5 pts < 10
    df["dol_range_week_pts"] = 80.0
    # default: no filter -> event kept
    assert len(find_confluence_events(df, window=30, min_separation=5)) == 1
    # dr10 (day pool): 5 < 10 -> dropped
    assert len(find_confluence_events(df, window=30, min_separation=5, min_dol_range_pts=10.0)) == 0
    # drw10 (week pool): 80 >= 10 -> kept
    assert (
        len(
            find_confluence_events(
                df, window=30, min_separation=5, min_dol_range_pts=10.0, dol_range_pool="week"
            )
        )
        == 1
    )
    # larger day range -> kept
    df["dol_range_day_pts"] = 15.0
    assert len(find_confluence_events(df, window=30, min_separation=5, min_dol_range_pts=10.0)) == 1
    # NaN range (no completed prior period) -> kept (documented, same as mindol NaN rule)
    df["dol_range_day_pts"] = np.nan
    assert len(find_confluence_events(df, window=30, min_separation=5, min_dol_range_pts=10.0)) == 1
    # missing column with the filter on -> loud KeyError
    df2 = _bull(_mk())
    with pytest.raises(KeyError):
        find_confluence_events(df2, window=30, min_separation=5, min_dol_range_pts=10.0)
    # variant matrix: dr10 cell shares the default events when the range is large
    df["dol_range_day_pts"] = 50.0
    df["dol_range_week_pts"] = 80.0
    sets = label_variant_sets(df, _variants_cfg(), window=30)
    assert len(sets["dr10"][0]) == 1 and len(sets["drw10"][0]) == 1
    assert len(sets["w45_slsweep_tpdol_dr10"][0]) == 1
    assert sets["w60_slsweep_tpdol_dr10"][0].index.equals(sets["w60"][0].index)


# ---------------------------------------------------------------------------
# 4. tick<n> entry (spec Part A: limit at FVG edge + n ticks toward price)
# ---------------------------------------------------------------------------


def test_tick_entry_known_answers():
    # FVG [100, 101] at bar 15; bar 20 wicks to 101.2 (above the gap top 101, below
    # top+1tick=101.25) and closes at 102 -> tick1 fills at 101.25, fvg_retrace does
    # NOT fill at 20 (low > top) and fills at 21 at min(close, 101)
    df = _mk(n=40)
    df.loc[df.index[5], "sweep_SSL"] = 1
    df.loc[df.index[10], "MSS_up"] = 1
    df.loc[df.index[15], ["fvg_bull", "fvg_bull_bot", "fvg_bull_top"]] = [1, 100.0, 101.0]
    for j in range(16, 20):
        df.loc[df.index[j], "Low"] = 101.5
    df.loc[df.index[20], ["Low", "Close"]] = [101.2, 102.0]
    df.loc[df.index[21], ["Low", "Close"]] = [100.5, 100.6]

    ev_retrace = find_confluence_events(df, window=30, min_separation=5, entry_mode="fvg_retrace")
    assert len(ev_retrace) == 1
    assert ev_retrace.iloc[0]["entry_time"] == df.index[21]
    assert ev_retrace.iloc[0]["entry_price"] == pytest.approx(100.6)

    ev_tick = find_confluence_events(df, window=30, min_separation=5, entry_mode="tick1")
    assert len(ev_tick) == 1
    assert ev_tick.iloc[0]["entry_time"] == df.index[20]
    assert ev_tick.iloc[0]["entry_price"] == pytest.approx(101.25)  # top + 1*0.25

    # custom tick size: 1.0 pt -> trigger 102.0 -> bar 16's Low (101.5) already touches it,
    # so the fill is at bar 16 at min(Close[16]=100.9, 102.0) = 100.9
    ev_tick_big = find_confluence_events(
        df, window=30, min_separation=5, entry_mode="tick1", tick_size_pts=1.0
    )
    assert ev_tick_big.iloc[0]["entry_time"] == df.index[16]
    assert ev_tick_big.iloc[0]["entry_price"] == pytest.approx(100.9)
    # tick3 with default 0.25 -> trigger 101.75 -> bar 16's Low (101.5) already touches it
    # -> entry at bar 16, fill min(Close[16]=100.9, 101.75) = 100.9 (earlier than tick1)
    ev_tick3 = find_confluence_events(df, window=30, min_separation=5, entry_mode="tick3")
    assert ev_tick3.iloc[0]["entry_time"] == df.index[16]
    assert ev_tick3.iloc[0]["entry_price"] == pytest.approx(100.9)
    # bear mirror: trigger = bot - n*tick, fill = max(close, trigger)
    dfb = _mk(n=40)
    dfb.loc[dfb.index[5], "sweep_BSL"] = 1
    dfb.loc[dfb.index[10], "MSS_down"] = 1
    dfb.loc[dfb.index[15], ["fvg_bear", "fvg_bear_bot", "fvg_bear_top"]] = [1, 99.0, 100.0]
    for j in range(16, 20):
        dfb.loc[dfb.index[j], "High"] = 98.5
    dfb.loc[dfb.index[20], ["High", "Close"]] = [99.8, 98.0]  # wick up to 99.8 >= bot-0.25=98.75
    ev_b = find_confluence_events(dfb, window=30, min_separation=5, entry_mode="tick1")
    assert len(ev_b) == 1 and ev_b.iloc[0]["direction"] == -1
    assert ev_b.iloc[0]["entry_time"] == dfb.index[20]
    assert ev_b.iloc[0]["entry_price"] == pytest.approx(98.75)  # max(close 98.0, trig 98.75)
    with pytest.raises(ValueError):
        find_confluence_events(df, window=30, entry_mode="tickx")


# ---------------------------------------------------------------------------
# 5. OTE fib entries (spec 2.4): 62%/70.5%/79% of the displacement swing,
#    window 08:30-11:00 NY (mask events outside)
# ---------------------------------------------------------------------------


def _ote_frame(n=140, sweep=5, mss=10, fvg=15, retrace=20):
    """Bull setup; bars between the FVG and `retrace` have Low above the OTE triggers."""
    df = _mk(n=n)
    df.loc[df.index[sweep], "sweep_SSL"] = 1
    df.loc[df.index[mss], "MSS_up"] = 1
    df.loc[df.index[fvg], ["fvg_bull", "fvg_bull_bot", "fvg_bull_top"]] = [1, 100.0, 101.0]
    for j in range(fvg + 1, retrace):
        df.loc[df.index[j], "Low"] = 101.5
    return df


def test_ote62_entry_level_known_answer():
    # swing_lo = min(Low[5], Low[10]) = 99.75; swing_hi = High[15] = 101.25
    # 62% level = 101.25 - 0.62*(101.25-99.75) = 100.32
    df = _ote_frame(n=40, retrace=20)
    df.loc[df.index[20], ["Low", "Close"]] = [100.2, 100.4]  # wick through 100.32
    ev = find_confluence_events(df, window=30, min_separation=5, entry_mode="ote62")
    assert len(ev) == 1
    assert ev.iloc[0]["entry_time"] == df.index[20]
    assert ev.iloc[0]["entry_price"] == pytest.approx(100.32)  # fill at the fib level
    # ote79 level = 101.25 - 0.79*1.5 = 100.065 -> bar 20 low 100.2 does NOT reach it
    assert len(find_confluence_events(df, window=30, min_separation=5, entry_mode="ote79")) == 0
    df.loc[df.index[21], ["Low", "Close"]] = [100.0, 100.1]
    ev79 = find_confluence_events(df, window=30, min_separation=5, entry_mode="ote79")
    assert len(ev79) == 1 and ev79.iloc[0]["entry_price"] == pytest.approx(100.065)
    # plain retrace on the same frame enters at bar 20 (low 100.2 <= top 101)
    evr = find_confluence_events(df, window=30, min_separation=5, entry_mode="fvg_retrace")
    assert evr.iloc[0]["entry_time"] == df.index[20]


def test_ote_window_mask_0830_1100_ny():
    # FVG bar at 09:15 NY (bar 15 of a 14:00 UTC start = 09:00 NY) -> inside the OTE window
    df_in = _ote_frame(n=40, retrace=20)
    df_in.loc[df_in.index[20], ["Low", "Close"]] = [100.2, 100.4]
    assert len(find_confluence_events(df_in, window=30, min_separation=5, entry_mode="ote62")) == 1
    # FVG bar at 11:00 NY (bar 120 of a 14:00 UTC start; 11:00 NY = mod 660, end-exclusive)
    df_out = _ote_frame(n=140, sweep=95, mss=100, fvg=120, retrace=125)
    df_out.loc[df_out.index[125], ["Low", "Close"]] = [100.2, 100.4]
    assert len(find_confluence_events(df_out, window=30, min_separation=5, entry_mode="ote62")) == 0
    # but the same late FVG fires under plain fvg_retrace (no OTE window mask)
    assert (
        len(find_confluence_events(df_out, window=30, min_separation=5, entry_mode="fvg_retrace"))
        == 1
    )


# ---------------------------------------------------------------------------
# 6. FVG invalidation (spec 2.3): body close vs wick beyond the far edge
# ---------------------------------------------------------------------------


def test_fvg_invalidation_bodyclose_vs_wick():
    # bar 16: Low=99.5 pierces the far edge (bot=100) but Close=100.5 is back inside ->
    # wick-based invalidation drops the event, body-close keeps it ("wicks may pierce")
    df = _mk(n=40)
    df.loc[df.index[5], "sweep_SSL"] = 1
    df.loc[df.index[10], "MSS_up"] = 1
    df.loc[df.index[15], ["fvg_bull", "fvg_bull_bot", "fvg_bull_top"]] = [1, 100.0, 101.0]
    df.loc[df.index[16], ["Low", "Close"]] = [99.5, 100.5]  # wick < bot, body >= bot
    for j in range(17, 20):
        df.loc[df.index[j], "Low"] = 101.5
    df.loc[df.index[20], ["Low", "Close"]] = [100.5, 101.4]  # retrace into the gap at 20
    base = find_confluence_events(df, window=30, min_separation=5)  # fvg_invalidate="none"
    assert len(base) == 1 and base.iloc[0]["entry_time"] == df.index[16]
    wick = find_confluence_events(df, window=30, min_separation=5, fvg_invalidate="wick")
    assert len(wick) == 0  # wick beyond bot at the entry bar -> invalidated
    body = find_confluence_events(df, window=30, min_separation=5, fvg_invalidate="bodyclose")
    assert len(body) == 1  # body close 100.5 >= bot -> NOT invalidated
    # body close beyond the far edge invalidates under BOTH rules
    df2 = df.copy()
    df2.loc[df2.index[16], ["Low", "Close"]] = [99.5, 99.8]  # close < bot
    assert (
        len(find_confluence_events(df2, window=30, min_separation=5, fvg_invalidate="bodyclose"))
        == 0
    )
    assert len(find_confluence_events(df2, window=30, min_separation=5, fvg_invalidate="wick")) == 0
    assert len(find_confluence_events(df2, window=30, min_separation=5)) == 1  # default none
    with pytest.raises(ValueError):
        find_confluence_events(df, window=30, fvg_invalidate="bogus")
    # variant matrix: fvgbody cell shares the default events here
    df["dol_range_day_pts"] = 50.0
    df["dol_range_week_pts"] = 80.0
    sets = label_variant_sets(df, _variants_cfg(), window=30)
    assert "fvgbody" in sets and len(sets["fvgbody"][0]) == 1


# ---------------------------------------------------------------------------
# 7. future-mutation (no lookahead) for all W20 axes
# ---------------------------------------------------------------------------


def test_w20_axes_future_mutation_no_lookahead():
    df = _bull(_mk(n=120))
    df["dol_range_day_pts"] = 50.0
    df["dol_range_week_pts"] = 80.0
    T = 80
    cfg = _variants_cfg()
    suffixes = sorted(W20_AXIS_KEYS | W20_DR_KEYS | {"w45_slsweep_tpdol_dr10", ""})
    base = label_variant_sets(df, cfg, window=30)
    mutated = df.copy()
    rng = np.random.default_rng(7)
    for col in ["Open", "High", "Low", "Close"]:
        mutated.loc[mutated.index[T + 1 :], col] = mutated.loc[
            mutated.index[T + 1 :], col
        ] + rng.normal(0, 5.0, len(mutated.index[T + 1 :]))
    mut = label_variant_sets(mutated, cfg, window=30)
    assert set(base) == set(mut)
    pos = {t: i for i, t in enumerate(df.index)}
    for suffix in suffixes:
        assert suffix in base
        b_ev, b_lab = base[suffix]
        a_ev, a_lab = mut[suffix]
        # events entering <= T bit-identical (entry mechanics / filters use bars <= entry)
        b_f = b_ev[[pos[t] <= T for t in b_ev.index]]
        a_f = a_ev[[pos[t] <= T for t in a_ev.index]]
        pd.testing.assert_frame_equal(b_f, a_f)
        # labels whose whole horizon ends <= T bit-identical (entry 18 + vb 60 <= 80)
        vb = variant_spec(suffix, cfg, 30).vertical_bars
        cut = T - vb
        if cut >= 0:
            b_lf = b_lab[[pos[t] <= cut for t in b_lab.index]]
            a_lf = a_lab[[pos[t] <= cut for t in a_lab.index]]
            pd.testing.assert_frame_equal(b_lf, a_lf)
    # the default set still labels the event once
    assert len(base[""][0]) == 1 and len(base[""][1]) == 1


# ---------------------------------------------------------------------------
# 8. fill-probability haircut p_fill (spec B-7) in eval/costs.py
# ---------------------------------------------------------------------------


def _ev_series():
    idx = pd.date_range("2024-01-02 15:00", periods=4, freq="h", tz="UTC")
    ret = pd.Series([2.0, -1.0, 1.0, 0.5], index=idx)
    pos = pd.Series([1.0, 1.0, 1.0, 0.0], index=idx)
    return ret, pos


def test_p_fill_default_byte_identical():
    ret, pos = _ev_series()
    a = apply_cost_R(ret, pos, 0.1, dpos=pos.abs())
    b = apply_cost_R(ret, pos, 0.1, dpos=pos.abs(), p_fill=1.0)
    c = apply_cost_R(ret, pos, 0.1, dpos=pos.abs(), p_fill=None)
    pd.testing.assert_series_equal(a, b)
    pd.testing.assert_series_equal(a, c)


def test_p_fill_scalar_known_answer():
    ret, pos = _ev_series()
    base = apply_cost_R(ret, pos, 0.1, dpos=pos.abs())
    half = apply_cost_R(ret, pos, 0.1, dpos=pos.abs(), p_fill=0.5)
    # EV haircut: strat = p_fill * (ret.where(acted) - cost*|dpos|)
    pd.testing.assert_series_equal(half, base * 0.5)
    assert half.iloc[0] == pytest.approx(0.5 * (2.0 - 0.1))
    assert half.iloc[3] == 0.0  # not acted -> 0


def test_p_fill_series_per_event():
    ret, pos = _ev_series()
    pf = pd.Series([1.0, 0.5, 1.0, 1.0], index=ret.index)
    out = apply_cost_R(ret, pos, 0.1, dpos=pos.abs(), p_fill=pf)
    base = apply_cost_R(ret, pos, 0.1, dpos=pos.abs())
    assert out.iloc[1] == pytest.approx(0.5 * base.iloc[1])
    assert out.iloc[0] == pytest.approx(base.iloc[0])
    # NaN in the series -> 1.0
    pf2 = pd.Series([np.nan, 0.5, 1.0, 1.0], index=ret.index)
    out2 = apply_cost_R(ret, pos, 0.1, dpos=pos.abs(), p_fill=pf2)
    assert out2.iloc[0] == pytest.approx(base.iloc[0])
    # invalid probabilities raise
    for bad in (0.0, 1.5, -0.2):
        with pytest.raises(ValueError):
            apply_cost_R(ret, pos, 0.1, dpos=pos.abs(), p_fill=bad)
    with pytest.raises(ValueError):
        apply_cost_R(ret, pos, 0.1, dpos=pos.abs(), p_fill=pd.Series([2.0] * 4, index=ret.index))


def test_p_fill_in_cost_sweeps():
    ret, pos = _ev_series()
    rows0 = cost_sweep(ret, pos, grid=(0.0, 1.0), dpos=pos.abs())
    rows1 = cost_sweep(ret, pos, grid=(0.0, 1.0), dpos=pos.abs(), p_fill=1.0)
    rowsH = cost_sweep(ret, pos, grid=(0.0, 1.0), dpos=pos.abs(), p_fill=0.5)
    assert rows0 == rows1  # p_fill=1.0 byte-identical
    for r0, rh in zip(rows0, rowsH, strict=True):
        assert rh["cum_R"] == pytest.approx(0.5 * r0["cum_R"])
        assert rh["expectancy_R"] == pytest.approx(0.5 * r0["expectancy_R"])
        assert rh["breakeven_cost_R"] == pytest.approx(
            r0["breakeven_cost_R"]
        )  # p scales net linearly
    rows_ci = cost_sweep_with_ci(ret, pos, grid=(0.0, 1.0), dpos=pos.abs(), p_fill=0.5, n_boot=200)
    assert all("expectancy_ci_lower" in r for r in rows_ci)
    assert rows_ci[0]["expectancy_R"] == pytest.approx(0.5 * rows0[0]["expectancy_R"])


# ---------------------------------------------------------------------------
# 9. gate --fill-prob on the --oos recompute path
# ---------------------------------------------------------------------------


def _gate_oos(tmp_path: Path) -> Path:
    idx = pd.date_range("2024-01-02 15:00", periods=6, freq="h", tz="UTC")
    oos = pd.DataFrame(
        {
            "y": [1, 0, 1, 0, 1, 0],
            "proba_cal": [0.7, 0.3, 0.6, 0.4, 0.8, 0.2],
            "act": [True, True, True, False, True, False],
            "pos": [1.0, -1.0, 1.0, 0.0, 1.0, 0.0],
            "ret_R": [2.0, -1.0, 2.0, 0.0, 1.0, 0.0],
            "killzone": ["SB_AM", "SB_AM", "SB_PM", "SB_PM", "SB_AM", "SB_AM"],
            "direction": [1, -1, 1, 1, 1, 1],
        },
        index=idx,
    )
    p = tmp_path / "oos.parquet"
    oos.to_parquet(p)
    return p


def _gate_metrics() -> dict:
    return {
        "run_id": "w20-test",
        "cost_model": {"SB_AM": {"cost_R": 0.1}, "SB_PM": {"cost_R": 0.2}},
        "cost_sweep": [
            {"cost_R": 0.0, "expectancy_R": 0.5},
            {"cost_R": 1.0, "expectancy_R": 0.2},
        ],
    }


def _load_eval_gate():
    """Load scripts/eval_gate.py by path (scripts/ is not a package on sys.path under the
    pytest binary, unlike `python -m pytest`) — same pattern as tests/test_eval_gate.py."""
    import importlib.util
    import sys

    spec = importlib.util.spec_from_file_location(
        "eval_gate", REPO_ROOT / "scripts" / "eval_gate.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["eval_gate"] = mod  # needed for @dataclass in exec_module
    spec.loader.exec_module(mod)
    return mod


def test_gate_fill_prob_recompute(tmp_path):
    gate = _load_eval_gate()

    oos_path = str(_gate_oos(tmp_path))
    m = _gate_metrics()
    ref, notes_ref = gate.apply_killzone_filter(m, [], oos_path=oos_path)
    same, _ = gate.apply_killzone_filter(m, [], oos_path=oos_path, fill_prob=1.0)
    half, notes_half = gate.apply_killzone_filter(m, [], oos_path=oos_path, fill_prob=0.5)
    # fill_prob=1.0 == default (byte-identical recompute; compare via JSON so NaN == NaN)
    assert json.dumps(ref, sort_keys=True, default=str) == json.dumps(
        same, sort_keys=True, default=str
    )
    # fill_prob=0.5 halves the net expectancy at every sweep row and stamps fill_prob
    assert half["fill_prob"] == 0.5
    for r_ref, r_half in zip(ref["cost_sweep"], half["cost_sweep"], strict=True):
        assert r_half["expectancy_R"] == pytest.approx(0.5 * r_ref["expectancy_R"], rel=1e-9)
    assert any("fill-prob" in n for n in notes_half)
    # invalid fill prob rejected
    with pytest.raises(ValueError):
        gate.apply_killzone_filter(m, [], oos_path=oos_path, fill_prob=0.0)
    # CLI: --fill-prob out of range exits 2; a valid run returns 0/1
    mfile = tmp_path / "metrics.json"
    mfile.write_text(json.dumps(m))
    assert gate.main([str(mfile), "--oos", oos_path, "--fill-prob", "0"]) == 2
    assert gate.main([str(mfile), "--oos", oos_path, "--fill-prob", "1.5"]) == 2
    rc = gate.main([str(mfile), "--oos", oos_path, "--fill-prob", "0.8"])
    assert rc in (0, 1)


# ---------------------------------------------------------------------------
# 10. kz_control: inside/outside SB-window arms
# ---------------------------------------------------------------------------


def test_in_sb_window_mask_ny_time_of_day():
    # NY time-of-day mask 03-04 / 10-11 / 14-15 (IANA tz, DST-safe)
    idx = pd.DatetimeIndex(
        [
            "2023-01-02 08:00",  # 03:00 EST -> inside (SB_London)
            "2023-01-02 09:00",  # 04:00 EST -> outside
            "2023-01-02 15:00",  # 10:00 EST -> inside (SB_AM)
            "2023-01-02 16:00",  # 11:00 EST -> outside
            "2023-01-02 19:30",  # 14:30 EST -> inside (SB_PM)
            "2023-07-03 07:30",  # 03:30 EDT (DST) -> inside
            "2023-03-13 07:00",  # 03:00 EDT (spring-forward day) -> inside
            "2023-03-13 06:59",  # 01:59 EST->EDT gap -> outside
        ]
    ).tz_localize("UTC")
    m = in_sb_window_mask(idx)
    assert m.tolist() == [True, False, True, False, True, True, True, False]


def _kz_run(tmp_path: Path) -> tuple[Path, Path]:
    run_dir = tmp_path / "runs" / "w20-kz"
    art = run_dir / "artifacts"
    art.mkdir(parents=True)
    # one event inside SB_AM (10:30 NY = 15:30 UTC), one outside (12:00 NY = 17:00 UTC)
    idx = pd.DatetimeIndex(["2023-01-02 15:30", "2023-01-02 17:00"]).tz_localize("UTC")
    oos = pd.DataFrame(
        {
            "y": [1, 0],
            "proba_cal": [0.8, 0.3],
            "act": [True, True],
            "pos": [1.0, -1.0],
            "ret_R": [2.0, -1.0],
            "killzone": ["SB_AM", ""],
            "direction": [1, -1],
        },
        index=idx,
    )
    oos.to_parquet(art / "oos_predictions.parquet")
    labels = pd.DataFrame(
        {
            "direction": [1, -1],
            "label": [1, -1],
            "ret_R": [2.0, -1.0],
            "killzone": ["SB_AM", ""],
        },
        index=idx,
    )
    labels.index.name = "event_time"
    labels_path = tmp_path / "labels_ES_kzall.parquet"
    labels.to_parquet(labels_path)
    metrics = {
        "run_id": "w20-kz",
        "cost_model": {"SB_AM": {"cost_R": 0.1}},
        "cost_sweep": [{"cost_R": 0.0}, {"cost_R": 1.0}],
    }
    (run_dir / "metrics.json").write_text(json.dumps(metrics))
    return run_dir, labels_path


def test_run_kz_control_arms(tmp_path):
    run_dir, labels_path = _kz_run(tmp_path)
    summary = run_kz_control(run_dir, labels_path, n_boot=200)
    assert summary["run_id"] == "w20-kz"
    inside = summary["arms"]["inside"]
    outside = summary["arms"]["outside"]
    assert inside["n_events"] == 1 and inside["n_acted"] == 1
    assert (
        outside["n_events"] == 1 and outside["n_acted"] == 1
    )  # act flag frozen; arm split is by time
    # arm parquets written and gate-compatible (same schema + in_sb_window)
    p_in = run_dir / "artifacts" / "oos_predictions_kz_inside.parquet"
    p_out = run_dir / "artifacts" / "oos_predictions_kz_outside.parquet"
    assert p_in.exists() and p_out.exists()
    din = pd.read_parquet(p_in)
    dout = pd.read_parquet(p_out)
    assert din["in_sb_window"].all() and not dout["in_sb_window"].any()
    assert len(din) == 1 and len(dout) == 1
    # gate-style metrics per arm: cost sweep rows (grid from the run's metrics: 0.0/1.0)
    assert inside["cost_sweep"] and {r["cost_R"] for r in inside["cost_sweep"]} == {0.0, 1.0}
    assert inside["realistic_cost_row"]["cost_R"] == 1.0
    assert inside["realistic_cost_row"]["expectancy_R"] == pytest.approx(
        2.0 - 0.1
    )  # 2R minus SB_AM cost
    # metrics.json merged with the kz_control section, existing keys untouched
    m = json.loads((run_dir / "metrics.json").read_text())
    assert "kz_control" in m and m["cost_model"] == {"SB_AM": {"cost_R": 0.1}}
    assert (run_dir / "artifacts" / "kz_control_summary.json").exists()
    # join by event_time brought the label-side columns over
    assert "label" in din.columns
    # unknown arm rejected
    with pytest.raises(ValueError):
        run_kz_control(run_dir, labels_path, arms=("bogus",))


# ---------------------------------------------------------------------------
# 11. gap930: the 9:30-gap CE-by-10:00 claim
# ---------------------------------------------------------------------------


def _gap_frame() -> pd.DataFrame:
    """Three NY sessions (2023-01-02/03/04), bars 09:30-10:00 NY each (14:30-15:00 UTC).

    day1: flat around 100, last close 100.0 (the prior settlement for day2).
    day2: 09:30 open 102.0 -> gap +2.0, CE 101.0, and a 09:45 bar with Low 100.9 -> touched.
    day3: 09:30 open 101.5 (prev close = day2 last close 101.0) -> gap +0.5, CE 101.25,
         lows stay >= 101.4 -> NOT touched.
    """
    rows = []
    # (day, 09:30 open, touch low at 09:45, forced last close)
    days = [
        ("2023-01-02", 100.0, None, None),
        ("2023-01-03", 102.0, 100.9, 101.0),
        ("2023-01-04", 101.5, None, None),
    ]
    for day, open930, touch_low, last_close in days:
        base = pd.Timestamp(f"{day} 14:30", tz="UTC")  # 09:30 NY
        prev_c = None
        for k in range(31):  # 09:30..10:00 NY inclusive
            t = base + pd.Timedelta(minutes=k)
            o = open930 if k == 0 else prev_c
            c = o
            if last_close is not None and k == 30:
                c = last_close
            h = max(o, c) + 0.1
            l = min(o, c) - 0.1
            if touch_low is not None and k == 15:  # 09:45 NY bar dips through the CE
                l = touch_low
            rows.append([t, o, h, l, c, 10])
            prev_c = c
    df = pd.DataFrame(rows, columns=["ts", "Open", "High", "Low", "Close", "Volume"])
    df = df.set_index(pd.DatetimeIndex(df["ts"])).drop(columns=["ts"])
    df["ATR"] = 1.0
    return df


def test_gap930_table_known_answers():
    df = _gap_frame()
    tab = gap930_table(df)
    assert len(tab) == 2  # day1 has no prior session -> skipped
    d2 = tab.loc[pd.Timestamp("2023-01-03").date()]
    assert d2["prev_close"] == pytest.approx(100.0)  # prior NY session's last bar close
    assert d2["open930"] == pytest.approx(102.0)
    assert d2["gap"] == pytest.approx(2.0)
    assert d2["ce"] == pytest.approx(101.0)  # 50% of the gap
    assert bool(d2["touched_by_1000"]) is True and d2["minutes_to_touch"] == pytest.approx(15.0)
    d3 = tab.loc[pd.Timestamp("2023-01-04").date()]
    assert d3["prev_close"] == pytest.approx(101.0)  # day2 last close (documented choice)
    assert d3["gap"] == pytest.approx(0.5)
    assert bool(d3["touched_by_1000"]) is False


def test_gap930_analysis_thresholds_and_ci(tmp_path):
    df = _gap_frame()
    s = gap930_analysis(df)
    assert s["n_sessions"] == 2
    assert s["prev_close_choice"].startswith("prior NY session's last 1m bar close")
    th = s["thresholds"]
    # top-quartile |gap| of {2.0, 0.5} = 1.625 -> only the 2.0 gap qualifies -> hit 1/1
    assert th["top_quartile_abs_gap"]["n_sessions"] == 1
    assert th["top_quartile_abs_gap"]["hit_rate"] == 1.0
    # |gap| >= 0.25*ATR (ATR=1.0) -> both sessions -> hit rate 0.5
    assert th["abs_gap_ge_0.25_atr"]["n_sessions"] == 2
    assert th["abs_gap_ge_0.25_atr"]["hit_rate"] == 0.5
    lo, hi = th["abs_gap_ge_0.25_atr"]["ci95_lower"], th["abs_gap_ge_0.25_atr"]["ci95_upper"]
    assert 0.0 <= lo < 0.5 < hi <= 1.0
    # the ~70% claim is reported per threshold with a CI
    claim = s["claim_70pct_by_1000"]
    assert "70%" in claim["text"] and "10:00" in claim["deadline"]
    assert set(claim["per_threshold_vs_0.70"]) == set(th)
    # run_gap930 writes runs-style JSON
    out = tmp_path / "runs" / "gap930_ES.json"
    s2 = run_gap930(df, "ES", out_json=out)
    assert s2["symbol"] == "ES"
    loaded = json.loads(out.read_text())
    assert loaded["n_sessions"] == 2 and "thresholds" in loaded
    # Wilson CI known answer: 7/10 -> approx (0.3967, 0.8921)
    lo, hi = wilson_ci(7, 10)
    assert lo == pytest.approx(0.3967, abs=2e-3) and hi == pytest.approx(0.8921, abs=2e-3)
    lo0, hi0 = wilson_ci(0, 0)
    assert np.isnan(lo0) and np.isnan(hi0)


# ---------------------------------------------------------------------------
# 12. features: dol_range pool-range columns (causal)
# ---------------------------------------------------------------------------


def test_add_dol_map_pool_range_columns_causal():
    # two NY sessions: 2023-01-02 14:00 UTC (09:00 NY) + 2023-01-03 14:00 UTC
    idx = pd.DatetimeIndex(
        list(pd.date_range("2023-01-02 14:00", periods=390, freq="1min", tz="UTC"))
        + list(pd.date_range("2023-01-03 14:00", periods=400, freq="1min", tz="UTC"))
    )
    n = len(idx)
    rng = np.random.default_rng(5)
    close = 100 + np.cumsum(rng.normal(0, 0.1, n))
    df = pd.DataFrame(
        {
            "Open": close,
            "High": close + 0.3,
            "Low": close - 0.3,
            "Close": close,
            "Volume": 10.0,
        },
        index=idx,
    )
    df["ATR"] = 0.6
    df["swing_high"] = np.nan
    df["swing_low"] = np.nan
    out = add_dol_map(df, df["ATR"], FeatureConfig())
    assert "dol_range_day_pts" in out.columns and "dol_range_week_pts" in out.columns
    # day1 (2023-01-02): no prior session -> NaN
    day1 = out.loc["2023-01-02"]
    assert day1["dol_range_day_pts"].isna().all()
    # day2 (2023-01-03): prior NY session range = day1 (High.max - Low.min)
    day2 = out.loc["2023-01-03"]
    day1_range = df.loc["2023-01-02", "High"].max() - df.loc["2023-01-02", "Low"].min()
    assert day2["dol_range_day_pts"].iloc[0] == pytest.approx(day1_range)
    # causality: mutating a LATER bar never changes an earlier bar's pool range
    mut = df.copy()
    mut.loc[mut.index[-1], ["High", "Low"]] = [1e6, 0.0]
    out2 = add_dol_map(mut, mut["ATR"], FeatureConfig())
    pd.testing.assert_series_equal(
        out["dol_range_day_pts"].iloc[:-1], out2["dol_range_day_pts"].iloc[:-1]
    )
    pd.testing.assert_series_equal(
        out["dol_range_week_pts"].iloc[:-1], out2["dol_range_week_pts"].iloc[:-1]
    )


# ---------------------------------------------------------------------------
# 13. Modal wiring: --job kz-control / --job gap930 exist and are lowercase-safe
# ---------------------------------------------------------------------------


def test_modal_app_w20_jobs_wired():
    src = (REPO_ROOT / "modal_app" / "app.py").read_text()
    assert "def kz_control(" in src and "def gap930(" in src
    assert '"kz-control"' in src and '"gap930"' in src
    assert "kz_control.remote(" in src and "gap930.remote(" in src
    assert "run_kz_control" in src and "run_gap930" in src
    # entrypoint params stay lowercase (modal CLI lowercases them — test_modal_app.py)
    assert "gap_years" in src
