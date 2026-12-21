"""Label tests: causal-order confluence, retrace entry, triple-barrier known answers, variants."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sbdrl.config import BarrierConfig, Config, ConfluenceConfig, Paths, VariantCombo
from sbdrl.labels import (
    EXIT_CAP_VARIANTS,
    VariantSpec,
    exit_cap_token,
    find_confluence_events,
    label_variant_sets,
    suffix_for_spec,
    triple_barrier_label,
    variant_spec,
    variant_suffix_meta,
)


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


# ---- W15-a1 (docs/plans/W15.md §2): tp_mode "dol_r" / "dol_cap" — TP at the opposing DoL
# capped at tp_r*R (tp_price = clip(level, entry +/- tp_r*risk)); capped -> tp_source
# "dol_r" and ret_R == tp_r exactly; nearer DoL -> tp_source "dol" with ret_R = dist/risk.
# Cap uses only the entry-time DoL level and entry-time risk (ADR-0009, no lookahead). ----


def _dol_frame(df, level_buy=np.nan, level_sell=np.nan, at=5):
    return pd.DataFrame(
        {
            "dol_buy": np.where(df.index == df.index[at], level_buy, np.nan),
            "dol_sell": np.where(df.index == df.index[at], level_sell, np.nan),
        },
        index=df.index,
    )


def test_label_tp_dol_r_capped_known_answer():
    # Bull event at bar 5; ATR 0.6 -> risk 0.6; tp_r=1.0 -> cap = entry + 0.6.
    # DoL at entry + 4.0 (beyond the cap) -> capped: tp_source "dol_r", ret_R == 1.0 exactly.
    df = _mk(n=40)
    events = pd.DataFrame({"direction": [1]}, index=[df.index[5]])
    entry = df["Close"].iloc[5]
    dol = _dol_frame(df, level_buy=entry + 4.0)
    cfg = BarrierConfig(tp_r=1.0, sl_atr_mult=1.0, vertical_bars=30, tp_mode="dol_r")
    df.loc[df.index[10], "High"] = entry + 4.5  # pierce the DoL (and the cap)
    lab = triple_barrier_label(df, events, df["ATR"], cfg, dol=dol)
    row = lab.iloc[0]
    assert row["tp_source"] == "dol_r"
    assert row["label"] == 1
    assert row["ret_R"] == 1.0  # EXACTLY tp_r when capped (not 4.0/0.6)


def test_label_tp_dol_r_uncapped_keeps_dol_ret():
    # DoL at entry + 0.3 (< cap entry + 0.6) -> uncapped: tp_source "dol", ret_R = 0.3/0.6.
    df = _mk(n=40)
    events = pd.DataFrame({"direction": [1]}, index=[df.index[5]])
    entry = df["Close"].iloc[5]
    dol = _dol_frame(df, level_buy=entry + 0.3)
    cfg = BarrierConfig(tp_r=1.0, sl_atr_mult=1.0, vertical_bars=30, tp_mode="dol_r")
    df.loc[df.index[10], "High"] = entry + 0.35
    lab = triple_barrier_label(df, events, df["ATR"], cfg, dol=dol)
    row = lab.iloc[0]
    assert row["tp_source"] == "dol"
    assert row["label"] == 1
    assert np.isclose(row["ret_R"], 0.3 / 0.6)


def test_label_tp_dol_r_bearish_capped():
    # Bear event (direction -1): cap = entry - tp_r*risk; DoL below the cap -> capped.
    # Post-entry highs are pinned below the SL so the TP is what gets hit.
    df = _mk(n=40)
    events = pd.DataFrame({"direction": [-1]}, index=[df.index[5]])
    entry = df["Close"].iloc[5]
    df.loc[df.index[6:], "High"] = entry + 0.1  # SL at entry+0.6 never touched
    dol = _dol_frame(df, level_sell=entry - 4.0)
    cfg = BarrierConfig(tp_r=2.0, sl_atr_mult=1.0, vertical_bars=30, tp_mode="dol_r")
    df.loc[df.index[10], "Low"] = entry - 4.5  # pierce the sell-side DoL (cap = entry-1.2)
    lab = triple_barrier_label(df, events, df["ATR"], cfg, dol=dol)
    row = lab.iloc[0]
    assert row["tp_source"] == "dol_r"
    assert row["label"] == 1
    assert row["ret_R"] == 2.0  # exactly tp_r


def test_label_tp_dol_r_fallback_and_alias():
    # No DoL on the correct side -> 2R_fallback (same as "dol"), ret_R == tp_r on TP hit.
    df = _mk(n=40)
    events = pd.DataFrame({"direction": [1]}, index=[df.index[5]])
    entry = df["Close"].iloc[5]
    dol = _dol_frame(df)  # all NaN
    cfg = BarrierConfig(tp_r=1.5, sl_atr_mult=1.0, vertical_bars=30, tp_mode="dol_r")
    df.loc[df.index[10], "High"] = entry + 1.5 * 0.6 + 0.01  # pierce the 1.5R fallback TP
    lab = triple_barrier_label(df, events, df["ATR"], cfg, dol=dol)
    assert lab.iloc[0]["tp_source"] == "2R_fallback"
    assert lab.iloc[0]["label"] == 1 and lab.iloc[0]["ret_R"] == 1.5
    # "dol_cap" is an alias of "dol_r": identical labels
    df2 = _mk(n=40)
    dol2 = _dol_frame(df2, level_buy=entry + 4.0)
    df2.loc[df2.index[10], "High"] = entry + 4.5
    lab_cap = triple_barrier_label(
        df2, events, df2["ATR"], replace(cfg, tp_mode="dol_cap"), dol=dol2
    )
    assert lab_cap.iloc[0]["tp_source"] == "dol_r" and lab_cap.iloc[0]["ret_R"] == 1.5
    # uncapped "dol" behaviour is byte-unchanged with a far DoL: ret_R = dist/risk
    lab_dol = triple_barrier_label(df2, events, df2["ATR"], replace(cfg, tp_mode="dol"), dol=dol2)
    assert lab_dol.iloc[0]["tp_source"] == "dol" and np.isclose(lab_dol.iloc[0]["ret_R"], 4.0 / 0.6)
    # unknown tp_mode is rejected loudly
    with pytest.raises(ValueError):
        triple_barrier_label(df, events, df["ATR"], replace(cfg, tp_mode="bogus"), dol=dol)


def test_dol_r_suffix_roundtrip_and_matrix_cells():
    # "tpdolr" cells encode/decode through suffix_for_spec / variant_spec and the W15-a1
    # matrix cells (W15_MATRIX_CELLS) are all emitted by the full variant matrix.
    from sbdrl.labels import _variant_specs

    cfg = Config()
    for suf in ("tpdolr", "slsweep_tpdolr", "tp10_slsweep_tpdolr", "w45_slsweep_tpdolr"):
        spec = variant_spec(suf, cfg, 30)
        assert spec.tp_mode == "dol_r"
        assert suffix_for_spec(spec, cfg, 30) == suf
    specs = _variant_specs(_variants_cfg(), 30)
    assert W15_MATRIX_CELLS <= set(specs)
    for suf in W15_MATRIX_CELLS:
        assert suffix_for_spec(variant_spec(suf, cfg, 30), cfg, 30) == suf


# W16 idea 3 (ADR-0013, docs/plans/W16.md §2.3): the 3 mindol filter cells appended to
# extra_combos (opposing-DoL distance at entry >= 2.0R, suffix token mdol20) on the
# pre-registered W16 label cells. Emitted only when the window + barrier + filter levers are
# all on (labels._variant_specs); with the filter lever off (default) no mdol cell appears.
W16_MDOL_COMBO_KEYS = {
    "w45_slsweep_tpdol_mdol20",
    "w60_slsweep_tpdolr_mdol20",
    "w60_tp15_slsweep_tpdolr_mdol20",
}


def test_w16_mdol_suffix_roundtrip_and_matrix_cells():
    # mdol<r*10> tokens encode/decode through suffix_for_spec / variant_spec, and the 3 W16
    # mindol combo cells are emitted when the filter lever is on (and only then).
    from sbdrl.labels import _variant_specs

    cfg = Config()
    for suf in (
        "mdol20",
        "w45_slsweep_tpdol_mdol20",
        "w60_slsweep_tpdolr_mdol20",
        "w60_tp15_slsweep_tpdolr_mdol20",
    ):
        spec = variant_spec(suf, cfg, 30)
        assert spec.min_dol_r == 2.0
        assert suffix_for_spec(spec, cfg, 30) == suf
    # filter lever off -> no mdol cells (default run stays byte-compatible)
    specs_off = _variant_specs(_variants_cfg(), 30)
    assert not (W16_MDOL_COMBO_KEYS & set(specs_off))
    assert set(specs_off) == ALL_VARIANT_KEYS
    # filter lever on -> the 3 mdol cells appear and round-trip
    specs_on = _variant_specs(_variants_cfg(enable_filter_variants=True), 30)
    assert W16_MDOL_COMBO_KEYS <= set(specs_on)
    for suf in W16_MDOL_COMBO_KEYS:
        assert suffix_for_spec(variant_spec(suf, cfg, 30), cfg, 30) == suf
    # default config: min_dol_r off, filter lever off
    assert cfg.confluence.min_dol_r == 0.0
    assert not cfg.variants.enable_filter_variants


def test_w16_mindol_filter_drops_close_dol_events():
    # find_confluence_events(min_dol_r=k) drops events whose OPPOSING dist_dol_*_R at entry
    # < k (entry-time only — causal); NaN (no DoL on that side) is kept (infinitely far).
    df = _add_bull_setup(_mk_kz(n=80))  # bull event: sweep 5 < mss 10 < fvg 15, entry 18
    df["dist_dol_buy_R"] = 1.0  # opposing (buy-side) DoL 1R away at entry
    df["dist_dol_sell_R"] = 5.0
    ev = find_confluence_events(df, window=30, min_separation=5)
    assert len(ev) == 1
    assert len(find_confluence_events(df, window=30, min_separation=5, min_dol_r=0.5)) == 1
    assert len(find_confluence_events(df, window=30, min_separation=5, min_dol_r=2.0)) == 0
    # bear event uses dist_dol_sell_R: flip to a bear setup
    df2 = _mk_kz(n=80)
    df2.loc[df2.index[5], "sweep_BSL"] = 1
    df2.loc[df2.index[10], "MSS_down"] = 1
    df2.loc[df2.index[15], ["fvg_bear", "fvg_bear_bot", "fvg_bear_top"]] = [1, 99.0, 100.0]
    for j in range(16, 18):
        df2.loc[df2.index[j], "High"] = 98.5  # no retrace up into the gap
    df2.loc[df2.index[18], ["High", "Close"]] = [99.5, 98.6]  # wick into the gap -> fill
    df2["dist_dol_buy_R"] = 5.0
    df2["dist_dol_sell_R"] = 1.5
    assert len(find_confluence_events(df2, window=30, min_separation=5, min_dol_r=2.0)) == 0
    assert len(find_confluence_events(df2, window=30, min_separation=5, min_dol_r=1.0)) == 1
    # NaN opposing distance -> kept (no DoL on that side)
    df3 = _add_bull_setup(_mk_kz(n=80))
    df3["dist_dol_buy_R"] = np.nan
    df3["dist_dol_sell_R"] = np.nan
    assert len(find_confluence_events(df3, window=30, min_separation=5, min_dol_r=2.0)) == 1
    # missing columns with min_dol_r > 0 -> loud KeyError (like the ATR requirement)
    df4 = _add_bull_setup(_mk_kz(n=80))
    with pytest.raises(KeyError):
        find_confluence_events(df4, window=30, min_separation=5, min_dol_r=2.0)


def test_w16_mdol_variant_sets_future_mutation_no_lookahead():
    # ADR-0009 leak test for the W16 mindol suffixes: mutate all OHLC bars after T; every
    # mdol variant's events entering <= T must be bit-identical (the mindol filter uses only
    # entry-time dist_dol_*_R at bars <= entry <= T).
    df = _add_bull_setup(_mk_kz(n=120))  # event: sweep 5 < mss 10 < fvg 15, entry 18
    df["dist_dol_buy_R"] = df["Close"] + 5.0 - df["Close"]  # 5R above -> keep at mdol20
    df["dist_dol_buy_R"] = 5.0
    df["dist_dol_sell_R"] = 5.0
    # W20 (ADR-0015): the filter lever now also emits the dolrange cells -> the pool-range
    # columns must be present (large ranges -> events kept, so mdol assertions are unchanged)
    df["dol_range_day_pts"] = 50.0
    df["dol_range_week_pts"] = 80.0
    T = 80
    cfg = _variants_cfg(enable_filter_variants=True)
    base = label_variant_sets(df, cfg, window=30)
    assert W16_MDOL_COMBO_KEYS <= set(base)
    mutated = df.copy()
    rng = np.random.default_rng(11)
    for col in ["Open", "High", "Low", "Close"]:
        mutated.loc[mutated.index[T + 1 :], col] = mutated.loc[
            mutated.index[T + 1 :], col
        ] + rng.normal(0, 5.0, len(mutated.index[T + 1 :]))
    mut = label_variant_sets(mutated, cfg, window=30)
    pos = {t: i for i, t in enumerate(df.index)}
    for suffix in W16_MDOL_COMBO_KEYS:
        b_ev, b_lab = base[suffix]
        a_ev, a_lab = mut[suffix]
        b_ev_f = b_ev[[pos[t] <= T for t in b_ev.index]]
        a_ev_f = a_ev[[pos[t] <= T for t in a_ev.index]]
        pd.testing.assert_frame_equal(b_ev_f, a_ev_f)
        # labels whose whole horizon ends at/before T (entry 18 + vb 60 = 78 <= 80): identical
        cut = T - 60
        b_lab_f = b_lab[[pos[t] <= cut for t in b_lab.index]]
        a_lab_f = a_lab[[pos[t] <= cut for t in a_lab.index]]
        pd.testing.assert_frame_equal(b_lab_f, a_lab_f)
        assert len(b_lab_f) == 1  # the entry-at-18 event is fully pre-cut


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


# ---- week-6 event-scarcity label variants (ROUND7, fix/w6-events; ROUND8 week-7
# additions: windows (30,45,60), w45_v30 combo, per-killzone files at w45, fix/w7-events;
# W9-B fix/w9-labels: full label/target matrix — window axis extended to 90, barrier
# cross tp_r x sl_mode x tp_mode, label modes, entry mode, min_separation axis;
# W11 fix/w11-combos: default extra_combos = window x barrier cross at w45/w60 + sep5
# at w45/w60 — the two ROUND12 winning axes combined) ----

# W11 combo cells (default VariantsConfig.extra_combos): the barrier cross emitted at
# the winning windows w45/w60 (previously only at the default w30) + sep5 there:
#   w45_slsweep_tpdol = (window=45, sl sweep_extreme, tp dol)
#   w45_slsweep       = (window=45, sl sweep_extreme, tp "R" = default 2R)
#   w45_tpdol         = (window=45, sl atr, tp dol)
#   w60_slsweep_tpdol = (window=60, sl sweep_extreme, tp dol)
#   w45_sep5 / w60_sep5 = min_separation 5 at window 45 / 60
W11_COMBO_KEYS = {
    "w45_slsweep_tpdol",
    "w45_slsweep",
    "w45_tpdol",
    "w60_slsweep_tpdol",
    "w45_sep5",
    "w60_sep5",
}

# W15-a1 (docs/plans/W15.md §2 label matrix): the 11 NEW TP:SL-sweep cells appended to
# extra_combos — tp_r {1.0, 1.5, 2.0} x window {45, 60} x exit {slsweep+fixed-R,
# slsweep+dol_r (capped DoL, "tpdolr" token)} minus the one cell that already exists
# from W11 (w45_slsweep). Together with w45_slsweep these are the 12 matrix cells:
#   w45: tp10_slsweep, tp15_slsweep, tp10_slsweep_tpdolr, tp15_slsweep_tpdolr,
#        slsweep_tpdolr        (+ w45_slsweep from W11)
#   w60: tp10_slsweep, tp15_slsweep, w60_slsweep, tp10_slsweep_tpdolr,
#        tp15_slsweep_tpdolr, slsweep_tpdolr
W15_COMBO_KEYS = {
    "w45_tp10_slsweep",
    "w45_tp15_slsweep",
    "w45_tp10_slsweep_tpdolr",
    "w45_tp15_slsweep_tpdolr",
    "w45_slsweep_tpdolr",
    "w60_tp10_slsweep",
    "w60_tp15_slsweep",
    "w60_slsweep",
    "w60_tp10_slsweep_tpdolr",
    "w60_tp15_slsweep_tpdolr",
    "w60_slsweep_tpdolr",
}
# all 12 W15-a1 matrix cells (incl. the W11-existing w45_slsweep)
W15_MATRIX_CELLS = W15_COMBO_KEYS | {"w45_slsweep"}

# W40 (exit-time caps, feat/w40-exit-sizing): the exit-cap axis rides the BARRIER lever —
# the standalone base+cap cells (token "timecap" for the default AM12:30/PM15:30 map,
# "tc<kz><hhmm>..." for the 8-cell sweep grid) plus the same caps on the W11
# w45_slsweep_tpdol combo cell. Emitted when the barrier lever is on (which _variants_cfg
# sets); with the window lever also on the w45 combos appear too (they are part of the
# full matrix here).
W40_TIMECAP_KEYS = {exit_cap_token(cap) for cap in EXIT_CAP_VARIANTS} | {
    f"w45_slsweep_tpdol_{exit_cap_token(cap)}" for cap in EXIT_CAP_VARIANTS
}
W40_TIMECAP_COMBO_KEYS = {f"w45_slsweep_tpdol_{exit_cap_token(cap)}" for cap in EXIT_CAP_VARIANTS}

# The full variant matrix with every enable flag on (defaults: window 30, vertical 60,
# entry fvg_retrace, sep 10, barrier tp_r=2.0 / sl atr / tp 2R, label hit):
# "" + w{45,60,90} + v{30,20} + w45_v30 + SB_* + 23 barrier cells (W9-B 11 + W15-a1
# tp10 cells x4 + dol_r cells x8) + labret/labmfe + entrybar + sep5 (W9-B, 25 sets)
# + the 6 W11 extra_combos + the 11 W15-a1 extra_combos = 54 sets.
# W20 (ADR-0015) adds, with the window/entry levers on (filter lever OFF here):
# "kzall" (all-day, killzone=None) + entry modes etick1/ote62/ote79 + fvgbody = 59 sets.
# W40 adds the 9 standalone timecap cells + the 9 w45_slsweep_tpdol+cap combo cells = 77.
# The dolrange cells (dr10/drw10 + the 2 dr10 extra_combos, W20_DR_COMBO_KEYS below) need
# the FILTER lever on and are tested separately (like the W16 mdol keys).
ALL_VARIANT_KEYS = (
    {
        "",
        "w45",
        "w60",
        "w90",
        "v30",
        "v20",
        "w45_v30",
        "SB_London",
        "SB_AM",
        "SB_PM",
        "tp10",
        "tp15",
        "tp30",
        "slsweep",
        "tpdol",
        "tpdolr",
        "slsweep_tpdolr",
        "tp10_slsweep",
        "tp10_tpdol",
        "tp10_slsweep_tpdol",
        "tp10_tpdolr",
        "tp10_slsweep_tpdolr",
        "tp15_slsweep",
        "tp15_tpdol",
        "tp15_slsweep_tpdol",
        "tp15_tpdolr",
        "tp15_slsweep_tpdolr",
        "tp30_slsweep",
        "tp30_tpdol",
        "tp30_slsweep_tpdol",
        "tp30_tpdolr",
        "tp30_slsweep_tpdolr",
        "slsweep_tpdol",
        "labret",
        "labmfe",
        "entrybar",
        "sep5",
        # W20 (ADR-0015, ADR-0015 spec 2026-12-17): all-day kzall + tick1/ote62/ote79
        # entry modes + the body-close FVG-invalidation cell
        "kzall",
        "etick1",
        "ote62",
        "ote79",
        "fvgbody",
    }
    | W11_COMBO_KEYS
    | W15_COMBO_KEYS
    | W40_TIMECAP_KEYS  # W40 exit-time caps (barrier lever)
)

# W20 (ADR-0015, spec 2.2): the dolrange cells (standalone dr<pts>/drw<pts> + the 2 dr10
# extra_combos on the pre-registered W16 label cells) are emitted only when the FILTER
# lever is on (same gating as the W16 mdol keys) — tested in tests/test_w20.py.
W20_DR_COMBO_KEYS = {
    "dr10",
    "drw10",
    "w45_slsweep_tpdol_dr10",
    "w60_slsweep_tpdol_dr10",
}


def _variants_cfg(**kw) -> Config:
    """Config with the FULL label-variant matrix enabled (all five W9-B axes on; ``kw``
    may override individual enable flags, e.g. ``enable_separation_variants=False``)."""
    flags = dict(
        enable_window_variants=True,
        enable_vertical_variants=True,
        enable_barrier_variants=True,
        enable_entry_variants=True,
        enable_separation_variants=True,
    )
    flags.update(kw)
    cfg = Config()
    return replace(cfg, variants=replace(cfg.variants, **flags))


def _mk_kz(n=80):
    """Synthetic frame whose bars all sit in SB_AM (killzone columns present) + a DoL
    map (dol_buy/dol_sell 5 pts away) so the tpdol variants exercise the real DoL branch."""
    df = _mk(n=n)
    for c in ("SB_London", "SB_AM", "SB_PM"):
        df[c] = 0
    df["SB_AM"] = 1
    df["dol_buy"] = df["Close"] + 5.0
    df["dol_sell"] = df["Close"] - 5.0
    return df


def test_variants_config_defaults_unchanged():
    # The DEFAULT label set contract is unchanged (w30 x v60, retrace, sep 10, hit,
    # tp 2R / sl atr / dol-off, min_move off) so existing evals stay comparable.
    cfg = Config()
    v = cfg.variants
    assert cfg.confluence.window == 30 and cfg.barrier.vertical_bars == 60
    assert cfg.confluence.entry_mode == "fvg_retrace" and cfg.confluence.min_separation == 10
    assert cfg.confluence.min_move_atr == 0.0
    assert cfg.barrier.tp_r == 2.0 and cfg.barrier.sl_mode == "atr" and cfg.barrier.tp_mode == "2R"
    assert cfg.barrier.label_mode == "hit"
    # variant AXIS lists (only used when the enable flags are on):
    assert v.windows == (30, 45, 60, 90)
    assert v.verticals == (60, 30, 20)
    assert v.combos == ((45, 30),)
    assert v.killzone_window == 45
    # W15-a1: tp_r 1.0 added; capped-DoL tp_mode "dol_r" added ("dol_cap" alias normalized)
    assert v.tp_rs == (1.0, 1.5, 2.0, 3.0)
    assert v.sl_modes == ("atr", "sweep_extreme")
    assert v.tp_modes == ("2R", "dol", "dol_r")
    assert v.label_modes == ("hit", "sign_ret_R", "mfe_sign")
    # W20 (ADR-0015): entry modes gain tick1 / ote62 / ote79 (spec Part A / 2.4)
    assert v.entry_modes == ("fvg_retrace", "fvg_bar", "tick1", "ote62", "ote79")
    assert v.min_separations == (10, 5)
    # W20 (ADR-0015): FVG-invalidation axis + dolrange filter axis lists
    assert v.fvg_invalidations == ("bodyclose",)
    assert v.dol_range_pts == (10.0,) and v.dol_range_pools == ("day", "week")
    # W11 default extra_combos (ROUND12_ES): the two winning axes combined — window
    # x barrier cells at w45/w60 + sep5 at w45/w60 (suffixes in W11_COMBO_KEYS below);
    # tp_mode="R" is normalized to the default fixed-R "2R" by VariantCombo.__post_init__.
    # W15-a1 appends the 11 new TP:SL-sweep cells (W15_COMBO_KEYS below).
    assert v.extra_combos[:6] == (
        VariantCombo(window=45, sl_mode="sweep_extreme", tp_mode="dol"),  # w45_slsweep_tpdol
        VariantCombo(window=45, sl_mode="sweep_extreme", tp_mode="2R"),  # w45_slsweep
        VariantCombo(window=45, sl_mode="atr", tp_mode="dol"),  # w45_tpdol
        VariantCombo(window=60, sl_mode="sweep_extreme", tp_mode="dol"),  # w60_slsweep_tpdol
        VariantCombo(window=45, min_separation=5),  # w45_sep5
        VariantCombo(window=60, min_separation=5),  # w60_sep5
    )
    assert len(v.extra_combos) == 22  # 6 W11 + 11 W15-a1 + 3 W16 mindol + 2 W20 dr10 (ADR-0015)
    assert VariantCombo(window=45, tp_mode="R").tp_mode == "2R"  # alias normalization
    assert VariantCombo(window=60, tp_mode="dol_cap").tp_mode == "dol_r"  # W15-a1 alias
    # W20 (ADR-0015) ConfluenceConfig defaults: all new axes OFF (byte-identical default)
    assert cfg.confluence.tick_size_pts == 0.25  # ES 1 pt = 4 ticks
    assert cfg.confluence.fvg_invalidate == "none"
    assert cfg.confluence.min_dol_range_pts == 0.0
    assert cfg.confluence.dol_range_pool == "day"
    assert cfg.confluence.ote_window_ny == (510, 660)  # 08:30-11:00 NY
    assert not v.enable_window_variants and not v.enable_vertical_variants
    assert not v.enable_barrier_variants and not v.enable_entry_variants
    assert not v.enable_separation_variants and not v.enable_filter_variants
    # cost model defaults (W9-B): 0.3 pt SPX CFD RTH, 1.5 pt at 03:00 SB_London
    assert cfg.cost.spread_pts == 0.3
    assert cfg.cost.spread_pts_for("SB_London") == 1.5
    assert cfg.cost.spread_pts_for("SB_AM") == 0.3
    assert cfg.cost.spread_pts_for("other") == 0.3


def test_variant_suffix_meta_parsing():
    cfg = Config()
    assert variant_suffix_meta("", cfg, 30) == (30, 60, None)
    assert variant_suffix_meta("w45", cfg, 30) == (45, 60, None)
    assert variant_suffix_meta("w60", cfg, 30) == (60, 60, None)
    assert variant_suffix_meta("w90", cfg, 30) == (90, 60, None)
    assert variant_suffix_meta("v20", cfg, 30) == (30, 20, None)
    assert variant_suffix_meta("w45_v30", cfg, 30) == (45, 30, None)
    assert variant_suffix_meta("SB_AM", cfg, 30) == (45, 60, "SB_AM")
    # W9-B compound suffixes decode through variant_spec
    assert variant_spec("tp10", cfg, 30).tp_r == 1.0  # W15-a1
    assert variant_spec("tp15", cfg, 30).tp_r == 1.5
    assert variant_spec("tp30", cfg, 30).tp_r == 3.0
    assert variant_spec("slsweep", cfg, 30).sl_mode == "sweep_extreme"
    assert variant_spec("tpdol", cfg, 30).tp_mode == "dol"
    # W15-a1: capped-DoL token "tpdolr" decodes to tp_mode "dol_r"
    assert variant_spec("tpdolr", cfg, 30).tp_mode == "dol_r"
    assert variant_spec("slsweep_tpdolr", cfg, 30).tp_mode == "dol_r"
    assert variant_spec("slsweep_tpdolr", cfg, 30).sl_mode == "sweep_extreme"
    s15 = variant_spec("w60_tp15_slsweep_tpdolr", cfg, 30)
    assert (s15.window, s15.tp_r, s15.sl_mode, s15.tp_mode) == (60, 1.5, "sweep_extreme", "dol_r")
    assert variant_spec("labret", cfg, 30).label_mode == "sign_ret_R"
    assert variant_spec("labmfe", cfg, 30).label_mode == "mfe_sign"
    assert variant_spec("entrybar", cfg, 30).entry_mode == "fvg_bar"
    assert variant_spec("sep5", cfg, 30).min_separation == 5
    spec = variant_spec("tp15_slsweep_tpdol", cfg, 30)
    assert (spec.tp_r, spec.sl_mode, spec.tp_mode) == (1.5, "sweep_extreme", "dol")
    assert (spec.window, spec.vertical_bars, spec.killzone) == (30, 60, None)
    # W11 combo suffixes (window x barrier at w45/w60 + sep5 at w45/w60) decode + round-trip
    assert variant_suffix_meta("w45_slsweep_tpdol", cfg, 30) == (45, 60, None)
    assert variant_suffix_meta("w60_slsweep_tpdol", cfg, 30) == (60, 60, None)
    assert variant_suffix_meta("w45_sep5", cfg, 30) == (45, 60, None)
    assert variant_suffix_meta("w60_sep5", cfg, 30) == (60, 60, None)
    s = variant_spec("w45_slsweep_tpdol", cfg, 30)
    assert (s.window, s.sl_mode, s.tp_mode) == (45, "sweep_extreme", "dol")
    s = variant_spec("w45_slsweep", cfg, 30)  # tp "R"/"2R" == default -> no token
    assert (s.window, s.sl_mode, s.tp_mode) == (45, "sweep_extreme", None)
    s = variant_spec("w45_tpdol", cfg, 30)  # sl "atr" == default -> no token
    assert (s.window, s.sl_mode, s.tp_mode) == (45, None, "dol")
    assert (variant_spec("w60_slsweep_tpdol", cfg, 30).window) == 60
    assert (
        variant_spec("w45_sep5", cfg, 30).window,
        variant_spec("w45_sep5", cfg, 30).min_separation,
    ) == (45, 5)
    assert (
        variant_spec("w60_sep5", cfg, 30).window,
        variant_spec("w60_sep5", cfg, 30).min_separation,
    ) == (60, 5)
    for suf in W11_COMBO_KEYS | W15_COMBO_KEYS:
        assert suffix_for_spec(variant_spec(suf, cfg, 30), cfg, 30) == suf  # round-trip
    # W15-a1: every matrix cell of the 12-cell TP:SL sweep round-trips (incl. tpdolr cells)
    for suf in W15_MATRIX_CELLS:
        spec = variant_spec(suf, cfg, 30)
        assert suffix_for_spec(spec, cfg, 30) == suf
        assert spec.sl_mode in (None, "sweep_extreme")  # all sweep cells carry slsweep
    with pytest.raises(ValueError):
        variant_suffix_meta("bogus", cfg, 30)
    with pytest.raises(ValueError):
        variant_spec("tp99x", cfg, 30)
    with pytest.raises(ValueError):
        variant_spec("tpdolx", cfg, 30)  # unknown tp-mode token


def test_variant_suffix_roundtrip_all_matrix_cells():
    # every suffix emitted by the full matrix re-encodes to itself (decodable suffix map)
    cfg = _variants_cfg()
    df = _add_bull_setup(_mk_kz(n=80))
    sets = label_variant_sets(df, cfg, window=30)
    assert set(sets) == ALL_VARIANT_KEYS
    for suffix in sets:
        assert suffix_for_spec(variant_spec(suffix, cfg, 30), cfg, 30) == suffix


def _add_bull_setup_wide(df, sweep=5, mss=10, fvg=40, retrace=50):
    """Bull setup with sweep->fvg span 35 bars: accepted by window 45, rejected by window 30."""
    df.loc[df.index[sweep], "sweep_SSL"] = 1
    df.loc[df.index[mss], "MSS_up"] = 1
    df.loc[df.index[fvg], ["fvg_bull", "fvg_bull_bot", "fvg_bull_top"]] = [1, 100.0, 101.0]
    for j in range(fvg + 1, retrace):
        df.loc[df.index[j], "Low"] = 101.5  # no retrace into the gap before `retrace`
    df.loc[df.index[retrace], ["Low", "Close"]] = [100.5, 101.4]  # wick into the gap -> fill
    return df


def test_variant_label_sets_default_only_when_disabled():
    df = _add_bull_setup(_mk(n=80))
    sets = label_variant_sets(df, Config(), window=30)
    assert set(sets) == {""}  # default flags off -> only the default set
    events, labels = sets[""]
    assert len(events) == 1 and len(labels) == 1
    # identical to the direct single-window call
    ev2 = find_confluence_events(df, window=30, min_separation=5)
    lab2 = triple_barrier_label(df, ev2, df["ATR"], BarrierConfig())
    pd.testing.assert_frame_equal(labels, lab2)


def test_variant_label_sets_window_and_vertical_keys():
    df = _add_bull_setup(_mk(n=80))
    sets = label_variant_sets(df, _variants_cfg(), window=30)
    assert set(sets) == ALL_VARIANT_KEYS
    # vertical variants reuse the SAME events (same index) — only the horizon changes
    assert sets["v30"][0].index.equals(sets[""][0].index)
    assert sets["v20"][0].index.equals(sets[""][0].index)
    # span 10 < 30 < 45 < 60: default, w45 and w60 all accept the setup
    assert len(sets[""][0]) == len(sets["w45"][0]) == len(sets["w60"][0]) == 1
    assert (sets["v20"][1]["bars_held"] <= 20).all()
    assert (sets["v30"][1]["bars_held"] <= 30).all()
    # week-7 combo w45_v30: the w45 events relabeled at horizon 30
    assert sets["w45_v30"][0].index.equals(sets["w45"][0].index)
    assert (sets["w45_v30"][1]["bars_held"] <= 30).all()
    # W11 extra_combos share the events of their window set (same window/entry/separation)
    for suf in ("w45_slsweep_tpdol", "w45_slsweep", "w45_tpdol", "w45_sep5"):
        assert sets[suf][0].index.equals(sets["w45"][0].index), suf
    for suf in ("w60_slsweep_tpdol", "w60_sep5"):
        assert sets[suf][0].index.equals(sets["w60"][0].index), suf
    # W15-a1 sweep cells likewise follow their window's event set
    for suf in W15_COMBO_KEYS:
        w = "w45" if suf.startswith("w45") else "w60"
        assert sets[suf][0].index.equals(sets[w][0].index), suf
    # _mk has no SB_* columns -> events carry killzone "" -> per-killzone sets are empty
    for kz in ("SB_London", "SB_AM", "SB_PM"):
        assert len(sets[kz][0]) == 0 and len(sets[kz][1]) == 0


def test_variant_per_killzone_and_combo_consistency():
    # Per-killzone files (week-7): the killzone_window (45) events filtered to one killzone,
    # labeled at the default vertical — labels identical to the w45 labels restricted to
    # that killzone. The w45_v30 combo labels equal the w45 events at horizon 30.
    df = _add_bull_setup(_mk_kz(n=80))  # event lands in SB_AM
    sets = label_variant_sets(df, _variants_cfg(), window=30)
    assert set(sets) == ALL_VARIANT_KEYS
    assert len(sets["w45"][0]) == 1
    assert sets["w45"][0].iloc[0]["killzone"] == "SB_AM"
    am_ev, am_lab = sets["SB_AM"]
    assert len(am_ev) == 1 and len(am_lab) == 1
    assert (am_ev["killzone"] == "SB_AM").all()
    assert len(sets["SB_London"][0]) == 0 and len(sets["SB_PM"][0]) == 0
    w45_lab = sets["w45"][1]
    pd.testing.assert_frame_equal(am_lab, w45_lab[w45_lab["killzone"] == "SB_AM"])
    combo_lab = triple_barrier_label(
        df, sets["w45"][0], df["ATR"], cfg=replace(Config().barrier, vertical_bars=30)
    )
    pd.testing.assert_frame_equal(sets["w45_v30"][1], combo_lab)


def test_variant_window_w45_catches_wider_span():
    df = _add_bull_setup_wide(_mk(n=80))  # sweep 5 -> fvg 40: span 35
    sets = label_variant_sets(df, _variants_cfg(), window=30)
    assert len(sets[""][0]) == 0  # default window 30 rejects span 35 (t - s >= window)
    assert len(sets["w45"][0]) == 1  # window 45 accepts
    assert len(sets["w60"][0]) == 1  # window 60 accepts
    assert len(sets["w90"][0]) == 1  # W9-B: window 90 accepts
    assert len(sets["w45"][1]) == 1
    assert sets["w45"][0].iloc[0]["fvg_time"] == df.index[40]
    # vertical variants still label the (empty) default-window event set
    assert len(sets["v30"][0]) == 0 and len(sets["v20"][0]) == 0
    # the w45_v30 combo follows the (non-empty) w45 events at horizon 30
    assert len(sets["w45_v30"][0]) == 1
    assert (sets["w45_v30"][1]["bars_held"] <= 30).all()
    # W11 combos follow their window set: span 35 accepted at w45/w60 (not at w30)
    for suf in (
        "w45_slsweep_tpdol",
        "w45_slsweep",
        "w45_tpdol",
        "w45_sep5",
        "w60_slsweep_tpdol",
        "w60_sep5",
    ):
        assert len(sets[suf][0]) == 1 and len(sets[suf][1]) == 1, suf
    # W15-a1 sweep cells (incl. all tpdolr capped-DoL cells) follow their window set
    for suf in W15_COMBO_KEYS:
        assert len(sets[suf][0]) == 1 and len(sets[suf][1]) == 1, suf


def test_variant_label_sets_future_mutation_no_lookahead():
    # Leak test for the WHOLE variant matrix (W9-B + W11 combos + W15-a1 sweep cells):
    # mutate all OHLC bars after T; every variant's events entering <= T must be
    # bit-identical, and every variant's LABELS whose whole barrier horizon ends
    # at/before T (entry_pos + vertical <= T) must be bit-identical. Covers ALL 54
    # suffixes — window/vertical/combo/killzone sets, the barrier cross (tp_r x sl_mode
    # x tp_mode, incl. the DoL branch via fixed dol cols AND the W15-a1 capped-DoL
    # "dol_r" branch: the cap uses only the entry-time DoL level and entry-time risk),
    # the label modes, the entry-mode set, the min_separation set, the W11 extra_combos
    # and the 11 W15-a1 extra_combos.
    # (Labels legitimately use post-entry bars — that is the horizon, not lookahead.)
    # n=120 with T=80 so even the v60 horizon of the entry-at-18 event (18+60=78 <= 80)
    # is fully pre-cut: EVERY suffix gets label-level comparison, incl. all W11 + W15.
    df = _add_bull_setup(_mk_kz(n=120))  # event: sweep 5 < mss 10 < fvg 15, entry (retrace) at 18
    T = 80
    cfg = _variants_cfg()
    base = label_variant_sets(df, cfg, window=30)
    mutated = df.copy()
    rng = np.random.default_rng(11)
    for col in ["Open", "High", "Low", "Close"]:
        mutated.loc[mutated.index[T + 1 :], col] = mutated.loc[
            mutated.index[T + 1 :], col
        ] + rng.normal(0, 5.0, len(mutated.index[T + 1 :]))
    mut = label_variant_sets(mutated, cfg, window=30)
    assert set(base) == set(mut) == ALL_VARIANT_KEYS
    pos = {t: i for i, t in enumerate(df.index)}
    n_label_cmp = 0
    label_covered: set[str] = set()
    for suffix, (b_ev, b_lab) in base.items():
        a_ev, a_lab = mut[suffix]
        _, vb, _kz = variant_suffix_meta(suffix, cfg, 30)
        # events entering at/before T: bit-identical (entry mode / min_separation /
        # min-move filter all use only bars <= entry <= T)
        b_ev_f = b_ev[[pos[t] <= T for t in b_ev.index]]
        a_ev_f = a_ev[[pos[t] <= T for t in a_ev.index]]
        pd.testing.assert_frame_equal(b_ev_f, a_ev_f)
        # labels whose full horizon ends at/before T (entry_pos + vb <= T): bit-identical
        # (barrier variants use SL sweep extreme / DoL / ATR at bars <= entry <= cut)
        cut = T - vb
        if cut >= 0:
            b_lab_f = b_lab[[pos[t] <= cut for t in b_lab.index]]
            a_lab_f = a_lab[[pos[t] <= cut for t in a_lab.index]]
            pd.testing.assert_frame_equal(b_lab_f, a_lab_f)
            n_label_cmp += len(b_lab_f)
            if len(b_lab_f):
                label_covered.add(suffix)
    assert n_label_cmp >= 1  # the entry-at-18 event's labels are fully pre-T
    # ALL combo suffixes (W11 + W15-a1, incl. every tpdolr cell) are covered at the
    # LABEL level (vb=60, entry 18, cut 20)
    assert (W11_COMBO_KEYS | W15_COMBO_KEYS) <= label_covered


def _expected_variant_files() -> set[str]:
    """labels.parquet + labels_<suffix>.parquet for every suffix in ALL_VARIANT_KEYS."""
    return {"labels.parquet"} | {f"labels_{s}.parquet" for s in ALL_VARIANT_KEYS if s}


def test_run_features_and_labels_writes_variant_files(tmp_path, monkeypatch):
    # End-to-end on synthetic data: one features run emits labels.parquet + ALL 31
    # variant files of the matrix (W9-B: windows 45/60/90, verticals 30/20, w45_v30,
    # SB_London/AM/PM, the 11-cell barrier cross, labret/labmfe, entrybar, sep5;
    # W11 extra_combos: w45/w60 x barrier cross + sep5 at w45/w60) and the summary
    # carries per-variant counts + the flat label_files map + label_mode_counts +
    # the per-killzone cost_model. With the flags off (default) only labels.parquet
    # (w30/v60) is written — the W11 default combos are NOT emitted.
    import sbdrl.pipeline as pl

    feats = _add_bull_setup(_mk_kz(n=80))  # the single event sits in SB_AM
    monkeypatch.setattr(
        pl, "load_ohlcv", lambda cfg, paths, symbol=None, years=None: feats.iloc[:, :5]
    )
    monkeypatch.setattr(pl, "build_features", lambda df, cfg, news_events=None: feats)

    def _paths() -> Paths:
        return Paths(
            repo_root=tmp_path,
            data=tmp_path / "data",
            raw=tmp_path / "data" / "raw",
            processed=tmp_path / "data" / "processed",
            runs=tmp_path / "runs",
            models=tmp_path / "models",
        )

    def _run(cfg: Config) -> dict:
        p = _paths()
        return pl.run_features_and_labels(
            cfg,
            p,
            out_features=p.processed / "features.parquet",
            out_labels=p.processed / "labels.parquet",
            summary_path=p.runs / "label_summary.json",
        )

    summary = _run(_variants_cfg())
    proc = _paths().processed
    expected_files = _expected_variant_files()
    assert (
        len(expected_files) == 77
    )  # 41 pure-axis (incl. W20 kzall/etick1/ote62/ote79/fvgbody) + 6 W11 + 11 W15-a1
    # + 9 W40 standalone timecap cells + 9 w45_slsweep_tpdol+cap combo cells
    for name in expected_files:
        assert (proc / name).exists(), name
    assert summary["n_events"] == 1
    assert summary["confluence_window"] == 30 and summary["vertical_bars"] == 60
    # flat per-file counts (the single event is in SB_AM; every set labels it once,
    # except the other killzones' files which are empty; the W20 ote62/ote79 sets do not
    # fire on this particular synthetic setup — the fib trigger sits below the retrace
    # low — they are covered with known answers in tests/test_w20.py)
    lf = summary["label_files"]
    assert set(lf) == expected_files
    assert all(v == 1 for k, v in lf.items() if not k.startswith("labels_SB_") and "_ote" not in k)
    assert lf["labels_ote62.parquet"] == 0 and lf["labels_ote79.parquet"] == 0
    assert lf["labels_SB_London.parquet"] == 0 and lf["labels_SB_PM.parquet"] == 0
    assert lf["labels_SB_AM.parquet"] == 1
    # window variants (W9-B adds w90)
    assert set(summary["window_variants"]) == {"45", "60", "90"}
    assert summary["window_variants"]["45"]["n_events"] == 1
    assert summary["window_variants"]["45"]["file"] == "labels_w45.parquet"
    assert summary["window_variants"]["90"]["n_events"] == 1
    assert summary["window_variants"]["90"]["file"] == "labels_w90.parquet"
    # vertical variants (the W40 standalone timecap cell rides the vertical bucket in
    # the summary — pipeline._spec_axis_families has no exit axis; the label_files map is
    # the authoritative per-file count)
    assert set(summary["vertical_variants"]) == {"30", "20", "60"}
    assert summary["vertical_variants"]["20"]["n_events"] == 1  # same events, horizon 20
    assert summary["vertical_variants"]["20"]["vertical_bars"] == 20
    assert summary["vertical_variants"]["20"]["file"] == "labels_v20.parquet"
    v20 = pd.read_parquet(proc / "labels_v20.parquet")
    assert (v20["bars_held"] <= 20).all()
    # compound cells (>= 2 axes overridden): week-7 w45_v30 + the 6 W11 extra_combos
    # + the 11 W15-a1 sweep cells + the 9 W40 w45_slsweep_tpdol+timecap cells
    assert set(summary["combo_variants"]) == (
        {"w45_v30"} | W11_COMBO_KEYS | W15_COMBO_KEYS | W40_TIMECAP_COMBO_KEYS
    )
    cv = summary["combo_variants"]
    combo = cv["w45_v30"]
    assert combo["n_events"] == 1 and combo["confluence_window"] == 45
    assert combo["vertical_bars"] == 30 and combo["file"] == "labels_w45_v30.parquet"
    assert (pd.read_parquet(proc / "labels_w45_v30.parquet")["bars_held"] <= 30).all()
    # W11 window x barrier cells at w45/w60 + sep5 at w45/w60 (spec echo per entry)
    assert cv["w45_slsweep_tpdol"]["file"] == "labels_w45_slsweep_tpdol.parquet"
    assert cv["w45_slsweep_tpdol"]["confluence_window"] == 45
    assert cv["w45_slsweep_tpdol"]["sl_mode"] == "sweep_extreme"
    assert cv["w45_slsweep_tpdol"]["tp_mode"] == "dol"
    assert cv["w45_slsweep"]["file"] == "labels_w45_slsweep.parquet"
    assert cv["w45_slsweep"]["sl_mode"] == "sweep_extreme" and cv["w45_slsweep"]["tp_mode"] == "2R"
    assert cv["w45_tpdol"]["file"] == "labels_w45_tpdol.parquet"
    assert cv["w45_tpdol"]["sl_mode"] == "atr" and cv["w45_tpdol"]["tp_mode"] == "dol"
    assert cv["w60_slsweep_tpdol"]["confluence_window"] == 60
    assert cv["w60_slsweep_tpdol"]["sl_mode"] == "sweep_extreme"
    assert cv["w45_sep5"]["file"] == "labels_w45_sep5.parquet"
    assert cv["w45_sep5"]["confluence_window"] == 45 and cv["w45_sep5"]["min_separation"] == 5
    assert cv["w60_sep5"]["file"] == "labels_w60_sep5.parquet"
    assert cv["w60_sep5"]["confluence_window"] == 60 and cv["w60_sep5"]["min_separation"] == 5
    assert all(e["n_events"] == 1 for e in cv.values())
    # the w45 barrier-combo label file really uses SL=sweep extreme / TP=DoL
    combo_lab = pd.read_parquet(proc / "labels_w45_slsweep_tpdol.parquet")
    assert len(combo_lab) == 1
    assert (combo_lab["sl_source"] == "sweep_extreme").all()
    assert (combo_lab["tp_source"] == "dol").all()
    # W15-a1 sweep cells: spec echo + the capped-DoL ("dol_r") cells really cap the TP
    # at tp_r*R (the synthetic DoL sits at Close+5, far beyond tp_r*risk -> dol_r)
    assert cv["w45_tp10_slsweep"]["file"] == "labels_w45_tp10_slsweep.parquet"
    assert (
        cv["w45_tp10_slsweep"]["tp_r"] == 1.0
        and cv["w45_tp10_slsweep"]["sl_mode"] == "sweep_extreme"
    )
    assert cv["w45_tp10_slsweep"]["tp_mode"] == "2R"
    assert cv["w60_slsweep"]["file"] == "labels_w60_slsweep.parquet"
    assert cv["w60_slsweep"]["confluence_window"] == 60 and cv["w60_slsweep"]["tp_mode"] == "2R"
    for suf, tp_r in (("w45_slsweep_tpdolr", 2.0), ("w60_tp15_slsweep_tpdolr", 1.5)):
        e = cv[suf]
        assert e["tp_mode"] == "dol_r" and e["sl_mode"] == "sweep_extreme"
        assert e["tp_r"] == tp_r
        assert e["file"] == f"labels_{suf}.parquet"
        lab = pd.read_parquet(proc / e["file"])
        assert (lab["sl_source"] == "sweep_extreme").all()
        assert (lab["tp_source"] == "dol_r").all()  # DoL at Close+5 is beyond tp_r*R -> capped
        assert (lab["ret_R"] == tp_r).all()  # capped TP -> ret_R == tp_r exactly
    lab_tp10 = pd.read_parquet(proc / "labels_w45_tp10_slsweep.parquet")
    assert (lab_tp10["tp_source"] == "2R").all() and (lab_tp10["ret_R"].abs() <= 1.0 + 1e-9).all()
    # week-7 per-killzone files at window 45 + the W20 all-day "kzall" set (window lever)
    assert set(summary["killzone_variants"]) == {"SB_London", "SB_AM", "SB_PM", "kzall"}
    kz_am = summary["killzone_variants"]["SB_AM"]
    assert kz_am["n_events"] == 1 and kz_am["killzone"] == "SB_AM"
    assert kz_am["confluence_window"] == 45 and kz_am["file"] == "labels_SB_AM.parquet"
    assert summary["killzone_variants"]["SB_London"]["n_events"] == 0
    sb_am = pd.read_parquet(proc / "labels_SB_AM.parquet")
    assert len(sb_am) == 1 and (sb_am["killzone"] == "SB_AM").all()
    kzall = summary["killzone_variants"]["kzall"]
    assert kzall["n_events"] == 1 and kzall["all_day"] is True
    assert kzall["confluence_window"] == 30 and kzall["file"] == "labels_kzall.parquet"
    # W9-B barrier cross (tp_r x sl_mode x tp_mode) — 11 pure-barrier cells, spec echo
    # per entry (the W11 w45/w60 barrier cells are compound -> combo_variants above)
    pure_axis_keys = {
        "",
        "w45",
        "w60",
        "w90",
        "v30",
        "v20",
        "SB_London",
        "SB_AM",
        "SB_PM",
        "kzall",  # W20 (ADR-0015): all-day set, filed under killzone_variants
        "labret",
        "labmfe",
        "entrybar",
        "etick1",  # W20 entry modes / invalidation ride the entry lever
        "ote62",
        "ote79",
        "fvgbody",
        "sep5",
    }
    # W40: the standalone timecap cells ride the vertical bucket and the
    # w45_slsweep_tpdol+cap cells the combo bucket (see above) — neither is a pure
    # barrier cell, so subtract the W40 keys here too
    assert set(summary["barrier_variants"]) == (
        ALL_VARIANT_KEYS
        - pure_axis_keys
        - ({"w45_v30"} | W11_COMBO_KEYS | W15_COMBO_KEYS | W40_TIMECAP_KEYS)
    )
    bv = summary["barrier_variants"]
    assert (
        bv["slsweep"]["sl_mode"] == "sweep_extreme"
        and bv["slsweep"]["file"] == "labels_slsweep.parquet"
    )
    assert bv["tpdol"]["tp_mode"] == "dol" and bv["tpdol"]["file"] == "labels_tpdol.parquet"
    assert bv["tp15"]["tp_r"] == 1.5 and bv["tp30"]["tp_r"] == 3.0
    assert bv["tp15_slsweep_tpdol"]["file"] == "labels_tp15_slsweep_tpdol.parquet"
    assert all(e["n_events"] == 1 and e["vertical_bars"] == 60 for e in bv.values())
    # slsweep labels use the swept extreme as SL (sl_source recorded)
    slsweep_lab = pd.read_parquet(proc / "labels_slsweep.parquet")
    assert (slsweep_lab["sl_source"] == "sweep_extreme").all()
    # label-mode variants + per-mode counts (W9-B item 2)
    assert set(summary["label_mode_variants"]) == {"labret", "labmfe"}
    assert set(summary["label_mode_counts"]) == {"hit", "sign_ret_R", "mfe_sign"}
    assert summary["label_mode_variants"]["labret"]["label_mode"] == "sign_ret_R"
    assert summary["label_mode_variants"]["labmfe"]["label_mode"] == "mfe_sign"
    assert summary["label_mode_counts"]["hit"] == summary["label_distribution"]
    # entry + separation variants (W20 adds etick1/ote62/ote79 entry modes + fvgbody)
    assert set(summary["entry_variants"]) == {"entrybar", "etick1", "ote62", "ote79", "fvgbody"}
    assert summary["entry_variants"]["entrybar"]["entry_mode"] == "fvg_bar"
    assert summary["entry_variants"]["entrybar"]["file"] == "labels_entrybar.parquet"
    assert summary["entry_variants"]["etick1"]["entry_mode"] == "tick1"
    assert summary["entry_variants"]["ote62"]["entry_mode"] == "ote62"
    assert summary["entry_variants"]["fvgbody"]["fvg_invalidate"] == "bodyclose"
    assert summary["entry_variants"]["fvgbody"]["file"] == "labels_fvgbody.parquet"
    # the tick1 entry really fills at the FVG edge + 1 tick (101.0 + 0.25 = 101.25)
    tick1_ev = pd.read_parquet(proc / "labels_etick1.parquet")
    assert len(tick1_ev) == 1 and tick1_ev.iloc[0]["entry_price"] == pytest.approx(101.25)
    assert set(summary["separation_variants"]) == {"sep5"}
    assert summary["separation_variants"]["sep5"]["min_separation"] == 5
    # per-killzone cost model (W9-B item 4): R size = median ATR at event time (0.6 here),
    # spread 0.3 pt (SB_AM) -> cost_R 0.5; only killzones with events appear
    cm = summary["cost_model"]
    assert set(cm) == {"SB_AM"}
    assert cm["SB_AM"]["r_size_pt"] == pytest.approx(0.6)
    assert cm["SB_AM"]["spread_pts"] == pytest.approx(0.3)
    assert cm["SB_AM"]["cost_R"] == pytest.approx(0.3 / 0.6)
    # variants_config echo (incl. the W11 + W15-a1 default extra_combos, tp "R"->"2R",
    # "dol_cap"->"dol_r" normalized)
    vc = summary["variants_config"]
    assert vc["windows"] == [30, 45, 60, 90] and vc["tp_rs"] == [1.0, 1.5, 2.0, 3.0]
    assert vc["tp_modes"] == ["2R", "dol", "dol_r"]
    assert vc["enable_barrier_variants"] is True
    assert len(vc["extra_combos"]) == 22  # 6 W11 + 11 W15-a1 + 3 W16 mindol + 2 W20 dr10
    assert vc["extra_combos"][0] == {
        "window": 45,
        "vertical_bars": None,
        "tp_r": None,
        "sl_mode": "sweep_extreme",
        "tp_mode": "dol",
        "label_mode": None,
        "entry_mode": None,
        "min_separation": None,
        "min_dol_r": None,
        "min_dol_range_pts": None,
        "dol_range_pool": None,
    }
    assert vc["extra_combos"][1]["tp_mode"] == "2R"  # "R" alias normalized
    assert vc["extra_combos"][4] == {
        "window": 45,
        "vertical_bars": None,
        "tp_r": None,
        "sl_mode": None,
        "tp_mode": None,
        "label_mode": None,
        "entry_mode": None,
        "min_separation": 5,
        "min_dol_r": None,
        "min_dol_range_pts": None,
        "dol_range_pool": None,
    }
    # W15-a1 cells echo with their axes (tp10 = tp_r 1.0, tpdolr = dol_r)
    assert vc["extra_combos"][6] == {
        "window": 45,
        "vertical_bars": None,
        "tp_r": 1.0,
        "sl_mode": "sweep_extreme",
        "tp_mode": "2R",
        "label_mode": None,
        "entry_mode": None,
        "min_separation": None,
        "min_dol_r": None,
        "min_dol_range_pts": None,
        "dol_range_pool": None,
    }
    dolr = [c for c in vc["extra_combos"][6:] if c["tp_mode"] == "dol_r"]
    # 6 W15-a1 dol_r cells + 2 W16 mindol dol_r cells (ADR-0013)
    assert len(dolr) == 8 and all(c["sl_mode"] == "sweep_extreme" for c in dolr)
    mdol = [c for c in vc["extra_combos"] if c["min_dol_r"] is not None]
    assert len(mdol) == 3 and all(c["min_dol_r"] == 2.0 for c in mdol)  # W16 mindol cells
    dr = [c for c in vc["extra_combos"] if c["min_dol_range_pts"] is not None]
    assert len(dr) == 2 and all(c["min_dol_range_pts"] == 10.0 for c in dr)  # W20 dr10 cells

    # default config: variants OFF -> only labels.parquet (w30/v60), no variant keys
    import shutil

    shutil.rmtree(tmp_path / "data")
    shutil.rmtree(tmp_path / "runs")
    summary2 = _run(Config())
    assert (proc / "labels.parquet").exists()
    assert not (proc / "labels_w45.parquet").exists()
    assert not (proc / "labels_SB_AM.parquet").exists()
    assert not (proc / "labels_tp15.parquet").exists()
    # W11: default run (all levers off) does NOT emit the extra_combos (they need the
    # window+barrier / window+separation levers) -> labels.parquet stays the only file
    assert not (proc / "labels_w45_slsweep_tpdol.parquet").exists()
    assert not (proc / "labels_w45_slsweep.parquet").exists()
    assert not (proc / "labels_w60_slsweep_tpdol.parquet").exists()
    assert not (proc / "labels_w45_sep5.parquet").exists()
    assert not (proc / "labels_w60_sep5.parquet").exists()
    # W15-a1: default run (all levers off) does NOT emit the new sweep cells either
    assert not (proc / "labels_w45_tp10_slsweep.parquet").exists()
    assert not (proc / "labels_w60_slsweep.parquet").exists()
    assert not (proc / "labels_w45_slsweep_tpdolr.parquet").exists()
    assert not (proc / "labels_w60_tp15_slsweep_tpdolr.parquet").exists()
    assert not (proc / "labels_tp10.parquet").exists()
    assert not (proc / "labels_tpdolr.parquet").exists()
    assert len(summary2["variants_config"]["extra_combos"]) == 22  # defaults still echoed
    for key in (
        "window_variants",
        "vertical_variants",
        "combo_variants",
        "killzone_variants",
        "barrier_variants",
        "label_mode_variants",
        "entry_variants",
        "separation_variants",
        "label_mode_counts",
    ):
        assert key not in summary2, key
    assert summary2["label_files"] == {"labels.parquet": 1}
    assert summary2["confluence_window"] == 30 and summary2["vertical_bars"] == 60
    assert summary2["label_mode"] == "hit" and summary2["tp_r"] == 2.0


def test_run_features_and_labels_variant_files_leak_free(tmp_path, monkeypatch):
    # Synthetic e2e leak test: run the FULL variant matrix (incl. the W11 combos and the
    # W15-a1 sweep cells) twice — once on the base synthetic features, once with all OHLC
    # bars after T mutated — and assert every written labels_*.parquet is leak-free:
    # events entering <= T bit-identical, and labels whose whole horizon ends <= T
    # (entry_pos + vertical <= T) bit-identical. T=80 on n=120 bars so even the v60
    # horizon of the entry-at-18 event ends pre-cut: every suffix incl. all W11 + W15
    # combos (and every tpdolr capped-DoL cell) is compared at the LABEL level.
    T = 80
    base_feats = _add_bull_setup(_mk_kz(n=120))
    mut_feats = base_feats.copy()
    rng = np.random.default_rng(3)
    for col in ["Open", "High", "Low", "Close"]:
        mut_feats.loc[mut_feats.index[T + 1 :], col] = mut_feats.loc[
            mut_feats.index[T + 1 :], col
        ] + rng.normal(0, 5.0, len(mut_feats.index[T + 1 :]))

    def _run_at(root: Path, feats: pd.DataFrame) -> dict:
        import sbdrl.pipeline as pl2

        monkeypatch.setattr(
            pl2, "load_ohlcv", lambda cfg, paths, symbol=None, years=None: feats.iloc[:, :5]
        )
        monkeypatch.setattr(pl2, "build_features", lambda df, cfg, news_events=None: feats)
        p = Paths(
            repo_root=root,
            data=root / "data",
            raw=root / "data" / "raw",
            processed=root / "data" / "processed",
            runs=root / "runs",
            models=root / "models",
        )
        return pl2.run_features_and_labels(
            cfg=_variants_cfg(),
            paths=p,
            out_features=p.processed / "features.parquet",
            out_labels=p.processed / "labels.parquet",
            summary_path=p.runs / "label_summary.json",
        )

    s1 = _run_at(Path(tmp_path) / "a", base_feats)
    s2 = _run_at(Path(tmp_path) / "b", mut_feats)
    assert set(s1["label_files"]) == set(s2["label_files"]) == _expected_variant_files()
    pos = {t: i for i, t in enumerate(base_feats.index)}
    cfg = _variants_cfg()
    label_compared: set[str] = set()
    for suffix in ALL_VARIANT_KEYS:
        name = "labels.parquet" if suffix == "" else f"labels_{suffix}.parquet"
        b = pd.read_parquet(Path(tmp_path) / "a" / "data" / "processed" / name)
        a = pd.read_parquet(Path(tmp_path) / "b" / "data" / "processed" / name)
        vb = variant_suffix_meta(suffix, cfg, 30)[1]
        # same set of events entering <= T (the label frame is indexed by entry time and
        # carries entry_price/direction/killzone)
        assert [t for t in b.index if pos[t] <= T] == [t for t in a.index if pos[t] <= T]
        # rows whose WHOLE horizon ends <= T (entry_pos + vb <= T) are bit-identical —
        # every column of such a row is determined by bars <= T (entry fill, barriers,
        # min-move filter, DoL/SL at bars <= entry, label target)
        cut = T - vb
        if cut >= 0:
            b_f = b[[pos[t] <= cut for t in b.index]]
            a_f = a[[pos[t] <= cut for t in a.index]]
            pd.testing.assert_frame_equal(b_f, a_f)
            if len(b_f):
                label_compared.add(suffix)
    # every combo suffix (W11 + W15-a1, incl. all tpdolr cells) is covered at the label
    # level (entry 18 + vb 60 <= T=80)
    assert (W11_COMBO_KEYS | W15_COMBO_KEYS) <= label_compared


def test_apply_env_overrides_variants(monkeypatch):
    from sbdrl.config import apply_env_overrides

    cfg = Config()
    monkeypatch.setenv("SBDRL_VARIANTS", "1")
    c = apply_env_overrides(cfg)
    v = c.variants
    assert (
        v.enable_window_variants
        and v.enable_vertical_variants
        and v.enable_barrier_variants
        and v.enable_entry_variants
        and v.enable_separation_variants
    )
    monkeypatch.setenv("SBDRL_VARIANTS", "all")
    c = apply_env_overrides(cfg)
    assert c.variants.enable_barrier_variants and c.variants.enable_entry_variants
    monkeypatch.setenv("SBDRL_VARIANTS", "windows")
    c = apply_env_overrides(cfg)
    assert c.variants.enable_window_variants and not c.variants.enable_vertical_variants
    assert not c.variants.enable_barrier_variants
    monkeypatch.setenv("SBDRL_VARIANTS", "verticals")
    c = apply_env_overrides(cfg)
    assert not c.variants.enable_window_variants and c.variants.enable_vertical_variants
    # W9-B narrow axes, incl. comma combos
    monkeypatch.setenv("SBDRL_VARIANTS", "barrier")
    c = apply_env_overrides(cfg)
    assert c.variants.enable_barrier_variants and not c.variants.enable_window_variants
    monkeypatch.setenv("SBDRL_VARIANTS", "entry,separation")
    c = apply_env_overrides(cfg)
    assert c.variants.enable_entry_variants and c.variants.enable_separation_variants
    assert not c.variants.enable_barrier_variants
    monkeypatch.setenv("SBDRL_VARIANTS", "windows,barrier")
    c = apply_env_overrides(cfg)
    assert c.variants.enable_window_variants and c.variants.enable_barrier_variants
    assert not c.variants.enable_entry_variants
    monkeypatch.setenv("SBDRL_VARIANTS", "0")
    c = apply_env_overrides(cfg)
    assert not c.variants.enable_window_variants and not c.variants.enable_vertical_variants
    assert not c.variants.enable_barrier_variants
    monkeypatch.delenv("SBDRL_VARIANTS")
    assert apply_env_overrides(cfg) is cfg


# ---- W9-B (fix/w9-labels, ROUND11 diagnosis items 1-2): min-move filter + label modes ----


def test_min_move_atr_filter_drops_small_move_events():
    # Bull setup: sweep bar 5 has Low 99.0 (deep wick), FVG at 15 [100, 101], retrace at
    # 18 fills at 101.0 -> |entry - sweep extreme| = |101 - 99| = 2.0; ATR = 0.6.
    df = _add_bull_setup(_mk(n=80))
    df.loc[df.index[5], "Low"] = 99.0
    # min_move_atr=0 (default) -> off, event kept
    assert len(find_confluence_events(df, window=30, min_separation=5, min_move_atr=0.0)) == 1
    # 2.0 < 4.0 = 4*0.6 -> dropped at min_move_atr=4
    assert len(find_confluence_events(df, window=30, min_separation=5, min_move_atr=4.0)) == 0
    # 2.0 >= 3.0 = 3*0.6 -> kept at min_move_atr=3
    assert len(find_confluence_events(df, window=30, min_separation=5, min_move_atr=3.0)) == 1
    # config default drives it (ConfluenceConfig.min_move_atr, default 0 = off)
    cfg = replace(ConfluenceConfig(), min_move_atr=4.0)
    assert len(find_confluence_events(df, cfg=cfg, window=30, min_separation=5)) == 0
    assert len(find_confluence_events(df, cfg=ConfluenceConfig(), window=30, min_separation=5)) == 1


def test_min_move_atr_requires_atr_column():
    df = _add_bull_setup(_mk(n=80)).drop(columns=["ATR"])
    with pytest.raises(KeyError):
        find_confluence_events(df, window=30, min_separation=5, min_move_atr=1.0)


def test_label_mode_sign_ret_R_vertical_uses_realized_return():
    # Event at bar 5 (fvg_bar-style direct event frame); ATR 0.6 -> risk 0.6, SL at
    # entry-0.6, TP at entry+1.2. Make post-entry bars NEVER touch either barrier, with the
    # horizon close ABOVE entry -> hit mode gives label 0 / ret_R 0; sign_ret_R gives the
    # sign of the realized close return at the vertical barrier.
    n = 30
    idx = pd.date_range("2023-01-02 14:00", periods=n, freq="1min", tz="UTC")
    df = pd.DataFrame(
        {
            "Open": 100.0,
            "High": 100.2,  # never reaches entry+1.2 = 101.2+... see below
            "Low": 99.9,  # never reaches entry-0.6
            "Close": 100.0,
            "Volume": 10.0,
        },
        index=idx,
    ).astype(float)
    df["ATR"] = 0.6
    entry = 100.0  # close of bar 5 (bar 5 itself untouched)
    df.loc[df.index[6:], "Close"] = 100.5  # horizon close above entry
    df.loc[df.index[6:], "High"] = 100.55
    df.loc[df.index[6:], "Low"] = 99.95
    events = pd.DataFrame({"direction": [1]}, index=[df.index[5]])
    b_hit = BarrierConfig(tp_r=2.0, sl_atr_mult=1.0, vertical_bars=10, label_mode="hit")
    b_ret = replace(b_hit, label_mode="sign_ret_R")
    lab_hit = triple_barrier_label(df, events, df["ATR"], b_hit)
    lab_ret = triple_barrier_label(df, events, df["ATR"], b_ret)
    assert lab_hit.iloc[0]["label"] == 0 and lab_hit.iloc[0]["ret_R"] == 0.0
    # realized ret_R at the vertical barrier = (close[last] - entry)/risk = 0.5/0.6
    assert lab_ret.iloc[0]["label"] == 1
    assert lab_ret.iloc[0]["ret_R"] == pytest.approx(0.5 / 0.6)
    # barrier-hit events keep sign(ret_R) in sign_ret_R mode
    df2 = df.copy()
    df2.loc[df2.index[8], "High"] = entry + 1.3  # pierce TP at bar 8
    lab_ret2 = triple_barrier_label(df2, events, df2["ATR"], b_ret)
    assert lab_ret2.iloc[0]["label"] == 1 and lab_ret2.iloc[0]["ret_R"] == pytest.approx(2.0)


def test_label_mode_mfe_sign():
    # Bull event at bar 5, entry 100, ATR 0.6 (risk 0.6, TP = 101.2, SL = 99.4). Bar 8
    # spikes High to 101.0 (mfe_R = +1.667, below TP) then bar 9 crashes Low to 99.3
    # (SL hit, mae_R = -1.167). hit mode -> label -1; mfe_sign -> |mfe| > |mae| -> +1.
    n = 30
    idx = pd.date_range("2023-01-02 14:00", periods=n, freq="1min", tz="UTC")
    df = pd.DataFrame(
        {"Open": 100.0, "High": 100.2, "Low": 99.9, "Close": 100.0, "Volume": 10.0},
        index=idx,
    ).astype(float)
    df["ATR"] = 0.6
    df.loc[df.index[8], "High"] = 101.0
    df.loc[df.index[9], "Low"] = 99.3
    events = pd.DataFrame({"direction": [1]}, index=[df.index[5]])
    b_hit = BarrierConfig(tp_r=2.0, sl_atr_mult=1.0, vertical_bars=10, label_mode="hit")
    b_mfe = replace(b_hit, label_mode="mfe_sign")
    lab_hit = triple_barrier_label(df, events, df["ATR"], b_hit)
    lab_mfe = triple_barrier_label(df, events, df["ATR"], b_mfe)
    assert lab_hit.iloc[0]["label"] == -1  # SL hit
    assert lab_mfe.iloc[0]["label"] == 1  # |mfe_R|=1.667 > |mae_R|=1.167
    assert lab_mfe.iloc[0]["ret_R"] == -1.0  # ret_R unchanged in mfe_sign mode
    # |mae| > |mfe| -> 0
    df3 = df.copy()
    df3.loc[df3.index[8], "High"] = 100.3  # mfe_R = 0.5
    lab_mfe3 = triple_barrier_label(df3, events, df3["ATR"], b_mfe)
    assert lab_mfe3.iloc[0]["label"] == 0  # |0.5| < |mae 1.167|
    with pytest.raises(ValueError):
        triple_barrier_label(df, events, df["ATR"], replace(b_hit, label_mode="bogus"))


def test_label_mode_variants_in_matrix_share_events():
    # labret/labmfe sets reuse the DEFAULT-window events (same index), only the label
    # target changes; per-mode counts are emitted by the pipeline summary (e2e above).
    df = _add_bull_setup(_mk_kz(n=80))
    sets = label_variant_sets(df, _variants_cfg(), window=30)
    assert sets["labret"][0].index.equals(sets[""][0].index)
    assert sets["labmfe"][0].index.equals(sets[""][0].index)
    assert set(sets["labret"][1].columns) == set(sets[""][1].columns)  # schema unchanged


# ---- W11 (fix/w11-combos, ROUND12_ES): default extra_combos = the two winning axes
# combined (window x barrier at w45/w60 + sep5 at w45/w60) ----


def test_extra_combos_emitted_only_when_touched_axes_enabled():
    # W11 gating: a VariantCombo is emitted iff EVERY axis it overrides (value != config
    # default) has its enable lever on. All levers off (default run) -> no combo, only
    # the default set — the labels_<sym>.parquet contract is unchanged.
    df = _add_bull_setup(_mk_kz(n=80))
    assert set(label_variant_sets(df, Config(), window=30)) == {""}
    # window + barrier on, separation off -> barrier combos yes, sep5 combos no
    cfg = _variants_cfg(
        enable_vertical_variants=False,
        enable_entry_variants=False,
        enable_separation_variants=False,
    )
    keys = set(label_variant_sets(df, cfg, window=30))
    assert {"w45_slsweep_tpdol", "w45_slsweep", "w45_tpdol", "w60_slsweep_tpdol"} <= keys
    assert not ({"w45_sep5", "w60_sep5"} & keys)
    # W15-a1: the sweep cells ride the same window+barrier levers (all override both)
    assert {s for s in W15_COMBO_KEYS if not s.endswith("sep5")} <= keys
    assert not ({"w45_sep5", "w60_sep5"} & keys)
    # window lever only -> no W11/W15 combo (every default combo also touches barrier or sep)
    cfg = _variants_cfg(
        enable_barrier_variants=False,
        enable_vertical_variants=False,
        enable_entry_variants=False,
        enable_separation_variants=False,
    )
    keys = set(label_variant_sets(df, cfg, window=30))
    assert not (keys & W11_COMBO_KEYS) and not (keys & W15_COMBO_KEYS)
    assert {"w45", "w60", "w90"} <= keys
    # all axes on (sbdrl features --variants / SBDRL_VARIANTS=all) -> all combos
    keys_all = set(label_variant_sets(df, _variants_cfg(), window=30))
    assert (W11_COMBO_KEYS | W15_COMBO_KEYS) <= keys_all
    assert W15_MATRIX_CELLS <= keys_all  # the full 12-cell W15-a1 matrix is emitted


def test_default_labels_parquet_byte_compatible_with_variants_on(tmp_path):
    # W11: the default set "" (-> labels_<sym>.parquet) is bit-identical whether or not
    # the variant axes / extra_combos are enabled — existing evals stay comparable.
    df = _add_bull_setup(_mk_kz(n=80))
    ev_off, lab_off = label_variant_sets(df, Config(), window=30)[""]
    ev_on, lab_on = label_variant_sets(df, _variants_cfg(), window=30)[""]
    pd.testing.assert_frame_equal(ev_off, ev_on)
    pd.testing.assert_frame_equal(lab_off, lab_on)
    p_off, p_on = tmp_path / "labels_off.parquet", tmp_path / "labels_on.parquet"
    lab_off.to_parquet(p_off)
    lab_on.to_parquet(p_on)
    assert p_off.read_bytes() == p_on.read_bytes()


def test_variant_combo_tp_mode_R_alias_roundtrips():
    # tp_mode="R" (short form of the default fixed-R TP) is normalized to "2R", so the
    # combo encodes WITHOUT a token (no dangling "tpr") and the suffix round-trips.
    cfg = Config()
    combo = VariantCombo(window=45, sl_mode="sweep_extreme", tp_mode="R")
    assert combo.tp_mode == "2R"
    spec = VariantSpec(window=45, vertical_bars=60, sl_mode="sweep_extreme", tp_mode=combo.tp_mode)
    suffix = suffix_for_spec(spec, cfg, 30)
    assert suffix == "w45_slsweep"  # "2R" == default tp_mode -> no tp token
    assert suffix_for_spec(variant_spec(suffix, cfg, 30), cfg, 30) == suffix
    # and the default extra_combos encode to exactly the W11 + W15-a1 suffixes
    from sbdrl.labels import _variant_specs

    specs = _variant_specs(_variants_cfg(), 30)
    assert (W11_COMBO_KEYS | W15_COMBO_KEYS) <= set(specs)
    for suf in W11_COMBO_KEYS | W15_COMBO_KEYS:
        assert suffix_for_spec(variant_spec(suf, cfg, 30), cfg, 30) == suf
    # the W15-a1 matrix cells decode to slsweep x (fixed-R | dol_r) at w45/w60
    for suf in W15_MATRIX_CELLS:
        spec = variant_spec(suf, cfg, 30)
        assert spec.window in (45, 60)
        assert spec.sl_mode == "sweep_extreme"
        assert spec.tp_mode in (None, "dol_r")  # None = default fixed-R "2R"


# W48 (feat/w48-exit): per-run extra compound cells via env SBDRL_EXTRA_COMBOS — the
# time-stop (vertical barrier) sweep on the W11 champion cell w45_slsweep_tpdol:
#   w45_v15_slsweep_tpdol / w45_v30_slsweep_tpdol / w45_v45_slsweep_tpdol = (window 45,
#   vertical {15,30,45}, sl sweep_extreme, tp dol) and w45_v45_slsweep (tp stays default 2R).
# Emitted by labels._variant_specs only when every overridden axis' lever is on (window +
# vertical + barrier here); parsed by labels.extra_combos_from_env with short aliases
# w/v/sl/tp. With the env unset the matrix is byte-unchanged (ALL_VARIANT_KEYS).
W48_EXIT_COMBO_KEYS = {
    "w45_v15_slsweep_tpdol",
    "w45_v30_slsweep_tpdol",
    "w45_v45_slsweep_tpdol",
    "w45_v45_slsweep",
}
W48_EXIT_COMBOS_ENV = (
    "w=45,v=15,sl=sweep_extreme,tp=dol;"
    "w=45,v=30,sl=sweep_extreme,tp=dol;"
    "window=45,vertical_bars=45,sl_mode=sweep_extreme,tp_mode=dol;"
    "w=45,v=45,sl=sweep_extreme"
)


def test_w48_extra_combos_env_roundtrip_and_matrix_cells(monkeypatch):
    from sbdrl.labels import _variant_specs, extra_combos_from_env

    cfg = Config()
    monkeypatch.setenv("SBDRL_EXTRA_COMBOS", W48_EXIT_COMBOS_ENV)
    # parsing: aliases and full field names both work, in order
    combos = extra_combos_from_env()
    assert combos == (
        VariantCombo(window=45, vertical_bars=15, sl_mode="sweep_extreme", tp_mode="dol"),
        VariantCombo(window=45, vertical_bars=30, sl_mode="sweep_extreme", tp_mode="dol"),
        VariantCombo(window=45, vertical_bars=45, sl_mode="sweep_extreme", tp_mode="dol"),
        VariantCombo(window=45, vertical_bars=45, sl_mode="sweep_extreme"),
    )
    # suffixes encode/decode round-trip and land in the matrix when the levers are on
    specs = _variant_specs(_variants_cfg(), 30)
    assert W48_EXIT_COMBO_KEYS <= set(specs)
    assert ALL_VARIANT_KEYS <= set(specs)
    for suf in W48_EXIT_COMBO_KEYS:
        spec = variant_spec(suf, cfg, 30)
        assert suffix_for_spec(spec, cfg, 30) == suf
        assert spec.window == 45 and spec.sl_mode == "sweep_extreme"
    assert variant_spec("w45_v45_slsweep_tpdol", cfg, 30).vertical_bars == 45
    assert variant_spec("w45_v45_slsweep_tpdol", cfg, 30).tp_mode == "dol"
    assert variant_spec("w45_v45_slsweep", cfg, 30).tp_mode is None  # default 2R
    # levers off (default Config) -> env cells are NOT emitted (default run byte-compatible)
    specs_off = _variant_specs(Config(), 30)
    assert set(specs_off) == {""}
    # a malformed cell raises loudly instead of silently dropping out
    monkeypatch.setenv("SBDRL_EXTRA_COMBOS", "bogus=1")
    with pytest.raises(ValueError):
        extra_combos_from_env()
    monkeypatch.setenv("SBDRL_EXTRA_COMBOS", "w=abc")
    with pytest.raises(ValueError):
        extra_combos_from_env()
    # env unset -> empty tuple, matrix unchanged
    monkeypatch.delenv("SBDRL_EXTRA_COMBOS")
    assert extra_combos_from_env() == ()
    assert set(_variant_specs(_variants_cfg(), 30)) == ALL_VARIANT_KEYS
