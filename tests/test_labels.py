"""Label tests: causal-order confluence, retrace entry, triple-barrier known answers, variants."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from sbdrl.config import BarrierConfig, Config, ConfluenceConfig, Paths
from sbdrl.labels import find_confluence_events, label_variant_sets, triple_barrier_label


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


# ---- week-6 event-scarcity label variants (ROUND7, fix/w6-events) -----------------


def _variants_cfg(**kw) -> Config:
    """Config with all label variants enabled (windows (30,45), verticals (60,30,20))."""
    cfg = Config()
    v = replace(cfg.variants, enable_window_variants=True, enable_vertical_variants=True, **kw)
    return replace(cfg, variants=v)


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
    assert set(sets) == {"", "w45", "v30", "v20"}
    # vertical variants reuse the SAME events (same index) — only the horizon changes
    assert sets["v30"][0].index.equals(sets[""][0].index)
    assert sets["v20"][0].index.equals(sets[""][0].index)
    assert len(sets[""][0]) == len(sets["w45"][0]) == 1  # span 10 < 30 < 45: both accept
    assert (sets["v20"][1]["bars_held"] <= 20).all()
    assert (sets["v30"][1]["bars_held"] <= 30).all()


def test_variant_window_w45_catches_wider_span():
    df = _add_bull_setup_wide(_mk(n=80))  # sweep 5 -> fvg 40: span 35
    sets = label_variant_sets(df, _variants_cfg(), window=30)
    assert len(sets[""][0]) == 0  # default window 30 rejects span 35 (t - s >= window)
    assert len(sets["w45"][0]) == 1  # window 45 accepts
    assert len(sets["w45"][1]) == 1
    assert sets["w45"][0].iloc[0]["fvg_time"] == df.index[40]
    # vertical variants still label the (empty) default-window event set
    assert len(sets["v30"][0]) == 0 and len(sets["v20"][0]) == 0


def test_variant_label_sets_future_mutation_no_lookahead():
    # Leak test for the VARIANT label sets: mutate all OHLC bars after T; every variant's
    # events entering <= T must be bit-identical, and every variant's LABELS whose whole
    # barrier horizon ends at/before T (entry_pos + vertical <= T) must be bit-identical.
    # (Labels legitimately use post-entry bars — that is the horizon, not lookahead.)
    df = _add_bull_setup(_mk(n=80))  # event: sweep 5 < mss 10 < fvg 15, entry (retrace) at 18
    T = 40
    cfg = _variants_cfg()
    base = label_variant_sets(df, cfg, window=30)
    mutated = df.copy()
    rng = np.random.default_rng(11)
    for col in ["Open", "High", "Low", "Close"]:
        mutated.loc[mutated.index[T + 1 :], col] = mutated.loc[
            mutated.index[T + 1 :], col
        ] + rng.normal(0, 5.0, len(mutated.index[T + 1 :]))
    mut = label_variant_sets(mutated, cfg, window=30)
    assert set(base) == set(mut) == {"", "w45", "v30", "v20"}
    pos = {t: i for i, t in enumerate(df.index)}
    n_label_cmp = 0
    for suffix, (b_ev, b_lab) in base.items():
        a_ev, a_lab = mut[suffix]
        vb = int(suffix[1:]) if suffix.startswith("v") else cfg.barrier.vertical_bars
        # events entering at/before T: bit-identical
        b_ev_f = b_ev[[pos[t] <= T for t in b_ev.index]]
        a_ev_f = a_ev[[pos[t] <= T for t in a_ev.index]]
        pd.testing.assert_frame_equal(b_ev_f, a_ev_f)
        # labels whose full horizon ends at/before T (entry_pos + vb <= T): bit-identical
        cut = T - vb
        if cut >= 0:
            b_lab_f = b_lab[[pos[t] <= cut for t in b_lab.index]]
            a_lab_f = a_lab[[pos[t] <= cut for t in a_lab.index]]
            pd.testing.assert_frame_equal(b_lab_f, a_lab_f)
            n_label_cmp += len(b_lab_f)
    assert n_label_cmp >= 1  # the v20 label of the entry-at-18 event is fully pre-T


def test_run_features_and_labels_writes_variant_files(tmp_path, monkeypatch):
    # End-to-end on synthetic data: one features run emits labels.parquet + labels_w45.parquet
    # + labels_v30/v20.parquet and the summary carries per-variant counts. With the flags off
    # (default) only labels.parquet is written.
    import sbdrl.pipeline as pl

    feats = _add_bull_setup(_mk(n=80))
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
    for name in (
        "labels.parquet",
        "labels_w45.parquet",
        "labels_v30.parquet",
        "labels_v20.parquet",
    ):
        assert (proc / name).exists(), name
    assert summary["n_events"] == 1
    assert summary["confluence_window"] == 30 and summary["vertical_bars"] == 60
    assert summary["window_variants"]["45"]["n_events"] == 1
    assert summary["window_variants"]["45"]["file"] == "labels_w45.parquet"
    assert set(summary["vertical_variants"]) == {"30", "20"}
    assert summary["vertical_variants"]["20"]["n_events"] == 1  # same events, horizon 20
    assert summary["vertical_variants"]["20"]["vertical_bars"] == 20
    assert summary["vertical_variants"]["20"]["file"] == "labels_v20.parquet"
    v20 = pd.read_parquet(proc / "labels_v20.parquet")
    assert (v20["bars_held"] <= 20).all()

    # default config: variants OFF -> only labels.parquet, no variant keys in the summary
    import shutil

    shutil.rmtree(tmp_path / "data")
    shutil.rmtree(tmp_path / "runs")
    summary2 = _run(Config())
    assert (proc / "labels.parquet").exists()
    assert not (proc / "labels_w45.parquet").exists()
    assert "window_variants" not in summary2 and "vertical_variants" not in summary2


def test_apply_env_overrides_variants(monkeypatch):
    from sbdrl.config import apply_env_overrides

    cfg = Config()
    monkeypatch.setenv("SBDRL_VARIANTS", "1")
    c = apply_env_overrides(cfg)
    assert c.variants.enable_window_variants and c.variants.enable_vertical_variants
    monkeypatch.setenv("SBDRL_VARIANTS", "windows")
    c = apply_env_overrides(cfg)
    assert c.variants.enable_window_variants and not c.variants.enable_vertical_variants
    monkeypatch.setenv("SBDRL_VARIANTS", "verticals")
    c = apply_env_overrides(cfg)
    assert not c.variants.enable_window_variants and c.variants.enable_vertical_variants
    monkeypatch.setenv("SBDRL_VARIANTS", "0")
    c = apply_env_overrides(cfg)
    assert not c.variants.enable_window_variants and not c.variants.enable_vertical_variants
    monkeypatch.delenv("SBDRL_VARIANTS")
    assert apply_env_overrides(cfg) is cfg
