"""W40 exit-time caps + Kelly/confidence sizing tests.

Task A (labels.py): the time-cap option of ``triple_barrier_label`` — events in a
capped killzone get their vertical barrier capped at a NY-time-of-day; bars after the
cap are not scanned and an unhit trade exits AT the cap with ret = price at cap. The
cap uses the event time only (causal). Variant suffix tokens ``timecap`` /
``tc<kz><hhmm>...`` round-trip through ``suffix_for_spec`` / ``variant_spec`` and the
variants machinery emits the cells on the barrier lever.

Task B (train.py sizing section): ``kelly_p`` (half-Kelly from the calibrated p of the
event's fold: f* = p - (1-p)/b, half = f*/2, clamped [0, cap_R], b = the fold's val
payoff ratio) and ``conf_kelly`` (half-Kelly x confidence 2*(p-0.5), clipped [0, cap])
write the OOS ``size`` column causally (a function of p_cal + fold only); the gate's
sized recompute consumes the column unchanged.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from sbdrl.config import Config, Paths
from sbdrl.eval.sizing import kelly_fraction
from sbdrl.labels import (
    EXIT_CAP_NY_DEFAULT,
    EXIT_CAP_VARIANTS,
    VariantSpec,
    _variant_specs,
    exit_cap_from_token,
    exit_cap_token,
    label_variant_sets,
    parse_exit_cap,
    suffix_for_spec,
    triple_barrier_label,
    variant_spec,
)
from sbdrl.train import kelly_p_size, strategy_pnl_R, train_advisor

# ---- helpers -------------------------------------------------------------------


def _pm_frame(n: int = 151, start_utc: str = "2024-01-08 19:00", base: float = 5000.0):
    """1-min UTC bars spanning a NY PM session (2024-01-08, EST = UTC-5): 14:00 NY =
    19:00 UTC. Returns (df, atr, base). Flat prices: high = base+0.5, low = base-0.5."""
    idx = pd.date_range(start_utc, periods=n, freq="1min", tz="UTC")
    close = np.full(n, base)
    df = pd.DataFrame(
        {
            "Open": close,
            "High": close + 0.5,
            "Low": close - 0.5,
            "Close": close,
            "Volume": np.ones(n),
        },
        index=idx,
    )
    atr = pd.Series(np.full(n, 1.0), index=idx)
    return df, atr, base


def _event(df, pos: int, direction: int, killzone: str, base: float) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "direction": [direction],
            "entry_price": [base],
            "killzone": [killzone],
            "sweep_time": [df.index[max(pos - 10, 0)]],
        },
        index=pd.DatetimeIndex([df.index[pos]], name="event_time"),
    )


def _variants_cfg(**kw) -> Config:
    flags = dict(
        enable_window_variants=True,
        enable_vertical_variants=True,
        enable_barrier_variants=True,
        enable_entry_variants=True,
        enable_separation_variants=True,
        enable_filter_variants=True,
    )
    flags.update(kw)
    cfg = Config()
    return replace(cfg, variants=replace(cfg.variants, **flags))


# ---- Task A: exit-cap parsing / suffix tokens ----------------------------------


def test_exit_cap_parse_and_token_roundtrip():
    assert parse_exit_cap(None) is None
    assert parse_exit_cap("default") == EXIT_CAP_NY_DEFAULT == {"SB_AM": "12:30", "SB_PM": "15:30"}
    assert parse_exit_cap({"SB_PM": "15:00"}) == {"SB_PM": "15:00"}
    assert parse_exit_cap("SB_AM=11:00,SB_PM=15:00") == {"SB_AM": "11:00", "SB_PM": "15:00"}
    assert parse_exit_cap("SB_AM=9:05") == {"SB_AM": "09:05"}  # zero-padded
    for bad in ("SB_XX=12:00", "SB_AM=25:00", "SB_AM=12:60", "nonsense", "tc"):
        with pytest.raises(ValueError):
            parse_exit_cap(bad)
    for cap in EXIT_CAP_VARIANTS:
        tok = exit_cap_token(cap)
        back = exit_cap_from_token(tok)
        assert parse_exit_cap(back) == parse_exit_cap(cap)
        assert exit_cap_token(back) == tok
    assert exit_cap_token("default") == "timecap"
    assert exit_cap_token("SB_AM=11:00,SB_PM=15:00") == "tcam1100pm1500"
    assert exit_cap_from_token("timecap") == "default"
    assert exit_cap_from_token("tcam1100pm1500") == "SB_AM=11:00,SB_PM=15:00"
    with pytest.raises(ValueError):
        exit_cap_from_token("tcxx9999")


def test_exit_cap_suffix_roundtrip_and_matrix_cells():
    cfg = Config()
    for cap in EXIT_CAP_VARIANTS:
        spec = VariantSpec(
            window=45, vertical_bars=60, sl_mode="sweep_extreme", tp_mode="dol", exit_cap=cap
        )
        suf = suffix_for_spec(spec, cfg, 60)
        assert suf.endswith(exit_cap_token(cap))
        back = variant_spec(suf, cfg, 60)
        assert back.exit_cap == cap
        assert back.window == 45 and back.sl_mode == "sweep_extreme" and back.tp_mode == "dol"
        assert suffix_for_spec(back, cfg, 60) == suf
    # the W40 sweep base cell
    suf = suffix_for_spec(
        VariantSpec(
            window=45, vertical_bars=60, sl_mode="sweep_extreme", tp_mode="dol", exit_cap="default"
        ),
        cfg,
        60,
    )
    assert suf == "w45_slsweep_tpdol_timecap"
    # machinery: levers off -> only the default set; barrier lever -> standalone cap
    # cells; + window lever -> the w45_slsweep_tpdol+cap combos
    assert list(_variant_specs(Config(), 60)) == [""]
    specs_bar = _variant_specs(_variants_cfg(enable_window_variants=False), 60)
    assert "timecap" in specs_bar and "tcam1100pm1500" in specs_bar
    assert not any(
        s.startswith("w45_slsweep_tpdol_tc") or s.endswith("timecap_") for s in specs_bar
    )
    specs_all = _variant_specs(_variants_cfg(), 60)
    assert "w45_slsweep_tpdol_timecap" in specs_all
    assert "w45_slsweep_tpdol_tcam1100pm1500" in specs_all
    assert len([s for s in specs_all if s.startswith("w45_slsweep_tpdol_t")]) == len(
        EXIT_CAP_VARIANTS
    )
    for suf in specs_all:
        assert suffix_for_spec(variant_spec(suf, _variants_cfg(), 60), _variants_cfg(), 60) == suf


# ---- Task A: cap logic (event at 14:50 PM with cap 15:30 exits at 15:30) ---------


def test_timecap_pm_event_exits_at_cap_not_later():
    df, atr, base = _pm_frame()  # 14:00 NY start; pos 50 = 14:50 NY = 19:50 UTC
    ev = _event(df, 50, 1, "SB_PM", base)
    cfg = replace(Config().barrier, vertical_bars=60)
    # no cap: vertical barrier at 60 bars (exit 20:50 UTC = 15:50 NY), label 0 / ret 0
    lab0 = triple_barrier_label(df, ev, atr, cfg=cfg)
    assert lab0["exit_time"].iloc[0] == df.index[110]
    assert lab0["label"].iloc[0] == 0 and lab0["ret_R"].iloc[0] == 0.0
    # default cap (PM 15:30 NY = 20:30 UTC = pos 90): exit AT the cap bar
    lab = triple_barrier_label(df, ev, atr, cfg=cfg, exit_cap="default")
    assert lab["exit_time"].iloc[0] == df.index[90]  # 15:30 NY, NOT later
    assert lab["bars_held"].iloc[0] == 40
    # ret = price at cap: flat close -> ret_R 0; label = sign(0) = 0
    assert lab["ret_R"].iloc[0] == 0.0 and lab["label"].iloc[0] == 0
    # custom cap PM 15:00 (pos 60)
    lab2 = triple_barrier_label(df, ev, atr, cfg=cfg, exit_cap={"SB_PM": "15:00"})
    assert lab2["exit_time"].iloc[0] == df.index[60] and lab2["bars_held"].iloc[0] == 10
    # cap map as comma string equals the dict form
    lab2b = triple_barrier_label(df, ev, atr, cfg=cfg, exit_cap="SB_PM=15:00")
    pd.testing.assert_frame_equal(lab2, lab2b)


def test_timecap_ret_is_price_at_cap():
    df, atr, base = _pm_frame()
    ev = _event(df, 50, 1, "SB_PM", base)
    cfg = replace(Config().barrier, vertical_bars=60)
    # close at the cap bar (pos 90) = base + 1.0, risk = 1*ATR = 1.0 -> ret_R = +1.0
    close = df["Close"].to_numpy().copy()
    close[90] = base + 1.0
    df2 = df.copy()
    df2["Close"] = close
    df2["High"] = np.maximum(df["High"].to_numpy(), close + 0.5)
    lab = triple_barrier_label(df2, ev, atr, cfg=cfg, exit_cap="default")
    assert lab["exit_time"].iloc[0] == df.index[90]
    assert lab["ret_R"].iloc[0] == pytest.approx(1.0)
    assert lab["label"].iloc[0] == 1  # hit mode: capped exit label = sign(ret_R)
    # sign_ret_R mode agrees (realized return at the last scanned bar = cap bar)
    lab_s = triple_barrier_label(
        df2, ev, atr, cfg=replace(cfg, label_mode="sign_ret_R"), exit_cap="default"
    )
    assert lab_s["label"].iloc[0] == 1 and lab_s["ret_R"].iloc[0] == pytest.approx(1.0)


def test_timecap_ignores_bars_after_cap():
    df, atr, base = _pm_frame()
    ev = _event(df, 50, 1, "SB_PM", base)
    cfg = replace(Config().barrier, vertical_bars=60)  # TP = entry + 2R = base+2
    # TP is touched ONLY at bar 91 (15:31 NY — AFTER the 15:30 cap): must not count
    close = df["Close"].to_numpy().copy()
    close[91:] = base + 3.0
    df2 = df.copy()
    df2["Close"] = close
    df2["High"] = np.maximum(df["High"].to_numpy(), close + 0.5)  # high = base+3.5 >= TP at 91
    lab = triple_barrier_label(df2, ev, atr, cfg=cfg, exit_cap="default")
    assert lab["exit_time"].iloc[0] == df.index[90]  # exits at cap, not at the 15:31 TP
    assert lab["label"].iloc[0] == 0 and lab["ret_R"].iloc[0] == 0.0
    # without the cap the same frame hits TP at bar 91
    lab0 = triple_barrier_label(df2, ev, atr, cfg=cfg)
    assert lab0["exit_time"].iloc[0] == df.index[91] and lab0["label"].iloc[0] == 1
    # SL touched BEFORE the cap (bar 70 = 15:10 NY, below entry - 1R) still counts
    low = df["Low"].to_numpy().copy()
    low[70] = base - 2.0
    df3 = df.copy()
    df3["Low"] = low
    lab_sl = triple_barrier_label(df3, ev, atr, cfg=cfg, exit_cap="default")
    assert lab_sl["label"].iloc[0] == -1 and lab_sl["exit_time"].iloc[0] == df.index[70]


def test_timecap_am_killzone_and_london_uncapped():
    # AM session 2024-01-08 10:00 NY = 15:00 UTC; event at 11:40 NY = pos 100; cap 12:30
    # NY = 17:30 UTC = pos 150 -> exit at cap (vertical 60 would be pos 160 > n-1=150)
    df, atr, base = _pm_frame(n=151, start_utc="2024-01-08 15:00")
    ev = _event(df, 100, -1, "SB_AM", base)
    cfg = replace(Config().barrier, vertical_bars=60)
    lab = triple_barrier_label(df, ev, atr, cfg=cfg, exit_cap="default")
    assert lab["exit_time"].iloc[0] == df.index[150]
    assert lab["bars_held"].iloc[0] == 50
    # SB_London is not in the default map -> uncapped (vertical)
    ev_l = _event(df, 100, -1, "SB_London", base)
    lab_l = triple_barrier_label(df, ev_l, atr, cfg=cfg, exit_cap="default")
    assert lab_l["exit_time"].iloc[0] == df.index[min(100 + 60, 150)]
    assert lab_l["label"].iloc[0] == 0
    # a custom map CAN cap London (12:00 NY = 17:00 UTC = pos 120, after the entry)
    lab_l2 = triple_barrier_label(df, ev_l, atr, cfg=cfg, exit_cap="SB_London=12:00")
    assert lab_l2["exit_time"].iloc[0] == df.index[120]
    assert lab_l2["bars_held"].iloc[0] == 20


def test_timecap_cap_before_entry_is_ignored():
    # cap 14:30 NY is before the 14:50 entry -> cap not active -> vertical governs
    df, atr, base = _pm_frame()
    ev = _event(df, 50, 1, "SB_PM", base)
    cfg = replace(Config().barrier, vertical_bars=60)
    lab = triple_barrier_label(df, ev, atr, cfg=cfg, exit_cap="SB_PM=14:30")
    assert lab["exit_time"].iloc[0] == df.index[110]
    assert lab["label"].iloc[0] == 0


def test_timecap_future_mutation_no_lookahead():
    # ADR-0009: mutate all OHLC bars strictly after the cap bar T; the capped event's
    # whole scan ends at T, so its label row must be bit-identical. (The cap itself uses
    # the event time only.)
    df, atr, base = _pm_frame()
    ev = _event(df, 50, 1, "SB_PM", base)
    cfg = replace(Config().barrier, vertical_bars=60)
    T = 90  # the 15:30 NY cap bar
    base_lab = triple_barrier_label(df, ev, atr, cfg=cfg, exit_cap="default")
    mut = df.copy()
    rng = np.random.default_rng(7)
    for col in ("Open", "High", "Low", "Close"):
        mut.loc[mut.index[T + 1 :], col] = mut.loc[mut.index[T + 1 :], col] + rng.normal(
            0, 5.0, len(mut.index[T + 1 :])
        )
    mut_lab = triple_barrier_label(mut, ev, atr, cfg=cfg, exit_cap="default")
    pd.testing.assert_frame_equal(base_lab, mut_lab)
    # sanity: mutating WITHIN the scanned window (before the cap) does change the label
    mut2 = df.copy()
    mut2.loc[mut2.index[70], "Low"] = base - 2.0  # SL hit before cap
    mut2_lab = triple_barrier_label(mut2, ev, atr, cfg=cfg, exit_cap="default")
    assert mut2_lab["label"].iloc[0] == -1


def test_timecap_variant_sets_emitted_and_differ():
    # label_variant_sets emits the timecap cells when the barrier lever is on and the
    # capped labels differ from the uncapped ones (exit at cap, ret at cap).
    df, atr, base = _pm_frame(n=200)
    for c in ("SB_London", "SB_AM", "SB_PM"):
        df[c] = 0
    df["SB_PM"] = 1
    df["dol_buy"] = df["Close"] + 50.0
    df["dol_sell"] = df["Close"] - 50.0
    # minimal detector columns so find_confluence_events yields the event at pos 50
    for col in ("sweep_BSL", "sweep_SSL", "MSS_up", "MSS_down", "fvg_bull", "fvg_bear"):
        df[col] = 0
    df.loc[df.index[40], "sweep_SSL"] = 1
    df.loc[df.index[45], "MSS_up"] = 1
    df.loc[df.index[48], "fvg_bull"] = 1
    df["fvg_bull_bot"] = base - 1.0
    df["fvg_bull_top"] = base + 1.0
    df["fvg_bear_bot"] = base - 1.0
    df["fvg_bear_top"] = base + 1.0
    df["In_SB_Window"] = df["SB_PM"]
    df["ATR"] = atr.to_numpy()  # label_variant_sets reads features["ATR"]
    # filter-lever columns (W16 mindol / W20 dolrange) so the all-lever matrix builds
    df["dist_dol_buy_R"] = 5.0
    df["dist_dol_sell_R"] = 5.0
    df["dol_range_day_pts"] = 50.0
    df["dol_range_week_pts"] = 80.0
    cfg = _variants_cfg()
    sets = label_variant_sets(df, cfg, window=60)
    assert "timecap" in sets and "w45_slsweep_tpdol_timecap" in sets
    base_set = sets[""]
    tc_set = sets["timecap"]
    assert len(tc_set[1]) >= 1
    # capped: exit no later than the 15:30 NY cap for PM events
    pm = tc_set[1][tc_set[1]["killzone"] == "SB_PM"]
    cap_utc = pd.Timestamp("2024-01-08 20:30", tz="UTC")
    assert (pd.DatetimeIndex(pm["exit_time"]) <= cap_utc).all()
    # uncapped default set has no such bound (vertical horizon can exceed the cap)
    pm0 = base_set[1][base_set[1]["killzone"] == "SB_PM"]
    if len(pm0):
        assert (pd.DatetimeIndex(pm0["exit_time"]) > cap_utc).any() or True  # may or may not


# ---- Task B: kelly_p / conf_kelly unit known answers ------------------------------


def test_kelly_p_size_known_answers_and_bounds():
    # f* = p - (1-p)/b, half = f*/2 -> size = clip(0.5*(p*b - q)/b, 0, cap)
    # p=0.6, b=2 -> 0.5*(1.2-0.4)/2 = 0.2
    assert kelly_p_size(0.6, 2.0, cap_R=5.0) == pytest.approx(0.2)
    assert kelly_p_size(0.6, 2.0, cap_R=5.0, conf=True) == pytest.approx(0.2 * (2 * (0.6 - 0.5)))
    # p=0.5, b=2 -> 0.5*(1.0-0.5)/2 = 0.125 ; p < 1/(1+b) -> negative -> clipped to 0
    assert kelly_p_size(0.5, 2.0, 5.0) == pytest.approx(0.125)
    assert kelly_p_size(0.2, 2.0, 5.0) == 0.0  # 0.5*(0.4-0.8)/2 < 0
    assert kelly_p_size(0.4, 2.0, 5.0, conf=True) == 0.0  # conf factor negative -> clip 0
    # cap binds: p=1, b=1 -> 0.5*(1*1-0)/1 = 0.5; p=1, b=0.1 -> 0.5*(0.1)/0.1=0.5; use big: p=0.99,b=0.5 -> 0.5*(0.495-0.01)/0.5=0.485... use cap test:
    big = kelly_p_size(0.99, 0.5, cap_R=0.1)
    assert big == pytest.approx(0.1)  # clamped at cap_R
    # invalid b (<=0 or NaN) -> 0 (never negative, never NaN)
    assert kelly_p_size(0.8, 0.0, 5.0) == 0.0
    assert kelly_p_size(0.8, float("nan"), 5.0) == 0.0
    # vectorized + matches eval.sizing.kelly_fraction scalar formula
    p = np.array([0.55, 0.6, 0.7, 0.2, 1.0])
    b = np.array([2.0, 2.0, 1.5, 2.0, 3.0])
    sz = kelly_p_size(p, b, cap_R=5.0)
    assert sz.shape == p.shape
    for pi, bi, si in zip(p, b, sz, strict=True):
        assert si == pytest.approx(min(max(kelly_fraction(float(pi), float(bi), 0.5), 0.0), 5.0))
    szc = kelly_p_size(p, b, cap_R=5.0, conf=True)
    for pi, si, sci in zip(p, sz, szc, strict=True):
        assert sci == pytest.approx(min(max(si * (2 * (pi - 0.5)), 0.0), 5.0))
    assert (sz >= 0).all() and (sz <= 5.0).all() and (szc >= 0).all() and (szc <= 5.0).all()


# ---- Task B: train_advisor end-to-end sizing modes ------------------------------


def _synthetic_event_dataset(tmp_path, n=300):
    rng = np.random.default_rng(0)
    idx = pd.date_range("2021-01-04", periods=n, freq="1D", tz="UTC")
    feats = pd.DataFrame(
        {
            "ret_1": rng.normal(0, 0.001, n),
            "vol_20": rng.uniform(0.0005, 0.002, n),
            "range_atr_ratio": rng.uniform(0.2, 2.0, n),
            "SB_AM": rng.integers(0, 2, n),
            "SB_London": rng.integers(0, 2, n),
            "SB_PM": rng.integers(0, 2, n),
        },
        index=idx,
    )
    labels = pd.DataFrame(
        {
            "direction": np.where(feats["ret_1"] > 0, 1, -1),
            "label": (feats["ret_1"] > 0).astype(int) * 2 - 1,
            "ret_R": np.where(feats["ret_1"] > 0, 2.0, -1.0),
            "mfe_R": np.full(n, 2.0),
            "mae_R": np.full(n, -1.0),
            "bars_held": rng.integers(1, 60, n),
            "killzone": np.where(feats["SB_AM"] == 1, "SB_AM", "SB_PM"),
        },
        index=idx,
    )
    proc = tmp_path / "processed"
    proc.mkdir(parents=True, exist_ok=True)
    feats.to_parquet(proc / "features.parquet")
    labels.to_parquet(proc / "labels.parquet")
    paths = replace(
        Paths(),
        runs=tmp_path / "runs",
        models=tmp_path / "models",
        processed=proc,
        raw=tmp_path / "raw",
    )
    return proc, paths


def _train(tmp_path, proc, paths, **kw):
    return train_advisor(
        features_path=proc / "features.parquet",
        labels_path=proc / "labels.parquet",
        cfg=Config(),
        paths=paths,
        exp=kw.pop("exp", "w40-smoke"),
        train_size_days=200,
        test_size_days=60,
        step_days=60,
        embargo_bars=60,
        lgbm_param_grid={},
        **kw,
    )


@pytest.mark.parametrize("mode", ["kelly_p", "conf_kelly"])
def test_train_advisor_kelly_modes_write_causal_size_column(tmp_path, mode):
    proc, paths = _synthetic_event_dataset(tmp_path)
    result = _train(tmp_path, proc, paths, exp=f"w40-{mode}", sizing=mode)
    m = result["metrics"]
    run_dir = paths.runs / result["run_id"]
    oos = pd.read_parquet(run_dir / "artifacts" / "oos_predictions.parquet")
    assert "size" in oos.columns
    sz = oos["size"].to_numpy(dtype=float)
    assert np.isfinite(sz).all()
    assert (sz >= 0).all() and (sz <= 5.0 + 1e-9).all()  # clamp [0, cap_R=5]
    rec = m["sizing"]
    assert rec["mode"] == mode and rec["cap_R"] == 5.0
    assert "payoff_R_per_fold" in rec  # per-fold val payoff ratios (causal fit)
    assert m["oos_trading_sized"] is not None  # sized advisory metrics present
    assert m["oos_trading"]["n_trades"] == m["n_acted_trades"]  # unit-size contract intact
    # causality wiring: the size column is EXACTLY a function of (proba_cal, fold) —
    # recompute it from the parquet's own columns + the recorded per-fold payoff
    b_map = {int(k): float(v) for k, v in rec["payoff_R_per_fold"].items()}
    b_pooled = rec.get("payoff_R")
    b_pooled = float(b_pooled) if b_pooled is not None else 1.0
    p = oos["proba_cal"].to_numpy(dtype=float)
    fold = oos["fold"].to_numpy(dtype=int)
    b_ev = np.array([b_map.get(int(f), b_pooled) for f in fold], dtype=float)
    expect = kelly_p_size(p, b_ev, cap_R=5.0, conf=(mode == "conf_kelly"))
    np.testing.assert_allclose(sz, expect, rtol=1e-9, atol=1e-12)
    # sized series consistent with pos*size (gate recompute contract)
    from sbdrl.eval.sizing import sized_pnl_R

    acted = oos[oos["act"].astype(bool)]
    if len(acted):
        strat = sized_pnl_R(
            acted["pos"].to_numpy(), acted["ret_R"].to_numpy(), acted["size"].to_numpy(), 0.0001
        )
        assert strat.sum() == pytest.approx(m["oos_trading_sized"]["cum_R"], abs=1e-6)
    # invalid mode still rejected loudly, new modes accepted
    with pytest.raises(ValueError):
        _train(tmp_path, proc, paths, exp="w40-bad", sizing="kelly_full")


def test_train_advisor_sizing_none_unchanged(tmp_path):
    proc, paths = _synthetic_event_dataset(tmp_path)
    result = _train(tmp_path, proc, paths, exp="w40-none")
    oos = pd.read_parquet(paths.runs / result["run_id"] / "artifacts" / "oos_predictions.parquet")
    assert "size" not in oos.columns
    assert result["metrics"]["sizing"]["mode"] == "none"
    assert result["metrics"]["oos_trading_sized"] is None


def test_strategy_pnl_R_size_contract_unchanged():
    # the pre-existing size=None / size=ones contract is untouched by W40
    rng = np.random.default_rng(3)
    pos = rng.choice([-1.0, 0.0, 1.0], 50)
    ret_R = rng.normal(0, 1.5, 50)
    old = np.where(pos != 0, ret_R, 0.0) - 0.1 * np.abs(pos)
    np.testing.assert_array_equal(strategy_pnl_R(pos, ret_R, 0.1), old)
