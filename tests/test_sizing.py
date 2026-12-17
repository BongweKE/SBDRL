"""W15-a3 (ADR-0011) sizing tests: eval/sizing.py unit known-answers, the size=None
regression (backtest + strategy_pnl_R must reproduce the pre-W15 results exactly),
the train_advisor size-column wiring, and the eval_gate --oos pos*size advisory."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from sbdrl.config import Config, Paths
from sbdrl.eval.backtest import run_backtest
from sbdrl.eval.sizing import (
    DEFAULT_CAP_R,
    fixed_fractional,
    half_kelly_from_val_tails,
    kelly_fraction,
    size_series,
    sized_pnl_R,
)
from sbdrl.train import strategy_pnl_R, train_advisor

# ---- unit known answers -------------------------------------------------------


def test_fixed_fractional_known_answers():
    # clip(frac * equity, floor, cap)
    assert fixed_fractional(100.0) == pytest.approx(2.0)  # 0.02 * 100
    assert fixed_fractional(1.0) == pytest.approx(0.25)  # floor binds
    assert fixed_fractional(10000.0) == pytest.approx(5.0)  # cap binds
    assert fixed_fractional(50.0, frac=0.1, floor_R=0.5, cap_R=3.0) == pytest.approx(3.0)
    assert fixed_fractional(2.0, frac=0.1, floor_R=0.5, cap_R=3.0) == pytest.approx(0.5)


def test_kelly_fraction_known_answers():
    # f* = kelly_frac * (p*b - q) / b; p=0.6, b=2.0, half -> 0.5*(1.2-0.4)/2 = 0.2
    assert kelly_fraction(0.6, 2.0, kelly_frac=0.5) == pytest.approx(0.2)
    assert kelly_fraction(0.6, 2.0, kelly_frac=1.0) == pytest.approx(0.4)  # full Kelly
    # negative edge -> 0 (min 0, never negative sizing)
    assert kelly_fraction(0.4, 2.0, kelly_frac=0.5) == pytest.approx(0.05)  # 0.5*(0.8-0.6)/2
    assert kelly_fraction(0.2, 2.0) == 0.0  # (0.4-0.8)/2 < 0 -> clipped to 0
    assert kelly_fraction(0.6, 0.0) == 0.0  # payoff must be > 0
    assert kelly_fraction(1.5, 2.0) == 0.0  # p out of [0,1] -> 0


def test_half_kelly_from_val_tails_known_answer():
    # val tail: 3 wins of +2R, 2 losses of -1R -> p_win=0.6, payoff=2.0 -> f=0.2 (half)
    ret = np.array([2.0, 2.0, 2.0, -1.0, -1.0])
    rec = half_kelly_from_val_tails(ret)
    assert rec["mode"] == "half_kelly"
    assert rec["n_val_acted"] == 5
    assert rec["p_win"] == pytest.approx(0.6)
    assert rec["payoff_R"] == pytest.approx(2.0)
    assert rec["f_kelly"] == pytest.approx(0.2)
    assert rec["cap_R"] == DEFAULT_CAP_R == 5.0
    # explicit p_win override
    rec2 = half_kelly_from_val_tails(ret, p_win=0.5)
    assert rec2["f_kelly"] == pytest.approx(0.5 * (0.5 * 2.0 - 0.5) / 2.0)
    # empty / one-sided tails -> f 0, no crash
    assert half_kelly_from_val_tails(np.array([]))["f_kelly"] == 0.0
    assert (
        half_kelly_from_val_tails(np.array([2.0, 2.0]))["f_kelly"] == 0.0
    )  # no losses -> payoff NaN
    # NaNs are dropped
    rec3 = half_kelly_from_val_tails(np.array([2.0, np.nan, -1.0]), p_win=0.5)
    assert rec3["n_val_acted"] == 2 and rec3["payoff_R"] == pytest.approx(2.0)


def test_size_series_modes_and_caps():
    eq = np.array([0.0, 10.0, 100.0, 10000.0])
    assert (size_series(eq, mode="none") == 1.0).all()  # unit size, byte-identical path
    fixed = size_series(eq, mode="fixed", frac=0.02, floor_R=0.25, cap_R=5.0)
    assert np.allclose(fixed, [0.25, 0.25, 2.0, 5.0])  # floor, floor, 2.0, cap
    hk = size_series(eq, mode="half_kelly", f_kelly=0.2, cap_R=5.0)
    assert np.allclose(hk, [0.0, 2.0, 5.0, 5.0])  # min 0, cap 5R
    with pytest.raises(ValueError):
        size_series(eq, mode="bogus")


def test_sized_pnl_R_known_answer():
    pos = np.array([1.0, -1.0, 0.0])
    ret_R = np.array([2.0, -1.0, 2.0])  # trade-signed
    size = np.array([2.0, 0.5, 3.0])
    cost = 0.1
    out = sized_pnl_R(pos, ret_R, size, cost)
    # acted: size*ret_R - cost*size*|pos|; abstained: 0
    assert np.isclose(out[0], 2.0 * 2.0 - 0.1 * 2.0 * 1.0)  # 4 - 0.2
    assert np.isclose(out[1], 0.5 * -1.0 - 0.1 * 0.5 * 1.0)  # -0.5 - 0.05
    assert out[2] == 0.0


# ---- size=None regression: byte-identical to the pre-W15 formulas ---------------


def test_strategy_pnl_R_size_none_matches_old_formula():
    rng = np.random.default_rng(3)
    pos = rng.choice([-1.0, 0.0, 1.0], 50)
    ret_R = rng.normal(0, 1.5, 50)
    cost = 0.112
    new = strategy_pnl_R(pos, ret_R, cost)  # size defaults to None
    old = np.where(pos != 0, ret_R, 0.0) - cost * np.abs(pos)  # pre-W15 formula
    np.testing.assert_array_equal(new, old)
    # and with an explicit all-ones size it is the same too
    np.testing.assert_array_equal(strategy_pnl_R(pos, ret_R, cost, size=np.ones(50)), old)
    # a real size changes the result exactly as sized_pnl_R says
    size = rng.uniform(0, 5, 50)
    np.testing.assert_allclose(
        strategy_pnl_R(pos, ret_R, cost, size=size), sized_pnl_R(pos, ret_R, size, cost)
    )


def test_run_backtest_size_none_matches_old_formula():
    n = 30
    idx = pd.date_range("2023-01-02 23:00", periods=n, freq="1min", tz="UTC")
    df = pd.DataFrame({"ret_1": np.arange(n) * 0.001}, index=idx)
    signal = pd.Series(np.where(np.arange(n) % 3 == 0, 1.0, 0.0), index=idx)
    cost, scale = 0.0001, 2.0
    new = run_backtest(df, signal, cost=cost, scale=scale)  # size=None default
    # pre-W15 formula, computed inline
    ret = df["ret_1"].fillna(0.0)
    pos = signal.reindex(df.index).fillna(0).shift(1).fillna(0)
    dpos = pos.diff().abs().fillna(pos.abs())
    old = (pos * ret * scale - cost * dpos).rename("strategy_ret")
    pd.testing.assert_series_equal(new, old)
    # with a size series: position is pos*size (shifted), cost on |d(pos*size)|
    size = pd.Series(np.linspace(0.5, 3.0, n), index=idx)
    sized = run_backtest(df, signal, cost=cost, scale=scale, size=size)
    sz = size.reindex(df.index).fillna(0).shift(1).fillna(0)
    pos_sz = pos * sz
    dpos_sz = pos_sz.diff().abs().fillna(pos_sz.abs())
    expected = (pos_sz * ret * scale - cost * dpos_sz).rename("strategy_ret")
    pd.testing.assert_series_equal(sized, expected)
    # size uses only equity up to t-1: mutating the size at/after t must not change bar t
    size_mut = size.copy()
    size_mut.iloc[10:] = 99.0
    sized_mut = run_backtest(df, signal, cost=cost, scale=scale, size=size_mut)
    pd.testing.assert_series_equal(sized.iloc[:10], sized_mut.iloc[:10])


# ---- train_advisor wiring: size column in the oos parquet + metrics keys --------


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
    # ret_R with a real edge so the act rule fires and sizing has val trades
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
        exp=kw.pop("exp", "sizing-smoke"),
        train_size_days=200,
        test_size_days=60,
        step_days=60,
        embargo_bars=60,
        lgbm_param_grid={},  # single combo -> fast
        **kw,
    )


def test_train_advisor_sizing_none_is_byte_compatible(tmp_path):
    # Default sizing="none": NO "size" column in the oos parquet, no sized metric keys
    # beyond the record, unit oos_trading present — the pre-W15 contract.
    proc, paths = _synthetic_event_dataset(tmp_path)
    result = _train(tmp_path, proc, paths, exp="sizing-none")
    m = result["metrics"]
    oos = pd.read_parquet(paths.runs / result["run_id"] / "artifacts" / "oos_predictions.parquet")
    assert "size" not in oos.columns
    assert m["sizing"]["mode"] == "none"
    assert m["oos_trading_sized"] is None
    assert "oos_trading" in m
    # invalid mode rejected loudly
    with pytest.raises(ValueError):
        _train(tmp_path, proc, paths, exp="sizing-bad", sizing="bogus")


def test_train_advisor_half_kelly_writes_size_column(tmp_path):
    proc, paths = _synthetic_event_dataset(tmp_path)
    result = _train(tmp_path, proc, paths, exp="sizing-hk", sizing="half_kelly")
    m = result["metrics"]
    run_dir = paths.runs / result["run_id"]
    oos = pd.read_parquet(run_dir / "artifacts" / "oos_predictions.parquet")
    assert "size" in oos.columns
    sz = oos["size"].to_numpy(dtype=float)
    assert np.isfinite(sz).all()
    assert (sz >= 0).all() and (sz <= 5.0 + 1e-9).all()  # min 0, cap 5R
    # sizing record: fit on pooled val tails only, per-fold values recorded
    rec = m["sizing"]
    assert rec["mode"] == "half_kelly" and rec["cap_R"] == 5.0
    assert 0.0 <= rec["f_kelly"]  # half-Kelly fraction (edge here is strong -> positive)
    assert isinstance(rec["per_fold"], list) and rec["per_fold"]
    assert "p_win" in rec and "payoff_R" in rec
    # sized advisory metrics present, unit metrics untouched
    assert m["oos_trading_sized"] is not None and "n_trades" in m["oos_trading_sized"]
    assert m["oos_trading"]["n_trades"] == m["n_acted_trades"]
    # config.json records the sizing block
    import json

    cfg_json = json.loads((run_dir / "config.json").read_text())
    assert cfg_json["sizing"]["mode"] == "half_kelly"
    # sized series is consistent with pos*size: recompute from the parquet
    acted = oos[oos["act"].astype(bool)]
    if len(acted):
        from sbdrl.eval.sizing import sized_pnl_R

        strat = sized_pnl_R(
            acted["pos"].to_numpy(), acted["ret_R"].to_numpy(), acted["size"].to_numpy(), 0.0001
        )
        assert strat.sum() == pytest.approx(m["oos_trading_sized"]["cum_R"], abs=1e-6)


def test_train_advisor_fixed_sizing(tmp_path):
    proc, paths = _synthetic_event_dataset(tmp_path)
    result = _train(tmp_path, proc, paths, exp="sizing-fixed", sizing="fixed")
    m = result["metrics"]
    oos = pd.read_parquet(paths.runs / result["run_id"] / "artifacts" / "oos_predictions.parquet")
    assert "size" in oos.columns
    assert m["sizing"]["mode"] == "fixed"
    # fixed_fractional: size in [floor_R, cap_R] = [0.25, 5.0]
    assert (oos["size"] >= 0.25 - 1e-9).all() and (oos["size"] <= 5.0 + 1e-9).all()


# ---- eval_gate --oos: pos*size advisory recompute -------------------------------


def test_eval_gate_oos_size_column_advisory(tmp_path):
    import importlib.util
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("eval_gate", root / "scripts" / "eval_gate.py")
    assert spec is not None and spec.loader is not None
    eval_gate = importlib.util.module_from_spec(spec)
    sys.modules["eval_gate"] = eval_gate
    spec.loader.exec_module(eval_gate)

    # synthetic oos parquet WITH a size column: 40 days x (AM +0.5R, PM +0.4R), all acted
    days = pd.date_range("2024-01-02", periods=40, freq="1D", tz="UTC")
    ts, rows = [], []
    for d in days:
        for j, (kz, ret) in enumerate((("SB_AM", 0.5), ("SB_PM", 0.4))):
            ts.append(d + pd.Timedelta(hours=9 + j))
            rows.append(
                {
                    "y": 1.0,
                    "proba_raw": 0.7,
                    "proba_cal": 0.7,
                    "act": True,
                    "pos": 1.0,
                    "size": 2.0,  # W15-a3 size column
                    "conformal_covered": 1.0,
                    "fold": 0,
                    "direction": 1,
                    "ret_R": ret,
                    "killzone": kz,
                }
            )
    oos = pd.DataFrame(rows, index=pd.DatetimeIndex(ts, name="utc"))
    p = tmp_path / "oos.parquet"
    oos.to_parquet(p)

    es_costs = {"SB_AM": 0.112, "SB_PM": 0.125, "SB_London": 1.2}
    metrics = {
        "cost_model": dict(es_costs),
        "cost_sweep": [
            {
                "cost_R": 0.0,
                "n_trades": 80,
                "expectancy_R": 0.45,
                "cum_R": 36.0,
                "hit_rate": 1.0,
                "expectancy_ci": [0.4, 0.5],
                "expectancy_ci_lower": 0.4,
                "expectancy_ci_upper": 0.5,
            },
            {
                "cost_R": 1.0,
                "n_trades": 80,
                "expectancy_R": 0.33,
                "cum_R": 26.4,
                "hit_rate": 1.0,
                "expectancy_ci": [0.3, 0.36],
                "expectancy_ci_lower": 0.3,
                "expectancy_ci_upper": 0.36,
                "per_killzone": {},
            },
        ],
    }
    m2, notes = eval_gate.apply_killzone_filter(metrics, [], oos_path=str(p))
    assert m2["killzone_filter"]["size_column"] is True
    assert any("size" in n for n in notes)
    # gated unit-size rows unchanged in semantics: expectancy at 1.0 multiplier = 0.45-ish cost
    row1 = next(r for r in m2["cost_sweep"] if abs(r["cost_R"] - 1.0) < 1e-9)
    assert row1["n_trades"] == 80
    am = row1["per_killzone"]["SB_AM"]
    assert am["expectancy_R"] == pytest.approx(0.5 - 0.112)  # UNIT size
    # sized advisory: pos*size = 2 -> P&L scaled by 2, cost scaled by size (2x)
    assert "cost_sweep_sized" in m2 and "oos_trading_sized" in m2
    srow1 = next(r for r in m2["cost_sweep_sized"] if abs(r["cost_R"] - 1.0) < 1e-9)
    am_s = srow1["per_killzone"]["SB_AM"]
    assert am_s["expectancy_R"] == pytest.approx(2.0 * 0.5 - 2.0 * 0.112)  # size*(ret - cost)
    assert srow1["n_trades"] == 80
    assert m2["oos_trading_sized"]["cum_R"] == pytest.approx(80 * 2.0 * 0.45)  # gross sized
    # gate thresholds untouched: the v2 gated rows are still the unit-size cost_sweep
    assert "cost_sweep_sized" not in {k for k in metrics.get("cost_sweep", [{}])[0]}

    # same parquet WITHOUT the size column -> no sized keys (byte-compatible v1/v2)
    oos2 = oos.drop(columns=["size"])
    p2 = tmp_path / "oos_nosize.parquet"
    oos2.to_parquet(p2)
    m3, _ = eval_gate.apply_killzone_filter(metrics, [], oos_path=str(p2))
    assert m3["killzone_filter"]["size_column"] is False
    assert "cost_sweep_sized" not in m3 and "oos_trading_sized" not in m3
    row1u = next(r for r in m3["cost_sweep"] if abs(r["cost_R"] - 1.0) < 1e-9)
    assert row1u["per_killzone"]["SB_AM"]["expectancy_R"] == pytest.approx(0.5 - 0.112)
