"""W19 pooled multi-symbol tests (ADR-0014).

Covers the pooled dataset contract end to end on synthetic frames:
- :func:`sbdrl.pool.build_pool` — column alignment, UTC-only indexes, no NaN mixing,
  symbol column + ``sym_*`` one-hots summing to 1, labels carry symbol, duplicate event
  times across symbols;
- cost-model pooling known answers (:func:`sbdrl.pool.merge_cost_models`,
  :func:`sbdrl.eval.costs.is_pooled_cost_model` / ``pooled_cost_R_map`` /
  ``symbol_killzone_cost_series``, ``cost_sweep_with_ci`` with ``symbol=`` — single-symbol
  behavior byte-identical);
- the gate on a synthetic POOLED oos parquet (``scripts/eval_gate.py --oos`` prices each
  row at ``cost_model_pool[symbol][killzone]``);
- a train smoke on a tiny synthetic pool (config.json ``symbols``, oos ``symbol`` column,
  ``sym_*`` kept / raw ``symbol`` dropped, duplicate timestamps all present in X);
- a future-mutation leak test on the pooled frame.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sbdrl.config import Config, Paths
from sbdrl.eval.costs import (
    cost_R_map,
    cost_sweep,
    cost_sweep_with_ci,
    is_pooled_cost_model,
    pooled_cost_R_map,
    symbol_killzone_cost_series,
)
from sbdrl.pool import (
    build_pool,
    merge_cost_models,
    pool_features_name,
    pool_labels_name,
    sym_col,
    symbol_labels_name,
)
from sbdrl.train import load_event_dataset, select_feature_cols, train_advisor

ROOT = Path(__file__).resolve().parents[1]

spec = importlib.util.spec_from_file_location("eval_gate", ROOT / "scripts" / "eval_gate.py")
assert spec is not None and spec.loader is not None
eval_gate = importlib.util.module_from_spec(spec)
sys.modules["eval_gate"] = eval_gate  # needed for @dataclass in exec_module
spec.loader.exec_module(eval_gate)

SYMS = ("ES", "NQ")


# ---------------------------------------------------------------------------
# synthetic per-symbol frames
# ---------------------------------------------------------------------------


def _synthetic_symbol_frame(
    symbol: str, n_days: int = 40, seed: int = 0
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """A tiny per-symbol (features, labels) pair: 1 bar + 1 event per day, UTC index.

    The SAME day grid is used for every symbol on purpose — event/bar times then COINCIDE
    across symbols, which is the pooled-index-duplicates case the (event_time, symbol)
    alignment must handle.
    """
    rng = np.random.default_rng(seed)
    days = pd.date_range("2024-01-02", periods=n_days, freq="1D", tz="UTC")
    bars = days + pd.Timedelta(hours=15)  # one bar per day
    feats = pd.DataFrame(
        {
            "ret_1": rng.normal(0, 0.001, n_days),
            "range_atr_ratio": rng.uniform(0.2, 2.0, n_days),
            "sweep_SSL": rng.integers(0, 2, n_days),
            "SB_AM": np.ones(n_days, dtype=int),
            "SB_PM": np.zeros(n_days, dtype=int),
            "SB_London": np.zeros(n_days, dtype=int),
            "Close": 4000 + rng.normal(0, 50, n_days).cumsum(),
        },
        index=pd.DatetimeIndex(bars, name="utc"),
    )
    events = days + pd.Timedelta(hours=14)
    labels = pd.DataFrame(
        {
            "direction": rng.choice([-1, 1], n_days),
            "label": rng.choice([-1, 1], n_days),
            "ret_R": rng.normal(0, 1, n_days),
            "mfe_R": rng.uniform(0, 3, n_days),
            "mae_R": rng.uniform(-3, 0, n_days),
            "bars_held": rng.integers(1, 60, n_days),
            "killzone": "SB_AM",
        },
        index=pd.DatetimeIndex(events, name="event_time"),
    )
    return feats, labels


def _pool_pair(n_days: int = 40, seed_es: int = 0, seed_nq: int = 1):
    f_es, l_es = _synthetic_symbol_frame("ES", n_days, seed_es)
    f_nq, l_nq = _synthetic_symbol_frame("NQ", n_days, seed_nq)
    return build_pool({"ES": f_es, "NQ": f_nq}, {"ES": l_es, "NQ": l_nq}, SYMS)


# ---------------------------------------------------------------------------
# build_pool
# ---------------------------------------------------------------------------


def test_pool_file_name_helpers():
    assert symbol_labels_name("ES") == "labels_ES.parquet"
    assert symbol_labels_name("ES", "w45_slsweep_tpdol") == "labels_ES_w45_slsweep_tpdol.parquet"
    assert pool_features_name() == "features_pool.parquet"
    assert pool_features_name("w45_slsweep_tpdol") == "features_pool_w45_slsweep_tpdol.parquet"
    assert pool_labels_name("w60") == "labels_pool_w60.parquet"
    assert sym_col("NAS100USD") == "sym_NAS100USD"


def test_build_pool_synthetic_frames_alignment_and_onehots():
    feats_pool, labels_pool, report = _pool_pair()
    n = 40
    # rows preserved per symbol (duplicate timestamps across symbols do NOT collapse)
    assert len(feats_pool) == 2 * n and len(labels_pool) == 2 * n
    assert report["n_bars"] == {"ES": n, "NQ": n}
    assert report["n_events"] == {"ES": n, "NQ": n}
    assert report["symbols"] == ["ES", "NQ"]
    # symbol column + one-hots
    for s in SYMS:
        assert sym_col(s) in feats_pool.columns
    assert "symbol" in feats_pool.columns and "symbol" in labels_pool.columns
    assert set(feats_pool["symbol"].unique()) == set(SYMS)
    oh = feats_pool[[sym_col(s) for s in SYMS]]
    assert np.allclose(oh.sum(axis=1).to_numpy(), 1.0)  # one-hot sums to 1 on every row
    # symbol column consistent with the one-hot block
    hot = oh.to_numpy().argmax(axis=1)
    assert np.array_equal(hot, [SYMS.index(v) for v in feats_pool["symbol"].tolist()])
    # base feature columns unchanged, sorted index, no NaN introduced
    assert "Close" in feats_pool.columns  # dropped later by train.DROP_COLS, present in the pool
    assert feats_pool.index.is_monotonic_increasing
    assert int(feats_pool[[sym_col(s) for s in SYMS] + ["symbol"]].isna().sum().sum()) == 0
    base_cols = [
        c for c in feats_pool.columns if c not in ("symbol",) + tuple(sym_col(s) for s in SYMS)
    ]
    assert not feats_pool[base_cols].isna().any().any()
    # labels carry symbol, same killzone/label columns + symbol
    assert set(labels_pool.columns) == {
        "direction",
        "label",
        "ret_R",
        "mfe_R",
        "mae_R",
        "bars_held",
        "killzone",
        "symbol",
    }


def test_build_pool_no_nan_mixing_assertion():
    # a NaN in one symbol's frame must show up exactly once in the pool (not be spread)
    f_es, l_es = _synthetic_symbol_frame("ES", 10, 0)
    f_nq, l_nq = _synthetic_symbol_frame("NQ", 10, 1)
    f_es.loc[f_es.index[3], "ret_1"] = np.nan
    feats_pool, _, _ = build_pool({"ES": f_es, "NQ": f_nq}, {"ES": l_es, "NQ": l_nq}, SYMS)
    assert int(feats_pool["ret_1"].isna().sum()) == 1
    assert feats_pool.loc[feats_pool["symbol"] == "NQ", "ret_1"].isna().sum() == 0


def test_build_pool_column_mismatch_raises():
    f_es, l_es = _synthetic_symbol_frame("ES", 5, 0)
    f_nq, l_nq = _synthetic_symbol_frame("NQ", 5, 1)
    f_nq = f_nq.drop(columns=["range_atr_ratio"])  # different feature columns
    with pytest.raises(ValueError, match="columns differ"):
        build_pool({"ES": f_es, "NQ": f_nq}, {"ES": l_es, "NQ": l_nq}, SYMS)
    f_nq2, l_nq2 = _synthetic_symbol_frame("NQ", 5, 1)
    l_nq2 = l_nq2.drop(columns=["mfe_R"])  # different label columns
    with pytest.raises(ValueError, match="columns differ"):
        build_pool({"ES": f_es, "NQ": f_nq2}, {"ES": l_es, "NQ": l_nq2}, SYMS)


def test_build_pool_non_utc_raises():
    f_es, l_es = _synthetic_symbol_frame("ES", 5, 0)
    f_nq, l_nq = _synthetic_symbol_frame("NQ", 5, 1)
    f_nq_naive = f_nq.copy()
    f_nq_naive.index = f_nq_naive.index.tz_localize(None)  # not UTC
    with pytest.raises(ValueError, match="UTC"):
        build_pool({"ES": f_es, "NQ": f_nq_naive}, {"ES": l_es, "NQ": l_nq}, SYMS)
    f_nq_ny = f_nq.copy()
    f_nq_ny.index = f_nq_ny.index.tz_convert("America/New_York")  # wrong tz (not UTC)
    with pytest.raises(ValueError, match="UTC"):
        build_pool({"ES": f_es, "NQ": f_nq_ny}, {"ES": l_es, "NQ": l_nq}, SYMS)


def test_build_pool_bad_symbol_args_raise():
    f_es, l_es = _synthetic_symbol_frame("ES", 5, 0)
    with pytest.raises(ValueError, match="non-empty"):
        build_pool({"ES": f_es}, {"ES": l_es}, [])
    with pytest.raises(ValueError, match="duplicate"):
        build_pool({"ES": f_es}, {"ES": l_es}, ["ES", "ES"])
    with pytest.raises(ValueError, match="exactly the keys"):
        build_pool({"ES": f_es}, {"ES": l_es}, ["ES", "NQ"])


# ---------------------------------------------------------------------------
# cost model pooling — known answers
# ---------------------------------------------------------------------------

POOL_COST_RAW = {
    "ES": {
        "SB_AM": {"r_size_pt": 2.68, "spread_pts": 0.3, "cost_R": 0.112},
        "SB_PM": {"r_size_pt": 2.40, "spread_pts": 0.3, "cost_R": 0.125},
        "SB_London": {"r_size_pt": 1.25, "spread_pts": 1.5, "cost_R": 1.2},
    },
    "NQ": {
        "SB_AM": {"r_size_pt": 5.0, "spread_pts": 1.0, "cost_R": 0.2},
        "SB_PM": {"r_size_pt": 4.0, "spread_pts": 1.0, "cost_R": 0.25},
        "SB_London": {"r_size_pt": 2.0, "spread_pts": 2.0, "cost_R": 1.0},
    },
}


def test_merge_cost_models_known_answers():
    merged = merge_cost_models({s: POOL_COST_RAW[s] for s in SYMS})
    assert set(merged) == set(SYMS)
    assert merged["ES"]["SB_AM"]["cost_R"] == 0.112
    assert merged["NQ"]["SB_PM"] == {"r_size_pt": 4.0, "spread_pts": 1.0, "cost_R": 0.25}
    with pytest.raises(ValueError, match="missing/empty"):
        merge_cost_models({"ES": POOL_COST_RAW["ES"], "NQ": {}})


def test_is_pooled_cost_model_shapes():
    assert is_pooled_cost_model(POOL_COST_RAW)  # raw nested {SYM: {kz: {cost_R…}}}
    assert is_pooled_cost_model({"ES": {"SB_AM": 0.112}})  # normalized {SYM: {kz: c}}
    assert not is_pooled_cost_model({"SB_AM": 0.112})  # plain flat
    assert not is_pooled_cost_model({"SB_AM": {"r_size_pt": 2.0, "cost_R": 0.112}})  # summary form
    assert not is_pooled_cost_model(None)
    assert not is_pooled_cost_model({})
    # eval_gate stdlib mirror agrees
    assert eval_gate._is_pooled_cost_model(POOL_COST_RAW)
    assert not eval_gate._is_pooled_cost_model({"SB_AM": {"cost_R": 0.1}})


def test_pooled_cost_R_map_and_cost_R_map_single_symbol_unchanged():
    pool = pooled_cost_R_map(POOL_COST_RAW)
    assert pool == {
        "ES": {"SB_AM": 0.112, "SB_PM": 0.125, "SB_London": 1.2},
        "NQ": {"SB_AM": 0.2, "SB_PM": 0.25, "SB_London": 1.0},
    }
    # normalized nested form normalizes identically
    assert pooled_cost_R_map({"ES": {"SB_AM": 0.112}}) == {"ES": {"SB_AM": 0.112}}
    # NaN entries dropped
    assert pooled_cost_R_map({"ES": {"SB_AM": float("nan")}}) == {}
    # cost_R_map: pooled -> {} (flat users must use pooled_cost_R_map); flat forms unchanged
    assert cost_R_map(POOL_COST_RAW) == {}
    assert cost_R_map({"SB_AM": {"r_size_pt": 2.0, "spread_pts": 0.3, "cost_R": 0.112}}) == {
        "SB_AM": 0.112
    }
    assert cost_R_map({"SB_AM": 0.112, "SB_PM": 0.125}) == {"SB_AM": 0.112, "SB_PM": 0.125}
    assert cost_R_map(None) == {}
    assert eval_gate._pooled_cost_R_map(POOL_COST_RAW) == pool


def test_symbol_killzone_cost_series_known_values():
    idx = pd.DatetimeIndex(pd.date_range("2024-01-02", periods=4, freq="1D", tz="UTC"))
    symbol = pd.Series(["ES", "NQ", "ES", "NQ"], index=idx)
    killzone = pd.Series(["SB_AM", "SB_AM", "SB_PM", "SB_London"], index=idx)
    pool = pooled_cost_R_map(POOL_COST_RAW)
    c = symbol_killzone_cost_series(symbol, killzone, pool, default=9.0)
    assert c.tolist() == [0.112, 0.2, 0.125, 1.0]
    # missing pair -> default
    c2 = symbol_killzone_cost_series(
        pd.Series(["XX"], index=idx[:1]), pd.Series(["SB_AM"], index=idx[:1]), pool, default=9.0
    )
    assert c2.tolist() == [9.0]


def test_cost_sweep_with_ci_pooled_known_values():
    # 4 acted events: per-row cost must be pool[symbol][killzone]
    idx = pd.DatetimeIndex(pd.date_range("2024-01-02", periods=4, freq="1D", tz="UTC"))
    ret = pd.Series([0.5, 0.4, 0.4, -1.5], index=idx)
    pos = pd.Series([1.0, 1.0, 1.0, 1.0], index=idx)
    killzone = pd.Series(["SB_AM", "SB_AM", "SB_PM", "SB_London"], index=idx)
    symbol = pd.Series(["ES", "NQ", "ES", "NQ"], index=idx)
    pool = pooled_cost_R_map(POOL_COST_RAW)
    rows = cost_sweep_with_ci(
        ret,
        pos,
        grid=(0.0, 1.0),
        dpos=pos.abs(),
        killzone=killzone,
        symbol=symbol,
        cost_R_by_symbol_killzone=pool,
        n_boot=50,
    )
    row0 = next(r for r in rows if r["cost_R"] == 0.0)
    row1 = next(r for r in rows if abs(r["cost_R"] - 1.0) < 1e-9)
    assert row0["cum_R"] == pytest.approx(0.5 + 0.4 + 0.4 - 1.5)  # free
    # realistic row: each row charged pool[symbol][killzone] (event level dpos=|pos|=1)
    expected = (0.5 - 0.112) + (0.4 - 0.2) + (0.4 - 0.125) + (-1.5 - 1.0)
    assert row1["cum_R"] == pytest.approx(expected)
    assert row1["expectancy_R"] == pytest.approx(expected / 4)
    assert row1["n_trades"] == 4
    # per-killzone breakdown still keyed by killzone (aggregated over symbols)
    assert set(row1["per_killzone"]) == {"SB_AM", "SB_PM", "SB_London"}
    assert row1["per_killzone"]["SB_AM"]["expectancy_R"] == pytest.approx(
        ((0.5 - 0.112) + (0.4 - 0.2)) / 2
    )
    # multiplier semantics: grid 2.0 doubles the per-row base cost
    rows2 = cost_sweep(
        ret,
        pos,
        grid=(2.0,),
        dpos=pos.abs(),
        killzone=killzone,
        symbol=symbol,
        cost_R_by_symbol_killzone=pool,
    )
    assert rows2[0]["cum_R"] == pytest.approx(
        (0.5 - 2 * 0.112) + (0.4 - 2 * 0.2) + (0.4 - 2 * 0.125) + (-1.5 - 2 * 1.0)
    )
    # pooled path requires symbol AND killzone
    with pytest.raises(ValueError, match="symbol and killzone"):
        cost_sweep(ret, pos, grid=(1.0,), cost_R_by_symbol_killzone=pool)
    # single-symbol per-kz path unchanged when symbol is not passed
    rows_flat = cost_sweep(
        ret,
        pos,
        grid=(1.0,),
        dpos=pos.abs(),
        killzone=killzone,
        cost_R_by_killzone={"SB_AM": 0.112, "SB_PM": 0.125, "SB_London": 1.2},
    )
    assert rows_flat[0]["cum_R"] == pytest.approx(
        (0.5 - 0.112) + (0.4 - 0.112) + (0.4 - 0.125) + (-1.5 - 1.2)
    )


# ---------------------------------------------------------------------------
# gate on a synthetic POOLED oos parquet (--oos prices pool[symbol][killzone])
# ---------------------------------------------------------------------------


def _synthetic_pooled_oos_parquet(tmp_path: Path) -> Path:
    """30 days x 2 symbols x 3 killzones, all acted pos=1. Known per-(symbol, killzone)
    costs from POOL_COST_RAW; ret_R: ES AM +0.5 / PM +0.4 / London -1.5; NQ AM +0.45 /
    PM +0.35 / London -1.6."""
    days = pd.date_range("2024-01-02", periods=30, freq="1D", tz="UTC")
    ts, rows = [], []
    rets = {
        ("ES", "SB_AM"): 0.5,
        ("ES", "SB_PM"): 0.4,
        ("ES", "SB_London"): -1.5,
        ("NQ", "SB_AM"): 0.45,
        ("NQ", "SB_PM"): 0.35,
        ("NQ", "SB_London"): -1.6,
    }
    for d in days:
        for j, (sym, kz) in enumerate(
            [
                ("ES", "SB_AM"),
                ("ES", "SB_PM"),
                ("ES", "SB_London"),
                ("NQ", "SB_AM"),
                ("NQ", "SB_PM"),
                ("NQ", "SB_London"),
            ]
        ):
            ts.append(d + pd.Timedelta(hours=9 + j))
            rows.append(
                {
                    "y": 1.0,
                    "proba_raw": 0.7,
                    "proba_cal": 0.7,
                    "act": True,
                    "pos": 1.0,
                    "conformal_covered": 1.0,
                    "fold": 0,
                    "direction": 1,
                    "ret_R": rets[(sym, kz)],
                    "killzone": kz,
                    "symbol": sym,
                }
            )
    df = pd.DataFrame(rows, index=pd.DatetimeIndex(ts, name="event_time"))
    df.loc[df.index[::2], "y"] = 0.0
    df.loc[df.index[::2], "proba_cal"] = 0.4
    df.loc[df.index[::2], "proba_raw"] = 0.4
    p = tmp_path / "oos_pool.parquet"
    df.to_parquet(p)
    return p


def _pool_metrics() -> dict:
    """Minimal metrics dict carrying the POOLED cost model (as the eval job writes it for
    --symbol POOL from features_label_summary_POOL.json)."""
    return {
        "run_id": "pool-synthetic",
        "cost_model": POOL_COST_RAW,  # nested {SYM: {kz: {r_size_pt, spread_pts, cost_R}}}
        "cost_model_kind": "pooled_by_symbol",
        "cost_sweep": [{"cost_R": float(c)} for c in (0.0, 0.1, 1.0)],
    }


def test_gate_pooled_cost_model_from_metrics():
    m = _pool_metrics()
    cm = eval_gate.cost_model_from_metrics(m)
    assert eval_gate._is_pooled_cost_model(cm)
    assert cm == pooled_cost_R_map(POOL_COST_RAW)
    # explicit cost_model_pool key also works
    m2 = {"cost_model_pool": {"ES": {"SB_AM": 0.112}}}
    assert eval_gate.cost_model_from_metrics(m2) == {"ES": {"SB_AM": 0.112}}
    # single-symbol flat model unchanged
    m3 = {"cost_model": {"SB_AM": {"cost_R": 0.112}}}
    assert eval_gate.cost_model_from_metrics(m3) == {"SB_AM": 0.112}


def test_gate_recompute_from_pooled_oos_known_answers(tmp_path):
    oos_path = _synthetic_pooled_oos_parquet(tmp_path)
    m = _pool_metrics()
    m2, notes = eval_gate.apply_killzone_filter(m, "SB_London", oos_path=str(oos_path))
    assert any("pooled multi-symbol cost model" in n for n in notes)
    kf = m2["killzone_filter"]
    assert kf["pooled_cost_model"] is True
    assert kf["symbols_present"] == ["ES", "NQ"]
    assert kf["n_events_oos_total"] == 180 and kf["n_events_oos_kept"] == 120
    row1 = next(r for r in m2["cost_sweep"] if abs(r["cost_R"] - 1.0) < 1e-9)
    assert row1["n_trades"] == 120
    # known answer: every kept row charged pool[symbol][killzone] (AM/PM only after exclusion)
    exp_cum = 30 * ((0.5 - 0.112) + (0.45 - 0.2) + (0.4 - 0.125) + (0.35 - 0.25))
    assert row1["cum_R"] == pytest.approx(exp_cum)
    assert row1["expectancy_R"] == pytest.approx(exp_cum / 120)
    # per-killzone breakdown aggregates over symbols but charges per-row pool costs
    am = row1["per_killzone"]["SB_AM"]
    assert am["n_trades"] == 60
    assert am["expectancy_R"] == pytest.approx(((0.5 - 0.112) + (0.45 - 0.2)) / 2)
    assert am["expectancy_ci_lower"] is not None  # per-kz bootstrap CI at the 1.0 row
    pm = row1["per_killzone"]["SB_PM"]
    assert pm["expectancy_R"] == pytest.approx(((0.4 - 0.125) + (0.35 - 0.25)) / 2)
    # v2 accepts the pooled cost model on the coverage check
    m2["per_killzone"] = {"SB_AM": {"n": 60}, "SB_PM": {"n": 60}}
    checks = eval_gate.evaluate(m2, profile="v2")
    by = {c.name: c for c in checks}
    assert by["cost_model_covers_killzones"].ok
    assert by["cost_model_covers_killzones"].value == pooled_cost_R_map(POOL_COST_RAW)


def test_gate_cli_on_pooled_oos(tmp_path, capsys):
    oos_path = _synthetic_pooled_oos_parquet(tmp_path)
    m = _pool_metrics()
    # make it a v2-passing-ish metrics file is not needed — just exercise the CLI path
    p = tmp_path / "metrics.json"
    p.write_text(json.dumps(m))
    rc = eval_gate.main(
        [str(p), "--profile", "v2", "--exclude-killzones", "SB_London", "--oos", str(oos_path)]
    )
    out = capsys.readouterr().out
    assert rc in (0, 1)  # synthetic file fails some v2 checks, but the recompute must run
    assert "pooled multi-symbol cost model" in out
    assert "pooled_cost_model" not in out  # stamp is in metrics, notes carry the text
    assert "recomputed from" in out


def test_gate_single_symbol_oos_byte_identical_behavior(tmp_path):
    """A single-symbol oos parquet (no symbol column) with a FLAT cost model must behave
    exactly as before (no pooled path taken)."""
    days = pd.date_range("2024-01-02", periods=30, freq="1D", tz="UTC")
    ts, rows = [], []
    for d in days:
        for j, (kz, ret) in enumerate((("SB_AM", 0.5), ("SB_PM", 0.4), ("SB_London", -1.5))):
            ts.append(d + pd.Timedelta(hours=9 + j))
            rows.append(
                {
                    "y": 1.0,
                    "proba_cal": 0.7,
                    "act": True,
                    "pos": 1.0,
                    "fold": 0,
                    "direction": 1,
                    "ret_R": ret,
                    "killzone": kz,
                }
            )
    df = pd.DataFrame(rows, index=pd.DatetimeIndex(ts, name="utc"))
    p = tmp_path / "oos.parquet"
    df.to_parquet(p)
    m = _pool_metrics()
    m["cost_model"] = {"SB_AM": 0.112, "SB_PM": 0.125, "SB_London": 1.2}  # flat
    m2, _ = eval_gate.apply_killzone_filter(m, "SB_London", oos_path=str(p))
    assert m2["killzone_filter"]["pooled_cost_model"] is False
    assert m2["killzone_filter"]["symbols_present"] == []
    row1 = next(r for r in m2["cost_sweep"] if abs(r["cost_R"] - 1.0) < 1e-9)
    assert row1["per_killzone"]["SB_AM"]["expectancy_R"] == pytest.approx(0.5 - 0.112)


# ---------------------------------------------------------------------------
# train on a tiny synthetic pool
# ---------------------------------------------------------------------------


def _write_tiny_pool(tmp_path: Path, n_days: int = 400) -> tuple[Path, Path]:
    """Two symbols sharing the SAME event-time grid (duplicates across symbols)."""
    rng = np.random.default_rng(7)
    days = pd.date_range("2021-01-04", periods=n_days, freq="1D", tz="UTC")
    feats, labs = {}, {}
    for _k, sym in enumerate(SYMS):
        n = len(days)
        f = pd.DataFrame(
            {
                "ret_1": rng.normal(0, 0.001, n),
                "range_atr_ratio": rng.uniform(0.2, 2.0, n),
                "fvg_size": rng.uniform(0, 5, n),
                "SB_AM": rng.integers(0, 2, n),
                "SB_PM": rng.integers(0, 2, n),
                "SB_London": rng.integers(0, 2, n),
                "Close": 4000 + rng.normal(0, 50, n).cumsum(),
            },
            index=pd.DatetimeIndex(days, name="utc"),
        )
        l = pd.DataFrame(
            {
                "direction": rng.choice([-1, 1], n),
                "label": rng.choice([-1, 1], n),
                "ret_R": rng.normal(0, 1, n),
                "mfe_R": rng.uniform(0, 3, n),
                "mae_R": rng.uniform(-3, 0, n),
                "bars_held": rng.integers(1, 60, n),
                "killzone": rng.choice(["SB_AM", "SB_PM", "SB_London"], n),
            },
            index=pd.DatetimeIndex(days, name="event_time"),
        )
        feats[sym], labs[sym] = f, l
    feats_pool, labels_pool, _ = build_pool(feats, labs, SYMS)
    proc = tmp_path / "processed"
    proc.mkdir(parents=True, exist_ok=True)
    fp = proc / pool_features_name()
    lp = proc / pool_labels_name()
    feats_pool.to_parquet(fp)
    labels_pool.to_parquet(lp)
    return fp, lp


def test_load_event_dataset_pooled_alignment_duplicate_times(tmp_path):
    fp, lp = _write_tiny_pool(tmp_path, n_days=50)
    X, y, meta = load_event_dataset(fp, lp)
    # both symbols' events survive — duplicate timestamps do NOT collapse
    assert len(X) == 100 and len(y) == 100 and len(meta) == 100
    assert set(meta["symbol"].unique()) == set(SYMS)
    # raw 'symbol' string dropped, sym_* one-hots kept
    assert "symbol" not in X.columns
    for s in SYMS:
        assert sym_col(s) in X.columns
    assert select_feature_cols(pd.read_parquet(fp)) == list(X.columns)
    # row alignment: (event_time, symbol) pairs match the labels
    lab = pd.read_parquet(lp)
    assert set(zip(meta.index.tolist(), meta["symbol"].tolist(), strict=True)) == set(
        zip(lab.index.tolist(), lab["symbol"].tolist(), strict=True)
    )


def test_train_smoke_tiny_pool(tmp_path):
    fp, lp = _write_tiny_pool(tmp_path, n_days=400)
    paths = replace(
        Paths(),
        runs=tmp_path / "runs",
        models=tmp_path / "models",
        processed=tmp_path / "processed",
        raw=tmp_path / "raw",
    )
    result = train_advisor(
        features_path=fp,
        labels_path=lp,
        cfg=Config(),
        paths=paths,
        exp="pool-smoke",
        train_size_days=200,
        test_size_days=60,
        step_days=60,
        embargo_bars=60,
        min_train_events=10,
        val_folds=3,
        lgbm_param_grid={},  # single fit — fast smoke
    )
    m = result["metrics"]
    assert m["n_events"] == 800  # 2 symbols x 400 days — duplicates preserved
    run_dir = paths.runs / result["run_id"]
    cfg_json = json.loads((run_dir / "config.json").read_text())
    assert cfg_json["symbols"] == ["ES", "NQ"]  # W19: symbols list recorded
    assert cfg_json["features_file"] == "features_pool.parquet"
    assert cfg_json["labels_file"] == "labels_pool.parquet"
    oos = pd.read_parquet(run_dir / "artifacts" / "oos_predictions.parquet")
    assert "symbol" in oos.columns  # gate --oos prices pool[symbol][killzone]
    assert set(oos["symbol"].unique()) <= set(SYMS)
    import joblib

    bundle = joblib.load(paths.models / "pool-smoke" / "model.pkl")
    assert set(sym_col(s) for s in SYMS) <= set(bundle["feature_cols"])
    assert "symbol" not in bundle["feature_cols"]


def test_train_smoke_single_symbol_has_no_symbol_column(tmp_path):
    """Single-symbol runs are unchanged: no symbol column in oos, symbols == [cfg symbol]."""
    rng = np.random.default_rng(3)
    days = pd.date_range("2021-01-04", periods=400, freq="1D", tz="UTC")
    n = len(days)
    feats = pd.DataFrame(
        {
            "ret_1": rng.normal(0, 0.001, n),
            "range_atr_ratio": rng.uniform(0.2, 2.0, n),
            "SB_AM": rng.integers(0, 2, n),
            "SB_PM": rng.integers(0, 2, n),
            "SB_London": rng.integers(0, 2, n),
            "Close": 4000 + rng.normal(0, 50, n).cumsum(),
        },
        index=pd.DatetimeIndex(days, name="utc"),
    )
    labels = pd.DataFrame(
        {
            "direction": rng.choice([-1, 1], n),
            "label": rng.choice([-1, 1], n),
            "ret_R": rng.normal(0, 1, n),
            "mfe_R": rng.uniform(0, 3, n),
            "mae_R": rng.uniform(-3, 0, n),
            "bars_held": rng.integers(1, 60, n),
            "killzone": rng.choice(["SB_AM", "SB_PM", "SB_London"], n),
        },
        index=pd.DatetimeIndex(days, name="event_time"),
    )
    proc = tmp_path / "processed"
    proc.mkdir(parents=True)
    feats.to_parquet(proc / "features_ES.parquet")
    labels.to_parquet(proc / "labels_ES.parquet")
    paths = replace(
        Paths(),
        runs=tmp_path / "runs",
        models=tmp_path / "models",
        processed=proc,
        raw=tmp_path / "raw",
    )
    result = train_advisor(
        features_path=proc / "features_ES.parquet",
        labels_path=proc / "labels_ES.parquet",
        cfg=Config(),
        paths=paths,
        exp="single-smoke",
        train_size_days=200,
        test_size_days=60,
        step_days=60,
        embargo_bars=60,
        min_train_events=10,
        val_folds=3,
        lgbm_param_grid={},
    )
    run_dir = paths.runs / result["run_id"]
    cfg_json = json.loads((run_dir / "config.json").read_text())
    assert cfg_json["symbols"] == [Config().data.symbol]
    oos = pd.read_parquet(run_dir / "artifacts" / "oos_predictions.parquet")
    assert "symbol" not in oos.columns  # byte-identical single-symbol artifact
    assert result["metrics"]["n_events"] == n


# ---------------------------------------------------------------------------
# future-mutation leak test on the pooled frame
# ---------------------------------------------------------------------------


def test_pooled_frame_future_mutation_leak():
    """Mutating a FUTURE row of one symbol must change nothing else in the pool — no
    cross-row / cross-symbol contamination is introduced by pooling (ADR-0009 extended
    to the pooled frame; per-symbol causality is covered by the per-symbol suites)."""
    f_es, l_es = _synthetic_symbol_frame("ES", 30, 0)
    f_nq, l_nq = _synthetic_symbol_frame("NQ", 30, 1)
    pool_f, pool_l, _ = build_pool({"ES": f_es, "NQ": f_nq}, {"ES": l_es, "NQ": l_nq}, SYMS)
    pool_f_before = pool_f.copy()
    pool_l_before = pool_l.copy()
    # mutate the LAST ES bar (the future w.r.t. every other row)
    f_es2 = f_es.copy()
    last = f_es2.index[-1]
    f_es2.loc[last, "ret_1"] = 999.0
    f_es2.loc[last, "Close"] = 1.0
    pool_f2, pool_l2, _ = build_pool({"ES": f_es2, "NQ": f_nq}, {"ES": l_es, "NQ": l_nq}, SYMS)
    # only the mutated ES row differs; every other row (incl. ALL NQ rows) is identical
    diff = pool_f2.drop(columns=[]) != pool_f_before
    diff_rows = diff.any(axis=1)
    assert diff_rows.sum() == 1
    changed = pool_f2[diff_rows]
    assert changed.index[0] == last and changed["symbol"].iloc[0] == "ES"
    assert pool_f2.loc[pool_f2["symbol"] == "NQ"].equals(
        pool_f_before.loc[pool_f_before["symbol"] == "NQ"]
    )
    # labels untouched by a feature mutation
    assert pool_l2.equals(pool_l_before)
    # and earlier ES rows untouched
    assert pool_f2.loc[(pool_f2["symbol"] == "ES") & (pool_f2.index < last)].equals(
        pool_f_before.loc[(pool_f_before["symbol"] == "ES") & (pool_f_before.index < last)]
    )
