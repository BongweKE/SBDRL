"""W44 EV act rule (pipeline-audit 2026-12-19 Q7 / DO-NEXT #1) tests.

Covers:
- :func:`sbdrl.train.act_rule_ev` synthetic p/b/cost cases: act iff
  ``p_cal * b_e * mult > (1 - p_cal) + cost_R``, multiplier scaling, NaN payoff never acts.
- :func:`sbdrl.train.ev_payoff_R`: direction-specific DoL distance (long -> buy-side
  ``dist_dol_buy_R``, short -> ``dist_dol_sell_R``), cap at ``tp_r``, NaN propagation.
- :func:`sbdrl.train.event_payoff_R` / no-lookahead: ``b_e`` comes ONLY from the
  entry-time feature columns + event direction — mutating the label side (``ret_R``)
  never changes the act flags.
- ``tune_act_rule`` default path byte-identical: not passing ``act_rule_mode`` equals
  passing ``"threshold"`` (same grid rows, no ``mult`` key, same alpha/p_thresh), and the
  pre-W44 threshold rule is unchanged.
- ``tune_act_rule`` EV mode: grid rows carry ``mult``, ``ev_mult`` is tuned over
  ``EV_MULT_GRID`` (or pinned via ``ev_mult_fixed``), ``mondrian_pthresh`` + ev raises,
  missing ``b_e`` raises.
- ``event_cost_R``: pooled per-(symbol, killzone) cost model -> per-event array; NaN
  entries fall back to the scalar cost; ``None`` model -> scalar broadcast.
- Modal CLI passthrough (source-level, no modal import needed): the entrypoint exposes
  ``--act-rule``/``--ev-mult``/``--ev-tp-r`` AND the W43 ``--alpha-kz`` flag, forwards
  them into ``train.remote(...)``, and the ``train`` function forwards them into
  ``train_advisor(...)`` (W43 --alpha-kz verified end-to-end: modal CLI lowercases
  param names, and all entrypoint params are lowercase).
- e2e smoke: ``train_advisor(act_rule_mode="ev")`` on a synthetic parquet pair records
  ``act_rule``/``ev_mult`` in config.json + metrics.json; the default run records
  threshold mode with no active ev knobs.
"""

from __future__ import annotations

import json
import re
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sbdrl.config import Config, Paths
from sbdrl.train import (
    ACT_RULE_MODES,
    EV_MULT_GRID,
    act_rule,
    act_rule_ev,
    ev_payoff_R,
    event_cost_R,
    event_payoff_R,
    train_advisor,
    tune_act_rule,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---- act_rule_ev synthetic p/b/cost cases --------------------------------------


def test_act_rule_ev_known_answers():
    p = np.array([0.6, 0.4, 0.9, 0.5, 0.55])
    b = np.array([2.0, 1.0, 0.5, 3.0, np.nan])
    c = np.array([0.1, 0.5, 0.05, 0.1, 0.1])
    # mult 1.0: act iff p*b > (1-p)+c
    # 0.6*2=1.2 > 0.4+0.1=0.5 -> True; 0.4*1=0.4 > 0.6+0.5=1.1 -> False;
    # 0.9*0.5=0.45 > 0.1+0.05=0.15 -> True; 0.5*3=1.5 > 0.5+0.1=0.6 -> True; NaN -> False
    np.testing.assert_array_equal(
        act_rule_ev(p, b, c, 1.0), np.array([True, False, True, True, False])
    )


def test_act_rule_ev_multiplier_scales_both_sides_of_breakeven():
    # p=0.5, b=2, c=0.4: 1.0*mult > 0.5+0.4=0.9 -> mult > 0.9 acts; mult 0.8 no, 1.0/1.2 yes
    p = np.array([0.5])
    b = np.array([2.0])
    c = np.array([0.4])
    assert not act_rule_ev(p, b, c, 0.8)[0]
    assert act_rule_ev(p, b, c, 1.0)[0]
    assert act_rule_ev(p, b, c, 1.2)[0]
    # lowering mult below the EV breakeven flips the act off (p=0.5,b=1,c=0:
    # 0.5*mult > 0.5 -> mult > 1 acts)
    assert not act_rule_ev(np.array([0.5]), np.array([1.0]), np.array([0.0]), 0.8)[0]
    assert act_rule_ev(np.array([0.5]), np.array([1.0]), np.array([0.0]), 1.2)[0]


def test_act_rule_ev_per_event_cost_matters():
    # same p/b, different cost: low-cost event acts, high-cost event does not
    p = np.array([0.6, 0.6])
    b = np.array([1.5, 1.5])
    c = np.array([0.01, 0.5])  # 0.9 > 0.41 act; 0.9 > 0.9 false (strict >)
    np.testing.assert_array_equal(act_rule_ev(p, b, c, 1.0), np.array([True, False]))


# ---- ev_payoff_R / event_payoff_R --------------------------------------------


def test_ev_payoff_R_direction_and_cap():
    direction = np.array([1, -1, 1, -1])
    buy = np.array([3.0, 5.0, 1.0, 0.5])
    sell = np.array([1.0, 2.0, 9.0, 4.0])
    out = ev_payoff_R(direction, buy, sell, tp_r=2.0)
    # long -> buy side capped at 2; short -> sell side capped at 2
    np.testing.assert_allclose(out, [2.0, 2.0, 1.0, 2.0])


def test_ev_payoff_R_nan_propagates():
    out = ev_payoff_R(np.array([1]), np.array([np.nan]), np.array([1.0]), 2.0)
    assert np.isnan(out[0])
    assert not act_rule_ev(np.array([0.9]), out, np.array([0.0]), 1.0)[0]  # NaN never acts


def test_event_payoff_R_no_lookahead_uses_only_entry_time_columns():
    n = 6
    idx = pd.date_range("2021-01-04", periods=n, freq="1D", tz="UTC")
    X = pd.DataFrame(
        {
            "dist_dol_buy_R": [3.0, 1.0, 2.5, np.nan, 2.0, 1.5],
            "dist_dol_sell_R": [1.0, 4.0, 2.0, 2.0, np.nan, 0.5],
            "ret_1": np.zeros(n),
        },
        index=idx,
    )
    meta = pd.DataFrame(
        {
            "direction": [1, -1, 1, 1, -1, -1],
            "ret_R": [9.9, -9.9, 9.9, -9.9, 9.9, -9.9],  # label side — must be ignored
        },
        index=idx,
    )
    b = event_payoff_R(X, meta, tp_r=2.0)
    np.testing.assert_allclose(b, [2.0, 2.0, 2.0, np.nan, np.nan, 0.5])
    # mutating ret_R (the label side) must not change b_e — no lookahead
    meta2 = meta.copy()
    meta2["ret_R"] = -meta2["ret_R"]
    np.testing.assert_allclose(event_payoff_R(X, meta2, 2.0), b)


def test_event_payoff_R_missing_columns_raises():
    X = pd.DataFrame({"ret_1": [0.0, 0.1]})
    meta = pd.DataFrame({"direction": [1, -1]})
    with pytest.raises(ValueError, match="dist_dol_buy_R"):
        event_payoff_R(X, meta, 2.0)


# ---- tune_act_rule: default byte-identical, EV mode --------------------------


def _synthetic_tail(n=400, seed=0):
    rng = np.random.default_rng(seed)
    p = rng.uniform(0.3, 0.9, n)
    y = (rng.random(n) < p).astype(int)
    ret = np.where(y == 1, 2.0, -1.0)
    groups = np.array(["SB_AM"] * (n // 2) + ["SB_PM"] * (n - n // 2))
    b = rng.uniform(0.5, 3.0, n)
    cost = np.full(n, 0.1)
    return p, y, ret, groups, b, cost


def _grid_rows(r):
    return [{k: v for k, v in row.items() if k != "conformal"} for row in r["grid"]]


def test_tune_act_rule_default_is_byte_identical_to_threshold():
    p, y, ret, groups, b, cost = _synthetic_tail()
    kw = dict(
        cost=0.1,
        alpha_grid=(0.05, 0.1, 0.15, 0.2),
        p_thresh_grid=(0.5, 0.6, 0.7, 0.8),
        flat_mass=0.0,
        min_act_rate=0.1,
        coverage_band=(0.85, 0.95),
        groups=groups,
    )
    r_default = tune_act_rule(p, y, ret, **kw)  # act_rule_mode not passed
    r_explicit = tune_act_rule(p, y, ret, act_rule_mode="threshold", **kw)
    assert r_default["act_rule"] == "threshold" and r_default["ev_mult"] is None
    assert _grid_rows(r_default) == _grid_rows(r_explicit)
    assert (r_default["alpha"], r_default["p_thresh"]) == (r_explicit["alpha"], r_explicit["p_thresh"])
    # pre-W44 grid rows carry p_thresh and NO mult key (byte-identical record)
    assert all("mult" not in row and row["p_thresh"] is not None for row in _grid_rows(r_default))


def test_tune_act_rule_ev_mode_tunes_mult_over_grid():
    p, y, ret, groups, b, cost = _synthetic_tail()
    r = tune_act_rule(
        p,
        y,
        ret,
        cost=0.1,
        alpha_grid=(0.05, 0.1, 0.15, 0.2),
        p_thresh_grid=(0.5, 0.6, 0.7, 0.8),
        flat_mass=0.0,
        min_act_rate=0.1,
        coverage_band=(0.85, 0.95),
        groups=groups,
        act_rule_mode="ev",
        b_e=b,
        cost_arr=cost,
    )
    assert r["act_rule"] == "ev"
    assert r["ev_mult"] in EV_MULT_GRID
    assert all("mult" in row for row in _grid_rows(r))
    # EV grid rows replace p_thresh with the multiplier
    assert all(row["p_thresh"] is None for row in _grid_rows(r))


def test_tune_act_rule_ev_pinned_mult_and_validation():
    p, y, ret, groups, b, cost = _synthetic_tail()
    r = tune_act_rule(
        p[:50],
        y[:50],
        ret[:50],
        cost=0.1,
        alpha_grid=(0.1,),
        p_thresh_grid=(0.5,),
        flat_mass=0.0,
        min_act_rate=0.0,
        coverage_band=(0.0, 1.0),
        act_rule_mode="ev",
        b_e=b[:50],
        cost_arr=cost[:50],
        ev_mult_fixed=0.8,
    )
    assert r["ev_mult"] == 0.8 and len(r["grid"]) == 1
    with pytest.raises(ValueError, match="b_e"):
        tune_act_rule(
            p[:50], y[:50], ret[:50], cost=0.1, alpha_grid=(0.1,), p_thresh_grid=(0.5,),
            flat_mass=0.0, min_act_rate=0.0, coverage_band=(0.0, 1.0), act_rule_mode="ev",
        )
    with pytest.raises(ValueError, match="mondrian_pthresh"):
        tune_act_rule(
            p, y, ret, cost=0.1, alpha_grid=(0.1,), p_thresh_grid=(0.5,), flat_mass=0.0,
            min_act_rate=0.0, coverage_band=(0.0, 1.0), groups=groups, act_rule_mode="ev",
            b_e=b, cost_arr=cost, mondrian_pthresh=True,
        )
    with pytest.raises(ValueError, match="act_rule_mode"):
        tune_act_rule(
            p[:10], y[:10], ret[:10], cost=0.1, alpha_grid=(0.1,), p_thresh_grid=(0.5,),
            flat_mass=0.0, min_act_rate=0.0, coverage_band=(0.0, 1.0), act_rule_mode="bogus",
        )


def test_threshold_act_rule_unchanged_known_answer():
    # pre-W44 rule: singleton {win} AND p_cal >= p_thresh
    sets = np.array([[0, 0, 1], [1, 0, 1], [0, 1, 1]], dtype="int8")
    p = np.array([0.7, 0.7, 0.4])
    np.testing.assert_array_equal(act_rule(sets, p, 0.5), np.array([True, False, False]))


# ---- event_cost_R --------------------------------------------------------------


def test_event_cost_R_pooled_per_symbol_killzone():
    n = 4
    idx = pd.date_range("2021-01-04", periods=n, freq="1D", tz="UTC")
    meta = pd.DataFrame(
        {
            "killzone": ["SB_AM", "SB_PM", "SB_AM", "SB_PM"],
            "symbol": ["ES", "ES", "GC", "GC"],
            "direction": [1, -1, 1, -1],
        },
        index=idx,
    )
    cost_model = {
        "ES": {"SB_AM": {"cost_R": 0.12}, "SB_PM": {"cost_R": 0.30}},
        "GC": {"SB_AM": {"cost_R": 0.9}, "SB_PM": {"cost_R": 1.2}},
    }
    arr, src = event_cost_R(meta, cost_model, default_cost=0.0001)
    assert src == "pooled_by_symbol"
    np.testing.assert_allclose(arr, [0.12, 0.30, 0.9, 1.2])
    # unknown (symbol, kz) falls back to the scalar default
    meta2 = meta.copy()
    meta2.loc[meta2.index[0], "killzone"] = "SB_London"
    arr2, _ = event_cost_R(meta2, cost_model, default_cost=0.0001)
    assert arr2[0] == pytest.approx(0.0001)
    # no model -> scalar broadcast
    arr3, src3 = event_cost_R(meta, None, default_cost=0.05)
    assert src3 == "scalar_cost" and np.allclose(arr3, 0.05)


# ---- Modal CLI passthrough (source-level; W43 --alpha-kz verification) --------


def test_modal_cli_act_rule_and_alpha_kz_passthrough():
    src = (REPO_ROOT / "modal_app" / "app.py").read_text()
    # entrypoint params (modal CLI lowercases them — all must be lowercase already)
    main_block = src[src.index("def main("):]
    head = main_block[: main_block.index("):\n")]
    main_params = set(re.findall(r"^    (\w+):", head, flags=re.M))
    for flag in ("alpha_kz", "act_rule", "ev_mult", "ev_tp_r"):
        assert flag in main_params, f"entrypoint missing --{flag.replace('_', '-')}"
        assert flag == flag.lower()
    # entrypoint forwards them into train.remote(...)
    i = src.index("train.with_options(**opts).remote(")
    blk = src[i : i + 4000]
    for s in ("alpha_kz=alpha_kz", "act_rule=act_rule", "ev_mult=ev_mult", "ev_tp_r=ev_tp_r"):
        assert s in blk, f"entrypoint does not forward {s}"
    # train() validates + forwards into train_advisor(...)
    j = src.index("result = train_advisor(")
    blk2 = src[j : j + 4000]
    for s in ("alpha_kz=alpha_kz", "act_rule_mode=act_rule", "ev_mult=ev_mult_f", "ev_tp_r=ev_tp_r_f"):
        assert s in blk2, f"train() does not forward {s}"
    assert 'act_rule not in ("threshold", "ev")' in src  # loud validation
    # every kwarg forwarded to train_advisor must exist in its signature (regression:
    # a wrong kwarg name TypeErrors only inside the Modal container)
    train_src = (REPO_ROOT / "src" / "sbdrl" / "train.py").read_text()
    sig_block = train_src[train_src.index("def train_advisor("):]
    sig_head = sig_block[: sig_block.index(") -> dict:")]
    sig_params = set(re.findall(r"(\w+):", sig_head)) | set(re.findall(r"\*\*(\w+)", sig_head))
    forwarded = set(re.findall(r"(\w+)=", blk2[: blk2.index(")") ]))
    unknown = {k for k in forwarded if k not in sig_params and k != "kwargs"}
    assert not unknown, f"train_advisor() got unexpected kwargs: {unknown}"


# ---- e2e smoke: train_advisor with act_rule_mode="ev" --------------------------


def _write_synth_pair(proc: Path, n: int = 400, seed: int = 0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2021-01-04", periods=n, freq="1D", tz="UTC")
    feats = pd.DataFrame(
        {
            "ret_1": rng.normal(0, 0.001, n),
            "vol_20": rng.uniform(0.0005, 0.002, n),
            "dist_dol_buy_R": rng.uniform(0.5, 3.0, n),
            "dist_dol_sell_R": rng.uniform(0.5, 3.0, n),
            "SB_AM": rng.integers(0, 2, n),
            "SB_PM": rng.integers(0, 2, n),
            "SB_London": rng.integers(0, 2, n),
            "Close": 4000 + rng.normal(0, 50, n).cumsum(),
        },
        index=idx,
    )
    p_true = 1.0 / (1.0 + np.exp(-(feats["dist_dol_buy_R"] - 1.5) * 2))
    y = (rng.random(n) < p_true).astype(int)
    labels = pd.DataFrame(
        {
            "direction": rng.choice([-1, 1], n),
            "label": np.where(y == 1, 1, -1),
            "ret_R": np.where(y == 1, 2.0, -1.0),
            "mfe_R": rng.uniform(0, 3, n),
            "mae_R": rng.uniform(-3, 0, n),
            "bars_held": rng.integers(1, 60, n),
            "killzone": np.where(
                feats["SB_AM"].to_numpy() == 1,
                "SB_AM",
                np.where(feats["SB_PM"] == 1, "SB_PM", "SB_London"),
            ),
        },
        index=idx,
    )
    proc.mkdir(parents=True, exist_ok=True)
    feats.to_parquet(proc / "features.parquet")
    labels.to_parquet(proc / "labels.parquet")


def test_train_advisor_ev_mode_records_and_flags(tmp_path):
    proc = tmp_path / "processed"
    _write_synth_pair(proc)
    paths = replace(
        Paths(),
        runs=tmp_path / "runs",
        models=tmp_path / "models",
        processed=proc,
        raw=tmp_path / "raw",
    )
    cfg = Config()
    res = train_advisor(
        features_path=proc / "features.parquet",
        labels_path=proc / "labels.parquet",
        cfg=cfg,
        paths=paths,
        exp="w44-ev-smoke",
        train_size_days=200,
        test_size_days=60,
        step_days=60,
        embargo_bars=60,
        act_rule_mode="ev",
        ev_mult=1.0,  # pinned multiplier
    )
    run_dir = paths.runs / res["run_id"]
    cfg_json = json.loads((run_dir / "config.json").read_text())
    metrics = json.loads((run_dir / "metrics.json").read_text())
    assert cfg_json["act_rule_mode"] == "ev"
    assert cfg_json["ev_mult"] == 1.0
    assert cfg_json["act_rule"].startswith("conformal singleton")  # description key unchanged
    assert metrics["acted_rule"]["act_rule_mode"] == "ev"
    assert metrics["acted_rule"]["ev_mult"] == 1.0
    assert "EV" in metrics["act_rule"]
    assert metrics["tuning"]["act_rule"] == "ev" and metrics["tuning"]["ev_mult"] == 1.0
    oos = pd.read_parquet(run_dir / "artifacts" / "oos_predictions.parquet")
    assert "act" in oos.columns
    # EV act flags on the OOS rows are exactly the recorded rule recomputed from the
    # entry-time payoff (b_e from dist_dol_* + direction, capped at tp_r) and the scalar
    # cost fallback (no cost-model summary in tmp runs) — no ret_R involved
    feats = pd.read_parquet(proc / "features.parquet")
    labels = pd.read_parquet(proc / "labels.parquet")
    ev_idx = labels.index.intersection(feats.index)
    b_all = event_payoff_R(feats.loc[ev_idx], labels.loc[ev_idx], cfg.barrier.tp_r)
    pos = feats.loc[ev_idx].index.get_indexer(oos.index)
    b = b_all[pos]
    p_cal = oos["proba_cal"].to_numpy(dtype=float)
    cost_arr = np.full(len(oos), 0.0001)  # scalar fallback (no cost model in tmp runs)
    expect = act_rule_ev(p_cal, b, cost_arr, 1.0)
    np.testing.assert_array_equal(oos["act"].to_numpy(), expect)


def test_train_advisor_default_has_no_ev_keys(tmp_path):
    proc = tmp_path / "processed"
    _write_synth_pair(proc)
    paths = replace(
        Paths(),
        runs=tmp_path / "runs",
        models=tmp_path / "models",
        processed=proc,
        raw=tmp_path / "raw",
    )
    cfg = Config()
    res = train_advisor(
        features_path=proc / "features.parquet",
        labels_path=proc / "labels.parquet",
        cfg=cfg,
        paths=paths,
        exp="w44-default-smoke",
        train_size_days=200,
        test_size_days=60,
        step_days=60,
        embargo_bars=60,
    )
    run_dir = paths.runs / res["run_id"]
    cfg_json = json.loads((run_dir / "config.json").read_text())
    metrics = json.loads((run_dir / "metrics.json").read_text())
    # default path: threshold mode, no active ev knobs recorded
    assert cfg_json["act_rule_mode"] == "threshold"
    assert cfg_json["ev_mult"] is None
    assert metrics["acted_rule"]["act_rule_mode"] == "threshold"
    assert metrics["tuning"]["act_rule"] == "threshold"
    assert metrics["tuning"]["ev_mult"] is None
    assert "EV" not in metrics["act_rule"]
    assert ACT_RULE_MODES == ("threshold", "ev")
