"""Tests for the ROUND5 honest overfitting/statistics harness:
CPCV->PBO, corrected DSR (vs the naive artifact), cost sweep, block-bootstrap CIs,
and the fixed classification metrics (MCC F4, ECE edge bin, Brier vs base rate,
conformal coverage). Synthetic series with known behavior only.
"""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import kurtosis as sp_kurtosis
from scipy.stats import skew as sp_skew
from sklearn.metrics import average_precision_score

from sbdrl.eval.costs import (
    DEFAULT_COST_GRID_R,
    apply_cost_R,
    breakeven_cost_R,
    cost_sweep,
)
from sbdrl.eval.metrics import (
    block_bootstrap_ci,
    block_bootstrap_indices,
    brier_vs_base_rate,
    classification_metrics,
    conformal_coverage,
    deflated_sharpe,
    expected_calibration_error,
    mean_fold_coverage,
)
from sbdrl.eval.overfit import (
    cpcv_partitions,
    deflated_sharpe_corrected,
    dsr_per_group,
    pbo_from_returns,
    sharpe_per_obs,
)

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# CPCV -> PBO
# ---------------------------------------------------------------------------


def test_pbo_pure_noise_is_high():
    rng = np.random.default_rng(7)
    blocks = [rng.normal(0.0, 1.0, 40) for _ in range(16)]
    res = pbo_from_returns(blocks, n_configs=400, seed=1)
    assert res.n_configs == 400  # C(16,4)=1820 > 400, so not capped
    assert res.n_strategies == 1
    # pure noise: OOS Sharpe is negative in ~half the partitions
    assert res.pbo >= 0.35
    assert float(res) == res.pbo  # backward-compatible float behavior


def test_pbo_n_configs_capped_at_combinations():
    rng = np.random.default_rng(8)
    blocks = [rng.normal(0.0, 1.0, 30) for _ in range(12)]  # C(12,3) = 220
    res = pbo_from_returns(blocks, n_configs=10_000, seed=1)
    assert res.n_configs == 220


def test_pbo_persistent_signal_is_zero():
    rng = np.random.default_rng(11)
    blocks = [rng.normal(0.10, 1.0, 40) for _ in range(12)]
    res = pbo_from_returns(blocks, n_configs=200, seed=2)
    assert res.pbo == 0.0
    assert res.oos_sharpe_median > 0


def test_pbo_reference_parameter_and_determinism():
    rng = np.random.default_rng(3)
    blocks = [rng.normal(0.10, 1.0, 30) for _ in range(10)]
    res_hi = pbo_from_returns(blocks, n_configs=100, seed=5, reference=100.0)
    assert res_hi.pbo == 1.0  # every OOS Sharpe is below the huge reference
    a = pbo_from_returns(blocks, n_configs=150, seed=9)
    b = pbo_from_returns(blocks, n_configs=150, seed=9)
    assert a.pbo == b.pbo
    assert np.array_equal(a.oos_sharpe_best, b.oos_sharpe_best)


def test_pbo_mapping_input_matches_list_input():
    rng = np.random.default_rng(13)
    blocks = [rng.normal(0.02, 1.0, 30) for _ in range(10)]
    r_list = pbo_from_returns(blocks, n_configs=100, seed=4)
    r_map = pbo_from_returns({"advisor": blocks}, n_configs=100, seed=4)
    assert r_list.pbo == r_map.pbo
    assert r_map.n_strategies == 1


def test_pbo_needs_two_blocks():
    with pytest.raises(ValueError):
        pbo_from_returns([np.array([0.01, -0.02])])


def test_cpcv_partitions_respect_embargo_and_disjointness():
    parts = cpcv_partitions(10, n_test_blocks=3, n_configs=50, embargo_blocks=1, seed=3)
    assert len(parts) == 50
    seen = set()
    for is_idx, oos_idx in parts:
        assert len(oos_idx) == 3
        assert len(np.intersect1d(is_idx, oos_idx)) == 0
        for b in oos_idx:
            for j in is_idx:
                assert abs(int(j) - int(b)) > 1  # embargo: no IS block adjacent to OOS
        key = tuple(oos_idx.tolist())
        assert key not in seen  # deduplicated
        seen.add(key)


# ---------------------------------------------------------------------------
# Corrected DSR
# ---------------------------------------------------------------------------


def test_dsr_zero_mean_n1_is_half():
    r = np.array([1.0, -1.0] * 250)  # mean 0, var > 0
    d = deflated_sharpe_corrected(r, n_trials=1)
    assert d["sr"] == pytest.approx(0.0)
    assert d["dsr"] == pytest.approx(0.5)  # Phi((0-0)/sd) = 0.5


def test_dsr_strong_signal_n1_near_one():
    rng = np.random.default_rng(21)
    r = 0.02 + rng.normal(0.0, 0.01, 2000)  # sr ~ 2
    d = deflated_sharpe_corrected(r, n_trials=1)
    assert d["sr"] == pytest.approx(2.0, abs=0.2)
    assert d["dsr"] > 0.999


def test_dsr_decreases_with_n_trials():
    r = np.array([1.0, -1.0] * 250)  # exactly zero mean -> sr = 0
    d1 = deflated_sharpe_corrected(r, n_trials=1)
    dN = deflated_sharpe_corrected(r, n_trials=10_000)
    assert d1["dsr"] == pytest.approx(0.5)  # Phi(0) = 0.5 at N=1
    assert dN["dsr"] < d1["dsr"]  # selection over many trials deflates the null
    assert dN["sr_star"] > 0


def test_dsr_corrected_vs_naive_artifact_no_double_count():
    """Same data: corrected DSR on pooled series (n enters once) vs naive artifact.

    The naive formula feeds mean/std*sqrt(n) as `sharpe` and divides by n again
    -> DSR ~ 1.0 on pure noise (the week-3 artifact, F6). The corrected formula
    uses per-observation mean/std and the 1/n variance term only once.
    """
    rng = np.random.default_rng(29)
    r = rng.normal(0.0, 1.0, 500)
    n = len(r)
    sr_per_trade = sharpe_per_obs(r) * math.sqrt(n)  # what train.py passed as `sharpe`
    naive = deflated_sharpe(sr_per_trade, n_trials=131, skew=0.0, kurt=3.0, n_obs=n, artifact=True)
    corrected = deflated_sharpe_corrected(r, n_trials=131)
    assert naive > 0.99  # artifact: always ~1
    assert corrected["dsr"] < 0.75  # honest: pure noise is not significant
    # passing the per-observation sr explicitly must match the raw-returns path
    pre = deflated_sharpe_corrected(
        sr=sharpe_per_obs(r), n_obs=n, skew=sp_skew(r), kurt=sp_kurtosis(r) + 3.0, n_trials=131
    )
    assert pre["dsr"] == pytest.approx(corrected["dsr"])


def test_deflated_sharpe_warns_unless_artifact_flag():
    with pytest.warns(UserWarning):
        deflated_sharpe(0.71, n_trials=131, skew=0.0, kurt=3.0, n_obs=918)
    # acknowledged artifact call does not warn
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        deflated_sharpe(0.71, n_trials=131, skew=0.0, kurt=3.0, n_obs=918, artifact=True)


def test_dsr_per_group():
    rng = np.random.default_rng(31)
    out = dsr_per_group(
        {"SB_AM": 0.02 + rng.normal(0, 0.01, 1000), "SB_PM": np.array([1.0, -1.0] * 500)},
        n_trials=1,
    )
    assert set(out) == {"SB_AM", "SB_PM"}
    assert out["SB_AM"]["dsr"] > 0.99
    assert out["SB_PM"]["dsr"] == pytest.approx(0.5)  # zero-mean noise, N=1


# ---------------------------------------------------------------------------
# Cost model
# ---------------------------------------------------------------------------


def test_apply_cost_R_event_level_dpos():
    idx = pd.date_range("2024-01-02", periods=3, freq="h", tz="UTC")
    ret_R = pd.Series([2.0, -1.0, 2.0], index=idx)
    pos = pd.Series([1, -1, 0], index=idx)
    strat = apply_cost_R(ret_R, pos, 0.1, dpos=pos.abs())  # one charge per round trip
    assert np.allclose(strat.to_numpy(), [1.9, -1.1, 0.0])


def test_apply_cost_R_grid_delta_pos_like_backtest():
    idx = pd.date_range("2024-01-02", periods=3, freq="h", tz="UTC")
    ret_R = pd.Series([2.0, -1.0, 0.0], index=idx)
    pos = pd.Series([1, -1, 0], index=idx)
    strat = apply_cost_R(ret_R, pos, 0.1)  # |Δpos| = [1, 2, 1] (backtest.py:23)
    assert np.allclose(strat.to_numpy(), [1.9, -1.2, -0.1])


def test_breakeven_cost_R():
    idx = pd.date_range("2024-01-02", periods=2, freq="h", tz="UTC")
    ret_R = pd.Series([2.0, -1.0], index=idx)
    pos = pd.Series([1, -1], index=idx)
    # event-level: gross 1R over 2 units of |Δpos| -> breakeven 0.5R
    assert breakeven_cost_R(ret_R, pos, dpos=pos.abs()) == pytest.approx(0.5)
    # grid-level |Δpos| = [1, 2] -> breakeven 1/3 R
    assert breakeven_cost_R(ret_R, pos) == pytest.approx(1.0 / 3.0)


def test_cost_sweep_grid_and_breakeven():
    idx = pd.date_range("2024-01-02", periods=4, freq="h", tz="UTC")
    ret_R = pd.Series([2.0, -1.0, 2.0, -1.0], index=idx)
    pos = pd.Series([1, 1, -1, -1], index=idx)
    rows = cost_sweep(ret_R, pos, dpos=pos.abs())
    assert [r["cost_R"] for r in rows] == list(DEFAULT_COST_GRID_R)
    assert all(r["breakeven_cost_R"] == pytest.approx(0.5) for r in rows)  # gross 2R / 4 units
    at0 = rows[0]
    assert at0["expectancy_R"] == pytest.approx(0.5)  # gross per trade
    assert at0["cum_R"] == pytest.approx(2.0)
    # at breakeven cost the net expectancy is exactly 0
    rows_be = cost_sweep(ret_R, pos, grid=(0.5,), dpos=pos.abs())
    assert rows_be[0]["expectancy_R"] == pytest.approx(0.0)
    assert rows_be[0]["cum_R"] == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# Classification metrics known values (F4 MCC fix, ECE edge bin, Brier vs base)
# ---------------------------------------------------------------------------


def test_mcc_fixed_label_known_value():
    y = np.array([1, 0, 1, 0])
    p = np.array([0.9, 0.1, 0.8, 0.2])  # perfect ranking & threshold -> MCC = 1
    m = classification_metrics(y, p)
    assert m["mcc"] == pytest.approx(1.0)
    # 2-D proba path (positive class = last column) gives the same MCC
    proba2 = np.stack([1 - p, p], axis=1)
    assert classification_metrics(y, proba2)["mcc"] == pytest.approx(1.0)
    # anti-correlated -> MCC = -1
    assert classification_metrics(y, 1 - p)["mcc"] == pytest.approx(-1.0)


def test_ece_includes_right_edge_and_known_value():
    # p=1.0 must land in the last bin [0.9, 1.0]: y mean 0.5 vs p 1.0 -> ECE = 0.5
    assert expected_calibration_error(np.array([1, 0]), np.array([1.0, 1.0])) == pytest.approx(0.5)
    # perfectly calibrated -> 0
    y = np.array([0, 1, 1, 0])
    p = np.array([0.0, 1.0, 1.0, 0.0])
    assert expected_calibration_error(y, p) == pytest.approx(0.0)


def test_brier_vs_base_rate_known_value():
    y = np.array([1, 1, 0, 0])
    p = np.full(4, 0.5)
    r = brier_vs_base_rate(y, p)
    assert r["brier"] == pytest.approx(0.25)
    assert r["base_rate"] == pytest.approx(0.5)
    assert r["brier_base_rate"] == pytest.approx(0.25)
    assert r["brier_skill"] == pytest.approx(0.0)  # constant predictor = no skill


def test_conformal_coverage_known_value():
    y = np.array([-1, 1, 1, -1])
    sets = np.array(
        [[1, 0, 0], [0, 0, 1], [1, 0, 0], [1, 0, 0]]  # third sample misses the true class
    )
    assert conformal_coverage(y, sets) == pytest.approx(0.75)
    assert mean_fold_coverage(
        [{"coverage": 0.9}, {"coverage": 0.8}, {"act_rate": 0.0}]
    ) == pytest.approx(0.85)


# ---------------------------------------------------------------------------
# Block bootstrap CI (by day, fixed seed)
# ---------------------------------------------------------------------------


def test_block_bootstrap_groups_by_day():
    days = pd.date_range("2024-01-01", periods=4, freq="D", tz="UTC")
    idx = np.repeat(days, 5)  # 5 events per day, 20 rows
    day_of_row = np.repeat(np.arange(4), 5)
    boots = block_bootstrap_indices(pd.DatetimeIndex(idx), n_boot=10, seed=0)
    assert len(boots) == 10
    for b in boots:
        assert len(b) == 20
        counts = pd.Series(day_of_row[b]).value_counts()
        # each resampled day contributes all of its 5 rows together
        assert (counts.values % 5 == 0).all()


def test_bootstrap_ci_contains_true_pr_auc_on_stationary_data():
    """Stationary synthetic data with a known scoring rule: the by-day block
    bootstrap CI for pooled PR-AUC must contain the population PR-AUC."""
    rng = np.random.default_rng(101)
    n_days, per_day = 250, 16
    days = pd.date_range("2022-01-03", periods=n_days, freq="D", tz="UTC")
    dates, y, s = [], [], []
    for d in days:
        yy = rng.random(per_day) < 0.3
        # stationary scoring rule with OVERLAPPING score distributions:
        # positives score in [0.45, 1.0], negatives in [0.0, 0.55]
        ss = np.where(yy, rng.uniform(0.45, 1.0, per_day), rng.uniform(0.0, 0.55, per_day))
        dates += [d] * per_day
        y.append(yy.astype(int))
        s.append(ss)
    y = np.concatenate(y)
    s = np.concatenate(s)
    dates = pd.DatetimeIndex(dates)
    # population PR-AUC of the rule via a large independent MC sample
    rng_big = np.random.default_rng(999)
    yb = (rng_big.random(400_000) < 0.3).astype(int)
    sb = np.where(yb == 1, rng_big.uniform(0.45, 1.0, 400_000), rng_big.uniform(0.0, 0.55, 400_000))
    true_ap = average_precision_score(yb, sb)
    lo, hi = block_bootstrap_ci(dates, y, s, n_boot=1000, seed=42)
    point = average_precision_score(y, s)
    assert 0 < lo < point < hi < 1
    assert lo <= true_ap <= hi  # CI contains the true value


def test_bootstrap_ci_deterministic_seed():
    rng = np.random.default_rng(5)
    days = pd.date_range("2023-01-01", periods=30, freq="D", tz="UTC")
    idx = np.repeat(days, 10)
    y = rng.integers(0, 2, 300)
    s = rng.random(300)
    a = block_bootstrap_ci(pd.DatetimeIndex(idx), y, s, n_boot=200, seed=7)
    b = block_bootstrap_ci(pd.DatetimeIndex(idx), y, s, n_boot=200, seed=7)
    assert a == b


def test_gate_module_importable():
    import sys

    spec = importlib.util.spec_from_file_location("eval_gate", ROOT / "scripts" / "eval_gate.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    sys.modules["eval_gate"] = mod
    spec.loader.exec_module(mod)
    assert hasattr(mod, "evaluate") and hasattr(mod, "main")
