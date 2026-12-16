"""Eval tests: walk-forward windows, purged folds, backtest no-lookahead, metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd

from sbdrl.eval.backtest import run_backtest
from sbdrl.eval.metrics import classification_metrics, trading_metrics
from sbdrl.eval.walkforward import anchored_walk_forward, purged_embargoed_folds


def test_anchored_walk_forward_count():
    idx = pd.date_range("2021-01-01", periods=365 * 24 * 60, freq="1min", tz="UTC")  # 1 year
    ws = anchored_walk_forward(
        idx,
        train_size=pd.Timedelta(days=200),
        test_size=pd.Timedelta(days=30),
        step=pd.Timedelta(days=30),
    )
    assert len(ws) >= 1
    for w in ws:
        assert w.train_start < w.train_end <= w.test_start < w.test_end


def test_walk_forward_embargo_gap():
    # ROUND5 P0-1: the WFO must leave an embargo between train_end and test_start that
    # covers the label vertical horizon (60 bars), else train events near the boundary have
    # outcomes computed from test bars. Default embargo is 0 only for explicit opt-out.
    idx = pd.date_range("2021-01-01", periods=365 * 24 * 60, freq="1min", tz="UTC")
    embargo = pd.Timedelta(minutes=60)  # = BarrierConfig.vertical_bars one-minute bars
    ws = anchored_walk_forward(
        idx,
        train_size=pd.Timedelta(days=200),
        test_size=pd.Timedelta(days=30),
        step=pd.Timedelta(days=30),
        embargo=embargo,
    )
    assert len(ws) >= 1
    for w in ws:
        # the embargo gap is real: test starts strictly after train_end + embargo
        assert w.train_end + embargo <= w.test_start
        assert w.test_start < w.test_end
    # zero embargo keeps the old contiguous behaviour
    ws0 = anchored_walk_forward(
        idx,
        train_size=pd.Timedelta(days=200),
        test_size=pd.Timedelta(days=30),
        step=pd.Timedelta(days=30),
        embargo=pd.Timedelta(0),
    )
    for w in ws0:
        assert w.train_end <= w.test_start
    with np.testing.assert_raises(ValueError):
        anchored_walk_forward(
            idx,
            train_size=pd.Timedelta(days=200),
            test_size=pd.Timedelta(days=30),
            step=pd.Timedelta(days=30),
            embargo=pd.Timedelta(days=-1),
        )


def test_purged_folds_disjoint_with_embargo():
    folds = purged_embargoed_folds(100, k=5, embargo=5)
    assert len(folds) == 5
    all_test = np.concatenate([t for _, t in folds])
    assert sorted(all_test.tolist()) == list(range(100))  # tests partition the data
    for train, test in folds:
        assert len(np.intersect1d(train, test)) == 0  # no overlap


def test_backtest_executes_next_bar_no_lookahead():
    n = 10
    idx = pd.date_range("2023-01-02 23:00", periods=n, freq="1min", tz="UTC")
    df = pd.DataFrame({"ret_1": np.arange(n) * 0.001}, index=idx)
    signal = pd.Series(1, index=idx)  # long everywhere
    strat = run_backtest(df, signal, cost=0.0, scale=1.0)
    # position at bar t uses signal shifted by 1 -> bar0 has pos 0; bar1 carries signal[0] applied to ret_1[1]
    assert strat.iloc[0] == 0.0
    assert np.isclose(strat.iloc[1], df["ret_1"].iloc[1])


def test_trading_metrics_basic():
    r = pd.Series([0.001, -0.0005, 0.002, -0.001, 0.0005])
    m = trading_metrics(r, periods_per_year=252)
    assert m["n_trades"] == 5
    assert 0 <= m["hit_rate"] <= 1
    assert "sharpe" in m and "max_drawdown" in m


def test_classification_metrics():
    y = np.array([1, 0, 1, 0, 1])
    proba = np.array(
        [[0.2, 0.3, 0.5], [0.6, 0.3, 0.1], [0.1, 0.2, 0.7], [0.5, 0.4, 0.1], [0.3, 0.3, 0.4]]
    )
    m = classification_metrics(y, proba)
    assert 0 <= m["pr_auc"] <= 1
    assert 0 <= m["brier"] <= 1
