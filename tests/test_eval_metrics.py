"""Tests for the W40 extended trading metrics (spec:
docs/research/trading-metrics-spec-2026-12-19.md).

- ``sbdrl.eval.metrics.trading_metrics_ext`` on a synthetic R series with
  hand-computed values: profit factor, payoff, Kelly, Sortino (downside-only
  denominator), Calmar, max drawdown (R and % equity), ulcer index, CPC, streaks,
  trades/year annualization, time-in-market.
- ``trading_metrics_R`` is backward compatible (unchanged keys/signature).
- Gate profile v3 = v2 + the additive trading_ext checks (emitted from
  metrics["trading_metrics_ext"]); v1/v2 behaviour unchanged.
- The gate's ``--oos`` recompute path emits ``trading_metrics_ext``.
"""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sbdrl.eval.metrics import trading_metrics_ext, trading_metrics_R

ROOT = Path(__file__).resolve().parents[1]

spec = importlib.util.spec_from_file_location("eval_gate", ROOT / "scripts" / "eval_gate.py")
assert spec is not None and spec.loader is not None
eval_gate = importlib.util.module_from_spec(spec)
sys.modules["eval_gate"] = eval_gate  # needed for @dataclass in exec_module
spec.loader.exec_module(eval_gate)


# ---------------------------------------------------------------------------
# Synthetic R series with hand-computed values
# ---------------------------------------------------------------------------
# 10 events over 5 days (2/day: 09:30 and 14:30), one unacted (R=0 at idx 2).
# trades (non-zero, in order): 1, 2, 0.5, -0.5, -0.25, 0.5, -0.8, 1.5, -0.5
#   wins  = [1, 2, 0.5, 0.5, 1.5]   sum 5.5   avg 1.1      (5 wins)
#   losses= [-0.5, -0.25, -0.8, -0.5] sum -2.05 avg -0.5125 (4 losses)
VALS = [1.0, 2.0, 0.0, 0.5, -0.5, -0.25, 0.5, -0.8, 1.5, -0.5]


def _series() -> pd.Series:
    ts = []
    for d in pd.date_range("2024-01-02", periods=5, freq="1D"):
        ts.append(d + pd.Timedelta(hours=9, minutes=30))
        ts.append(d + pd.Timedelta(hours=14, minutes=30))
    return pd.Series(VALS, index=pd.DatetimeIndex(ts))


TRADES = [v for v in VALS if v != 0]
WINS = [t for t in TRADES if t > 0]
LOSSES = [t for t in TRADES if t < 0]
MEAN = sum(TRADES) / len(TRADES)  # 3.45/9
STD = float(np.std(TRADES, ddof=1))
TRADES_PER_YEAR = 9 / 5 * 252  # 453.6


def test_ext_known_values_core():
    m = trading_metrics_ext(_series())
    assert m["n"] == 10 and m["n_trades"] == 9
    assert m["win_rate"] == pytest.approx(5 / 9)
    assert m["avg_win"] == pytest.approx(1.1)
    assert m["avg_loss"] == pytest.approx(-0.5125)
    assert m["payoff_ratio"] == pytest.approx(1.1 / 0.5125)
    assert m["profit_factor"] == pytest.approx(5.5 / 2.05)  # gross win / |gross loss|
    assert m["expectancy_R"] == pytest.approx(MEAN)
    assert m["cum_R"] == pytest.approx(3.45)
    # Kelly f* = p - (1-p)/b, raw unclipped
    b = 1.1 / 0.5125
    assert m["kelly_f"] == pytest.approx(5 / 9 - (4 / 9) / b)
    assert m["half_kelly"] == pytest.approx(m["kelly_f"] / 2)


def test_ext_known_values_risk_ratios():
    m = trading_metrics_ext(_series())
    assert m["sharpe_per_trade"] == pytest.approx(MEAN / STD)  # unscaled mean/std
    assert m["sharpe_annualized"] == pytest.approx(MEAN / STD * math.sqrt(TRADES_PER_YEAR))
    # Sortino denominator is DOWNSIDE-ONLY over all trades: sqrt(mean(min(0,R)^2))
    dd = math.sqrt(sum(min(0.0, t) ** 2 for t in TRADES) / len(TRADES))
    assert m["sortino_per_trade"] == pytest.approx(MEAN / dd)
    assert m["sortino_annualized"] == pytest.approx(MEAN / dd * math.sqrt(TRADES_PER_YEAR))
    # adding a huge WIN must not change the Sortino denominator (downside-only)
    m_big_win = trading_metrics_ext(pd.Series([1.0, -0.5, 100.0]))
    dd2 = math.sqrt((0.25 + 0.0 + 0.0) / 3)
    assert m_big_win["sortino_per_trade"] == pytest.approx((1 - 0.5 + 100) / 3 / dd2)
    # Calmar = annualized R return / |maxDD_R|
    assert m["max_drawdown_R"] == pytest.approx(-1.05)
    assert m["calmar"] == pytest.approx(MEAN * TRADES_PER_YEAR / 1.05)


def test_ext_drawdown_ulcer_cpc_streaks():
    m = trading_metrics_ext(_series())
    # linear equity cumsum: max peak-to-trough in R
    cum = np.cumsum(VALS)
    assert m["max_drawdown_R"] == pytest.approx((cum - np.maximum.accumulate(cum)).min())
    assert m["max_drawdown_R"] == pytest.approx(-1.05)
    # compounded equity C = cumprod(1+R)
    c = np.cumprod(1 + np.array(VALS))
    pk = np.maximum.accumulate(c)
    dd_pct = (c - pk) / pk
    assert m["max_drawdown_pct_equity"] == pytest.approx(dd_pct.min())
    assert m["max_drawdown_pct_equity"] == pytest.approx(-0.8875)
    assert m["cpc"] == pytest.approx(c[-1])  # compounded payoff = prod(1+R)
    assert m["cpc"] == pytest.approx(1.265625)
    assert m["ulcer_index"] == pytest.approx(math.sqrt(np.mean(dd_pct**2)))
    assert m["longest_win_streak"] == 3  # W W W L L W L W L
    assert m["longest_loss_streak"] == 2


def test_ext_time_based_keys():
    m = trading_metrics_ext(_series())
    assert m["n_days"] == 5
    assert m["events_per_day"] == pytest.approx(10 / 5)
    assert m["trades_per_day"] == pytest.approx(9 / 5)
    assert m["trades_per_year"] == pytest.approx(TRADES_PER_YEAR)  # mean trades/day * 252
    # years_span from first to last event (4 days + 5h)
    span = (5 * 24 - 24 + 5) / (365.25 * 24)  # 101h
    assert m["years_span"] == pytest.approx(span)
    # time in market: acted events hold until the next event; the unacted event's
    # 5h gap (day2 09:30 -> day2 14:30) is out of market -> (101h - 5h)/101h
    assert m["time_in_market_frac"] == pytest.approx(96 / 101)
    # mar = compounded CAGR / |maxDD_pct|
    cagr = 1.265625 ** (1 / span) - 1
    assert m["mar"] == pytest.approx(cagr / 0.8875, rel=1e-9)


def test_ext_event_times_argument_and_no_times():
    s = _series()
    m_idx = trading_metrics_ext(s)  # DatetimeIndex picked up automatically
    m_arg = trading_metrics_ext(pd.Series(VALS), event_times=list(s.index))
    assert m_arg["trades_per_year"] == pytest.approx(m_idx["trades_per_year"])
    # no timestamps anywhere -> time-based keys are NaN, never silently zero
    m_none = trading_metrics_ext(pd.Series(VALS))
    for k in (
        "sharpe_annualized",
        "sortino_annualized",
        "calmar",
        "mar",
        "trades_per_year",
        "time_in_market_frac",
        "years_span",
    ):
        assert math.isnan(m_none[k]), k
    # per-trade keys still computed
    assert m_none["profit_factor"] == pytest.approx(5.5 / 2.05)
    # misaligned event_times raise
    with pytest.raises(ValueError):
        trading_metrics_ext(pd.Series(VALS), event_times=list(s.index)[:-1])


def test_ext_edge_cases():
    # all wins -> payoff/profit_factor inf, kelly = win rate = 1, sortino +inf
    m = trading_metrics_ext(pd.Series([1.0, 2.0, 0.5]))
    assert m["profit_factor"] == float("inf")
    assert m["payoff_ratio"] == float("inf")
    assert m["kelly_f"] == pytest.approx(1.0)
    assert m["sortino_per_trade"] == float("inf")
    # all losses -> profit factor 0, kelly -inf
    m = trading_metrics_ext(pd.Series([-1.0, -0.5]))
    assert m["profit_factor"] == 0.0
    assert m["kelly_f"] == float("-inf")
    assert m["payoff_ratio"] == 0.0
    # ruin (R <= -1) breaks compounding: cpc = 0, maxDD_pct = -1
    m = trading_metrics_ext(pd.Series([0.5, -1.5, 0.2]))
    assert m["cpc"] == 0.0
    assert m["max_drawdown_pct_equity"] == pytest.approx(-1.0)
    assert math.isnan(m["mar"])  # mar undefined on ruin
    # empty series
    m = trading_metrics_ext(pd.Series([], dtype=float))
    assert m["n"] == 0 and m["n_trades"] == 0 and math.isnan(m["expectancy_R"])


def test_trading_metrics_R_backward_compatible():
    """Legacy function untouched: same keys, same signature, same values."""
    s = _series()
    m = trading_metrics_R(s)
    assert set(m) == {
        "n",
        "n_trades",
        "cum_R",
        "hit_rate",
        "payoff_ratio",
        "expectancy_R",
        "sharpe_per_trade",
        "max_drawdown_R",
    }
    assert m["n_trades"] == 9
    assert m["hit_rate"] == pytest.approx(5 / 9)
    # legacy sharpe_per_trade keeps its mean/std*sqrt(n) convention
    assert m["sharpe_per_trade"] == pytest.approx(MEAN / STD * math.sqrt(9))
    assert m["max_drawdown_R"] == pytest.approx(-1.05)


# ---------------------------------------------------------------------------
# Gate v3 (additive trading_ext checks) — eval_gate.evaluate(profile="v3")
# ---------------------------------------------------------------------------

ES_COSTS = {"SB_AM": 0.112, "SB_PM": 0.125, "SB_London": 1.2}


def passing_metrics_v2() -> dict:
    """Synthetic metrics.json that passes every v2 check (mirrors test_eval_gate)."""
    return {
        "run_id": "synthetic-v3",
        "n_configs_effective": 24,
        "oos_classification": {
            "pr_auc": 0.45,
            "pr_auc_ci": [0.42, 0.48],
            "base_rate": 0.38,
            "brier": 0.20,
            "brier_base_rate": 0.2356,
            "ece": 0.03,
            "mcc": 0.10,
        },
        "pooled_oos_pr_auc_ci": [0.42, 0.48],
        "per_killzone": {
            kz: {"n": 400, "base_rate": 0.36, "pr_auc_ci_lower": 0.40, "pr_auc_ci": [0.40, 0.50]}
            for kz in ("SB_London", "SB_AM", "SB_PM")
        },
        "overfit": {"pbo": 0.05, "n_configs": 1000, "dsr_corrected": 0.95, "n_trials": 24},
        "oos_trading": {"n": 1300, "n_trades": 400, "cum_R": 40.0, "expectancy_R": 0.10},
        "cost_sweep": [
            {
                "cost_R": 0.0,
                "n_trades": 400,
                "expectancy_R": 0.30,
                "cum_R": 120.0,
                "breakeven_cost_R": 0.30,
                "expectancy_ci": [0.20, 0.40],
                "expectancy_ci_lower": 0.20,
            },
            {
                "cost_R": 1.0,
                "n_trades": 400,
                "expectancy_R": 0.08,
                "cum_R": 32.0,
                "breakeven_cost_R": 0.30,
                "expectancy_ci": [0.03, 0.13],
                "expectancy_ci_lower": 0.03,
                "per_killzone": {
                    kz: {
                        "n_trades": 100,
                        "expectancy_R": 0.07,
                        "cum_R": 7.0,
                        "cost_R": 1.0,
                        "expectancy_ci": [0.02, 0.12],
                        "expectancy_ci_lower": 0.02,
                    }
                    for kz in ("SB_AM", "SB_PM", "SB_London")
                },
            },
        ],
        "breakeven_cost_R": 0.30,
        "positive_year_fraction": 0.7,
        "conformal_coverage_oos": 0.90,
        "conformal_coverage_oos_per_killzone": {"SB_AM": 0.90, "SB_London": 0.91, "SB_PM": 0.89},
        "n_folds": 100,
        "n_constant_folds": 10,
    }


def passing_ext() -> dict:
    """trading_metrics_ext block that passes all four v3 checks."""
    return {
        "n": 1300,
        "n_trades": 400,
        "cum_R": 40.0,
        "expectancy_R": 0.10,
        "win_rate": 0.55,
        "avg_win": 0.30,
        "avg_loss": -0.15,
        "payoff_ratio": 2.0,
        "profit_factor": 1.8,
        "sharpe_per_trade": 0.20,
        "sharpe_annualized": 2.5,
        "sortino_per_trade": 0.30,
        "sortino_annualized": 3.8,
        "kelly_f": 0.15,
        "half_kelly": 0.075,
        "max_drawdown_R": -3.0,
        "max_drawdown_pct_equity": -0.12,
        "ulcer_index": 0.05,
        "calmar": 0.9,
        "mar": 1.4,
        "cpc": 1.6,
        "longest_win_streak": 6,
        "longest_loss_streak": 3,
        "n_days": 250,
        "years_span": 0.99,
        "events_per_day": 5.2,
        "trades_per_day": 1.6,
        "trades_per_year": 403.2,
        "time_in_market_frac": 0.5,
    }


def test_v3_passes_with_good_ext_and_emits_new_checks():
    m = passing_metrics_v2()
    m["trading_metrics_ext"] = passing_ext()
    checks = eval_gate.evaluate(m, profile="v3", cost_model=ES_COSTS)
    assert all(c.ok for c in checks), [c.name for c in checks if not c.ok]
    names = {c.name for c in checks}
    # v3 = v2 checks + the four new trading_ext checks
    assert "trading_ext.profit_factor>=1.5" in names
    assert "trading_ext.calmar>=0.3" in names
    assert "trading_ext.sortino_annualized>0" in names
    assert "trading_ext.kelly_f>0" in names
    # v2 checks are all still there (additive, not replaced)
    v2_names = {c.name for c in eval_gate.evaluate(m, profile="v2", cost_model=ES_COSTS)}
    assert v2_names <= names
    assert len(checks) == len(v2_names) + 4


def test_v3_is_additive_v1_v2_unchanged():
    """v1/v2 verdicts on the same metrics are byte-identical with or without ext."""
    m = passing_metrics_v2()
    v2_before = [(c.name, c.ok) for c in eval_gate.evaluate(m, profile="v2", cost_model=ES_COSTS)]
    m["trading_metrics_ext"] = passing_ext()
    v2_after = [(c.name, c.ok) for c in eval_gate.evaluate(m, profile="v2", cost_model=ES_COSTS)]
    assert v2_before == v2_after  # ext is reported, non-gating in v2
    # v1 verdicts identical with or without the ext block
    v1_a = [(c.name, c.ok) for c in eval_gate.evaluate(passing_metrics_v2(), profile="v1")]
    v1_b = [(c.name, c.ok) for c in eval_gate.evaluate(m, profile="v1")]
    assert v1_a == v1_b
    # v3 without ext FAILS on the missing block but keeps all v2 checks
    m2 = passing_metrics_v2()
    checks = eval_gate.evaluate(m2, profile="v3", cost_model=ES_COSTS)
    assert not all(c.ok for c in checks)
    miss = [c for c in checks if c.name == "trading_metrics_ext"]
    assert miss and not miss[0].ok and "trading_metrics_ext" in miss[0].detail


def test_v3_known_failures():
    def check_fail(mut, expect_name):
        m = passing_metrics_v2()
        m["trading_metrics_ext"] = passing_ext()
        mut(m["trading_metrics_ext"])
        checks = eval_gate.evaluate(m, profile="v3", cost_model=ES_COSTS)
        hit = [c for c in checks if c.name == expect_name and not c.ok]
        assert hit, (
            f"expected {expect_name} to FAIL; failing: {[c.name for c in checks if not c.ok]}"
        )

    check_fail(lambda e: e.update(profit_factor=1.49), "trading_ext.profit_factor>=1.5")
    # boundary values pass (>=, not >)
    m = passing_metrics_v2()
    m["trading_metrics_ext"] = passing_ext()
    m["trading_metrics_ext"]["profit_factor"] = 1.5
    m["trading_metrics_ext"]["calmar"] = 0.3
    by = {c.name: c for c in eval_gate.evaluate(m, profile="v3", cost_model=ES_COSTS)}
    assert by["trading_ext.profit_factor>=1.5"].ok and by["trading_ext.calmar>=0.3"].ok
    # strict >0 checks fail at exactly 0
    check_fail(lambda e: e.update(calmar=0.29), "trading_ext.calmar>=0.3")
    check_fail(lambda e: e.update(sortino_annualized=0.0), "trading_ext.sortino_annualized>0")
    check_fail(lambda e: e.update(sortino_annualized=-0.5), "trading_ext.sortino_annualized>0")
    check_fail(lambda e: e.update(kelly_f=0.0), "trading_ext.kelly_f>0")
    check_fail(lambda e: e.update(kelly_f=-0.2), "trading_ext.kelly_f>0")
    # NaN is a FAIL, never a pass — reported on the missing/non-numeric key entry
    check_fail(lambda e: e.update(profit_factor=float("nan")), "trading_metrics_ext.profit_factor")

    # missing single key -> that check fails explicitly
    def pop_key(e):
        e.pop("kelly_f")

    m = passing_metrics_v2()
    m["trading_metrics_ext"] = passing_ext()
    pop_key(m["trading_metrics_ext"])
    checks = eval_gate.evaluate(m, profile="v3", cost_model=ES_COSTS)
    hit = [c for c in checks if c.name == "trading_ext.kelly_f>0"]
    assert not hit  # replaced by the missing-key FAIL entry
    assert any(c.name == "trading_metrics_ext.kelly_f" and not c.ok for c in checks)


def test_v3_unknown_profile_still_raises():
    with pytest.raises(ValueError):
        eval_gate.evaluate(passing_metrics_v2(), profile="v9")
    with pytest.raises(ValueError):
        # v4 is a REAL profile since ADR-0016, v5 since ADR-0017 — use v6 as the
        # unknown-profile example
        eval_gate.evaluate(passing_metrics_v2(), profile="v6")


def test_v3_cli_renders_and_exits(tmp_path, capsys):
    import json

    m = passing_metrics_v2()
    m["trading_metrics_ext"] = passing_ext()
    p = tmp_path / "metrics.json"
    p.write_text(json.dumps(m))
    costs = tmp_path / "costs.json"
    costs.write_text(json.dumps(ES_COSTS))
    rc = eval_gate.main([str(p), "--profile", "v3", "--costs", str(costs)])
    out = capsys.readouterr().out
    assert rc == 0, out
    assert "EVAL GATE v3" in out and "RESULT: PASS" in out
    assert "trading_ext.profit_factor>=1.5" in out
    # failing ext -> exit 1
    m["trading_metrics_ext"]["kelly_f"] = -0.1
    p.write_text(json.dumps(m))
    rc = eval_gate.main([str(p), "--profile", "v3", "--costs", str(costs)])
    out = capsys.readouterr().out
    assert rc == 1 and "trading_ext.kelly_f>0" in out and "[FAIL]" in out


def test_oos_recompute_emits_trading_metrics_ext(tmp_path):
    """The gate's --oos recompute path emits m['trading_metrics_ext'] with the
    event-time annualization (n_days / trades_per_year) from the parquet."""
    days = pd.date_range("2024-01-02", periods=40, freq="1D", tz="UTC")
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
                    "ret_R": ret,
                    "killzone": kz,
                }
            )
    df = pd.DataFrame(rows, index=pd.DatetimeIndex(ts, name="utc"))
    oos = tmp_path / "oos_predictions.parquet"
    df.to_parquet(oos)

    m = passing_metrics_v2()
    m["cost_model"] = dict(ES_COSTS)
    m2, notes = eval_gate.apply_killzone_filter(m, "SB_London", oos_path=str(oos))
    assert "trading_metrics_ext" in notes[-1] or any("trading_metrics_ext" in n for n in notes)
    ext = m2["trading_metrics_ext"]
    assert ext["n_trades"] == 80  # 40 days x 2 kept killzones
    assert ext["n"] == 80
    assert ext["n_days"] == 40
    assert ext["trades_per_year"] == pytest.approx(80 / 40 * 252)
    assert ext["profit_factor"] == float("inf")  # AM/PM all wins, no losses after filter
    assert ext["sortino_annualized"] > 0
    # v3 on the recomputed metrics emits the trading_ext checks and they pass
    checks = eval_gate.evaluate(m2, profile="v3", cost_model=ES_COSTS)
    by = {c.name: c for c in checks}
    assert by["trading_ext.profit_factor>=1.5"].ok
    assert by["trading_ext.sortino_annualized>0"].ok
    assert by["trading_ext.kelly_f>0"].ok  # win rate 1.0 -> kelly 1.0
    assert by["trading_ext.calmar>=0.3"].ok
