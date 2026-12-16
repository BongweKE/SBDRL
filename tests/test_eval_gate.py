"""Tests for scripts/eval_gate.py — the ROUND5 edge gate.

The gate must PASS a synthetic metrics.json that meets every threshold, FAIL a
failing one, FAIL (never pass) on missing keys, and exit 2 on unreadable input.
Also: the committed pre-fix week-3 run (runs/metrics_gbm_v2.json, old schema)
must FAIL the gate — that is the correct pre-fix behavior.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

spec = importlib.util.spec_from_file_location("eval_gate", ROOT / "scripts" / "eval_gate.py")
assert spec is not None and spec.loader is not None
eval_gate = importlib.util.module_from_spec(spec)
sys.modules["eval_gate"] = eval_gate  # needed for @dataclass in exec_module
spec.loader.exec_module(eval_gate)

KILLZONES = ("SB_London", "SB_AM", "SB_PM")


def passing_metrics() -> dict:
    return {
        "run_id": "synthetic-pass",
        "dataset_revision": "h0d4r1/SPX@283f84cfd31abd344a9899ec5efdba2f3660f902",
        "oos_classification": {
            "pr_auc": 0.40,
            "brier": 0.20,
            "ece": 0.03,
            "mcc": 0.10,
            "base_rate": 0.3254,
        },
        "per_killzone": {
            kz: {"n": 1200, "pr_auc": 0.38, "pr_auc_ci_lower": 0.34, "pr_auc_ci": [0.34, 0.42]}
            for kz in KILLZONES
        },
        "overfit": {
            "pbo": 0.05,
            "n_configs": 1000,
            "dsr_corrected": 0.97,
            "n_trials": 12,
            "dsr_naive_artifact": 1.0,
        },
        "oos_trading": {"n": 3912, "n_trades": 500, "expectancy_R": 0.08, "cum_R": 40.0},
        "cost_sweep": [
            {
                "cost_R": 0.0,
                "n_trades": 500,
                "expectancy_R": 0.09,
                "cum_R": 45.0,
                "expectancy_ci": [0.03, 0.15],
                "expectancy_ci_lower": 0.03,
            },
            {
                "cost_R": 0.02,
                "n_trades": 500,
                "expectancy_R": 0.088,
                "cum_R": 44.0,
                "expectancy_ci_lower": 0.028,
            },
            {
                "cost_R": 0.05,
                "n_trades": 500,
                "expectancy_R": 0.085,
                "cum_R": 42.5,
                "expectancy_ci_lower": 0.025,
            },
            {
                "cost_R": 0.1,
                "n_trades": 500,
                "expectancy_R": 0.08,
                "cum_R": 40.0,
                "expectancy_ci": [0.02, 0.14],
                "expectancy_ci_lower": 0.02,
            },
            {
                "cost_R": 0.2,
                "n_trades": 500,
                "expectancy_R": 0.07,
                "cum_R": 35.0,
                "expectancy_ci_lower": 0.01,
            },
        ],
        "breakeven_cost_R": 0.18,
        "positive_year_fraction": 0.8,
        "conformal_coverage_oos": 0.90,
    }


def write(tmp_path: Path, metrics: dict, name: str = "metrics.json") -> Path:
    p = tmp_path / name
    p.write_text(json.dumps(metrics))
    return p


def test_gate_passes_synthetic_passing_metrics(tmp_path, capsys):
    p = write(tmp_path, passing_metrics())
    rc = eval_gate.main([str(p)])
    out = capsys.readouterr().out
    assert rc == 0, out
    assert "RESULT: PASS" in out
    assert "[FAIL]" not in out
    checks = eval_gate.evaluate(passing_metrics())
    assert all(c.ok for c in checks)
    assert len(checks) >= 11  # one per gate clause incl. per-killzone


def test_gate_fails_failing_metrics(tmp_path, capsys):
    m = passing_metrics()
    m["oos_classification"]["pr_auc"] = 0.30  # below 0.36
    p = write(tmp_path, m)
    rc = eval_gate.main([str(p)])
    out = capsys.readouterr().out
    assert rc == 1
    assert "RESULT: FAIL" in out
    assert "pooled_oos_pr_auc" in out


def test_gate_missing_keys_are_explicit_fail(tmp_path, capsys):
    p = write(tmp_path, {"run_id": "empty"})
    rc = eval_gate.main([str(p)])
    out = capsys.readouterr().out
    assert rc == 1
    assert out.count("missing key") >= 5
    assert "RESULT: FAIL" in out
    # a None value is also a FAIL, never a pass
    m = passing_metrics()
    m["overfit"]["pbo"] = None
    checks = eval_gate.evaluate(m)
    pbo_checks = [c for c in checks if c.name == "overfit.pbo"]
    assert pbo_checks and not pbo_checks[0].ok


def test_gate_unreadable_input_exit_2(tmp_path, capsys):
    assert eval_gate.main([str(tmp_path / "nope.json")]) == 2
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    assert eval_gate.main([str(bad)]) == 2
    capsys.readouterr()


def test_gate_threshold_boundaries():
    m = passing_metrics()
    # exact boundary values: pbo<=0.10 pass, dsr>=0.95 pass, brier<=0.2195 pass,
    # coverage 0.85/0.95 pass, but pr_auc_ci_lower must be STRICTLY > 0.325
    m["overfit"]["pbo"] = 0.10
    m["overfit"]["dsr_corrected"] = 0.95
    m["oos_classification"]["brier"] = 0.2195
    m["conformal_coverage_oos"] = 0.85
    assert all(c.ok for c in eval_gate.evaluate(m))
    m["per_killzone"]["SB_AM"]["pr_auc_ci_lower"] = 0.325
    checks = eval_gate.evaluate(m)
    assert not all(c.ok for c in checks)
    assert any("SB_AM" in c.name and not c.ok for c in checks)
    m["conformal_coverage_oos"] = 0.96
    assert not all(c.ok for c in eval_gate.evaluate(m))
    # n_trades below 300 fails
    m = passing_metrics()
    m["cost_sweep"][3]["n_trades"] = 299
    m["oos_trading"]["n_trades"] = 299
    assert not all(c.ok for c in eval_gate.evaluate(m))
    # expectancy at 0.1R below 0.05R fails; CI lower <= 0 fails
    m = passing_metrics()
    m["cost_sweep"][3]["expectancy_R"] = 0.04
    assert not all(c.ok for c in eval_gate.evaluate(m))
    m = passing_metrics()
    m["cost_sweep"][3]["expectancy_ci_lower"] = 0.0
    m["cost_sweep"][3]["expectancy_ci"] = [0.0, 0.14]
    assert not all(c.ok for c in eval_gate.evaluate(m))
    # positive years below 70% fails
    m = passing_metrics()
    m["positive_year_fraction"] = 0.6
    assert not all(c.ok for c in eval_gate.evaluate(m))


def test_gate_wrapped_baseline_form(tmp_path):
    """evals/baseline.json wraps the metrics under "metrics" + "unavailable" reasons."""
    payload = {
        "status": "PRE-FIX baseline",
        "metrics": passing_metrics(),
        "unavailable": {"per_year": "not computed in week-3"},
    }
    p = tmp_path / "baseline.json"
    p.write_text(json.dumps(payload))
    assert eval_gate.main([str(p)]) == 0


def test_gate_wrapped_baseline_reports_unavailable_reasons(tmp_path, capsys):
    m = passing_metrics()
    del m["conformal_coverage_oos"]
    payload = {
        "metrics": m,
        "unavailable": {
            "conformal_coverage_oos": "OOS conformal coverage never reported in week-3"
        },
    }
    p = tmp_path / "baseline.json"
    p.write_text(json.dumps(payload))
    rc = eval_gate.main([str(p)])
    out = capsys.readouterr().out
    assert rc == 1
    assert "never reported in week-3" in out


def test_gate_committed_prefix_run_fails():
    """runs/metrics_gbm_v2.json is the PRE-FIX week-3 run (old schema, no gate keys):
    the gate must FAIL it — that is the correct pre-fix behavior."""
    src = ROOT / "runs" / "metrics_gbm_v2.json"
    if not src.exists():
        pytest.skip("pre-fix run artifact not present")
    rc = eval_gate.main([str(src)])
    assert rc == 1
    checks = eval_gate.evaluate(json.loads(src.read_text()))
    assert not all(c.ok for c in checks)
