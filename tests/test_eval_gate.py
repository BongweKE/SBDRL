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


# ---------------------------------------------------------------------------
# Gate v2 (ROUND11_next-phase §5 Tier-1) + Holm + matrix mode (W11-gate)
# ---------------------------------------------------------------------------

ES_COSTS = {"SB_AM": 0.112, "SB_PM": 0.125, "SB_London": 1.2}  # sbdrl.eval.costs.ES_COST_MODEL_R


def passing_metrics_v2() -> dict:
    """Synthetic metrics.json that passes EVERY v2 check (and also v1, for contrast)."""
    return {
        "run_id": "synthetic-pass-v2",
        "dataset_revision": "syncster-data/historical-market-data@eff0dac5/ES",
        "n_configs_effective": 24,  # N=M logged for the DSR check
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
            "SB_London": {
                "n": 400,
                "base_rate": 0.36,
                "pr_auc_ci_lower": 0.40,
                "pr_auc_ci": [0.40, 0.50],
            },
            "SB_AM": {
                "n": 500,
                "base_rate": 0.40,
                "pr_auc_ci_lower": 0.44,
                "pr_auc_ci": [0.44, 0.52],
            },
            "SB_PM": {
                "n": 400,
                "base_rate": 0.37,
                "pr_auc_ci_lower": 0.41,
                "pr_auc_ci": [0.41, 0.50],
            },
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
                "cost_R": 0.1,
                "n_trades": 400,
                "expectancy_R": 0.20,
                "cum_R": 80.0,
                "breakeven_cost_R": 0.30,
                "expectancy_ci": [0.10, 0.30],
                "expectancy_ci_lower": 0.10,
            },
            {
                "cost_R": 1.0,  # multiplier 1.0 on cost_model = realistic per-killzone cost
                "n_trades": 400,
                "expectancy_R": 0.08,
                "cum_R": 32.0,
                "breakeven_cost_R": 0.30,
                "expectancy_ci": [0.03, 0.13],
                "expectancy_ci_lower": 0.03,
                "per_killzone": {
                    "SB_AM": {
                        "n_trades": 200,
                        "expectancy_R": 0.09,
                        "cum_R": 18.0,
                        "cost_R": 1.0,
                        "expectancy_ci": [0.04, 0.14],
                        "expectancy_ci_lower": 0.04,
                    },
                    "SB_PM": {
                        "n_trades": 120,
                        "expectancy_R": 0.07,
                        "cum_R": 8.4,
                        "cost_R": 1.0,
                        "expectancy_ci": [0.03, 0.11],
                        "expectancy_ci_lower": 0.03,
                    },
                    "SB_London": {
                        "n_trades": 80,
                        "expectancy_R": 0.07,
                        "cum_R": 5.6,
                        "cost_R": 1.0,
                        "expectancy_ci": [0.02, 0.12],
                        "expectancy_ci_lower": 0.02,
                    },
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


def test_v1_remains_default_profile(tmp_path, capsys):
    """No --profile flag -> v1 (ROUND5) gate, unchanged, for comparability with old evals."""
    p = write(tmp_path, passing_metrics())
    rc = eval_gate.main([str(p)])
    out = capsys.readouterr().out
    assert rc == 0
    assert "ROUND5 edge gate" in out and "profile v1" in out


def test_v2_passes_synthetic(tmp_path, capsys):
    m = passing_metrics_v2()
    p = write(tmp_path, m)
    costs = tmp_path / "costs.json"
    costs.write_text(json.dumps(ES_COSTS))
    rc = eval_gate.main([str(p), "--profile", "v2", "--costs", str(costs)])
    out = capsys.readouterr().out
    assert rc == 0, out
    assert "RESULT: PASS" in out and "[FAIL]" not in out
    assert "EVAL GATE v2" in out
    checks = eval_gate.evaluate(m, profile="v2", cost_model=ES_COSTS)
    assert all(c.ok for c in checks), [c.name for c in checks if not c.ok]


def test_v2_cost_model_read_from_metrics_summary_form():
    """The features run writes cost_model as {kz: {r_size_pt, spread_pts, cost_R}};
    the eval job copies it into metrics.json — the gate must accept that form."""
    m = passing_metrics_v2()
    m["cost_model"] = {
        kz: {"r_size_pt": 2.0, "spread_pts": c, "cost_R": c} for kz, c in ES_COSTS.items()
    }
    checks = eval_gate.evaluate(m, profile="v2")  # no explicit cost_model -> metrics
    cm = [c for c in checks if c.name == "cost_model_covers_killzones"]
    assert cm and cm[0].ok
    assert cm[0].value == pytest.approx(ES_COSTS)
    assert all(c.ok for c in checks), [c.name for c in checks if not c.ok]


def test_v2_unknown_profile_raises():
    with pytest.raises(ValueError):
        eval_gate.evaluate(passing_metrics_v2(), profile="v9")


def test_v2_known_failures():
    def check_fail(mut, expect_name):
        m = passing_metrics_v2()
        mut(m)
        checks = eval_gate.evaluate(m, profile="v2", cost_model=ES_COSTS)
        assert not all(c.ok for c in checks)
        hit = [c for c in checks if c.name == expect_name and not c.ok]
        assert hit, (
            f"expected {expect_name} to FAIL; failing: {[c.name for c in checks if not c.ok]}"
        )

    check_fail(lambda m: m["overfit"].update(dsr_corrected=0.85), "dsr_corrected>=0.90 & N logged")
    check_fail(
        lambda m: (m.pop("n_configs_effective"), m["overfit"].pop("n_trials")),
        "dsr_n_trials_logged",
    )
    check_fail(lambda m: m["cost_sweep"][2].update(n_trades=299), "n_trades>=300")
    check_fail(lambda m: m["cost_sweep"].pop(2), "cost_sweep[1.0R per-kz]")
    check_fail(
        lambda m: m["cost_sweep"][2].update(expectancy_ci_lower=-0.01, expectancy_ci=[-0.01, 0.13]),
        "expectancy_ci_lower>0 @per-kz cost",
    )
    check_fail(
        lambda m: (
            m["per_killzone"]["SB_AM"].update(pr_auc_ci_lower=0.30),
            m["per_killzone"]["SB_PM"].update(pr_auc_ci_lower=0.30),
        ),
        "per_kz_ci_lower>max(0.325,base) in >=2/3 kz",
    )
    check_fail(
        lambda m: m.pop("conformal_coverage_oos_per_killzone"),
        "conformal_coverage_oos_per_killzone",
    )
    check_fail(lambda m: m["oos_classification"].update(brier=0.24), "brier<brier_base_rate")
    check_fail(
        lambda m: m.update(
            breakeven_cost_R=0.15,
            cost_sweep=[{**r, "breakeven_cost_R": 0.15} for r in m["cost_sweep"]],
        ),
        "breakeven_cost_R>=0.2R",
    )
    check_fail(lambda m: m.update(n_constant_folds=60), "constant_model_folds<50%")
    check_fail(lambda m: m.update(positive_year_fraction=0.5), "positive_year_fraction>=0.6")
    check_fail(
        lambda m: m.update(
            pooled_oos_pr_auc_ci=[0.37, 0.48],
            oos_classification={**m["oos_classification"], "pr_auc_ci": [0.37, 0.48]},
        ),
        "pooled_pr_auc_ci_lower>base(0.3800)",
    )
    check_fail(lambda m: m["oos_classification"].update(ece=0.07), "ece<=0.05")
    check_fail(lambda m: m["overfit"].update(pbo=0.5), "pbo<=0.10")


def test_v2_missing_cost_model_is_explicit_fail():
    m = passing_metrics_v2()
    checks = eval_gate.evaluate(m, profile="v2")  # no cost_model anywhere
    hit = [c for c in checks if c.name == "cost_model" and not c.ok]
    assert hit and "per-killzone" in hit[0].detail
    assert not all(c.ok for c in checks)


def test_v2_gates_at_per_kz_cost_not_flat_0p1(tmp_path, capsys):
    """The 0.1R flat row passes (v1) but the realistic per-kz row (cost_R=1.0 multiplier)
    has CI including 0 -> v2 must FAIL on the per-kz row, v1 on the same file must PASS."""
    m = passing_metrics_v2()
    m["cost_sweep"][2].update(expectancy_ci_lower=-0.02, expectancy_ci=[-0.02, 0.18])
    p = write(tmp_path, m)
    costs = tmp_path / "costs.json"
    costs.write_text(json.dumps(ES_COSTS))
    rc = eval_gate.main([str(p), "--profile", "v2", "--costs", str(costs)])
    out = capsys.readouterr().out
    assert rc == 1
    assert "expectancy_ci_lower>0 @per-kz cost" in out
    # same file under the default v1 profile reads the 0.1R row and passes
    rc1 = eval_gate.main([str(p)])
    out1 = capsys.readouterr().out
    assert rc1 == 0, out1
    assert "RESULT: PASS" in out1


def test_v2_rejects_v1_shaped_metrics(tmp_path, capsys):
    """The v1 synthetic (flat 0-0.2R sweep, no cost_model, no n_trials) must FAIL v2."""
    p = write(tmp_path, passing_metrics())
    rc = eval_gate.main([str(p), "--profile", "v2"])
    out = capsys.readouterr().out
    assert rc == 1
    assert "cost_model" in out and "cost_sweep[1.0R per-kz]" in out


def test_holm_adjust_known_math():
    res = eval_gate.holm_adjust(
        [
            {"name": "a", "p_value": 0.001},
            {"name": "b", "p_value": 0.01},
            {"name": "c", "p_value": 0.04},
            {"name": "d", "p_value": 0.5},
        ],
        alpha=0.05,
    )
    assert [r["name"] for r in res] == ["a", "b", "c", "d"]  # original order preserved
    by = {r["name"]: r for r in res}
    assert [by[n]["rank"] for n in "abcd"] == [1, 2, 3, 4]
    assert by["a"]["p_adj"] == pytest.approx(0.001 * 4) and by["a"]["reject"]
    assert by["b"]["p_adj"] == pytest.approx(0.01 * 3) and by["b"]["reject"]
    assert by["c"]["p_adj"] == pytest.approx(0.08) and not by["c"]["reject"]
    assert by["d"]["p_adj"] == pytest.approx(0.5) and not by["d"]["reject"]


def test_holm_monotonicity_enforced():
    # raw (m-rank+1)*p = 0.03, 0.04, 0.03 -> adjusted must be monotone: 0.03, 0.04, 0.04
    res = eval_gate.holm_adjust([0.01, 0.02, 0.03], alpha=0.05)
    assert sorted(r["p_adj"] for r in res) == pytest.approx([0.03, 0.04, 0.04])
    assert all(r["reject"] for r in res)  # all <= alpha after step-down


def test_holm_all_equal_none_reject():
    res = eval_gate.holm_adjust([0.04, 0.04, 0.04], alpha=0.05)  # 3 * 0.04 = 0.12 > 0.05
    assert all(r["p_adj"] == pytest.approx(0.12) for r in res)
    assert not any(r["reject"] for r in res)
    # bare floats are named h0, h1, ...
    assert [r["name"] for r in res] == ["h0", "h1", "h2"]


def test_run_p_value_from_gated_ci():
    import math

    m = passing_metrics_v2()
    p, src = eval_gate.run_p_value(m, "v2")
    assert src == "cost_sweep[1.0R].expectancy_ci"
    exp, (lo, hi) = 0.08, (0.03, 0.13)
    se = (hi - lo) / (2 * 1.959963984540054)
    expect = 0.5 * math.erfc((exp / se) / math.sqrt(2.0))
    assert p == pytest.approx(expect, rel=1e-9)
    # v1 reads the 0.1R row instead
    p1, src1 = eval_gate.run_p_value(m, "v1")
    assert src1 == "cost_sweep[0.1R].expectancy_ci" and p1 < p
    # explicit key wins over the derived value
    m["holm_p_value"] = 0.123
    assert eval_gate.run_p_value(m, "v2") == (0.123, "holm_p_value")
    # no CI anywhere -> p = 1.0 (never a pass)
    m2 = passing_metrics_v2()
    m2["cost_sweep"] = [
        {**r, "expectancy_ci": None, "expectancy_ci_lower": None} for r in m2["cost_sweep"]
    ]
    p2, _ = eval_gate.run_p_value(m2, "v2")
    assert p2 == 1.0


def _write_v2_run(tmp_path: Path, name: str, mutate=None) -> Path:
    m = passing_metrics_v2()
    m["run_id"] = name
    m["n_configs_effective"] = 3  # M = 3 runs in the matrix
    m["overfit"]["n_trials"] = 3
    if mutate:
        mutate(m)
    return write(tmp_path, m, name + ".json")


def test_matrix_mode_family_wise_pass(tmp_path, capsys):
    """3 runs pass their own v2 gate; run-a has a tight CI (tiny p) -> Holm rejects it ->
    family-wise PASS (exit 0). N=M logged, matrix PBO note within bar."""

    def tight(m):
        m["cost_sweep"][2].update(
            expectancy_R=0.08, expectancy_ci=[0.075, 0.085], expectancy_ci_lower=0.075
        )

    def wide(m):
        m["cost_sweep"][2].update(
            expectancy_R=0.08, expectancy_ci=[-0.5, 0.66], expectancy_ci_lower=0.001
        )

    p1 = _write_v2_run(tmp_path, "run-a", tight)
    p2 = _write_v2_run(tmp_path, "run-b", wide)
    p3 = _write_v2_run(tmp_path, "run-c", wide)
    matrix = tmp_path / "matrix.json"
    matrix.write_text(json.dumps({"runs": [str(p1), str(p2), str(p3)], "alpha": 0.05}))
    costs = tmp_path / "costs.json"
    costs.write_text(json.dumps(ES_COSTS))
    rc = eval_gate.main(["--matrix", str(matrix), "--profile", "v2", "--costs", str(costs)])
    out = capsys.readouterr().out
    assert rc == 0, out
    assert "FAMILY-WISE (Holm): 1/3 hypotheses rejected" in out
    assert "run-a p=" in out and "REJECT" in out
    assert "MATRIX PBO NOTE" in out and "max=0.050 vs matrix bar 0.35 -> OK" in out
    assert "DSR N=M CHECK: M=3" in out and "-> OK" in out
    assert "RESULT: PASS" in out


def test_matrix_mode_holm_blocks_weak_evidence(tmp_path, capsys):
    """All 3 runs pass their own gate but with weak p-values (p_adj > alpha) ->
    family-wise FAIL (exit 1): no family-wise error-controlled edge."""

    def weak(m):
        m["cost_sweep"][2].update(
            expectancy_R=0.08, expectancy_ci=[0.001, 0.159], expectancy_ci_lower=0.001
        )

    runs = [_write_v2_run(tmp_path, f"run-{n}", weak) for n in "abc"]
    matrix = tmp_path / "matrix.json"
    matrix.write_text(json.dumps([str(r) for r in runs]))  # bare-list form
    costs = tmp_path / "costs.json"
    costs.write_text(json.dumps(ES_COSTS))
    rc = eval_gate.main(["--matrix", str(matrix), "--profile", "v2", "--costs", str(costs)])
    out = capsys.readouterr().out
    assert rc == 1
    assert "FAMILY-WISE (Holm): 0/3" in out
    assert "RESULT: FAIL" in out


def test_matrix_mode_n_equals_m_enforced_in_v2(tmp_path, capsys):
    """Runs log N=32 but the matrix lists 3 -> N != M -> FAIL; with "n_trials": 32 in the
    matrix file (M=32) the check passes."""

    def big_n(m):
        m["n_configs_effective"] = 32
        m["overfit"]["n_trials"] = 32

    runs = [_write_v2_run(tmp_path, f"run-{n}", big_n) for n in "abc"]
    costs = tmp_path / "costs.json"
    costs.write_text(json.dumps(ES_COSTS))
    m3 = tmp_path / "m3.json"
    m3.write_text(json.dumps({"runs": [str(r) for r in runs]}))
    rc = eval_gate.main(["--matrix", str(m3), "--profile", "v2", "--costs", str(costs)])
    out = capsys.readouterr().out
    assert "DSR N=M CHECK: M=3" in out and "FAIL" in out
    assert rc == 1
    m32 = tmp_path / "m32.json"
    m32.write_text(json.dumps({"runs": [str(r) for r in runs], "n_trials": 32}))
    capsys.readouterr()
    rc2 = eval_gate.main(["--matrix", str(m32), "--profile", "v2", "--costs", str(costs)])
    out2 = capsys.readouterr().out
    assert "DSR N=M CHECK: M=32" in out2 and "-> OK" in out2
    assert rc2 in (0, 1)  # N=M satisfied now; Holm may still reject (tight CI in run-a? no: weak)
    assert "N=M OK" in out2


def test_matrix_mode_missing_input_and_bad_file(tmp_path, capsys):
    matrix = tmp_path / "matrix.json"
    matrix.write_text(json.dumps({"runs": [str(tmp_path / "nope.json")]}))
    rc = eval_gate.main(["--matrix", str(matrix), "--profile", "v2"])
    out = capsys.readouterr().out
    assert rc == 1 and "input not found" in out
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    assert eval_gate.main(["--matrix", str(bad), "--profile", "v2"]) == 2
    capsys.readouterr()
    empty = tmp_path / "empty.json"
    empty.write_text(json.dumps({"runs": []}))
    assert eval_gate.main(["--matrix", str(empty), "--profile", "v2"]) == 2
    capsys.readouterr()


def test_v2_on_committed_es_w45_fails_known_round12_gaps():
    """evals/es-v1-w45-*.json (ROUND12) under v2 with the ES cost model must FAIL exactly
    the known gaps: DSR 0.853 < 0.90, coverage 0.748 < 0.85 (+ per-kz), ECE, Brier,
    n_trades 85 < 300, no per-kz cost_sweep[1.0] row, per-kz CIs vs kz base."""
    src = ROOT / "evals" / "es-v1-w45-6b0e0f6-20261216-230628.json"
    if not src.exists():
        pytest.skip("ROUND12 ES eval artifact not present")
    m = json.loads(src.read_text())
    checks = eval_gate.evaluate(m, profile="v2", cost_model=ES_COSTS)
    failed = {c.name for c in checks if not c.ok}
    passed = {c.name for c in checks if c.ok}
    assert "dsr_corrected>=0.90 & N logged" in failed
    assert "conformal_coverage_oos in [0.85,0.95]" in failed
    assert "conformal_coverage_oos_per_killzone" not in failed  # present, but per-kz rows fail
    assert any(n.startswith("coverage_per_kz.") for n in failed)
    assert "ece<=0.05" in failed and "brier<brier_base_rate" in failed
    assert "n_trades>=300" in failed or "cost_sweep[1.0R per-kz]" in failed
    assert any(n.startswith("per_kz_ci_lower") for n in failed)
    assert "pbo<=0.10" in passed
    assert any(n.startswith("pooled_pr_auc_ci_lower>base") for n in passed)
    assert any(n.startswith("breakeven_cost_R>=") for n in passed)
    assert any(n.startswith("constant_model_folds<") for n in passed)


# ---------------------------------------------------------------------------
# W13 (ROUND13): --exclude-killzones / --oos killzone-filtered gate + per-kz
# expectancy checks at the realistic cost (per_kz_expectancy>=2/3)
# ---------------------------------------------------------------------------


def test_parse_killzone_list():
    assert eval_gate.parse_killzone_list("") == []
    assert eval_gate.parse_killzone_list(None) == []
    assert eval_gate.parse_killzone_list("SB_London, SB_AM") == ["SB_London", "SB_AM"]
    assert eval_gate.parse_killzone_list(["SB_PM"]) == ["SB_PM"]


def test_exclude_killzones_row_filter_without_oos():
    """No --oos: per_killzone dict + cost_sweep[].per_killzone are filtered and the pooled
    row fields re-aggregated from the remaining killzones (n_trades-weighted)."""
    m = passing_metrics_v2()
    m2, notes = eval_gate.apply_killzone_filter(m, "SB_London")
    assert notes and "killzone filter" in notes[0]
    assert set(m2["per_killzone"]) == {"SB_AM", "SB_PM"}
    row1 = next(r for r in m2["cost_sweep"] if r["cost_R"] == 1.0)
    assert set(row1["per_killzone"]) == {"SB_AM", "SB_PM"}
    assert row1["n_trades"] == 320  # 200 AM + 120 PM
    assert row1["cum_R"] == pytest.approx(18.0 + 8.4)
    assert row1["expectancy_R"] == pytest.approx((0.09 * 200 + 0.07 * 120) / 320)
    assert m2["killzone_filter"]["excluded"] == ["SB_London"]
    assert m2["killzone_filter"]["source"] == "metrics-rows"
    # original dict untouched (deep copy)
    assert "SB_London" in m["per_killzone"]
    # v2 on the filtered metrics: per-kz expectancy checks cover only AM/PM, summary 2/2
    checks = eval_gate.evaluate(m2, profile="v2", cost_model=ES_COSTS)
    by = {c.name: c for c in checks}
    assert "per_kz_expectancy.SB_London@1.0R(exp>=0.05R,ci>0)" not in by
    assert by["per_kz_expectancy.SB_AM@1.0R(exp>=0.05R,ci>0)"].ok
    assert by["per_kz_expectancy.SB_PM@1.0R(exp>=0.05R,ci>0)"].ok
    assert by["per_kz_expectancy>=2/3"].ok
    # London no longer required in the cost-model coverage check
    assert by["cost_model_covers_killzones"].ok


def test_per_kz_expectancy_summary_2of3_semantics():
    """Summary per_kz_expectancy>=2/3 passes at 2/3 killzones passing, fails below; a
    missing per-kz breakdown on the realistic-cost row is an explicit FAIL."""
    m = passing_metrics_v2()
    m["cost_sweep"][2]["per_killzone"]["SB_London"]["expectancy_R"] = 0.01  # fails exp>=0.05R
    by = {c.name: c for c in eval_gate.evaluate(m, profile="v2", cost_model=ES_COSTS)}
    assert not by["per_kz_expectancy.SB_London@1.0R(exp>=0.05R,ci>0)"].ok
    assert by["per_kz_expectancy>=2/3"].ok  # AM + PM = 2/3

    m2 = passing_metrics_v2()
    m2["cost_sweep"][2]["per_killzone"]["SB_London"]["expectancy_R"] = 0.01
    m2["cost_sweep"][2]["per_killzone"]["SB_PM"]["expectancy_ci_lower"] = -0.01
    m2["cost_sweep"][2]["per_killzone"]["SB_PM"]["expectancy_ci"] = [-0.01, 0.11]
    by2 = {c.name: c for c in eval_gate.evaluate(m2, profile="v2", cost_model=ES_COSTS)}
    assert not by2["per_kz_expectancy.SB_PM@1.0R(exp>=0.05R,ci>0)"].ok
    assert not by2["per_kz_expectancy>=2/3"].ok  # only 1/3 pass

    m3 = passing_metrics_v2()
    m3["cost_sweep"][2].pop("per_killzone")
    by3 = {c.name: c for c in eval_gate.evaluate(m3, profile="v2", cost_model=ES_COSTS)}
    assert not by3["per_kz_expectancy>=2/3"].ok
    assert "per-killzone breakdown" in by3["per_kz_expectancy>=2/3"].detail


def _synthetic_oos_parquet(tmp_path: Path) -> Path:
    """120 OOS events (40 days x 3 killzones), all acted, pos=1. AM ret +0.5R, PM +0.4R,
    London -1.5R — at the ES realistic cost (AM 0.112R / PM 0.125R / London 1.2R) only
    London is net negative (ROUND13 shape)."""
    import pandas as pd

    days = pd.date_range("2024-01-02", periods=40, freq="1D", tz="UTC")
    ts, rows = [], []
    for d in days:
        for j, (kz, ret) in enumerate((("SB_AM", 0.5), ("SB_PM", 0.4), ("SB_London", -1.5))):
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
                    "ret_R": ret,
                    "killzone": kz,
                }
            )
    df = pd.DataFrame(rows, index=pd.DatetimeIndex(ts, name="utc"))
    df.loc[df.index[::2], "y"] = 0.0  # mixed labels so PR-AUC is defined
    df.loc[df.index[::2], "proba_cal"] = 0.4
    df.loc[df.index[::2], "proba_raw"] = 0.4
    p = tmp_path / "oos_predictions.parquet"
    df.to_parquet(p)
    return p


def test_recompute_from_oos_excludes_killzone(tmp_path):
    """With --oos the gate recomputes cost_sweep (same grid + per-kz bootstrap CI at the
    realistic-cost row), per_killzone, per_year/positive_year_fraction and acted_rule on the
    FILTERED event set from oos_predictions.parquet."""
    oos_path = _synthetic_oos_parquet(tmp_path)
    m = passing_metrics_v2()
    m["cost_model"] = dict(ES_COSTS)
    m2, notes = eval_gate.apply_killzone_filter(m, "SB_London", oos_path=str(oos_path))
    assert any("recomputed from" in n for n in notes)
    kf = m2["killzone_filter"]
    assert kf["excluded"] == ["SB_London"] and kf["source"].startswith("oos:")
    assert kf["n_events_oos_total"] == 120 and kf["n_events_oos_kept"] == 80
    assert set(m2["per_killzone"]) == {"SB_AM", "SB_PM"}
    row1 = next(r for r in m2["cost_sweep"] if abs(r["cost_R"] - 1.0) < 1e-9)
    assert row1["n_trades"] == 80
    assert set(row1["per_killzone"]) == {"SB_AM", "SB_PM"}
    am = row1["per_killzone"]["SB_AM"]
    assert am["expectancy_R"] == pytest.approx(0.5 - 0.112, abs=1e-9)  # event-level dpos=|pos|
    assert am["expectancy_ci_lower"] is not None and am["expectancy_ci_lower"] > 0
    assert row1["expectancy_R"] == pytest.approx((40 * (0.5 - 0.112) + 40 * (0.4 - 0.125)) / 80)
    assert m2["acted_rule"]["n_trades"] == 80
    assert m2["positive_year_fraction"] is not None and m2["per_year"]
    checks = eval_gate.evaluate(m2, profile="v2", cost_model=ES_COSTS)
    by = {c.name: c for c in checks}
    assert by["per_kz_expectancy>=2/3"].ok
    assert "per_kz_expectancy.SB_London@1.0R(exp>=0.05R,ci>0)" not in by

    # unfiltered recompute keeps London, whose per-kz expectancy check FAILS (net -2.7R)
    m3, _ = eval_gate.apply_killzone_filter(m, [], oos_path=str(oos_path))
    row1u = next(r for r in m3["cost_sweep"] if abs(r["cost_R"] - 1.0) < 1e-9)
    assert row1u["per_killzone"]["SB_London"]["expectancy_R"] == pytest.approx(-1.5 - 1.2)
    by3 = {c.name: c for c in eval_gate.evaluate(m3, profile="v2", cost_model=ES_COSTS)}
    assert not by3["per_kz_expectancy.SB_London@1.0R(exp>=0.05R,ci>0)"].ok
    assert by3["per_kz_expectancy>=2/3"].ok  # AM + PM still 2/3


def test_cli_exclude_killzones_with_and_without_oos(tmp_path, capsys):
    m = passing_metrics_v2()
    m["cost_model"] = dict(ES_COSTS)
    p = write(tmp_path, m)
    oos = _synthetic_oos_parquet(tmp_path)
    costs = tmp_path / "costs.json"
    costs.write_text(json.dumps(ES_COSTS))

    rc = eval_gate.main(
        [
            str(p),
            "--profile",
            "v2",
            "--costs",
            str(costs),
            "--exclude-killzones",
            "SB_London",
            "--oos",
            str(oos),
        ]
    )
    out = capsys.readouterr().out
    assert rc in (0, 1)
    assert "[note] killzone filter" in out and "recomputed from" in out
    assert "[PASS] per_kz_expectancy>=2/3" in out
    assert "per_kz_expectancy.SB_London" not in out

    rc2 = eval_gate.main(
        [str(p), "--profile", "v2", "--costs", str(costs), "--exclude-killzones", "SB_London"]
    )
    out2 = capsys.readouterr().out
    assert rc2 in (0, 1)
    assert "killzone filter" in out2 and "row-based" in out2
    assert "per_kz_expectancy.SB_London" not in out2
    assert "per_kz_expectancy>=2/3" in out2

    # unreadable --oos -> exit 2
    rc3 = eval_gate.main(
        [str(p), "--exclude-killzones", "SB_London", "--oos", str(tmp_path / "nope.parquet")]
    )
    capsys.readouterr()
    assert rc3 == 2
