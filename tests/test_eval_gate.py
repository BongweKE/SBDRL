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


# ---------------------------------------------------------------------------
# Gate v4 (W42, ADR-0016): THREE-VALUED per-killzone expectancy verdict —
# PASS / FAIL / INSUFFICIENT when n_kz < V4_MIN_N_KZ (40); INSUFFICIENT is
# reported but NOT gating; summary per_kz_expectancy>=2/3 counts
# #PASS/(#PASS+#FAIL) with #PASS>=1. v1/v2/v3 stay byte-identical (golden below).
# ---------------------------------------------------------------------------


def _v4_fixture(**pm_overrides) -> dict:
    """passing_metrics_v2 with the PM per-kz cell shaped like the W37/W40 champion
    (n=30 acted, exp +0.069R, ci_lo -0.612 at the realistic PM cost) unless overridden."""
    m = passing_metrics_v2()
    pm = m["cost_sweep"][2]["per_killzone"]["SB_PM"]
    pm.update(
        {
            "n_trades": 30,
            "expectancy_R": 0.069,
            "expectancy_ci_lower": -0.612,
            "expectancy_ci": [-0.612, 0.75],
        }
    )
    pm.update(pm_overrides)
    return m


def test_v4_pm_low_n_is_insufficient_and_gate_can_pass(tmp_path, capsys):
    """Champion shape: PM n=30 < MIN_N_KZ=40 with ci_lo=-0.612 -> per-kz verdict
    INSUFFICIENT (reported, not gating); the summary counts only PASS/FAIL
    (2/2 gating pass) and the whole v4 gate reaches a full pass — unlike v2,
    where the same fixture FAILs the PM cell."""
    m = _v4_fixture()
    checks = eval_gate.evaluate(m, profile="v4", cost_model=ES_COSTS)
    by = {c.name: c for c in checks}
    pm = by["per_kz_expectancy.SB_PM@1.0R(exp>=0.05R,ci>0)"]
    assert pm.verdict == "INSUFFICIENT" and pm.ok  # not gating
    assert f"MIN_N_KZ={eval_gate.V4_MIN_N_KZ}" in pm.detail
    assert by["per_kz_expectancy>=2/3"].ok  # 2 PASS / 0 FAIL / 1 INSUFFICIENT -> 2/2
    assert "INSUFFICIENT excluded from the ratio: 2/2" in by["per_kz_expectancy>=2/3"].detail
    assert all(c.ok for c in checks)
    # v2 on the SAME fixture fails the PM cell (binary verdict); on the 2-kz
    # (London-excluded) view the v2 summary also FAILs at 1/2 < 2/3
    checks2 = eval_gate.evaluate(m, profile="v2", cost_model=ES_COSTS)
    by2 = {c.name: c for c in checks2}
    assert not by2["per_kz_expectancy.SB_PM@1.0R(exp>=0.05R,ci>0)"].ok
    assert by2["per_kz_expectancy.SB_PM@1.0R(exp>=0.05R,ci>0)"].verdict is None
    m2, _ = eval_gate.apply_killzone_filter(m, "SB_London")
    by2f = {c.name: c for c in eval_gate.evaluate(m2, profile="v2", cost_model=ES_COSTS)}
    assert not by2f["per_kz_expectancy>=2/3"].ok  # 1/2 in v2
    # CLI: exit 0, three-valued verdict printed, RESULT counts only PASS/FAIL
    p = write(tmp_path, m)
    costs = tmp_path / "costs.json"
    costs.write_text(json.dumps(ES_COSTS))
    rc = eval_gate.main([str(p), "--profile", "v4", "--costs", str(costs)])
    out = capsys.readouterr().out
    assert rc == 0, out
    assert "[INSUFFICIENT] per_kz_expectancy.SB_PM@1.0R" in out
    assert "RESULT: PASS (21/21 checks passed); 1 INSUFFICIENT reported separately" in out
    assert "EVAL GATE v4" in out


def test_v4_pm_high_n_negative_ci_is_a_real_fail(tmp_path, capsys):
    """PM n=100 (>= MIN_N_KZ) with ci_lo<0 -> binary FAIL in v4 (not INSUFFICIENT);
    with London excluded (2 kz) the summary 1/2 < 2/3 also FAILs -> exit 1."""
    m = _v4_fixture(n_trades=100)
    m2, _ = eval_gate.apply_killzone_filter(m, "SB_London")  # row-based: AM+PM only
    checks = eval_gate.evaluate(m2, profile="v4", cost_model=ES_COSTS)
    by = {c.name: c for c in checks}
    pm = by["per_kz_expectancy.SB_PM@1.0R(exp>=0.05R,ci>0)"]
    assert not pm.ok and pm.verdict is None  # real FAIL, three-valued does not rescue it
    assert not by["per_kz_expectancy>=2/3"].ok  # AM PASS, PM FAIL -> 1/2 < 2/3
    assert "1/2 = 0.500" in by["per_kz_expectancy>=2/3"].detail
    assert not all(c.ok for c in checks)
    p = write(tmp_path, m)
    costs = tmp_path / "costs.json"
    costs.write_text(json.dumps(ES_COSTS))
    rc = eval_gate.main(
        [str(p), "--profile", "v4", "--costs", str(costs), "--exclude-killzones", "SB_London"]
    )
    out = capsys.readouterr().out
    assert rc == 1
    assert "[FAIL] per_kz_expectancy.SB_PM@1.0R" in out
    assert "[INSUFFICIENT]" not in out
    assert "RESULT: FAIL" in out


def test_v4_summary_excludes_insufficient_two_kz(tmp_path, capsys):
    """2 killzones (London excluded), PM n=30 -> INSUFFICIENT, AM PASS -> summary
    1/1 = 100% >= 2/3 AND >=1 PASS -> PASS: a low-n killzone is 'not gating',
    not 'passing'. Gate reaches full pass (21/21-equivalent)."""
    m = _v4_fixture()
    m["cost_sweep"][2]["per_killzone"]["SB_AM"]["n_trades"] = 400  # pooled excl-London >= 300
    m2, _ = eval_gate.apply_killzone_filter(m, "SB_London")
    checks = eval_gate.evaluate(m2, profile="v4", cost_model=ES_COSTS)
    by = {c.name: c for c in checks}
    assert by["per_kz_expectancy.SB_PM@1.0R(exp>=0.05R,ci>0)"].verdict == "INSUFFICIENT"
    assert by["per_kz_expectancy>=2/3"].ok
    assert "1/1 = 1.000" in by["per_kz_expectancy>=2/3"].detail
    assert "INSUFFICIENT (not gating): SB_PM" in by["per_kz_expectancy>=2/3"].detail
    assert all(c.ok for c in checks)
    p = write(tmp_path, m)
    costs = tmp_path / "costs.json"
    costs.write_text(json.dumps(ES_COSTS))
    rc = eval_gate.main(
        [str(p), "--profile", "v4", "--costs", str(costs), "--exclude-killzones", "SB_London"]
    )
    out = capsys.readouterr().out
    assert rc == 0, out
    assert "RESULT: PASS (19/19 checks passed); 1 INSUFFICIENT reported separately" in out


def test_v4_all_killzones_insufficient_summary_fails():
    """Every per-kz cell below MIN_N_KZ -> all INSUFFICIENT, #PASS=0 -> the summary
    FAILs (>=1 PASS required): INSUFFICIENT is not a pass."""
    m = _v4_fixture()
    pk = m["cost_sweep"][2]["per_killzone"]
    for kz in ("SB_AM", "SB_London"):
        pk[kz].update(
            n_trades=30, expectancy_R=0.06, expectancy_ci_lower=-0.5, expectancy_ci=[-0.5, 0.6]
        )
    checks = eval_gate.evaluate(m, profile="v4", cost_model=ES_COSTS)
    by = {c.name: c for c in checks}
    assert all(
        by[f"per_kz_expectancy.{kz}@1.0R(exp>=0.05R,ci>0)"].verdict == "INSUFFICIENT"
        for kz in KILLZONES
    )
    assert not by["per_kz_expectancy>=2/3"].ok
    assert "0 PASS / 0 FAIL / 3 INSUFFICIENT" in by["per_kz_expectancy>=2/3"].detail
    assert not all(c.ok for c in checks)


def test_v4_min_n_kz_boundary_and_missing_values():
    """n_kz == MIN_N_KZ (40) is NOT insufficient (binary verdict); n_kz == 39 is.
    Missing n_trades / missing CI -> binary FAIL, never INSUFFICIENT (missing key
    = explicit FAIL, never a pass)."""
    assert eval_gate.V4_MIN_N_KZ == 40
    # boundary: n=40 with good exp/ci -> PASS (binary)
    m = _v4_fixture(
        n_trades=40, expectancy_R=0.09, expectancy_ci_lower=0.04, expectancy_ci=[0.04, 0.14]
    )
    by = {c.name: c for c in eval_gate.evaluate(m, profile="v4", cost_model=ES_COSTS)}
    pm = by["per_kz_expectancy.SB_PM@1.0R(exp>=0.05R,ci>0)"]
    assert pm.ok and pm.verdict is None
    # boundary: n=39 -> INSUFFICIENT even with a positive point estimate
    m = _v4_fixture(n_trades=39)
    by = {c.name: c for c in eval_gate.evaluate(m, profile="v4", cost_model=ES_COSTS)}
    assert by["per_kz_expectancy.SB_PM@1.0R(exp>=0.05R,ci>0)"].verdict == "INSUFFICIENT"
    # missing CI at low n -> still a FAIL (missing = FAIL, not INSUFFICIENT)
    m = _v4_fixture(n_trades=30)
    m["cost_sweep"][2]["per_killzone"]["SB_PM"].pop("expectancy_ci_lower")
    m["cost_sweep"][2]["per_killzone"]["SB_PM"].pop("expectancy_ci")
    by = {c.name: c for c in eval_gate.evaluate(m, profile="v4", cost_model=ES_COSTS)}
    pm = by["per_kz_expectancy.SB_PM@1.0R(exp>=0.05R,ci>0)"]
    assert not pm.ok and pm.verdict is None
    # missing n_trades at low exp -> binary verdict path (FAIL), not INSUFFICIENT
    m = _v4_fixture()
    m["cost_sweep"][2]["per_killzone"]["SB_PM"].pop("n_trades")
    by = {c.name: c for c in eval_gate.evaluate(m, profile="v4", cost_model=ES_COSTS)}
    pm = by["per_kz_expectancy.SB_PM@1.0R(exp>=0.05R,ci>0)"]
    assert not pm.ok and pm.verdict is None


def test_v4_accepted_everywhere_profiles_are_parsed(tmp_path, capsys):
    """'v4' is accepted by evaluate(), run_p_value (1.0R row like v3), the CLI
    --profile choices and --matrix mode (DSR N=M check + INSUFFICIENT in the
    per-run line)."""
    m = _v4_fixture()
    assert eval_gate.evaluate(m, profile="v4", cost_model=ES_COSTS)
    with pytest.raises(ValueError, match="v4"):
        eval_gate.evaluate(m, profile="v9")
    p, src = eval_gate.run_p_value(m, "v4")
    assert src == "cost_sweep[1.0R].expectancy_ci"

    # matrix mode with v4: N=M check runs, per-run line lists INSUFFICIENT
    def low_n(mut):
        mut["cost_sweep"][2]["per_killzone"]["SB_PM"].update(
            n_trades=30,
            expectancy_R=0.069,
            expectancy_ci_lower=-0.612,
            expectancy_ci=[-0.612, 0.75],
        )

    runs = [_write_v2_run(tmp_path, f"run-{n}", low_n) for n in "abc"]
    matrix = tmp_path / "matrix.json"
    matrix.write_text(json.dumps({"runs": [str(r) for r in runs]}))
    costs = tmp_path / "costs.json"
    costs.write_text(json.dumps(ES_COSTS))
    rc = eval_gate.main(["--matrix", str(matrix), "--profile", "v4", "--costs", str(costs)])
    out = capsys.readouterr().out
    assert rc in (0, 1)  # family-wise Holm verdict depends on the p-values, not the profile
    assert "DSR N=M CHECK: M=3" in out and "-> OK" in out
    assert "N=M OK" in out
    assert "INSUFFICIENT (not gating): per_kz_expectancy.SB_PM" in out
    assert "profile v4" in out


# Golden outputs — v1/v2/v3 must stay BYTE-IDENTICAL after the v4 change (ADR-0016:
# v4 is a new profile; the existing profiles are not touched). Regenerate with:
#   render(evaluate(fixture, profile=P, cost_model=ES_COSTS), "FIXTURE", profile=P)
GOLDEN_V1 = """EVAL GATE (ROUND5 edge gate), profile v1 — FIXTURE
[PASS] pbo<=0.10 value=0.05 :: PBO 0.05 must be <= 0.1
[PASS] dsr_corrected>=0.95 value=0.97 :: corrected DSR 0.97 must be >= 0.95 (naive dsr is an artifact, not gated)
[PASS] pooled_oos_pr_auc>=0.36 value=0.4 :: pooled OOS PR-AUC 0.4 must be >= 0.36
[PASS] per_killzone.SB_AM.pr_auc_ci_lower>0.325 value=0.34 :: SB_AM bootstrap CI lower 0.34 must be > 0.325
[PASS] per_killzone.SB_London.pr_auc_ci_lower>0.325 value=0.34 :: SB_London bootstrap CI lower 0.34 must be > 0.325
[PASS] per_killzone.SB_PM.pr_auc_ci_lower>0.325 value=0.34 :: SB_PM bootstrap CI lower 0.34 must be > 0.325
[PASS] mcc>=0.05 value=0.1 :: MCC 0.1 must be >= 0.05
[PASS] expectancy_R@0.1R>= 0.05R value=0.08 :: acted-rule expectancy at 0.1R cost 0.08 must be >= 0.05R
[PASS] expectancy_ci_lower>0 value=0.02 :: expectancy CI lower bound 0.02 at 0.1R cost must be > 0
[PASS] n_trades>=300 value=500 :: n_trades 500 must be >= 300
[PASS] positive_year_fraction>=0.7 value=0.8 :: positive-year fraction 0.8 must be >= 0.7
[PASS] ece<=0.05 value=0.03 :: ECE 0.03 must be <= 0.05
[PASS] brier<=0.2195 value=0.2 :: Brier 0.2 must be <= 0.2195 (base-rate constant)
[PASS] conformal_coverage_oos in [0.85,0.95] value=0.9 :: OOS conformal coverage 0.9 must be in [0.85, 0.95]
RESULT: PASS (14/14 checks passed)"""

GOLDEN_V2 = """EVAL GATE v2 (ROUND11_next-phase §5 Tier-1), profile v2 — FIXTURE
[PASS] cost_model_covers_killzones value={'SB_AM': 0.112, 'SB_PM': 0.125, 'SB_London': 1.2} :: per-killzone realistic cost_R: {'SB_AM': 0.112, 'SB_PM': 0.125, 'SB_London': 1.2}
[PASS] pooled_pr_auc_ci_lower>base(0.3800) value=0.42 :: pooled OOS PR-AUC CI lower 0.4200 must be > pooled base rate 0.3800 (v2 #1)
[PASS] per_kz_ci_lower>max(0.325,base) in >=2/3 kz value=3 :: SB_AM: lo=0.44 vs >0.400 CLEAR; SB_London: lo=0.4 vs >0.360 CLEAR; SB_PM: lo=0.41 vs >0.370 CLEAR
[PASS] expectancy_R@1.0R(per-kz)>=0.05R value=0.08 :: acted expectancy at per-kz realistic cost 0.08 must be >= 0.05R; per-kz expectancy at realistic cost: SB_AM=0.09, SB_London=0.07, SB_PM=0.07
[PASS] expectancy_ci_lower>0 @per-kz cost value=0.03 :: expectancy CI lower 0.03 at per-kz realistic cost must be > 0
[PASS] n_trades>=300 value=400 :: n_trades 400 at realistic cost must be >= 300
[PASS] per_kz_expectancy.SB_AM@1.0R(exp>=0.05R,ci>0) value=0.09 :: SB_AM at the realistic per-kz cost: expectancy_R 0.09 must be >= 0.05R and CI lower 0.04 must be > 0
[PASS] per_kz_expectancy.SB_London@1.0R(exp>=0.05R,ci>0) value=0.07 :: SB_London at the realistic per-kz cost: expectancy_R 0.07 must be >= 0.05R and CI lower 0.02 must be > 0
[PASS] per_kz_expectancy.SB_PM@1.0R(exp>=0.05R,ci>0) value=0.07 :: SB_PM at the realistic per-kz cost: expectancy_R 0.07 must be >= 0.05R and CI lower 0.03 must be > 0
[PASS] per_kz_expectancy>=2/3 value=3 :: per-killzone expectancy at realistic cost (exp>=0.05R AND ci_lower>0): 3/3 killzones pass, need >= 2 (>= 2/3 of the 3 present after --exclude-killzones); SB_AM: exp=0.09 ci_lo=0.04 PASS; SB_London: exp=0.07 ci_lo=0.02 PASS; SB_PM: exp=0.07 ci_lo=0.03 PASS
[PASS] pbo<=0.10 value=0.05 :: PBO 0.05 must be <= 0.1 (primary; matrix bar 0.35 in --matrix mode)
[PASS] dsr_corrected>=0.90 & N logged value=0.95 :: corrected DSR 0.95 must be >= 0.9 with n_trials (N=M) logged; logged N=24
[PASS] mcc>=0.05 value=0.1 :: MCC 0.1 must be >= 0.05
[PASS] ece<=0.05 value=0.03 :: ECE 0.03 must be <= 0.05
[PASS] brier<brier_base_rate value=0.2 :: Brier 0.2 must be < base-rate constant 0.2356
[PASS] conformal_coverage_oos in [0.85,0.95] value=0.9 :: OOS conformal coverage 0.9 must be in [0.85, 0.95]
[PASS] coverage_per_kz.SB_AM in [0.85,0.95] value=0.9 :: per-killzone OOS coverage SB_AM 0.9 must be in [0.85, 0.95]
[PASS] coverage_per_kz.SB_London in [0.85,0.95] value=0.91 :: per-killzone OOS coverage SB_London 0.91 must be in [0.85, 0.95]
[PASS] coverage_per_kz.SB_PM in [0.85,0.95] value=0.89 :: per-killzone OOS coverage SB_PM 0.89 must be in [0.85, 0.95]
[PASS] positive_year_fraction>=0.6 value=0.7 :: positive-year fraction 0.7 must be >= 0.6
[PASS] breakeven_cost_R>=0.2R value=0.3 :: breakeven cost 0.3R must be >= 0.2R (realistic cost ~0.11-0.13R RTH, ~1.2R at 03:00 on ES)
[PASS] constant_model_folds<50% value=0.1 :: constant-model folds 10/100 = 0.10 must be < 50%
RESULT: PASS (22/22 checks passed)"""

GOLDEN_V3 = GOLDEN_V2.replace(
    "EVAL GATE v2 (ROUND11_next-phase §5 Tier-1), profile v2 — FIXTURE",
    "EVAL GATE v3 (v2 + W40 trading metrics — additive, v1/v2 unchanged), profile v3 — FIXTURE",
).replace(
    "RESULT: PASS (22/22 checks passed)",
    "[FAIL] trading_metrics_ext :: missing key 'trading_metrics_ext' — v3 gates the extended "
    "trading metrics (emitted by the --oos recompute path / the eval job; "
    "docs/research/trading-metrics-spec-2026-12-19.md)\nRESULT: FAIL (22/23 checks passed)",
)


def test_v1_v2_v3_golden_output_unchanged_by_v4():
    """Backward compatibility (ADR-0016): profiles v1/v2/v3 render BYTE-IDENTICAL
    output to before the v4 change — no INSUFFICIENT tags, old RESULT format."""
    out_v1 = eval_gate.render(
        eval_gate.evaluate(passing_metrics(), profile="v1"), "FIXTURE", profile="v1"
    )
    out_v2 = eval_gate.render(
        eval_gate.evaluate(passing_metrics_v2(), profile="v2", cost_model=ES_COSTS),
        "FIXTURE",
        profile="v2",
    )
    out_v3 = eval_gate.render(
        eval_gate.evaluate(passing_metrics_v2(), profile="v3", cost_model=ES_COSTS),
        "FIXTURE",
        profile="v3",
    )
    assert out_v1 == GOLDEN_V1
    assert out_v2 == GOLDEN_V2
    assert out_v3 == GOLDEN_V3
    for out in (out_v1, out_v2, out_v3):
        assert "INSUFFICIENT" not in out
        assert "not gating" not in out
    # the failing-fixture shape is unchanged too (PM low-n still FAILs v2)
    m = _v4_fixture()
    out_fail = eval_gate.render(
        eval_gate.evaluate(m, profile="v2", cost_model=ES_COSTS), "FIXTURE", profile="v2"
    )
    assert "[FAIL] per_kz_expectancy.SB_PM@1.0R" in out_fail
    assert "INSUFFICIENT" not in out_fail
    assert (
        "RESULT: FAIL (21/22 checks passed)" in out_fail
    )  # only the PM cell fails in v2 (3 kz: 2/3 summary still passes)


# ---------------------------------------------------------------------------
# Gate v5 (W44, ADR-0017): v4 checks + W40 trading-ext gates re-run on the SIZED
# rows (cost_sweep_sized / oos_trading_sized / trading_metrics_ext_sized /
# per_year_sized / positive_year_fraction_sized / acted_rule_sized — everything
# computed on ret_R*size). Size absent -> unit (size=1). v1/v2/v3/v4 stay
# byte-identical (golden below).
# ---------------------------------------------------------------------------

GOLDEN_V4 = """EVAL GATE v4 (v2 + three-valued per-kz expectancy verdict — ADR-0016), profile v4 — FIXTURE
[PASS] cost_model_covers_killzones value={'SB_AM': 0.112, 'SB_PM': 0.125, 'SB_London': 1.2} :: per-killzone realistic cost_R: {'SB_AM': 0.112, 'SB_PM': 0.125, 'SB_London': 1.2}
[PASS] pooled_pr_auc_ci_lower>base(0.3800) value=0.42 :: pooled OOS PR-AUC CI lower 0.4200 must be > pooled base rate 0.3800 (v2 #1)
[PASS] per_kz_ci_lower>max(0.325,base) in >=2/3 kz value=3 :: SB_AM: lo=0.44 vs >0.400 CLEAR; SB_London: lo=0.4 vs >0.360 CLEAR; SB_PM: lo=0.41 vs >0.370 CLEAR
[PASS] expectancy_R@1.0R(per-kz)>=0.05R value=0.08 :: acted expectancy at per-kz realistic cost 0.08 must be >= 0.05R; per-kz expectancy at realistic cost: SB_AM=0.09, SB_London=0.07, SB_PM=0.069
[PASS] expectancy_ci_lower>0 @per-kz cost value=0.03 :: expectancy CI lower 0.03 at per-kz realistic cost must be > 0
[PASS] n_trades>=300 value=400 :: n_trades 400 at realistic cost must be >= 300
[PASS] per_kz_expectancy.SB_AM@1.0R(exp>=0.05R,ci>0) value=0.09 :: SB_AM at the realistic per-kz cost: expectancy_R 0.09 must be >= 0.05R and CI lower 0.04 must be > 0
[PASS] per_kz_expectancy.SB_London@1.0R(exp>=0.05R,ci>0) value=0.07 :: SB_London at the realistic per-kz cost: expectancy_R 0.07 must be >= 0.05R and CI lower 0.02 must be > 0
[INSUFFICIENT] per_kz_expectancy.SB_PM@1.0R(exp>=0.05R,ci>0) value=0.069 :: SB_PM at the realistic per-kz cost: expectancy_R 0.069 must be >= 0.05R and CI lower -0.612 must be > 0; verdict=INSUFFICIENT (n_kz=30 < MIN_N_KZ=40 on the filtered OOS set — too few trades to gate; reported, NOT gating; ADR-0016)
[PASS] per_kz_expectancy>=2/3 value=2 :: per-killzone expectancy at realistic cost (exp>=0.05R AND ci_lower>0), v4 three-valued (ADR-0016): 2 PASS / 0 FAIL / 1 INSUFFICIENT — INSUFFICIENT excluded from the ratio: 2/2 = 1.000 of the gating killzones pass, need >= 2 (>= 2/3 of the 2 gating killzones, and >= 1 PASS); INSUFFICIENT (not gating): SB_PM; SB_AM: exp=0.09 ci_lo=0.04 n=200 PASS; SB_London: exp=0.07 ci_lo=0.02 n=80 PASS; SB_PM: exp=0.069 ci_lo=-0.612 n=30 INSUFFICIENT
[PASS] pbo<=0.10 value=0.05 :: PBO 0.05 must be <= 0.1 (primary; matrix bar 0.35 in --matrix mode)
[PASS] dsr_corrected>=0.90 & N logged value=0.95 :: corrected DSR 0.95 must be >= 0.9 with n_trials (N=M) logged; logged N=24
[PASS] mcc>=0.05 value=0.1 :: MCC 0.1 must be >= 0.05
[PASS] ece<=0.05 value=0.03 :: ECE 0.03 must be <= 0.05
[PASS] brier<brier_base_rate value=0.2 :: Brier 0.2 must be < base-rate constant 0.2356
[PASS] conformal_coverage_oos in [0.85,0.95] value=0.9 :: OOS conformal coverage 0.9 must be in [0.85, 0.95]
[PASS] coverage_per_kz.SB_AM in [0.85,0.95] value=0.9 :: per-killzone OOS coverage SB_AM 0.9 must be in [0.85, 0.95]
[PASS] coverage_per_kz.SB_London in [0.85,0.95] value=0.91 :: per-killzone OOS coverage SB_London 0.91 must be in [0.85, 0.95]
[PASS] coverage_per_kz.SB_PM in [0.85,0.95] value=0.89 :: per-killzone OOS coverage SB_PM 0.89 must be in [0.85, 0.95]
[PASS] positive_year_fraction>=0.6 value=0.7 :: positive-year fraction 0.7 must be >= 0.6
[PASS] breakeven_cost_R>=0.2R value=0.3 :: breakeven cost 0.3R must be >= 0.2R (realistic cost ~0.11-0.13R RTH, ~1.2R at 03:00 on ES)
[PASS] constant_model_folds<50% value=0.1 :: constant-model folds 10/100 = 0.10 must be < 50%
RESULT: PASS (21/21 checks passed); 1 INSUFFICIENT reported separately (not gating, ADR-0016)"""


def _synthetic_oos_parquet_sized(tmp_path: Path, size: float | dict) -> Path:
    """Same 120-event synthetic OOS parquet as _synthetic_oos_parquet PLUS a causal
    'size' column: a scalar applied to every row, or a {killzone: size} map."""
    import pandas as pd

    p = _synthetic_oos_parquet(tmp_path)
    df = pd.read_parquet(p)
    if isinstance(size, dict):
        df["size"] = df["killzone"].map(size).astype(float)
    else:
        df["size"] = float(size)
    out = tmp_path / "oos_predictions_sized.parquet"
    df.to_parquet(out)
    return out


def test_v1_v2_v3_v4_golden_output_unchanged_by_v5():
    """Backward compatibility (ADR-0017): profiles v1/v2/v3/v4 render BYTE-IDENTICAL
    output after the v5 change — the existing golden test covers v1/v2/v3; v4 is
    pinned here on the _v4_fixture shape."""
    assert eval_gate.render(
        eval_gate.evaluate(passing_metrics(), profile="v1"), "FIXTURE", profile="v1"
    ) == GOLDEN_V1
    assert (
        eval_gate.render(
            eval_gate.evaluate(passing_metrics_v2(), profile="v2", cost_model=ES_COSTS),
            "FIXTURE",
            profile="v2",
        )
        == GOLDEN_V2
    )
    assert (
        eval_gate.render(
            eval_gate.evaluate(passing_metrics_v2(), profile="v3", cost_model=ES_COSTS),
            "FIXTURE",
            profile="v3",
        )
        == GOLDEN_V3
    )
    out_v4 = eval_gate.render(
        eval_gate.evaluate(_v4_fixture(), profile="v4", cost_model=ES_COSTS), "FIXTURE", profile="v4"
    )
    assert out_v4 == GOLDEN_V4
    with pytest.raises(ValueError, match="v5"):
        eval_gate.evaluate(passing_metrics_v2(), profile="v9")


def test_v5_sized_parquet_emits_sized_keys_and_gates_sized_rows(tmp_path):
    """With a 'size' column in the oos parquet the recompute emits the v5 sized keys
    (cost_sweep_sized / oos_trading_sized / trading_metrics_ext_sized / per_year_sized /
    positive_year_fraction_sized / acted_rule_sized) and keeps the unit rows under
    '*_unit'; profile v5 gates the SIZED rows (uniform size=2 doubles the gated
    expectancy) while v4 on the same recomputed metrics still gates the unit rows."""
    oos = _synthetic_oos_parquet_sized(tmp_path, 2.0)
    m = passing_metrics_v2()
    m["cost_model"] = dict(ES_COSTS)
    m2, notes = eval_gate.apply_killzone_filter(m, "SB_London", oos_path=str(oos))
    # sized keys present, unit keys preserved
    for k in (
        "cost_sweep_sized",
        "oos_trading_sized",
        "trading_metrics_ext_sized",
        "per_year_sized",
        "positive_year_fraction_sized",
        "acted_rule_sized",
    ):
        assert k in m2, k
    for k in ("cost_sweep_unit", "oos_trading_unit", "trading_metrics_ext_unit", "per_year_unit"):
        assert k in m2, k
    assert any("v5-sized keys" in n for n in notes)
    row1 = next(r for r in m2["cost_sweep"] if abs(r["cost_R"] - 1.0) < 1e-9)
    row1s = next(r for r in m2["cost_sweep_sized"] if abs(r["cost_R"] - 1.0) < 1e-9)
    # uniform size=2 scales the net exactly by 2 (cost scales with |pos*size| too)
    assert row1s["expectancy_R"] == pytest.approx(2.0 * row1["expectancy_R"], rel=1e-9)
    assert row1s["expectancy_ci_lower"] == pytest.approx(2.0 * row1["expectancy_ci_lower"], rel=1e-9)
    assert m2["trading_metrics_ext_sized"]["cum_R"] == pytest.approx(
        2.0 * m2["trading_metrics_ext"]["cum_R"], rel=1e-9
    )
    assert m2["acted_rule_sized"]["n_trades"] == 80
    assert m2["acted_rule_sized"]["n_trades_sized"] == 80
    # v5 gates the sized row, v4 the unit row, on the SAME recomputed metrics
    by5 = {c.name: c for c in eval_gate.evaluate(m2, profile="v5", cost_model=ES_COSTS)}
    by4 = {c.name: c for c in eval_gate.evaluate(m2, profile="v4", cost_model=ES_COSTS)}
    chk = "expectancy_R@1.0R(per-kz)>=0.05R"
    assert by5[chk].value == pytest.approx(row1s["expectancy_R"], rel=1e-9)
    assert by4[chk].value == pytest.approx(row1["expectancy_R"], rel=1e-9)
    # v5 appends the W40 trading-ext gates on the SIZED ext block
    ext_names = [c.name for c in eval_gate.evaluate(m2, profile="v5", cost_model=ES_COSTS)]
    assert any(n.startswith("trading_ext.") for n in ext_names)
    assert not any(n.startswith("trading_ext.") for n in by4)
    # sized view helper
    view, mode = eval_gate._sized_view(m2)
    assert mode == "sized" and view["cost_sweep"] is m2["cost_sweep_sized"]
    assert view["cost_sweep_unit"] is m2["cost_sweep"]
    assert view["sizing_mode"] == "sized"


def test_v5_size_absent_is_unit(tmp_path):
    """No 'size' column (the unit champion): no sized keys are emitted, _sized_view
    falls back to unit (size=1), and v5's gated expectancy equals v4's unit value."""
    oos = _synthetic_oos_parquet(tmp_path)  # no size column
    m = passing_metrics_v2()
    m["cost_model"] = dict(ES_COSTS)
    m2, notes = eval_gate.apply_killzone_filter(m, "SB_London", oos_path=str(oos))
    assert "cost_sweep_sized" not in m2
    assert not any("v5-sized keys" in n for n in notes)
    view, mode = eval_gate._sized_view(m2)
    assert mode == "unit" and view["cost_sweep"] is m2["cost_sweep"]
    by5 = {c.name: c for c in eval_gate.evaluate(m2, profile="v5", cost_model=ES_COSTS)}
    by4 = {c.name: c for c in eval_gate.evaluate(m2, profile="v4", cost_model=ES_COSTS)}
    chk = "expectancy_R@1.0R(per-kz)>=0.05R"
    assert by5[chk].value == pytest.approx(by4[chk].value, rel=1e-12)
    # v5 on unit == v4 + the W40 trading-ext gates on the (unit) ext block, which the
    # --oos recompute emits -> 4 extra checks (profit_factor/calmar/sortino/kelly_f)
    checks5 = eval_gate.evaluate(m2, profile="v5", cost_model=ES_COSTS)
    n4 = len(eval_gate.evaluate(m2, profile="v4", cost_model=ES_COSTS))
    assert len(checks5) == n4 + 4
    assert sum(1 for c in checks5 if c.name.startswith("trading_ext.")) == 4


def test_v5_sized_gate_bites_when_sizing_shrinks_edge(tmp_path):
    """uniform size=0.01: the sized gated expectancy ~0.0033R < 0.05R -> v5 FAILS the
    expectancy check while v4 on the same recompute passes (unit 0.33R): v5 really
    reads the sized rows."""
    oos = _synthetic_oos_parquet_sized(tmp_path, 0.01)
    m = passing_metrics_v2()
    m["cost_model"] = dict(ES_COSTS)
    m2, _ = eval_gate.apply_killzone_filter(m, "SB_London", oos_path=str(oos))
    by5 = {c.name: c for c in eval_gate.evaluate(m2, profile="v5", cost_model=ES_COSTS)}
    by4 = {c.name: c for c in eval_gate.evaluate(m2, profile="v4", cost_model=ES_COSTS)}
    chk = "expectancy_R@1.0R(per-kz)>=0.05R"
    assert not by5[chk].ok and by5[chk].value < 0.05
    assert by4[chk].ok and by4[chk].value >= 0.05
    # per-killzone sized cells scale too (AM 0.388 -> 0.00388 < 0.05R)
    assert not by5["per_kz_expectancy.SB_AM@1.0R(exp>=0.05R,ci>0)"].ok


def test_v5_accepted_everywhere_profiles_are_parsed(tmp_path, capsys):
    """'v5' is accepted by evaluate(), run_p_value (sized gated row when present, else
    unit), the CLI --profile choices, --matrix mode (N=M check + per-run lines) and
    render()'s title/INSUFFICIENT tag (ADR-0017)."""
    m = _v4_fixture()
    checks = eval_gate.evaluate(m, profile="v5", cost_model=ES_COSTS)
    assert any(c.name.startswith("trading_ext.") or c.name == "trading_metrics_ext" for c in checks)
    p, src = eval_gate.run_p_value(m, "v5")
    assert src == "cost_sweep[1.0R].expectancy_ci"
    out = eval_gate.render(checks, "FIXTURE", profile="v5")
    assert out.startswith("EVAL GATE v5 (v4 checks + trading ext on SIZED returns ret_R*size — ADR-0017)")
    assert "ADR-0017" in out.splitlines()[-1]

    # CLI end-to-end on a SIZED parquet: note says v5 gates the sized rows
    oos = _synthetic_oos_parquet_sized(tmp_path, 2.0)
    mm = passing_metrics_v2()
    mm["cost_model"] = dict(ES_COSTS)
    pth = write(tmp_path, mm)
    costs = tmp_path / "costs.json"
    costs.write_text(json.dumps(ES_COSTS))
    rc = eval_gate.main(
        [str(pth), "--profile", "v5", "--costs", str(costs), "--exclude-killzones", "SB_London",
         "--oos", str(oos)]
    )
    out = capsys.readouterr().out
    assert rc in (0, 1)
    assert "EVAL GATE v5" in out
    assert "profile v5 (ADR-0017): trading blocks gated on SIZED returns ret_R*size" in out

    # CLI on the UNIT parquet: note says size treated as 1
    oos_u = _synthetic_oos_parquet(tmp_path)
    rc = eval_gate.main(
        [str(pth), "--profile", "v5", "--costs", str(costs), "--exclude-killzones", "SB_London",
         "--oos", str(oos_u)]
    )
    out = capsys.readouterr().out
    assert rc in (0, 1)
    assert "size treated as 1; v5 gates the UNIT trading rows" in out

    # matrix mode with v5: N=M check runs, per-run lines carry the profile
    runs = [_write_v2_run(tmp_path, f"run-{n}") for n in "abc"]
    matrix = tmp_path / "matrix.json"
    matrix.write_text(json.dumps({"runs": [str(r) for r in runs]}))
    rc = eval_gate.main(["--matrix", str(matrix), "--profile", "v5", "--costs", str(costs)])
    out = capsys.readouterr().out
    assert rc in (0, 1)
    assert "profile v5" in out and "DSR N=M CHECK: M=3" in out and "-> OK" in out
