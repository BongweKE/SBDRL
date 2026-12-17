"""Tests for the week-8 packaged advisor (src/sbdrl/advisor.py, ADR-0010).

- run mode: load_run_advice re-emits per-event advice with correct tiers
  (A acted / B watch / C abstain), exact conformal set on acted rows, sound superset
  otherwise, killzone filter, and a provenance block carrying PR-AUC/coverage/ECE/PBO/DSR
  + the edge-gate verdict (synthetic run FAILs the gate — the honest week-7 finding).
- bar mode: advise_bars scores killzone bars with a saved joblib bundle under the SAME
  act rule; outside-killzone bars abstain (tier C) when emitted.
- model card: render_run_model_card fills docs/model-card-template.md and contains the
  gate verdict.
- CLI smoke: `sbdrl advise --run-dir` and `sbdrl model-card --run-dir` via CliRunner.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from sbdrl.advisor import (
    HONEST_FINDING,
    AdviceSheet,
    advise_bars,
    build_model_card_context,
    gate_verdict,
    load_run_advice,
    render_run_model_card,
    summarize_provenance,
)
from sbdrl.cli import app
from sbdrl.config import REPO_ROOT
from sbdrl.models.calibration import ConformalAdvisor, proba3

RUNNER = CliRunner()


def _synthetic_metrics() -> dict:
    """A week-7-style honest metrics.json: the edge gate FAILs (no edge on SPX CFD)."""
    return {
        "run_id": "gbm-v6-test-0000000-20261216-000000",
        "git_sha": "0000000",
        "dataset_revision": "h0d4r1/SPX@283f84cfd31abd344a9899ec5efdba2f3660f902",
        "n_events": 1155,
        "n_folds": 96,
        "base_rate_win": 0.379,
        "oos_classification": {
            "pr_auc": 0.368,
            "pr_auc_ci": [0.331, 0.405],
            "brier": 0.244,
            "brier_base_rate": 0.235,
            "ece": 0.046,
            "mcc": -0.023,
            "base_rate": 0.379,
        },
        "per_killzone": {
            kz: {
                "n": 300,
                "base_rate": 0.38,
                "pr_auc": 0.364,
                "pr_auc_ci_lower": 0.30,
                "brier": 0.24,
                "ece": 0.05,
                "mcc": 0.0,
            }
            for kz in ("SB_London", "SB_AM", "SB_PM")
        },
        "overfit": {"pbo": 0.42, "n_configs": 500, "dsr_corrected": 0.21, "n_trials": 12},
        "oos_trading": {"n": 855, "n_trades": 17, "cum_R": -2.9, "expectancy_R": -0.171},
        "acted_rule": {"n_trades": 17, "act_rate": 0.0199, "n_events_oos": 855},
        "tuning": {"mode": "pooled", "alpha": 0.2, "p_thresh": 0.6},
        "conformal_coverage_oos": 0.74,
        "conformal_coverage_oos_per_killzone": {"SB_AM": 0.73, "SB_London": 0.78, "SB_PM": 0.72},
        "cost_sweep": [
            {
                "cost_R": 0.1,
                "n_trades": 17,
                "cum_R": -2.9,
                "expectancy_R": -0.171,
                "expectancy_ci": [-0.31, -0.03],
                "expectancy_ci_lower": -0.31,
            }
        ],
        "positive_year_fraction": 0.3,
        "act_rule": "conformal singleton {win} AND p_cal >= p_thresh",
    }


def _synthetic_run_dir(tmp_path: Path) -> Path:
    run_dir = tmp_path / "runs" / "gbm-v6-test-0000000-20261216-000000"
    (run_dir / "artifacts").mkdir(parents=True)
    (run_dir / "config.json").write_text(
        json.dumps(
            {
                "exp": "gbm-v6-test",
                "tuned_alpha": 0.2,
                "tuned_p_thresh": 0.6,
                "flat_mass": 0.0,
                "mondrian": True,
                "dataset_revision": "h0d4r1/SPX@283f84cfd31abd344a9899ec5efdba2f3660f902",
            }
        )
    )
    (run_dir / "metrics.json").write_text(json.dumps(_synthetic_metrics()))
    idx = pd.DatetimeIndex(
        [
            "2024-01-02 15:10:00+00:00",  # acted (tier A)
            "2024-01-02 15:20:00+00:00",  # p_cal >= thresh, not acted -> tier B
            "2024-01-03 08:10:00+00:00",  # below thresh -> tier C (SB_London)
        ],
        name="utc",
    )
    oos = pd.DataFrame(
        {
            "y": [1.0, 0.0, 1.0],
            "proba_raw": [0.75, 0.66, 0.40],
            "proba_cal": [0.80, 0.70, 0.40],
            "act": [True, False, False],
            "pos": [1.0, 0.0, 0.0],
            "conformal_covered": [1.0, 1.0, 0.0],
            "fold": [0, 0, 1],
            "direction": [1, -1, 1],
            "ret_R": [2.0, -1.0, 2.0],
            "killzone": ["SB_AM", "SB_AM", "SB_London"],
        },
        index=idx,
    )
    oos.to_parquet(run_dir / "artifacts" / "oos_predictions.parquet")
    return run_dir


# ---- run mode ---------------------------------------------------------------


def test_load_run_advice_tiers_and_schema(tmp_path):
    run_dir = _synthetic_run_dir(tmp_path)
    sheet = load_run_advice(run_dir)
    assert isinstance(sheet, AdviceSheet) and sheet.mode == "run"
    adv = sheet.advice
    assert adv.index.name == "timestamp"
    assert list(adv.columns) == [
        "killzone",
        "direction",
        "p_raw",
        "p_cal",
        "conformal_set",
        "acted",
        "tier",
    ]
    assert len(adv) == 3
    a, b, c = adv.iloc[0], adv.iloc[1], adv.iloc[2]
    # tier A: acted -> singleton {win} set, direction = event direction
    assert a["tier"] == "A" and a["acted"] and a["conformal_set"] == [1] and a["direction"] == 1
    assert a["p_cal"] == pytest.approx(0.80) and a["p_raw"] == pytest.approx(0.75)
    # tier B: p_cal >= p_thresh (0.6) but not acted -> sound superset (flat_mass=0 -> [-1, 1])
    assert (
        b["tier"] == "B"
        and not b["acted"]
        and b["conformal_set"] == [-1, 1]
        and b["direction"] == 0
    )
    # tier C: below threshold -> abstain
    assert c["tier"] == "C" and not c["acted"] and c["killzone"] == "SB_London"
    assert sheet.tier_counts() == {"A": 1, "B": 1, "C": 1}


def test_load_run_advice_killzone_filter(tmp_path):
    run_dir = _synthetic_run_dir(tmp_path)
    sheet = load_run_advice(run_dir, killzone="SB_AM")
    assert len(sheet.advice) == 2
    assert set(sheet.advice["killzone"]) == {"SB_AM"}
    assert sheet.provenance["killzone_filter"] == "SB_AM"


def test_load_run_advice_provenance_carries_gate_fail(tmp_path):
    run_dir = _synthetic_run_dir(tmp_path)
    sheet = load_run_advice(run_dir)
    prov = sheet.provenance
    # confidence metrics summary is present
    assert prov["pr_auc"] == pytest.approx(0.368)
    assert prov["ece"] == pytest.approx(0.046)
    assert prov["conformal_coverage_oos"] == pytest.approx(0.74)
    assert prov["pbo"] == pytest.approx(0.42)
    assert prov["dsr_corrected"] == pytest.approx(0.21)
    assert prov["n_trades"] == 17
    assert prov["tuned_p_thresh"] == pytest.approx(0.6)
    # the honest gate result: FAIL, and the finding is attached
    assert prov["gate"]["passed"] is False
    assert prov["gate"]["n_total"] > 0 and prov["gate"]["failed_checks"]
    assert "no statistically solid ranking edge" in prov["honest_finding"]
    # gate_verdict agrees with the gate script itself
    metrics = json.loads((run_dir / "metrics.json").read_text())
    assert gate_verdict(metrics)["passed"] is False
    assert (
        summarize_provenance(metrics, json.loads((run_dir / "config.json").read_text()))["gate"][
            "passed"
        ]
        is False
    )


def test_advice_sheet_to_parquet_writes_sidecar(tmp_path):
    run_dir = _synthetic_run_dir(tmp_path)
    sheet = load_run_advice(run_dir)
    out = tmp_path / "advice.parquet"
    advice_path, prov_path = sheet.to_parquet(out)
    assert advice_path.exists() and prov_path.name == "advice.provenance.json"
    back = pd.read_parquet(advice_path)
    assert len(back) == 3 and list(back["tier"]) == ["A", "B", "C"]
    prov = json.loads(prov_path.read_text())
    assert prov["gate"]["passed"] is False


# ---- bar mode ----------------------------------------------------------------


class _DummyModel:
    """predict_proba reads the probability straight from the first feature column."""

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        p = np.asarray(X.iloc[:, 0], dtype=float)
        return np.column_stack([1.0 - p, p])


def _synthetic_bar_bundle(tmp_path: Path) -> Path:
    import joblib

    # conformal fit: scores [0.2, 0.3] -> q_hat = 0.3 -> set threshold 1 - q_hat = 0.7
    conf = ConformalAdvisor(alpha=0.1).fit(proba3(np.array([0.8, 0.3]), 0.0), np.array([1, -1]))
    bundle = {"models": [_DummyModel()], "feature_cols": ["f1"], "conformal": conf, "p_thresh": 0.5}
    path = tmp_path / "models" / "exp" / "model.pkl"
    path.parent.mkdir(parents=True)
    joblib.dump(bundle, path)
    return path


def _synthetic_features(tmp_path: Path) -> Path:
    idx = pd.DatetimeIndex(
        [
            "2024-01-02 15:00:00+00:00",  # SB_AM, fvg_bull, p=0.9 -> tier A
            "2024-01-02 15:05:00+00:00",  # SB_AM, no fvg, p=0.65 -> tier B
            "2024-01-02 15:10:00+00:00",  # SB_AM, p=0.4 -> tier C
            "2024-01-02 18:00:00+00:00",  # outside killzones
        ],
        name="utc",
    )
    feats = pd.DataFrame(
        {
            "f1": [0.9, 0.65, 0.4, 0.9],
            "SB_London": [0, 0, 0, 0],
            "SB_AM": [1, 1, 1, 0],
            "SB_PM": [0, 0, 0, 0],
            "In_SB_Window": [1, 1, 1, 0],
            "fvg_bull": [1, 0, 0, 0],
            "fvg_bear": [0, 0, 0, 0],
        },
        index=idx,
    )
    path = tmp_path / "features.parquet"
    feats.to_parquet(path)
    return path


def test_advise_bars_tiers_and_abstain_outside(tmp_path):
    feats = _synthetic_features(tmp_path)
    bundle = _synthetic_bar_bundle(tmp_path)
    sheet = advise_bars(feats, bundle, include_outside=True)
    adv = sheet.advice
    assert sheet.mode == "bars"
    assert len(adv) == 4  # include_outside keeps the outside bar as an abstain row
    tiers = list(adv["tier"])
    assert tiers == ["A", "B", "C", "C"]
    a = adv.iloc[0]
    assert a["acted"] and a["conformal_set"] == [1] and a["direction"] == 1  # fvg_bull -> long
    assert a["p_cal"] == pytest.approx(0.9)  # no calibrator in bundle -> p_cal == p_raw
    out = adv.iloc[3]
    assert not out["acted"] and out["direction"] == 0 and np.isnan(out["p_cal"])
    assert sheet.provenance["n_scored_bars"] == 3
    assert sheet.provenance["has_conformal"] is True
    assert "no statistically solid ranking edge" in sheet.provenance["honest_finding"]


def test_advise_bars_default_drops_outside_and_killzone_filter(tmp_path):
    feats = _synthetic_features(tmp_path)
    bundle = _synthetic_bar_bundle(tmp_path)
    sheet = advise_bars(feats, bundle)
    assert len(sheet.advice) == 3  # outside bar not emitted by default
    sheet_am = advise_bars(feats, bundle, killzone="SB_AM")
    assert len(sheet_am.advice) == 3
    sheet_pm = advise_bars(feats, bundle, killzone="SB_PM")
    assert len(sheet_pm.advice) == 0


def test_advise_bars_without_conformal_abstains(tmp_path):
    import joblib

    feats = _synthetic_features(tmp_path)
    bundle = {"models": [_DummyModel()], "feature_cols": ["f1"], "p_thresh": 0.5}
    path = tmp_path / "models" / "exp" / "bare.pkl"
    path.parent.mkdir(parents=True)
    joblib.dump(bundle, path)
    sheet = advise_bars(feats, path)
    # no conformal in the bundle -> no singleton can be certified -> nothing acts
    assert not sheet.advice["acted"].any()
    assert set(sheet.advice["tier"]) <= {"B", "C"}
    assert sheet.provenance["has_conformal"] is False


# ---- model card ---------------------------------------------------------------


def test_model_card_contains_gate_verdict(tmp_path):
    run_dir = _synthetic_run_dir(tmp_path)
    template = REPO_ROOT / "docs" / "model-card-template.md"
    text = render_run_model_card(run_dir, template)
    assert "FAIL" in text  # gate verdict rendered
    assert "gbm-v6-test-0000000-20261216-000000" in text
    assert "0.3680" in text  # pr_auc
    assert "no statistically solid ranking edge" in text
    ctx = build_model_card_context(run_dir, template)
    assert ctx["gate_verdict"] == "FAIL"
    assert ctx["gate_failed_checks"]
    assert "SB_AM" in ctx["per_killzone_table"]
    assert HONEST_FINDING == ctx["honest_finding"]


# ---- CLI smoke -----------------------------------------------------------------


def test_cli_advise_and_model_card_smoke(tmp_path):
    run_dir = _synthetic_run_dir(tmp_path)
    out = tmp_path / "advice.parquet"
    res = RUNNER.invoke(app, ["advise", "--run-dir", str(run_dir), "--out", str(out)])
    assert res.exit_code == 0, res.output
    assert out.exists() and out.with_suffix(".provenance.json").exists()
    assert "FAIL" in res.output  # honest gate verdict printed
    assert "tiers=" in res.output

    res = RUNNER.invoke(
        app, ["advise", "--run-dir", str(run_dir), "--killzone", "SB_AM", "--out", str(out)]
    )
    assert res.exit_code == 0, res.output
    assert pd.read_parquet(out).shape[0] == 2

    res = RUNNER.invoke(
        app, ["model-card", "--run-dir", str(run_dir), "--out", str(tmp_path / "card.md")]
    )
    assert res.exit_code == 0, res.output
    card = (tmp_path / "card.md").read_text()
    assert "FAIL" in card and "model card" in card.lower()
    # default writes into the run dir
    res = RUNNER.invoke(app, ["model-card", "--run-dir", str(run_dir)])
    assert res.exit_code == 0, res.output
    assert (run_dir / "model_card.md").exists()

    # bar mode via CLI
    feats = _synthetic_features(tmp_path)
    bundle = _synthetic_bar_bundle(tmp_path)
    res = RUNNER.invoke(
        app,
        [
            "advise",
            "--features",
            str(feats),
            "--model",
            str(bundle),
            "--out",
            str(tmp_path / "bars.parquet"),
        ],
    )
    assert res.exit_code == 0, res.output
    assert len(pd.read_parquet(tmp_path / "bars.parquet")) == 3

    # missing both modes -> usage error
    res = RUNNER.invoke(app, ["advise"])
    assert res.exit_code != 0


# ---- W13 (ROUND13): --killzones list filter + filtered provenance expectancy -------


def test_resolve_killzones_helper():
    from sbdrl.advisor import _resolve_killzones

    assert _resolve_killzones(None, None) is None
    assert _resolve_killzones("SB_AM", None) == ["SB_AM"]
    assert _resolve_killzones(None, "SB_AM,SB_PM") == ["SB_AM", "SB_PM"]
    assert _resolve_killzones("SB_AM", ["SB_PM", "SB_AM"]) == ["SB_AM", "SB_PM"]
    assert _resolve_killzones(None, "") is None


def test_es_killzone_recommendation_constants():
    """ROUND13: London is a no-trade zone on ES at realistic cost (1.2R); ES runs
    should advise --killzones SB_AM,SB_PM."""
    from sbdrl.advisor import ES_NO_TRADE_KILLZONES, ES_RECOMMENDED_KILLZONES

    assert ES_NO_TRADE_KILLZONES == ("SB_London",)
    assert set(ES_RECOMMENDED_KILLZONES) == {"SB_AM", "SB_PM"}
    assert not set(ES_RECOMMENDED_KILLZONES) & set(ES_NO_TRADE_KILLZONES)


def test_load_run_advice_killzones_list_filter_and_filtered_provenance(tmp_path):
    run_dir = _synthetic_run_dir(tmp_path)
    sheet = load_run_advice(run_dir, killzones="SB_AM,SB_PM")
    assert set(sheet.advice["killzone"]) <= {"SB_AM", "SB_PM"}
    assert len(sheet.advice) == 2  # the SB_London row is dropped
    prov = sheet.provenance
    assert prov["killzones_filter"] == ["SB_AM", "SB_PM"]
    fp = prov["filtered_expectancy"]
    assert fp["killzones"] == ["SB_AM", "SB_PM"]
    assert fp["n_events_oos_total"] == 3 and fp["n_events_oos_filtered"] == 2
    # headline provenance fields are replaced by the FILTERED values; unfiltered kept
    assert prov["n_trades"] == fp["at_run_cost"]["n_trades"] == 1  # only the acted SB_AM row
    assert prov["expectancy_R"] == pytest.approx(2.0)  # ret_R=2.0 at cost 0 (config has no cost)
    assert prov["unfiltered"]["n_trades"] == 17
    # synthetic metrics carry no cost_model -> no realistic-cost block
    assert "at_realistic_cost_R" not in fp
    # per-killzone breakdown of the filtered acted set
    assert set(fp["per_killzone"]) == {"SB_AM"}


def test_load_run_advice_filtered_provenance_at_realistic_cost(tmp_path):
    """With a cost_model in metrics.json the filtered provenance also carries the
    realistic per-killzone cost block (gate cost_sweep[1.0] semantics, dpos=|pos|)."""
    run_dir = _synthetic_run_dir(tmp_path)
    m = json.loads((run_dir / "metrics.json").read_text())
    m["cost_model"] = {"SB_AM": 0.112, "SB_PM": 0.125, "SB_London": 1.2}
    (run_dir / "metrics.json").write_text(json.dumps(m))
    sheet = load_run_advice(run_dir, killzones=["SB_AM", "SB_PM"])
    fp = sheet.provenance["filtered_expectancy"]
    assert "at_realistic_cost_R" in fp
    assert set(fp["at_realistic_cost_R_per_killzone"]) == {"SB_AM"}  # only AM has an acted row
    am = fp["at_realistic_cost_R_per_killzone"]["SB_AM"]
    assert am["expectancy_R"] == pytest.approx(2.0 - 0.112)  # one round trip at 0.112R
    assert am["cost_R"]["per_killzone_multiplier"] == 1.0
    assert fp["blended_cost_R"] == pytest.approx(0.112)
    # single --killzone still works and is equivalent
    sheet1 = load_run_advice(run_dir, killzone="SB_AM")
    assert sheet1.provenance["killzones_filter"] == ["SB_AM"]
    assert len(sheet1.advice) == 2


def test_advise_bars_killzones_list_filter(tmp_path):
    feats = _synthetic_features(tmp_path)
    bundle = _synthetic_bar_bundle(tmp_path)
    sheet = advise_bars(feats, bundle, killzones="SB_AM,SB_PM")
    assert len(sheet.advice) == 3  # the 3 SB_AM bars; outside bar not emitted
    assert set(sheet.advice["killzone"]) == {"SB_AM"}
    assert sheet.provenance["killzones_filter"] == ["SB_AM", "SB_PM"]
    assert sheet.provenance["n_scored_bars"] == 3
    # a killzone with no bars -> empty sheet
    sheet_lon = advise_bars(feats, bundle, killzones="SB_London")
    assert len(sheet_lon.advice) == 0
    assert sheet_lon.provenance["n_scored_bars"] == 0


def test_cli_advise_killzones_and_train_min_act_rate(tmp_path):
    run_dir = _synthetic_run_dir(tmp_path)
    out = tmp_path / "advice_kz.parquet"
    res = RUNNER.invoke(
        app,
        ["advise", "--run-dir", str(run_dir), "--killzones", "SB_AM,SB_PM", "--out", str(out)],
    )
    assert res.exit_code == 0, res.output
    adv = pd.read_parquet(out)
    assert set(adv["killzone"]) == {"SB_AM"}
    prov = json.loads(out.with_suffix(".provenance.json").read_text())
    assert prov["killzones_filter"] == ["SB_AM", "SB_PM"]
    assert "filtered_expectancy" in prov
    assert prov["filtered_expectancy"]["n_events_oos_total"] == 3

    # W13: train exposes --min-act-rate (passthrough to train_advisor, default 0.10)
    res = RUNNER.invoke(app, ["train", "--help"])
    assert res.exit_code == 0, res.output
    assert "--min-act-rate" in res.output
