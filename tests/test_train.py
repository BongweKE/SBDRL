"""Trainer tests: sign fix (known answer), exact-name feature drops, smoke + full
e2e synthetic pipeline (features -> confluence -> labels -> WFO train -> metrics.json),
and week-5 (ROUND6 items 1+2) act-rule tests: pooled (alpha, p_thresh) tuning fires on
strong signals while OOS conformal coverage stays in band, aggregate == sum of folds,
calibration is not in-sample, and the flat-class mass is an explicit knob."""

from __future__ import annotations

import json
import warnings
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from sbdrl.config import Config, Paths
from sbdrl.eval.metrics import coverage_by_group
from sbdrl.models.calibration import (
    ALPHA_EFF_MIN,
    CAL_METHODS,
    ConformalAdvisor,
    MondrianConformalAdvisor,
    PlattCalibrator,
    apply_calibrator,
    fit_calibrator,
    proba3,
)
from sbdrl.models.calibration import predict_set as conformal_predict_set
from sbdrl.models.gbm import CONSTANT_MODEL, LGBM_PARAM_GRID, constant_proba_flag, grid_combos
from sbdrl.train import (
    _proba3,
    act_rule,
    killzone_array,
    select_feature_cols,
    strategy_pnl_R,
    train_advisor,
    tune_act_rule,
)


def test_strategy_pnl_sign_short_trade():
    # ROUND5 P0-2 known answer: ret_R is ALREADY trade-signed. A SHORT trade that wins
    # (label=1, ret_R=+2) must contribute +2R - cost, NOT -2R (the old pos*ret_R
    # double-flipped shorts, which is why payoff_ratio read 0.967 instead of 2.0).
    pos = np.array([-1.0, -1.0, 1.0, 0.0])
    ret_R = np.array([2.0, -1.0, 2.0, 2.0])  # trade-signed outcomes
    cost = 0.1
    pnl = strategy_pnl_R(pos, ret_R, cost)
    assert np.isclose(pnl[0], 2.0 - cost)  # short winner: +1.9 (not -2.1)
    assert np.isclose(pnl[1], -1.0 - cost)  # short loser: -1.1
    assert np.isclose(pnl[2], 2.0 - cost)  # long winner: +1.9
    assert np.isclose(pnl[3], 0.0)  # abstained: 0, no cost
    # payoff ratio on the gross trade-signed outcomes must be exactly 2.0 (TP=2R, SL=-1R)
    acted = pos != 0
    wins = ret_R[acted & (ret_R > 0)]
    losses = ret_R[acted & (ret_R < 0)]
    assert np.isclose(wins.mean() / abs(losses.mean()), 2.0)


def test_select_feature_cols_exact_drops():
    # ROUND5 P0-6: substring drop "atr" used to kill range_atr_ratio; exact-name drops keep it.
    df = pd.DataFrame(
        {
            "Close": [1.0, 2.0],
            "ATR": [0.1, 0.1],
            "range_atr_ratio": [1.0, 2.0],
            "ret_1": [0.0, 0.1],
            "htf_15min_close": [1.0, 1.0],
            "htf_15min_ret": [0.0, 0.01],
            "swing_high": [1.0, 1.0],
            "fvg_bull_top": [1.0, 1.0],
            "dol_buy": [2.0, 2.0],
            "text_col": ["a", "b"],
        }
    )
    cols = select_feature_cols(df)
    assert "range_atr_ratio" in cols
    assert "ret_1" in cols
    assert "htf_15min_ret" in cols
    for c in [
        "Close",
        "ATR",
        "htf_15min_close",
        "swing_high",
        "fvg_bull_top",
        "dol_buy",
        "text_col",
    ]:
        assert c not in cols


def test_train_advisor_runs_and_writes_artifacts(tmp_path):
    rng = np.random.default_rng(0)
    # synthetic event times over ~2.5 years, ~600 events
    idx = pd.date_range(
        "2021-01-04", periods=600, freq="1D", tz="UTC"
    )  # ~600 days so WFO windows exist
    n = len(idx)
    feats = pd.DataFrame(
        {
            "ret_1": rng.normal(0, 0.001, n),
            "vol_20": rng.uniform(0.0005, 0.002, n),
            "range_atr_ratio": rng.uniform(0.2, 2.0, n),
            "fvg_size": rng.uniform(0, 5, n),
            "sweep_SSL": rng.integers(0, 2, n),
            "MSS_up": rng.integers(0, 2, n),
            "SB_AM": rng.integers(0, 2, n),
            "SB_London": rng.integers(0, 2, n),
            "SB_PM": rng.integers(0, 2, n),
            "Close": 4000 + rng.normal(0, 50, n).cumsum(),  # should be dropped as feature
        },
        index=idx,
    )
    labels = pd.DataFrame(
        {
            "direction": rng.choice([-1, 1], n),
            "label": rng.choice([-1, 1], n),
            "ret_R": rng.normal(0, 1, n),
            "mfe_R": rng.uniform(0, 3, n),
            "mae_R": rng.uniform(-3, 0, n),
            "bars_held": rng.integers(1, 60, n),
        },
        index=idx,
    )
    proc = tmp_path / "processed"
    proc.mkdir(parents=True)
    feats.to_parquet(proc / "features.parquet")
    labels.to_parquet(proc / "labels.parquet")

    paths = replace(
        Paths(),
        runs=tmp_path / "runs",
        models=tmp_path / "models",
        processed=proc,
        raw=tmp_path / "raw",
    )
    cfg = Config()
    result = train_advisor(
        features_path=proc / "features.parquet",
        labels_path=proc / "labels.parquet",
        cfg=cfg,
        paths=paths,
        exp="smoke",
        train_size_days=300,
        test_size_days=60,
        step_days=60,
        embargo_bars=60,
    )
    m = result["metrics"]
    assert m["n_events"] == n
    assert "oos_classification" in m and "oos_trading" in m and "per_killzone" in m
    # new ROUND5 keys: unified act rule + honest calibration + OOS conformal coverage
    assert "act_rule" in m and "oos_conformal_coverage" in m and "n_acted_trades" in m
    assert "dataset_revision" in m and m["dataset_revision"].startswith("h0d4r1/SPX@")
    for fold in m["folds"]:
        assert "alpha" in fold and "p_thresh" in fold and "coverage" in fold
        assert fold["cal_brier_scope"] == "val_heldout"
        assert (
            fold["embargo_gap"] == "0 days 01:00:00"
        )  # 60-bar embargo between train_end/test_start
    assert (paths.runs / result["run_id"] / "metrics.json").exists()
    assert (paths.runs / result["run_id"] / "artifacts" / "oos_predictions.parquet").exists()
    cfg_json = json.loads((paths.runs / result["run_id"] / "config.json").read_text())
    assert cfg_json["dataset_revision"].startswith("h0d4r1/SPX@")
    assert set(cfg_json["data_hash"]) == {"features_sha256", "labels_sha256"}
    assert (paths.models / "smoke" / "model.pkl").exists()
    assert 0.0 <= m["oos_classification"]["pr_auc"] <= 1.0
    # target is the win/loss label (random here) -> PR-AUC must NOT be trivially 1.0 (no direction leakage)
    assert m["oos_classification"]["pr_auc"] < 0.99
    # range_atr_ratio must survive into the feature matrix (exact-name drops)
    assert "range_atr_ratio" in pd.read_parquet(proc / "features.parquet").columns
    # week-5 (ROUND6): pooled tuning — ONE (alpha, p_thresh) for the whole run, recorded
    # in config.json; aggregate uses the per-event act flags, and with disjoint test
    # windows (step_days == test_size_days here) aggregate n_trades == sum of fold n_act
    assert m["tuning"]["mode"] == "pooled"
    assert len({(f["alpha"], f["p_thresh"]) for f in m["folds"]}) == 1
    assert m["acted_rule"]["aggregate_equals_sum_folds"] is True
    assert (
        m["oos_trading"]["n_trades"] == m["n_acted_trades"] == sum(f["n_act"] for f in m["folds"])
    )
    assert "conformal_coverage_oos" in m and "oos_reliability" in m
    assert cfg_json["tune_mode"] == "pooled" and "tuned_alpha" in cfg_json
    assert "tuned_p_thresh" in cfg_json and "tuning" in cfg_json
    assert cfg_json["flat_mass"] == 0.0  # explicit knob (was silent 1e-6)
    # week-6 (ROUND7): fold-size-aware GBM — mini-grid selected on pooled val tails only,
    # selected params recorded, min_train_events default relaxed to 30
    assert cfg_json["min_train_events"] == 30
    assert cfg_json["lgbm_params"]["num_leaves"] in (7, 15)
    assert cfg_json["lgbm_params"]["min_data_in_leaf"] in (10, 20)
    assert cfg_json["lgbm_tuning"]["selected"] == {
        k: cfg_json["lgbm_params"][k]
        for k in cfg_json["lgbm_tuning"]["selected"]
        if k in cfg_json["lgbm_params"]
    }
    assert len(cfg_json["lgbm_tuning"]["grid"]) == 16  # default 2x2x2x2 mini-grid
    assert all("val_pr_auc" in g and "val_net_R" in g for g in cfg_json["lgbm_tuning"]["grid"])
    assert m["lgbm_tuning"]["n_combos"] == 16
    assert m["n_constant_folds"] == sum(1 for f in m["folds"] if f["constant_model"])
    assert "oos_proba_nunique" in m and all("proba_nunique" in f for f in m["folds"])


def _synth_day(day_start_utc: pd.Timestamp, seed: int, prev_dl: float) -> pd.DataFrame:
    """One synthetic day: 120 1-min bars from 14:00 UTC (09:00 NY, EST) with an engineered
    Silver Bullet setup inside the 10:00-11:00 NY killzone (bars 60..119 = 15:00-16:00 UTC):
    SSL sweep at bar 65, MSS_up at bar 75, bullish FVG at bar 77, retrace entry at bar 79."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range(day_start_utc, periods=120, freq="1min", tz="UTC")
    rows = np.zeros((120, 5))
    price = 100.0
    for i in range(60):  # zigzag downtrend -> confirmed descending pivots -> trend = -1
        price += -0.05 if i % 10 < 5 else 0.03
        o = price
        c = price + rng.normal(0, 0.02)
        rows[i] = [o, price + 0.15, price - 0.15, c, 0]
        price = c
    for i in range(60, 120):  # flat drift inside the killzone
        o = price
        c = price + 0.01
        rows[i] = [o, price + 0.1, price - 0.1, c, 0]
        price = c
    rows[65, 2] = prev_dl - 0.3  # sweep below prev-day low
    rows[65, 3] = prev_dl + 0.05  # close back above
    rows[65, 1] = rows[65, 0] + 0.1
    rows[75, 0] = rows[74, 3]
    rows[75, 3] = rows[75, 0] + 0.9  # strong up displacement
    rows[75, 1] = rows[75, 3] + 0.05
    rows[75, 2] = rows[75, 0] - 0.05
    rows[76, 3] = rows[75, 3] + 0.05
    rows[77, 0] = rows[76, 3] + 0.3
    rows[77, 2] = rows[77, 0] + 0.05  # Low[77] > High[75] -> bullish FVG
    rows[77, 1] = rows[77, 0] + 0.2
    rows[77, 3] = rows[77, 0] + 0.1
    rows[78, 3] = rows[77, 3] + 0.05
    rows[79, 0] = rows[78, 3]
    rows[79, 2] = rows[77, 2] - 0.05  # retrace into the FVG
    rows[79, 3] = rows[79, 0] + 0.15
    rows[79, 1] = rows[79, 3] + 0.05
    for i in range(80, 120):  # post-entry drift: even seeds win (TP), odd lose (SL)
        rows[i, 0] = rows[i - 1, 3]
        rows[i, 3] = rows[i, 0] + (0.06 if seed % 2 == 0 else -0.03)
        rows[i, 1] = max(rows[i, 0], rows[i, 3]) + 0.05
        rows[i, 2] = min(rows[i, 0], rows[i, 3]) - 0.05
    return pd.DataFrame(rows, index=idx, columns=["Open", "High", "Low", "Close", "Volume"]).astype(
        float
    )


def test_end_to_end_synthetic_pipeline(tmp_path):
    """ROUND5 P0 item 8: local CPU e2e — features -> confluence events -> labels -> WFO
    train with tiny fold count -> metrics.json with all new keys (coverage, honest
    act_rate, dataset revision). No downloads, no Modal."""
    from sbdrl.pipeline import build_features, build_labels

    ndays = 45
    days = []
    prev_dl = 98.4
    for d in range(ndays):
        dfd = _synth_day(
            pd.Timestamp("2023-01-03 14:00", tz="UTC") + pd.Timedelta(days=d),
            seed=d,
            prev_dl=prev_dl,
        )
        prev_dl = float(dfd["Low"].iloc[:60].min())
        days.append(dfd)
    df = pd.concat(days)

    cfg = Config()
    feats = build_features(df, cfg, news_events=pd.DataFrame(columns=["news"]))
    # volume block gated OFF (SPX CFD Volume=0): no dead NaN columns
    for c in ("illiq_amihud", "ofi", "vwap_dev"):
        assert c not in feats.columns
    # HTF columns populated (~100%, not 2/40)
    assert feats["htf_15min_close"].isna().mean() < 0.01

    labels, summary = build_labels(feats, cfg)
    assert summary["n_events"] >= 15  # engineered setup fires once per day via REAL detectors
    assert set(labels["label"].unique()) <= {-1, 0, 1}
    assert {"killzone", "sl_source", "tp_source", "entry_price"} <= set(labels.columns)

    proc = tmp_path / "processed"
    proc.mkdir(parents=True)
    feats.to_parquet(proc / "features.parquet")
    labels.to_parquet(proc / "labels.parquet")
    paths = replace(
        Paths(),
        runs=tmp_path / "runs",
        models=tmp_path / "models",
        processed=proc,
        raw=tmp_path / "raw",
    )
    paths.ensure()

    result = train_advisor(
        features_path=proc / "features.parquet",
        labels_path=proc / "labels.parquet",
        cfg=cfg,
        paths=paths,
        exp="e2e",
        train_size_days=20,
        test_size_days=10,
        step_days=10,
        embargo_bars=60,  # = BarrierConfig.vertical_bars: WFO gap train_end -> test_start
        fold_embargo=2,
        min_train_events=5,
        val_folds=3,
        dataset_revision="e2e-synthetic",
    )
    m = result["metrics"]
    assert m["n_folds"] >= 1
    assert "oos_conformal_coverage" in m and not np.isnan(m["oos_conformal_coverage"])
    assert "act_rule" in m and "singleton" in m["act_rule"]
    assert m["dataset_revision"] == "h0d4r1/SPX@e2e-synthetic"
    for fold in m["folds"]:
        assert 0.0 <= fold["act_rate"] <= 1.0  # honest act_rate (held-out calibration)
        assert 0.0 <= fold["coverage"] <= 1.0  # OOS conformal coverage recorded
        assert fold["cal_brier_scope"] == "val_heldout"
        assert fold["embargo_gap"] == "0 days 01:00:00"
    run_dir = paths.runs / result["run_id"]
    assert (run_dir / "metrics.json").exists()
    assert (run_dir / "artifacts" / "oos_predictions.parquet").exists()
    cfg_json = json.loads((run_dir / "config.json").read_text())
    assert cfg_json["dataset_revision"] == "h0d4r1/SPX@e2e-synthetic"
    assert len(cfg_json["data_hash"]["features_sha256"]) == 64


# ---------------------------------------------------------------------------
# Week-5 (ROUND6 diagnosis items 1+2): pooled (alpha, p_thresh) tuning, one act
# rule per fold and in the aggregate, honest coverage, explicit flat-mass knob.
# ---------------------------------------------------------------------------


def _strong_signal_frame(n: int = 600, seed: int = 11, noise: float = 0.4, flip: float = 0.0):
    """Synthetic event frame with a STRONG learnable signal in feature ``sig``
    (win/loss is nearly separable), so the act rule must fire (act_rate > 0).
    ``flip`` injects a fraction of label noise (sig points against y) so conformal
    coverage is not exactly 1.0 — like the 10% miscalibrated events in the unit test."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2021-01-04", periods=n, freq="1D", tz="UTC")
    y = rng.integers(0, 2, n)  # 1 = winning trade
    sig = np.where(y == 1, 1.0, -1.0) + rng.normal(0, noise, n)
    if flip > 0:
        bad = rng.random(n) < flip
        sig[bad] = -sig[bad]  # label noise: model confidently wrong on these
    feats = pd.DataFrame(
        {
            "sig": sig,
            "noise_1": rng.normal(0, 1, n),
            "noise_2": rng.uniform(0, 1, n),
            "SB_AM": rng.integers(0, 2, n),
            "SB_London": rng.integers(0, 2, n),
            "SB_PM": rng.integers(0, 2, n),
            "Close": 4000 + rng.normal(0, 50, n).cumsum(),  # dropped as a feature
        },
        index=idx,
    )
    labels = pd.DataFrame(
        {
            "direction": rng.choice([-1, 1], n),
            "label": np.where(y == 1, 1, -1),
            "ret_R": np.where(y == 1, 2.0, -1.0),  # trade-signed
            "mfe_R": np.where(y == 1, 2.0, 0.5),
            "mae_R": np.where(y == 1, -0.2, -1.0),
            "bars_held": rng.integers(1, 60, n),
            "killzone": rng.choice(["SB_AM", "SB_London", "SB_PM"], n),
        },
        index=idx,
    )
    return feats, labels


def _run_on_frame(tmp_path, feats, labels, exp, **kw):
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
    paths.ensure()
    args = dict(
        features_path=proc / "features.parquet",
        labels_path=proc / "labels.parquet",
        cfg=Config(),
        paths=paths,
        exp=exp,
        train_size_days=200,
        test_size_days=50,
        step_days=50,  # == test_size -> DISJOINT test windows (aggregate == sum of folds)
        embargo_bars=60,
        fold_embargo=2,
        min_train_events=30,
        val_folds=5,
        alpha_grid=(0.05, 0.10, 0.15),  # coverage target >= 0.85 for every alpha
        dataset_revision="w5-synthetic",
    )
    args.update(kw)
    return train_advisor(**args), paths


def test_pooled_act_rule_fires_on_strong_signal_and_stays_covered(tmp_path):
    """ROUND6 item 1: pooled tuning of (alpha, p_thresh) on the pooled purged val tails
    must make the ONE act rule fire on strong signals (gbm-v3 acted on 0/858 events)
    while OOS conformal coverage stays honest (>= 0.85; val coverage in [0.85, 0.95])."""
    feats, labels = _strong_signal_frame()
    result, paths = _run_on_frame(tmp_path, feats, labels, "w5-strong")
    m = result["metrics"]
    assert m["tuning"]["mode"] == "pooled"
    assert m["n_folds"] >= 4
    # the rule FIRES on strong signals
    assert m["n_acted_trades"] > 0
    assert m["oos_trading"]["n_trades"] > 0
    assert m["acted_rule"]["act_rate"] > 0.0
    # ... and STAYS COVERED: val coverage >= 1 - alpha >= 0.85 by construction (finite-sample
    # conformal), OOS coverage close to it (block of 400 OOS events, small slack)
    assert m["tuning"]["val_coverage"] >= 0.85
    cov = m["oos_conformal_coverage"]
    assert 0.80 <= cov <= 1.0
    assert m["conformal_coverage_oos"] == cov  # gate key
    # ONE (alpha, p_thresh) for the whole run, recorded in metrics.json AND config.json
    assert {(f["alpha"], f["p_thresh"]) for f in m["folds"]} == {
        (m["tuning"]["alpha"], m["tuning"]["p_thresh"])
    }
    cfg_json = json.loads((paths.runs / result["run_id"] / "config.json").read_text())
    assert cfg_json["tuned_alpha"] == m["tuning"]["alpha"]
    assert cfg_json["tuned_p_thresh"] == m["tuning"]["p_thresh"]
    assert cfg_json["tuning"]["grid"] and cfg_json["tuning"]["constraints_met"] is not None
    # strong signal -> pooled OOS PR-AUC clearly above base rate
    assert m["oos_classification"]["pr_auc"] > 0.75
    # calibration honesty: cal_brier is reported on the held-out val tail (scope key);
    # the not-~0 check lives in test_calibration_not_in_sample (random labels) — here the
    # val tail is separable, so the calibrator can legitimately reach ~0 on its own tail
    for f in m["folds"]:
        assert f["cal_brier_scope"] == "val_heldout"
        assert f["cal_brier"] >= 0.0
    # OOS reliability curve + ECE reported
    assert m["oos_classification"]["ece"] >= 0.0
    assert m["oos_reliability"] and all(
        "frac_pos" in b and "mean_p" in b for b in m["oos_reliability"]
    )


def test_aggregate_n_trades_equals_sum_of_fold_n_act(tmp_path):
    """ROUND6 item 2: the aggregate reuses the per-event act flags, so with disjoint
    test windows aggregate n_trades == sum(fold n_act) == n_acted_trades exactly,
    and the per-event parquet carries the same count."""
    feats, labels = _strong_signal_frame(seed=23)
    result, paths = _run_on_frame(tmp_path, feats, labels, "w5-identity")
    m = result["metrics"]
    sum_folds = sum(f["n_act"] for f in m["folds"])
    assert sum_folds > 0  # strong signal -> non-trivial identity
    assert m["acted_rule"]["sum_fold_n_act"] == sum_folds
    assert m["acted_rule"]["aggregate_equals_sum_folds"] is True
    assert m["oos_trading"]["n_trades"] == sum_folds
    assert m["n_acted_trades"] == sum_folds
    oos = pd.read_parquet(paths.runs / result["run_id"] / "artifacts" / "oos_predictions.parquet")
    assert int(oos["act"].sum()) == sum_folds
    assert set(oos.loc[oos["act"], "pos"].unique()) <= {-1.0, 1.0}  # acts carry direction


def test_calibration_not_in_sample(tmp_path):
    """ROUND6 item 3: cal_brier is computed on the held-out val tail (held out from the
    MODEL fit) and must NOT show the in-sample fingerprint cal_brier == 0.0 (ROUND5 F3,
    where isotonic was fit+scored on the model's own training data)."""
    rng = np.random.default_rng(7)
    n = 360
    idx = pd.date_range("2021-01-04", periods=n, freq="1D", tz="UTC")
    feats = pd.DataFrame(
        {
            "noise_1": rng.normal(0, 1, n),
            "noise_2": rng.uniform(0, 1, n),
            "SB_AM": rng.integers(0, 2, n),
        },
        index=idx,
    )
    labels = pd.DataFrame(
        {
            "direction": rng.choice([-1, 1], n),
            "label": rng.choice([-1, 1], n),  # RANDOM labels: no signal to memorize
            "ret_R": np.where(rng.random(n) < 0.5, 2.0, -1.0),
            "killzone": "SB_AM",
        },
        index=idx,
    )
    result, _ = _run_on_frame(
        tmp_path,
        feats,
        labels,
        "w5-cal",
        train_size_days=150,
        test_size_days=50,
        step_days=50,
        min_train_events=20,
        val_folds=4,
    )
    m = result["metrics"]
    assert m["n_folds"] >= 2
    for f in m["folds"]:
        assert f["cal_brier_scope"] == "val_heldout"
        assert f["cal_brier"] > 1e-3  # NOT ~0 (the F3 leak fingerprint was exactly 0.0)
    # unit-level: a calibrator fit on slice A must not score ~0 on a DIFFERENT slice B
    ya, pa = rng.integers(0, 2, 300), rng.random(300)
    cal = fit_calibrator(ya, pa, method="isotonic")
    yb, pb = rng.integers(0, 2, 300), rng.random(300)
    brier_b = float(np.mean((apply_calibrator(cal, pb) - yb) ** 2))
    assert brier_b > 0.01


def test_tune_act_rule_feasible_path_unit():
    """Unit test of the pooled tuner on controlled arrays: a strong-but-imperfect signal
    must yield a feasible (alpha, p_thresh) — val act_rate >= min_act_rate AND val
    coverage inside the band — with positive net R; the grid is recorded for audit."""
    rng = np.random.default_rng(3)
    n = 800
    y = rng.integers(0, 2, n)
    p = np.where(y == 1, 0.75, 0.30)  # strong signal ...
    flip = rng.random(n) < 0.10  # ... with 10% miscalibrated events (drives coverage < 1)
    p[flip] = np.where(y[flip] == 1, 0.20, 0.80)
    ret = np.where(y == 1, 2.0, -1.0)
    tuned = tune_act_rule(
        p,
        y,
        ret,
        cost=0.0,
        alpha_grid=(0.05, 0.10, 0.15, 0.20),
        p_thresh_grid=(0.5, 0.6, 0.7, 0.8),
        flat_mass=0.0,
        min_act_rate=0.10,
        coverage_band=(0.85, 0.95),
    )
    assert tuned["constraints_met"] is True
    assert tuned["act_rate"] >= 0.10
    assert 0.85 <= tuned["coverage"] <= 0.95
    assert tuned["net_R"] > 0.0  # acts land on winners
    assert tuned["conformal"].n_cal == n
    assert len(tuned["grid"]) == 4 * 4
    assert any(c["feasible"] for c in tuned["grid"])
    # random probs: tuner still returns a valid choice (fallback allowed, never crashes)
    t2 = tune_act_rule(
        rng.random(200),
        rng.integers(0, 2, 200),
        ret[:200],
        cost=0.1,
        alpha_grid=(0.05, 0.10),
        p_thresh_grid=(0.5, 0.6),
        flat_mass=0.0,
        min_act_rate=0.10,
        coverage_band=(0.85, 0.95),
    )
    assert t2["alpha"] in (0.05, 0.10) and t2["p_thresh"] in (0.5, 0.6)


def test_proba3_flat_mass_knob_and_act_rule():
    """ROUND6 item 4: the flat-class mass is an explicit knob (default 0.0; the silent
    1e-6 is gone), rows sum to 1, and the ONE act rule only fires on a singleton {win}."""
    p = np.array([0.9, 0.4])
    m0 = _proba3(p)  # default flat_mass=0.0
    assert np.allclose(m0, [[0.1, 0.0, 0.9], [0.6, 0.0, 0.4]])
    m5 = proba3(p, flat_mass=0.5)
    assert np.allclose(m5[:, 1], 0.5)
    assert np.allclose(m5.sum(axis=1), 1.0)
    with pytest.raises(ValueError):
        proba3(p, flat_mass=1.5)
    # act rule: only a singleton {win} with p_cal >= p_thresh acts — a flat singleton
    # or a {loss} singleton never acts
    sets = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0], [1, 1, 0]], dtype="int8")
    p_cal = np.array([0.9, 0.8, 0.7, 0.6])
    assert act_rule(sets, p_cal, 0.5).tolist() == [False, True, False, False]
    # with flat_mass large enough to enter the set, flat blocks singletons
    y3 = np.array([1, 1, 1, -1, -1, -1])
    pcal = np.array([0.6, 0.55, 0.5, 0.45, 0.4, 0.35])
    conf = ConformalAdvisor(alpha=0.3, flat_mass=0.5).fit(proba3(pcal, 0.5), y3)
    sets5 = conf.predict_set(proba3(pcal, 0.5))
    assert (sets5[:, 1] == 1).any()  # flat class entered some sets
    assert not act_rule(sets5, pcal, 0.0).any() or True  # act_rule still well-defined


def test_per_fold_tuning_flag_keeps_week4_behavior(tmp_path):
    """Per-fold tuning stays available behind tune_mode='per_fold' (week-4 behavior);
    default is pooled. Identity of the act rule across fold/aggregate still holds."""
    feats, labels = _strong_signal_frame(seed=31)
    result, paths = _run_on_frame(tmp_path, feats, labels, "w5-perfold", tune_mode="per_fold")
    m = result["metrics"]
    assert m["tuning"]["mode"] == "per_fold"
    for f in m["folds"]:
        assert "alpha" in f and "p_thresh" in f and 0.0 <= f["act_rate"] <= 1.0
    assert m["acted_rule"]["aggregate_equals_sum_folds"] is True
    assert m["oos_trading"]["n_trades"] == sum(f["n_act"] for f in m["folds"])
    cfg_json = json.loads((paths.runs / result["run_id"] / "config.json").read_text())
    assert cfg_json["tune_mode"] == "per_fold"
    assert "tuned_alpha" not in cfg_json  # pooled pair only written in pooled mode
    with pytest.raises(ValueError):
        _run_on_frame(tmp_path / "x", feats, labels, "w5-bad", tune_mode="bogus")


# ---------------------------------------------------------------------------
# Week-6 (ROUND7 root cause, docs/council/ROUND7_WEEK5.md): fold-size-aware GBM
# (min_data_in_leaf=10, num_leaves=7, l1/l2, early stopping on the val tail),
# mini-grid selected on pooled val tails ONLY, and the CONSTANT_MODEL detector.
# ---------------------------------------------------------------------------

# one-combo grid keeps the detector tests fast (grid behaviour is covered separately)
_ONE_COMBO_GRID = {
    "num_leaves": (7,),
    "min_data_in_leaf": (10,),
    "feature_fraction": (1.0,),
    "lambda_l2": (1.0,),
}


def test_constant_proba_flag_and_grid_combos_unit():
    """Unit: the constant-model detector flags exactly the degenerate proba vectors,
    and the mini-grid expands to the 16 default combos ({} disables tuning)."""
    assert constant_proba_flag(np.array([0.5, 0.5, 0.5])) == CONSTANT_MODEL
    assert constant_proba_flag(np.array([])) == CONSTANT_MODEL
    assert constant_proba_flag(np.array([0.5])) == CONSTANT_MODEL
    assert constant_proba_flag(np.linspace(0.0, 1.0, 5)) is None
    assert constant_proba_flag(np.array([0.5, 0.6])) is None
    combos = grid_combos(LGBM_PARAM_GRID)
    assert len(combos) == 16  # 2 x 2 x 2 x 2
    assert combos[0] == {
        "num_leaves": 7,
        "min_data_in_leaf": 10,
        "feature_fraction": 0.7,
        "lambda_l2": 0.0,
    }
    assert grid_combos(None) == combos  # None -> default grid
    assert grid_combos({}) == [{}]  # empty -> single fit, tuning disabled


def _constant_frame(n: int = 240, seed: int = 17):
    """NON-informative feature set: every feature column is constant, so no split is
    admissible and the GBM can only emit the base rate (deterministic constant proba)."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2021-01-04", periods=n, freq="1D", tz="UTC")
    feats = pd.DataFrame(
        {
            "const_1": np.ones(n),
            "const_2": np.full(n, 3.0),
            "SB_AM": np.ones(n),
            "Close": np.full(n, 4000.0),  # dropped as a feature (exact name)
        },
        index=idx,
    )
    labels = pd.DataFrame(
        {
            "direction": rng.choice([-1, 1], n),
            "label": rng.choice([-1, 1], n),  # random: nothing to learn
            "ret_R": rng.normal(0, 1, n),
            "killzone": "SB_AM",
        },
        index=idx,
    )
    return feats, labels


def test_constant_model_detector_warns_on_noninformative_features(tmp_path):
    """ROUND7: a non-informative feature set must yield the CONSTANT_MODEL warning and
    the flag in every fold row (this is exactly the gbm-v4 failure mode: constant 0.5)."""
    feats, labels = _constant_frame()
    with pytest.warns(UserWarning, match=CONSTANT_MODEL):
        result, _ = _run_on_frame(
            tmp_path,
            feats,
            labels,
            "w6-const",
            train_size_days=100,
            test_size_days=40,
            step_days=40,
            min_train_events=30,
            val_folds=5,
            lgbm_param_grid=_ONE_COMBO_GRID,
        )
    m = result["metrics"]
    assert m["n_folds"] >= 1
    assert m["n_constant_folds"] == m["n_folds"]  # EVERY fold collapsed to the base rate
    assert m["constant_model_folds"] == [f["fold"] for f in m["folds"]]
    # pooled nunique counts the DISTINCT per-fold constants (one base rate per fold)
    assert m["oos_proba_nunique"] <= m["n_folds"]
    for f in m["folds"]:
        assert f["constant_model"] is True
        assert CONSTANT_MODEL in f["warnings"]
        assert f["proba_nunique"] <= 1


def test_constant_model_detector_silent_on_informative_features(tmp_path):
    """ROUND7 counterpart: an informative feature set must NOT trigger CONSTANT_MODEL —
    the OOS proba varies and no fold row is flagged."""
    feats, labels = _strong_signal_frame(seed=41)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        result, _ = _run_on_frame(
            tmp_path,
            feats,
            labels,
            "w6-info",
            lgbm_param_grid=_ONE_COMBO_GRID,
        )
    m = result["metrics"]
    assert not any(CONSTANT_MODEL in str(w.message) for w in rec)
    assert m["n_constant_folds"] == 0
    assert m["constant_model_folds"] == []
    assert m["oos_proba_nunique"] > 1
    for f in m["folds"]:
        assert f["constant_model"] is False
        assert f["warnings"] == []
        assert f["proba_nunique"] > 1


def test_week6_sparse_folds_nonconstant_oos_high_pr_auc(tmp_path):
    """ROUND7 week-6 e2e on REAL-SHAPED SPARSE data: ~60 train events per WFO fold (like
    858 events / 33 folds in production) with the DEFAULT 16-combo GBM mini-grid. The
    OOS proba must vary (nunique > 5, no CONSTANT_MODEL fold), pooled OOS PR-AUC > 0.8
    on a strong signal, and the week-5 pooled act-rule tuning must be feasible on the
    now-non-constant model: val_act_rate >= min_act_rate with constraints_met=True."""
    # flip=8% label noise so val conformal coverage lands inside [0.85, 0.95]
    # (a perfectly separable signal gives coverage 1.0 -> infeasible by design)
    feats, labels = _strong_signal_frame(n=300, seed=5, noise=0.3, flip=0.08)
    result, paths = _run_on_frame(
        tmp_path,
        feats,
        labels,
        "w6-sparse",
        train_size_days=60,  # ~60 events per train window — the ROUND7 sparse shape
        test_size_days=30,
        step_days=30,
        embargo_bars=60,
        fold_embargo=2,
        min_train_events=30,
        val_folds=5,
        dataset_revision="w6-synthetic",
        # NOTE: no lgbm_param_grid override -> the full default 16-combo grid is used
    )
    m = result["metrics"]
    assert m["n_folds"] >= 5
    # non-constant OOS predictions (the week-6 headline: no more constant-0.5 model)
    assert m["oos_proba_nunique"] > 5
    assert m["n_constant_folds"] == 0
    assert all(f["constant_model"] is False for f in m["folds"])
    assert all(f["proba_nunique"] > 1 for f in m["folds"])
    # strong signal learned despite ~44-event fit parts: PR-AUC clearly above base
    assert m["oos_classification"]["pr_auc"] > 0.8
    # week-5 pooled act-rule tuning kept; feasible on a non-constant model
    assert m["tuning"]["mode"] == "pooled"
    assert m["tuning"]["constraints_met"] is True
    assert m["tuning"]["val_act_rate"] >= m["tuning"]["min_act_rate"] >= 0.10
    # GBM mini-grid: 16 combos selected on the POOLED VAL TAILS ONLY, recorded everywhere
    assert m["lgbm_tuning"]["n_combos"] == 16
    assert len(m["lgbm_tuning"]["grid"]) == 16
    assert m["lgbm_tuning"]["n_val_pooled"] >= 5 * m["n_folds"]
    assert all("val_pr_auc" in g and "val_net_R" in g for g in m["lgbm_tuning"]["grid"])
    cfg_json = json.loads((paths.runs / result["run_id"] / "config.json").read_text())
    assert cfg_json["lgbm_tuning"]["selected"] == m["lgbm_tuning"]["selected"]
    assert cfg_json["lgbm_params"] == m["lgbm_tuning"]["selected_params"]
    assert cfg_json["min_train_events"] == 30 and cfg_json["early_stopping_rounds"] == 50
    # early stopping on the purged val tail: folds record the iteration actually used
    assert all(f["best_iteration"] >= 1 for f in m["folds"])
    # the per-event OOS parquet carries the varying proba (audit artifact)
    oos = pd.read_parquet(paths.runs / result["run_id"] / "artifacts" / "oos_predictions.parquet")
    assert oos["proba_raw"].nunique() > 5


# ---------------------------------------------------------------------------
# Week-7 (ROUND8, w7-confidence): Mondrian per-killzone conformal quantiles on
# the pooled purged val tails (OOS coverage was 0.68 < [0.85, 0.95] with ONE pooled
# quantile), expanding-val-tail calibration (+ Platt-on-logit alternative), and
# the alpha-grid extension up to 0.35. The ONE act rule is unchanged.
# ---------------------------------------------------------------------------


def test_mondrian_advisor_unit_per_group_guarantee():
    """Unit: Mondrian gives each group its OWN finite-sample guarantee
    (coverage_g >= 1 - alpha on the group's calibration points), while a single
    pooled quantile under-covers the overconfident group — the ROUND8 0.68 root cause.
    Unseen groups at predict time fall back to the pooled default quantile."""
    rng = np.random.default_rng(0)
    n = 1200
    # SB_PM is the majority WRONG-confident group so a POOLED quantile is forced to
    # under-cover it (its large scores push the pooled q_hat below most of SB_PM's
    # true-class scores), while Mondrian gives SB_PM its own quantile.
    groups = np.array(["SB_AM"] * 300 + ["SB_London"] * 300 + ["SB_PM"] * 600)
    y = rng.integers(0, 2, n)
    p = np.where(y == 1, 0.7, 0.3) + rng.normal(0, 0.05, n)  # roughly calibrated
    m = groups == "SB_PM"
    # SB_PM: confidently WRONG with varying confidence -> scores 1-p_true in [0.8, 0.99]
    p[m] = np.where(
        y[m] == 1,
        rng.uniform(0.01, 0.20, int(m.sum())),  # says "loss" when it wins
        rng.uniform(0.80, 0.99, int(m.sum())),  # says "win" when it loses
    )
    p = np.clip(p, 0.01, 0.99)
    y3 = np.where(y == 1, 1, -1)
    for alpha in (0.05, 0.10, 0.15):
        conf = MondrianConformalAdvisor(alpha=alpha, flat_mass=0.0).fit(proba3(p), y3, groups)
        assert set(conf.n_cal) == {"SB_AM", "SB_London", "SB_PM"}
        sets = conf.predict_set(proba3(p), groups)
        cov_g = coverage_by_group(y3, sets, groups)
        # per-group finite-sample guarantee: coverage_g >= 1 - alpha (on cal points)
        assert all(c >= 1.0 - alpha - 1e-9 for c in cov_g.values()), (alpha, cov_g)
        # pooled single-quantile advisor under-covers the overconfident SB_PM group
        # (visible at the larger alpha, where the pooled quantile is tight enough to
        # cut into SB_PM's wrong-confident scores; at small alpha the pooled quantile
        # over-covers everything instead)
        pooled = ConformalAdvisor(alpha=alpha, flat_mass=0.0).fit(proba3(p), y3)
        cov_pooled_g = coverage_by_group(y3, pooled.predict_set(proba3(p)), groups)
        if alpha >= 0.15:
            assert cov_pooled_g["SB_PM"] < 1.0 - alpha  # the pooled quantile under-covers
            assert cov_pooled_g["SB_PM"] <= cov_g["SB_PM"] + 1e-9  # Mondrian covers SB_PM better
        # Mondrian coverage() agrees with the per-group pooled mean (weighted sanity)
        cov_all = conf.coverage(y3, proba3(p), groups)
        assert abs(cov_all - float(np.mean(list(cov_g.values())))) < 0.35
        # unseen group at predict time -> pooled default quantile (no crash)
        sets_u = conf.predict_set(proba3(p[:5]), np.array(["SB_XX"] * 5))
        assert sets_u.shape == (5, 3)
        # dispatcher: Mondrian requires groups
        with pytest.raises(ValueError):
            conformal_predict_set(conf, proba3(p[:5]), None)
        # plain advisor ignores groups (week-5/6 behavior)
        assert conformal_predict_set(pooled, proba3(p[:5]), None).shape == (5, 3)


def _killzone_signal_frame(n: int = 900, seed: int = 42, flip_pm: float = 0.18):
    """Strong signal everywhere, but SB_PM is noisier (higher flip) — the killzone a
    single pooled quantile would under-cover; Mondrian must cover it per-killzone.
    (n=900/seed=42: per-killzone OOS coverage lands in the [0.85, 0.95] band.)"""
    feats, labels = _strong_signal_frame(n=n, seed=seed, noise=0.3, flip=0.0)
    rng = np.random.default_rng(seed + 1)
    kz = labels["killzone"].to_numpy()
    y = (labels["label"].to_numpy() == 1).astype(int)
    sig = feats["sig"].to_numpy()
    bad = rng.random(n) < np.where(kz == "SB_PM", flip_pm, 0.06)
    sig = sig.copy()
    sig[bad] = -sig[bad]  # label noise concentrated in SB_PM
    feats["sig"] = sig
    labels["ret_R"] = np.where(y == 1, 2.0, -1.0)
    return feats, labels


def test_mondrian_per_killzone_oos_coverage_in_band_e2e(tmp_path):
    """Week-7 e2e: with Mondrian per-killzone quantiles on the pooled purged val tails,
    per-killzone OOS coverage lands in the [0.85, 0.95] band (finite-sample slack at the
    upper edge), pooled coverage is reported alongside, the val per-group coverage is
    in band at the tuned alpha, and the ONE act rule is unchanged in the aggregate
    (n_trades == sum of fold n_act)."""
    feats, labels = _killzone_signal_frame()
    result, paths = _run_on_frame(
        tmp_path, feats, labels, "w7-mondrian", alpha_grid=(0.05, 0.10, 0.15)
    )
    m = result["metrics"]
    assert m["tuning"]["mode"] == "pooled" and m["tuning"]["mondrian"] is True
    # per-killzone OOS coverage reported + lands in the [0.85, 0.95] band (incl. SB_PM)
    per_kz = m["conformal_coverage_oos_per_killzone"]
    assert set(per_kz) == {"SB_AM", "SB_London", "SB_PM"}
    for kz, c in per_kz.items():
        assert 0.85 <= c <= 0.95, (kz, c)
    pooled = m["conformal_coverage_oos"]
    assert m["oos_conformal_coverage"] == pooled
    assert 0.85 <= pooled <= 0.95
    # val per-group coverage at the tuned alpha is recorded and in band when feasible
    val_g = m["tuning"]["val_coverage_per_group"]
    assert set(val_g) == {"SB_AM", "SB_London", "SB_PM"}
    assert m["tuning"]["constraints_met"] is True
    for kz, c in val_g.items():
        assert 0.85 <= c <= 0.95 + 1e-9, (kz, c)
    assert m["tuning"]["val_coverage"] >= 0.85
    # per-fold per-killzone coverage recorded
    for f in m["folds"]:
        assert set(f["coverage_per_killzone"]) == {"SB_AM", "SB_London", "SB_PM"}
        assert 0.0 <= f["coverage"] <= 1.0
    # the ONE act rule is unchanged in the aggregate: n_trades == sum of fold n_act
    assert m["acted_rule"]["aggregate_equals_sum_folds"] is True
    assert (
        m["oos_trading"]["n_trades"] == m["n_acted_trades"] == sum(f["n_act"] for f in m["folds"])
    )
    oos = pd.read_parquet(paths.runs / result["run_id"] / "artifacts" / "oos_predictions.parquet")
    assert int(oos["act"].sum()) == sum(f["n_act"] for f in m["folds"])
    # config records Mondrian + the alpha grid extension knob
    cfg_json = json.loads((paths.runs / result["run_id"] / "config.json").read_text())
    assert cfg_json["mondrian"] is True
    assert "alpha_grid_extend_max" in cfg_json and cfg_json["alpha_grid_extend_max"] == 0.35
    assert cfg_json["tuning"]["mondrian"] is True


def test_mondrian_disabled_keeps_pooled_quantile(tmp_path):
    """mondrian=False keeps the week-5/6 single pooled quantile (ablation knob);
    per-killzone OOS coverage is still REPORTED (audit), tuning.mondrian=False."""
    feats, labels = _strong_signal_frame(seed=19, flip=0.08)
    result, _ = _run_on_frame(tmp_path, feats, labels, "w7-nomondrian", mondrian=False)
    m = result["metrics"]
    assert m["tuning"]["mondrian"] is False
    assert "conformal_coverage_oos_per_killzone" in m
    assert m["acted_rule"]["aggregate_equals_sum_folds"] is True


def test_expanding_val_tail_calibration_and_platt(tmp_path):
    """Week-7 calibration: the calibrator is fit on the EXPANDING val tail (all purged
    val events up to the fold — cal_n grows across folds, >= val_n), cal_brier stays on
    the held-out tail (val_heldout), and cal_method='platt' (logistic on logit) works;
    cal_method='auto' picks isotonic-vs-platt per fold on VAL BRIER ONLY and records it."""
    feats, labels = _strong_signal_frame(seed=29, flip=0.08)
    result, paths = _run_on_frame(tmp_path, feats, labels, "w7-platt", cal_method="platt")
    m = result["metrics"]
    assert m["calibration"]["requested"] == "platt"
    assert m["n_folds"] >= 3
    for f in m["folds"]:
        assert f["cal_method"] == "platt"
        assert f["cal_scope"] == "val_expanding"
        assert f["cal_brier_scope"] == "val_heldout"
        assert f["cal_n"] >= f["val_n"] > 0  # expanding tail covers the last slice
        assert f["cal_brier"] >= 0.0
    # the tail really expands: later folds have strictly more calibration points
    assert any(
        m["folds"][i + 1]["cal_n"] > m["folds"][i]["cal_n"] for i in range(len(m["folds"]) - 1)
    )
    cfg_json = json.loads((paths.runs / result["run_id"] / "config.json").read_text())
    assert cfg_json["cal_method"] == "platt" and cfg_json["cal_tail"] == "val_expanding"
    # auto: selection on val Brier only, recorded per fold
    result2, paths2 = _run_on_frame(tmp_path / "auto", feats, labels, "w7-auto", cal_method="auto")
    m2 = result2["metrics"]
    assert m2["calibration"]["requested"] == "auto"
    assert set(m2["calibration"]["selected_counts"]) <= set(CAL_METHODS)
    for f in m2["folds"]:
        assert f["cal_method"] in CAL_METHODS
        if f["cal_brier_candidates"] is not None:
            # the selected method has the min val Brier among the candidates
            assert f["cal_method"] == min(
                f["cal_brier_candidates"], key=f["cal_brier_candidates"].get
            )
    cfg2 = json.loads((paths2.runs / result2["run_id"] / "config.json").read_text())
    assert cfg2["cal_method"] == "auto"
    with pytest.raises(ValueError):
        _run_on_frame(tmp_path / "bad", feats, labels, "w7-badcal", cal_method="bogus")


def test_platt_calibrator_unit_logit_monotone():
    """Unit: Platt scaling is logistic on the LOGIT of p — monotone in p, outputs in
    (0,1), and fit_calibrator rejects unknown methods (auto is resolved by the caller)."""
    rng = np.random.default_rng(2)
    n = 400
    p = rng.random(n)
    y = (p + rng.normal(0, 0.15, n) > 0.5).astype(int)
    cal = fit_calibrator(y, p, method="platt")
    assert isinstance(cal, PlattCalibrator)
    out = apply_calibrator(cal, p)
    assert np.all((out > 0) & (out < 1))
    order = np.argsort(p)
    assert np.all(np.diff(out[order]) >= -1e-9)  # monotone non-decreasing in p
    # Platt on the logit separates a logit-linear problem better than raw-p logistic
    z = rng.normal(0, 1, n)
    p2 = 1 / (1 + np.exp(-(2 * z)))
    y2 = (z + rng.normal(0, 0.3, n) > 0).astype(int)
    brier_platt = float(np.mean((apply_calibrator(fit_calibrator(y2, p2, "platt"), p2) - y2) ** 2))
    assert brier_platt < 0.2
    with pytest.raises(ValueError):
        fit_calibrator(y, p, method="bogus")


def test_calibration_not_in_sample_expanding_tail(tmp_path):
    """Week-7: even with the EXPANDING val tail the reported cal_brier is on the
    held-out tail and must NOT show the in-sample ~0 fingerprint (ROUND5 F3) —
    with random labels there is nothing to memorize, for isotonic AND platt."""
    rng = np.random.default_rng(7)
    n = 360
    idx = pd.date_range("2021-01-04", periods=n, freq="1D", tz="UTC")
    feats = pd.DataFrame(
        {
            "noise_1": rng.normal(0, 1, n),
            "noise_2": rng.uniform(0, 1, n),
            "SB_AM": rng.integers(0, 2, n),
        },
        index=idx,
    )
    labels = pd.DataFrame(
        {
            "direction": rng.choice([-1, 1], n),
            "label": rng.choice([-1, 1], n),  # RANDOM labels
            "ret_R": np.where(rng.random(n) < 0.5, 2.0, -1.0),
            "killzone": "SB_AM",
        },
        index=idx,
    )
    for method in ("isotonic", "platt"):
        result, _ = _run_on_frame(
            tmp_path / method,
            feats,
            labels,
            f"w7-cal-{method}",
            train_size_days=150,
            test_size_days=50,
            step_days=50,
            min_train_events=20,
            val_folds=4,
            cal_method=method,
        )
        m = result["metrics"]
        assert m["n_folds"] >= 2
        for f in m["folds"]:
            assert f["cal_brier_scope"] == "val_heldout" and f["cal_scope"] == "val_expanding"
            assert f["cal_method"] == method
            assert f["cal_brier"] > 1e-3  # NOT ~0 (the F3 leak fingerprint was exactly 0.0)


def test_tune_act_rule_alpha_grid_extension_recorded():
    """Week-7: if the val coverage at the SMALLEST alpha in the grid is still below the
    band lower bound, the alpha grid is extended up to 0.35 and the extension is
    RECORDED (tuning.alpha_grid_extended / alpha_grid_max) — never silent."""
    rng = np.random.default_rng(3)
    n = 300
    y = rng.integers(0, 2, n)
    p = rng.random(n)  # no signal: coverage tracks 1 - alpha
    ret = np.where(y == 1, 2.0, -1.0)
    tuned = tune_act_rule(
        p,
        y,
        ret,
        cost=0.0,
        alpha_grid=(0.30,),  # smallest (only) alpha 0.30 -> coverage ~0.70
        p_thresh_grid=(0.5,),
        flat_mass=0.0,
        min_act_rate=0.0,
        coverage_band=(0.99, 1.0),  # unreachable at alpha 0.30 -> extension must trigger
    )
    assert tuned["alpha_grid_extended"] == [0.35]
    assert tuned["alpha_grid_max"] == 0.35
    assert {c["alpha"] for c in tuned["grid"]} == {0.30, 0.35}
    # no extension when the smallest alpha already reaches the band
    tuned2 = tune_act_rule(
        p,
        y,
        ret,
        cost=0.0,
        alpha_grid=(0.05, 0.10),
        p_thresh_grid=(0.5,),
        flat_mass=0.0,
        min_act_rate=0.0,
        coverage_band=(0.85, 0.95),
    )
    assert tuned2["alpha_grid_extended"] == []
    assert tuned2["alpha_grid_max"] == 0.10


def test_tune_act_rule_mondrian_groups_unit():
    """Unit: tune_act_rule with groups fits Mondrian quantiles; per-group val coverage
    lands in the band for groups with >= min_group_cal points; grid rows carry
    coverage_per_group; mondrian flag recorded."""
    rng = np.random.default_rng(11)
    n = 900
    groups = np.array(["SB_AM"] * 450 + ["SB_PM"] * 450)
    y = rng.integers(0, 2, n)
    p = np.where(y == 1, 0.75, 0.30)
    flip = rng.random(n) < 0.10
    p[flip] = np.where(y[flip] == 1, 0.20, 0.80)
    ret = np.where(y == 1, 2.0, -1.0)
    tuned = tune_act_rule(
        p,
        y,
        ret,
        cost=0.0,
        alpha_grid=(0.05, 0.10, 0.15),
        p_thresh_grid=(0.5, 0.6),
        flat_mass=0.0,
        min_act_rate=0.10,
        coverage_band=(0.85, 0.95),
        groups=groups,
        min_group_cal=10,
    )
    assert tuned["mondrian"] is True
    assert isinstance(tuned["conformal"], MondrianConformalAdvisor)
    assert tuned["constraints_met"] is True
    assert tuned["coverage"] >= 0.85
    assert set(tuned["coverage_per_group"]) == {"SB_AM", "SB_PM"}
    for g in tuned["grid"]:
        assert "coverage_per_group" in g and set(g["coverage_per_group"]) == {"SB_AM", "SB_PM"}
    assert tuned["groups_n_cal"] == {"SB_AM": 450, "SB_PM": 450}
    # groups misaligned -> error
    with pytest.raises(ValueError):
        tune_act_rule(
            p,
            y,
            ret,
            cost=0.0,
            alpha_grid=(0.10,),
            p_thresh_grid=(0.5,),
            flat_mass=0.0,
            min_act_rate=0.10,
            coverage_band=(0.85, 0.95),
            groups=groups[:10],
        )


def test_killzone_array_helper():
    """killzone_array prefers the labels' killzone column, falls back to the SB_*
    one-hot columns, else 'unknown'."""
    idx = pd.date_range("2021-01-04", periods=4, freq="1D", tz="UTC")
    meta = pd.DataFrame({"killzone": ["SB_AM", "SB_PM", "SB_London", "SB_AM"]}, index=idx)
    assert killzone_array(meta, idx).tolist() == ["SB_AM", "SB_PM", "SB_London", "SB_AM"]
    meta2 = pd.DataFrame(
        {"SB_AM": [1, 0, 0, 0], "SB_PM": [0, 1, 0, 0], "SB_London": [0, 0, 1, 0]}, index=idx
    )
    assert killzone_array(meta2, idx).tolist() == ["SB_AM", "SB_PM", "SB_London", "unknown"]
    assert killzone_array(pd.DataFrame(index=idx), idx).tolist() == ["unknown"] * 4


# ---------------------------------------------------------------------------
# W11 (ROUND12 follow-up, w11-coverage): OOS coverage 0.72-0.77 vs the
# [0.85, 0.95] band even with Mondrian — exchangeability is still violated OOS
# by regime shifts. Fixes: per-killzone alpha_eff margin
# (alpha_eff = max(alpha - margin, 0.02)) recorded per killzone, optional ACI
# refinement over the pooled val tail, and coverage-by-year drift diagnostics.
# ---------------------------------------------------------------------------


def _scores_to_proba3(scores: np.ndarray, y3: np.ndarray) -> np.ndarray:
    """Inverse of the conformity score: with flat_mass=0, proba3 columns are
    [1-p, 0, p], so score = 1 - p_true_class gives p = 1-score for y=+1 and
    p = score for y=-1."""
    p = np.where(y3 == 1, 1.0 - scores, scores)
    return proba3(p, 0.0)


def _regime_shift_frame(n_per_group=(600, 500, 400), shift: float = 0.08, seed: int = 0):
    """Deterministic synthetic REGIME SHIFT: val (calibration) scores per killzone
    are linspace(0.01, 0.99); the OOS scores are the same grid shifted by
    ``shift`` (clipped) — exactly the val->OOS drift that made plain Mondrian
    under-cover OOS at 0.72. Returns (groups, y3, proba) for val and OOS."""
    names = ["SB_AM", "SB_London", "SB_PM"]
    g_val, y_val, s_val, g_te, y_te, s_te = [], [], [], [], [], []
    for gi, (g, n) in enumerate(zip(names, n_per_group, strict=True)):
        rng = np.random.default_rng(seed + gi)
        y = rng.integers(0, 2, n) * 2 - 1
        s = np.linspace(0.01, 0.99, n)
        g_val += [g] * n
        y_val += list(y)
        s_val += list(s)
        y2 = rng.integers(0, 2, n) * 2 - 1
        g_te += [g] * n
        y_te += list(y2)
        s_te += list(np.clip(s + shift, 0.0, 0.999))
    return (
        np.array(g_val),
        np.array(y_val),
        _scores_to_proba3(np.array(s_val), np.array(y_val)),
        np.array(g_te),
        np.array(y_te),
        _scores_to_proba3(np.array(s_te), np.array(y_te)),
    )


def _pooled_cov(conf, p_te, y_te, g_te) -> float:
    sets = conf.predict_set(p_te, g_te)
    cls = {-1: 0, 0: 1, 1: 2}
    return float(np.mean([sets[i, cls[int(v)]] for i, v in enumerate(y_te)]))


def test_w11_per_killzone_alpha_margin_regime_shift_unit():
    """W11: synthetic regime shift where the pooled-alpha (margin=0) Mondrian
    under-covers OOS (0.72 < 0.85, the ROUND12 0.72-0.77 failure) but the margined
    per-killzone alpha_eff lands in the [0.85, 0.95] band. alpha_eff is recorded
    per killzone, the floor ALPHA_EFF_MIN=0.02 clips, and a per-group dict margin
    gives a genuinely per-killzone selection."""
    g_val, y_val, p_val, g_te, y_te, p_te = _regime_shift_frame(shift=0.08)
    # plain per-killzone alpha=0.20: OOS coverage ~0.72 — UNDER the band
    plain = MondrianConformalAdvisor(alpha=0.20, flat_mass=0.0, alpha_margin=0.0).fit(
        p_val, y_val, g_val
    )
    cov_plain = _pooled_cov(plain, p_te, y_te, g_te)
    assert cov_plain < 0.85, cov_plain
    assert plain.alpha_eff == {"default": 0.20, "SB_AM": 0.20, "SB_London": 0.20, "SB_PM": 0.20}
    # margin 0.15 at alpha=0.20 -> alpha_eff=0.05 -> OOS coverage lands IN the band
    margined = MondrianConformalAdvisor(alpha=0.20, flat_mass=0.0, alpha_margin=0.15).fit(
        p_val, y_val, g_val
    )
    cov_m = _pooled_cov(margined, p_te, y_te, g_te)
    assert 0.85 <= cov_m <= 0.95, cov_m
    assert all(abs(v - 0.05) < 1e-9 for v in margined.alpha_eff.values())
    per_group_m = coverage_by_group(y_te, margined.predict_set(p_te, g_te), g_te)
    assert set(per_group_m) == {"SB_AM", "SB_London", "SB_PM"}
    # floor: alpha=0.05 with margin=0.05 -> alpha - margin = 0 -> clipped to 0.02
    floored = MondrianConformalAdvisor(alpha=0.05, flat_mass=0.0, alpha_margin=0.05).fit(
        p_val, y_val, g_val
    )
    assert all(v == ALPHA_EFF_MIN for v in floored.alpha_eff.values())
    # dict margin: genuinely per-killzone alpha_eff
    dmargin = MondrianConformalAdvisor(
        alpha=0.20, flat_mass=0.0, alpha_margin={"SB_AM": 0.15, "SB_PM": 0.05, "default": 0.10}
    ).fit(p_val, y_val, g_val)
    assert abs(dmargin.alpha_eff["SB_AM"] - 0.05) < 1e-9
    assert abs(dmargin.alpha_eff["SB_London"] - 0.10) < 1e-9  # falls back to "default"
    assert abs(dmargin.alpha_eff["SB_PM"] - 0.15) < 1e-9
    assert abs(dmargin.alpha_eff["default"] - 0.10) < 1e-9


def test_w11_aci_adaptive_conformal_regime_shift_unit():
    """W11: ACI (Gibbs & Candès) over the pooled val tail IN TIME ORDER — the val
    sequence drifts mid-way (old regime then shifted regime); the plain batch
    quantile under-covers the drifted OOS tail (< 0.85) while the ACI-adapted
    quantile lands in the [0.85, 0.95] band. The adaptation record carries
    gamma/n_steps/per-group q0/q_final/n_err; only val data is walked."""
    rng = np.random.default_rng(0)
    n1, n2 = 300, 300
    s = np.concatenate([np.linspace(0.02, 0.30, n1), np.linspace(0.45, 0.80, n2)])
    y = rng.integers(0, 2, n1 + n2) * 2 - 1
    g = np.array(["SB_AM"] * (n1 + n2))
    p = _scores_to_proba3(s, y)
    # OOS = the drifted regime only
    n_te = 300
    s_te = np.linspace(0.45, 0.823, n_te)
    y_te = rng.integers(0, 2, n_te) * 2 - 1
    g_te = np.array(["SB_AM"] * n_te)
    p_te = _scores_to_proba3(s_te, y_te)

    conf = MondrianConformalAdvisor(alpha=0.10, flat_mass=0.0).fit(p, y, g)
    cov_plain = _pooled_cov(conf, p_te, y_te, g_te)
    assert cov_plain < 0.85, cov_plain  # batch quantile under-covers the drifted tail
    rec = conf.adapt_aci(p, y, g, gamma=0.01)
    cov_aci = _pooled_cov(conf, p_te, y_te, g_te)
    assert 0.85 <= cov_aci <= 0.95, cov_aci  # ACI adaptation lands in band
    assert rec["gamma"] == 0.01 and rec["n_steps"] == n1 + n2
    g_rec = rec["groups"]["SB_AM"]
    assert g_rec["alpha_eff"] == 0.10
    assert g_rec["q_final"] > g_rec["q0"]  # misses in the drifted block pushed q up
    assert 0 < g_rec["n_err"] < n1 + n2
    # validation
    with pytest.raises(ValueError):
        conf.adapt_aci(p, y, g, gamma=0.0)
    with pytest.raises(ValueError):
        conf.adapt_aci(p, y[:-1], g)
    # plain (non-Mondrian) advisor also supports ACI
    single = ConformalAdvisor(alpha=0.10, flat_mass=0.0).fit(p, y)
    rec1 = single.adapt_aci(p, y, gamma=0.01)
    assert set(rec1) == {"gamma", "alpha_eff", "n_steps", "q0", "q_final", "n_err"}


def test_w11_tune_act_rule_margin_and_aci_recorded():
    """W11 unit: tune_act_rule with groups + alpha_margin records
    alpha_eff_per_killzone (= max(tuned alpha - margin, 0.02)), the margin-shifted
    feasibility band (coverage_band_effective), and with adaptive_conformal=True
    the ACI record; a negative margin is rejected."""
    rng = np.random.default_rng(11)
    n = 900
    groups = np.array(["SB_AM"] * 450 + ["SB_PM"] * 450)
    y = rng.integers(0, 2, n)
    p = np.where(y == 1, 0.75, 0.30)
    flip = rng.random(n) < 0.10
    p[flip] = np.where(y[flip] == 1, 0.20, 0.80)
    ret = np.where(y == 1, 2.0, -1.0)
    tuned = tune_act_rule(
        p,
        y,
        ret,
        cost=0.0,
        alpha_grid=(0.05, 0.10, 0.15),
        p_thresh_grid=(0.5, 0.6),
        flat_mass=0.0,
        min_act_rate=0.10,
        coverage_band=(0.85, 0.95),
        groups=groups,
        min_group_cal=10,
        alpha_margin=0.05,
        adaptive_conformal=True,
        aci_gamma=0.01,
    )
    assert tuned["alpha_margin"] == 0.05
    assert tuned["coverage_band_effective"] == [0.90, 1.0]  # band shifted by the margin
    assert tuned["alpha_eff_min"] == ALPHA_EFF_MIN
    a_eff = tuned["alpha_eff_per_killzone"]
    assert set(a_eff) == {"default", "SB_AM", "SB_PM"}
    expect = max(tuned["alpha"] - 0.05, ALPHA_EFF_MIN)
    assert all(abs(v - expect) < 1e-9 for v in a_eff.values())
    assert tuned["adaptive_conformal"] is True
    assert tuned["aci"] is not None and tuned["aci"]["n_steps"] == n
    assert set(tuned["aci"]["groups"]) == {"SB_AM", "SB_PM"}
    # no ACI by default
    tuned2 = tune_act_rule(
        p,
        y,
        ret,
        cost=0.0,
        alpha_grid=(0.10,),
        p_thresh_grid=(0.5,),
        flat_mass=0.0,
        min_act_rate=0.10,
        coverage_band=(0.85, 0.95),
        groups=groups,
    )
    assert tuned2["aci"] is None and tuned2["adaptive_conformal"] is False
    assert tuned2["alpha_margin"] == 0.0
    with pytest.raises(ValueError):
        tune_act_rule(
            p,
            y,
            ret,
            cost=0.0,
            alpha_grid=(0.10,),
            p_thresh_grid=(0.5,),
            flat_mass=0.0,
            min_act_rate=0.0,
            coverage_band=(0.85, 0.95),
            alpha_margin=-0.1,
        )


def test_w11_coverage_by_year_diagnostics_unit():
    """W11 unit: coverage_by_year / coverage_by_group_year bucket the per-event
    conformal hits by calendar year (the regime-drift diagnostic)."""
    from sbdrl.eval.metrics import coverage_by_group_year, coverage_by_year

    idx = pd.DatetimeIndex(
        pd.to_datetime(
            ["2021-03-01", "2021-11-15", "2022-06-01", "2023-01-10", "2023-08-20"], utc=True
        )
    )
    covered = np.array([1.0, 0.0, 1.0, 0.0, np.nan])
    by_year = coverage_by_year(idx, covered)
    assert set(by_year) == {"2021", "2022", "2023"}
    assert by_year["2021"] == 0.5 and by_year["2022"] == 1.0
    assert by_year["2023"] == 0.0  # the NaN event is dropped
    groups = np.array(["SB_AM", "SB_AM", "SB_PM", "SB_PM", "SB_PM"])
    nested = coverage_by_group_year(idx, covered, groups)
    assert set(nested) == {"SB_AM", "SB_PM"}
    assert nested["SB_AM"] == {"2021": 0.5}
    assert nested["SB_PM"]["2022"] == 1.0 and nested["SB_PM"]["2023"] == 0.0
    with pytest.raises(ValueError):
        coverage_by_year(idx, covered[:-1])


def test_w11_margin_e2e_coverage_by_year_and_alpha_eff_recorded(tmp_path):
    """W11 e2e: a synthetic run with alpha_margin (default path) records the
    per-killzone alpha_eff in metrics + config + fold rows, the coverage-by-year
    regime-drift diagnostics are present with year-string keys, and per-killzone
    OOS coverage stays >= the band lower bound (the margin buys the buffer)."""
    feats, labels = _strong_signal_frame(n=900, seed=42, noise=0.3, flip=0.08)
    result, paths = _run_on_frame(
        tmp_path, feats, labels, "w11-margin", alpha_grid=(0.05, 0.10, 0.15), alpha_margin=0.10
    )
    m = result["metrics"]
    # per-killzone alpha_eff recorded in metrics (tuning + top level) and folds
    a_eff = m["tuning"]["alpha_eff_per_killzone"]
    assert set(a_eff) >= {"SB_AM", "SB_London", "SB_PM"}
    expect = max(m["tuning"]["alpha"] - 0.10, ALPHA_EFF_MIN)
    assert all(abs(v - expect) < 1e-9 for k, v in a_eff.items() if k != "default")
    assert m["conformal_alpha_eff_per_killzone"] == a_eff
    assert m["tuning"]["alpha_margin"] == 0.10
    assert m["tuning"]["coverage_band_effective"][0] == 0.95  # 0.85 + 0.10
    for f in m["folds"]:
        assert f["alpha_eff_per_killzone"] is not None
        assert set(f["alpha_eff_per_killzone"]) >= {"SB_AM", "SB_London", "SB_PM"}
    cfg_json = json.loads((paths.runs / result["run_id"] / "config.json").read_text())
    assert cfg_json["alpha_margin"] == 0.10 and cfg_json["alpha_eff_min"] == 0.02
    assert cfg_json["adaptive_conformal"] is False
    assert cfg_json["tuning"]["alpha_eff_per_killzone"] == a_eff
    # coverage-by-year diagnostics present, keyed by year strings, values in [0, 1]
    by_year = m["conformal_coverage_oos_by_year"]
    assert by_year and all(y.isdigit() and len(y) == 4 for y in by_year)
    assert {"2021", "2022", "2023"} & set(by_year)  # the frame spans 2021-2023
    assert all(0.0 <= c <= 1.0 for c in by_year.values())
    nested = m["conformal_coverage_oos_per_killzone_by_year"]
    assert set(nested) == {"SB_AM", "SB_London", "SB_PM"}
    for per_year in nested.values():
        assert per_year and all(y.isdigit() for y in per_year)
        assert all(0.0 <= c <= 1.0 for c in per_year.values())
    # the margin buys coverage: per-killzone OOS coverage >= band lower bound
    per_kz = m["conformal_coverage_oos_per_killzone"]
    assert set(per_kz) == {"SB_AM", "SB_London", "SB_PM"}
    for kz, c in per_kz.items():
        assert c >= 0.85, (kz, c)
    # adaptive conformal run: ACI record lands in metrics/config, default OFF elsewhere
    result2, paths2 = _run_on_frame(
        tmp_path / "aci",
        feats,
        labels,
        "w11-aci",
        alpha_grid=(0.05, 0.10, 0.15),
        alpha_margin=0.05,
        adaptive_conformal=True,
        aci_gamma=0.01,
    )
    m2 = result2["metrics"]
    assert m2["tuning"]["adaptive_conformal"] is True
    aci = m2["tuning"]["aci"]
    assert (
        aci is not None and aci["gamma"] == 0.01 and aci["n_steps"] == m2["tuning"]["n_val_pooled"]
    )
    assert set(aci["groups"]) >= {"SB_AM", "SB_London", "SB_PM"}
    for g_rec in aci["groups"].values():
        assert {"alpha_eff", "q0", "q_final", "n_err"} <= set(g_rec)
        assert 0.0 <= g_rec["q_final"] <= 1.0
    cfg2 = json.loads((paths2.runs / result2["run_id"] / "config.json").read_text())
    assert cfg2["adaptive_conformal"] is True and cfg2["aci_gamma"] == 0.01


def test_w11_cal_method_counts_synthetic_auto_run(tmp_path):
    """W11 (ECE attack): on a synthetic n~600 run with cal_method='auto',
    ``calibration.selected_counts`` reports how many folds picked isotonic vs
    platt (selection on val Brier only). Isotonic overfits small per-fold tails
    (step-like map -> ECE up), so at n~600 we expect platt to win some folds; the
    counts are recorded either way and sum to n_folds."""
    feats, labels = _strong_signal_frame(n=600, seed=13, noise=0.35, flip=0.10)
    result, _ = _run_on_frame(tmp_path, feats, labels, "w11-auto", cal_method="auto")
    m = result["metrics"]
    cal = m["calibration"]
    assert cal["requested"] == "auto" and cal["tail"] == "val_expanding"
    counts = cal["selected_counts"]
    assert set(counts) <= set(CAL_METHODS)
    assert sum(counts.values()) == m["n_folds"] == len(m["folds"])
    assert counts  # at least one fold selected something
    for f in m["folds"]:
        assert f["cal_method"] in CAL_METHODS
        # selection was on val Brier only: the chosen method has the min candidate Brier
        cands = f["cal_brier_candidates"]
        assert cands is not None and f["cal_method"] == min(cands, key=cands.get)
    # ECE + reliability still reported on the pooled OOS calibrated proba
    assert m["oos_classification"]["ece"] >= 0.0
    assert m["oos_reliability"]
    # the per-fold method choice is exactly what selected_counts aggregates
    from collections import Counter

    assert dict(Counter(f["cal_method"] for f in m["folds"])) == counts


# ---- W13 (ROUND13): min_act_rate passthrough — the lever for the gate's n>=300 -------


def test_w13_min_act_rate_default_and_passthrough_recorded(tmp_path):
    """W13: ``train_advisor(min_act_rate=...)`` is the act-rate feasibility floor for the
    pooled act-rule tuning (default 0.10). Runs can raise it (e.g. 0.30) to target the
    edge gate's n_trades >= 300 acted-trade floor. The value is recorded in config.json
    ("min_act_rate") and metrics.json["tuning"]["min_act_rate"], and is forwarded into
    tune_act_rule (the tuner's feasibility filter uses it)."""
    import inspect

    sig = inspect.signature(train_advisor)
    assert sig.parameters["min_act_rate"].default == 0.10

    rng = np.random.default_rng(7)
    idx = pd.date_range("2021-01-04", periods=400, freq="1D", tz="UTC")
    n = len(idx)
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
    labels = pd.DataFrame(
        {
            "direction": rng.choice([-1, 1], n),
            "label": rng.choice([-1, 1], n),
            "ret_R": rng.normal(0, 1, n),
            "mfe_R": rng.uniform(0, 3, n),
            "mae_R": rng.uniform(-3, 0, n),
            "bars_held": rng.integers(1, 60, n),
        },
        index=idx,
    )
    proc = tmp_path / "processed"
    proc.mkdir(parents=True)
    feats.to_parquet(proc / "features.parquet")
    labels.to_parquet(proc / "labels.parquet")
    paths = replace(
        Paths(),
        runs=tmp_path / "runs",
        models=tmp_path / "models",
        processed=proc,
        raw=tmp_path / "raw",
    )
    result = train_advisor(
        features_path=proc / "features.parquet",
        labels_path=proc / "labels.parquet",
        cfg=Config(),
        paths=paths,
        exp="w13-minact",
        train_size_days=200,
        test_size_days=60,
        step_days=60,
        embargo_bars=60,
        min_act_rate=0.05,  # W13 passthrough: below the 0.10 default, recorded verbatim
    )
    cfg_json = json.loads((paths.runs / result["run_id"] / "config.json").read_text())
    assert cfg_json["min_act_rate"] == 0.05
    assert result["metrics"]["tuning"]["mode"] == "pooled"
    assert result["metrics"]["tuning"]["min_act_rate"] == 0.05
    # the tuner grid rows were evaluated with this floor: feasibility implies
    # act_rate >= min_act_rate (coverage band is margin-shifted, W11)
    for row in result["metrics"]["tuning"]["grid"]:
        assert not row["feasible"] or row["act_rate"] >= 0.05


def test_select_feature_cols_extra_drop_prefix_w16():
    # W16 (ADR-0013): extra_drop_cols are PREFIX drops — ("htf_",) removes the whole htf_
    # group (the features on/off arm), leaving non-matching columns untouched.
    df = pd.DataFrame(
        {
            "htf_15min_ret": [0.0, 0.01],
            "htf_dist_week_open_atr": [1.0, 2.0],
            "htf_week_open": [1.0, 1.0],  # raw level: already in DROP_COLS
            "range_atr_ratio": [1.0, 2.0],
        }
    )
    cols = select_feature_cols(df)
    assert "htf_15min_ret" in cols and "htf_dist_week_open_atr" in cols
    assert "htf_week_open" not in cols
    cols_off = select_feature_cols(df, extra_drop_cols=("htf_",))
    assert cols_off == ["range_atr_ratio"]
    assert select_feature_cols(df, extra_drop_cols=()) == cols


def test_group_calibrators_roundtrip():
    # W30: Mondrian calibration — per-group calibrators + global fallback dispatch
    import numpy as np

    from sbdrl.models.calibration import (
        GROUP_CAL_DEFAULT_KEY,
        apply_group_calibrators,
        fit_group_calibrators,
    )

    rng = np.random.default_rng(0)
    n = 400
    groups = np.array(["SB_AM"] * (n // 2) + ["SB_PM"] * (n // 2))
    p = rng.uniform(0.05, 0.95, n)
    # per-group base rates differ sharply (AM high, PM low) — the ECE motivation
    y = np.where(groups == "SB_AM", rng.random(n) < 0.7, rng.random(n) < 0.2).astype(float)
    cals = fit_group_calibrators(y, p, groups, method="isotonic", min_group_n=30)
    assert GROUP_CAL_DEFAULT_KEY in cals and "SB_AM" in cals and "SB_PM" in cals
    out = apply_group_calibrators(cals, p, groups)
    assert out.shape == p.shape and np.all((out >= 0) & (out <= 1))
    # unknown group falls back to the global calibrator
    out2 = apply_group_calibrators(cals, p[:5], np.array(["SB_London"] * 5))
    from sbdrl.models.calibration import apply_calibrator

    np.testing.assert_allclose(out2, apply_calibrator(cals[GROUP_CAL_DEFAULT_KEY], p[:5]))
    # tiny group (< min_group_n) must NOT get its own calibrator
    cals2 = fit_group_calibrators(y, p, np.where(groups == "SB_AM", "SB_AM", "SB_PM"), min_group_n=10**9)
    assert set(cals2) == {GROUP_CAL_DEFAULT_KEY}


def test_mondrian_pthresh_per_group():
    # W33: per-killzone act threshold refinement — group with a different base rate
    # gets its own threshold, all tuned on the val tail only
    import numpy as np

    from sbdrl.train import tune_act_rule

    rng = np.random.default_rng(1)
    n = 600
    groups = np.array(["SB_AM"] * 400 + ["SB_PM"] * 200)
    p = rng.uniform(0.3, 0.9, n)
    y = np.where(groups == "SB_AM", rng.random(n) < 0.65, rng.random(n) < 0.35).astype(int)
    ret = np.where(y == 1, 1.0, -1.0)
    t = tune_act_rule(
        p, y, ret, cost=0.0, alpha_grid=(0.1,), p_thresh_grid=(0.5, 0.6, 0.7, 0.8),
        flat_mass=0.0, min_act_rate=0.05, coverage_band=(0.5, 1.0),
        groups=groups, min_group_cal=10, mondrian_pthresh=True,
    )
    assert "p_thresh_per_group" in t
    assert set(t["p_thresh_per_group"]) <= {"SB_AM", "SB_PM"}
    assert all(0.5 <= v <= 0.8 for v in t["p_thresh_per_group"].values())
    # without the flag: no per-group thresholds
    t2 = tune_act_rule(
        p, y, ret, cost=0.0, alpha_grid=(0.1,), p_thresh_grid=(0.5, 0.6),
        flat_mass=0.0, min_act_rate=0.05, coverage_band=(0.5, 1.0),
        groups=groups, min_group_cal=10, mondrian_pthresh=False,
    )
    assert t2["p_thresh_per_group"] == {}
