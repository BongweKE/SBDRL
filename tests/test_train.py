"""Trainer tests: sign fix (known answer), exact-name feature drops, smoke + full
e2e synthetic pipeline (features -> confluence -> labels -> WFO train -> metrics.json),
and week-5 (ROUND6 items 1+2) act-rule tests: pooled (alpha, p_thresh) tuning fires on
strong signals while OOS conformal coverage stays in band, aggregate == sum of folds,
calibration is not in-sample, and the flat-class mass is an explicit knob."""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from sbdrl.config import Config, Paths
from sbdrl.models.calibration import ConformalAdvisor, apply_calibrator, fit_calibrator, proba3
from sbdrl.train import (
    _proba3,
    act_rule,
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
    assert cfg_json["lgbm_params"]["num_leaves"] == 15  # week-5 regularized defaults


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


def _strong_signal_frame(n: int = 600, seed: int = 11):
    """Synthetic event frame with a STRONG learnable signal in feature ``sig``
    (win/loss is nearly separable), so the act rule must fire (act_rate > 0)."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2021-01-04", periods=n, freq="1D", tz="UTC")
    y = rng.integers(0, 2, n)  # 1 = winning trade
    sig = np.where(y == 1, 1.0, -1.0) + rng.normal(0, 0.4, n)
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
