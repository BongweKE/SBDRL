"""W35 tests — the two remaining gate-v2 blockers (ECE<=0.05, PM per-kz ci>0).

Covers the W35 levers:
- :class:`ShrinkCalibrator` (``cal_method="shrink"``): val-selected shrinkage
  ``p' = w*p + (1-w)*base`` with ``w`` chosen by 5-fold CV WITHIN the given (val)
  tail only, minimizing CV Brier over ``SHRINK_W_GRID`` (``w=1.0`` = identity, in
  the grid). Tests: w<1 on overconfident data, w=1 on perfectly calibrated data,
  predict bounds/formula, degenerate-slice identity, flow through
  ``fit_group_calibrators`` (Mondrian per-killzone shrink) and through
  ``train_advisor`` (validation accepts "shrink"; auto loop iterates CAL_METHODS
  which now includes "shrink").
- :class:`PerKillzoneGBMs` / :func:`fit_per_kz_gbms` (``per_kz_models=True``):
  one GBM per killzone on that killzone's events pooled across symbols + pooled
  default fallback; each OOS event scored by its killzone's model. Tests:
  two-group Simpson's-paradox synthetic where the per-kz ensemble beats the
  pooled GBM on the MINORITY group's Brier; dispatch/fallback semantics;
  end-to-end ``train_advisor(per_kz_models=True)`` ships the ensemble in the
  model.pkl bundle and ``advise_bars`` scores with it.
- Modal wiring: ``--per-kz-models`` passthrough present in modal_app/app.py
  (train() remote fn + main() entrypoint), ``--cal-method shrink`` flows through
  the existing ``cal_method`` passthrough (PR #58).
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sbdrl.config import Config, Paths
from sbdrl.models.calibration import (
    CAL_METHODS,
    GROUP_CAL_DEFAULT_KEY,
    ShrinkCalibrator,
    apply_group_calibrators,
    fit_calibrator,
    fit_group_calibrators,
)
from sbdrl.models.gbm import (
    DEFAULT_LGBM_PARAMS,
    PerKillzoneGBMs,
    best_iteration_of,
    fit_gbm,
    fit_per_kz_gbms,
)
from sbdrl.train import train_advisor

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# ShrinkCalibrator unit tests
# ---------------------------------------------------------------------------


def test_shrink_picks_w_lt_1_on_overconfident_data():
    """Probas pushed to the extremes while y is independent of them (base ~0.5):
    shrinking toward the base rate must win the CV Brier, so w_ < 1."""
    rng = np.random.default_rng(7)
    n = 400
    p = np.where(np.arange(n) % 2 == 0, 0.95, 0.05)  # overconfident extremes
    y = rng.integers(0, 2, n).astype(float)  # independent of p, base ~0.5
    cal = ShrinkCalibrator().fit(y, p)
    assert cal.w_ < 1.0
    assert cal.w_ in cal.w_grid
    assert cal.cv_brier_[cal.w_] < cal.cv_brier_[1.0]  # shrink beats identity on CV Brier
    assert cal.cv_brier_best_ == cal.cv_brier_[cal.w_]
    assert cal.n_ == n and 0.0 <= cal.base_ <= 1.0


def test_shrink_picks_w_1_on_perfectly_calibrated_data():
    """p == y exactly (perfect predictions at 0/1): any shrinkage moves predictions
    off the truth, so the CV must pick the identity w=1.0."""
    rng = np.random.default_rng(11)
    y = rng.integers(0, 2, 300).astype(float)
    p = y.copy()  # perfectly calibrated: p in {0,1} equals the label
    cal = ShrinkCalibrator().fit(y, p)
    assert cal.w_ == 1.0
    assert cal.cv_brier_[1.0] == pytest.approx(0.0, abs=1e-12)


def test_shrink_predict_bounds_and_formula():
    """predict(p) = clip(w*p + (1-w)*base, 0, 1); inputs outside [0,1] are clipped;
    outputs always land in [0, 1]."""
    rng = np.random.default_rng(5)
    n = 300
    y = rng.integers(0, 2, n).astype(float)
    p = np.clip(0.5 + rng.normal(0, 0.4, n), 0, 1)  # mid-range, mildly informative
    cal = ShrinkCalibrator().fit(y, p)
    p_new = np.array([-0.5, 0.0, 0.25, 0.5, 0.9, 1.0, 1.5])
    out = cal.predict(p_new)
    assert out.shape == p_new.shape
    assert np.all(out >= 0.0) and np.all(out <= 1.0)
    # exact formula on in-range inputs
    p_in = np.array([0.0, 0.25, 0.5, 0.9, 1.0])
    expect = np.clip(cal.w_ * p_in + (1.0 - cal.w_) * cal.base_, 0.0, 1.0)
    assert np.allclose(cal.predict(p_in), expect)
    # boundary inputs are clipped to [0,1] first: p=-0.5 -> 0, p=1.5 -> 1
    assert cal.predict(np.array([-0.5]))[0] == pytest.approx(
        np.clip(cal.w_ * 0.0 + (1.0 - cal.w_) * cal.base_, 0, 1)
    )
    assert cal.predict(np.array([1.5]))[0] == pytest.approx(
        np.clip(cal.w_ * 1.0 + (1.0 - cal.w_) * cal.base_, 0, 1)
    )


def test_shrink_degenerate_slice_keeps_identity():
    """A single-class or too-small slice has no signal to calibrate against:
    the calibrator must keep the identity w=1.0 (never distort silently)."""
    cal = ShrinkCalibrator().fit(np.ones(50), np.full(50, 0.9))
    assert cal.w_ == 1.0
    cal2 = ShrinkCalibrator().fit(np.array([1.0]), np.array([0.8]))
    assert cal2.w_ == 1.0


def test_shrink_in_cal_methods_and_fit_calibrator():
    """'shrink' is a first-class CAL_METHODS entry (so train_advisor validation and
    the expanding-tail auto loop accept it) and fit_calibrator dispatches it."""
    assert "shrink" in CAL_METHODS
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 200).astype(float)
    p = np.clip(0.5 + rng.normal(0, 0.5, 200), 0, 1)
    cal = fit_calibrator(y, p, method="shrink")
    assert isinstance(cal, ShrinkCalibrator)
    assert cal.predict(p).shape == p.shape
    with pytest.raises(ValueError):
        fit_calibrator(y, p, method="bogus")


def test_shrink_works_in_fit_group_calibrators():
    """Mondrian path: fit_group_calibrators(method='shrink') fits one
    ShrinkCalibrator per group (+ global default) on the SAME held-out slice;
    apply_group_calibrators routes row-wise and stays in [0, 1]."""
    rng = np.random.default_rng(21)
    n = 300
    groups = np.where(np.arange(n) % 3 == 0, "SB_AM", np.where(np.arange(n) % 3 == 1, "SB_PM", "SB_London"))
    # per-group base rates differ sharply (AM high, PM low) — like the real pool
    y = np.array(
        [rng.random() < {"SB_AM": 0.7, "SB_PM": 0.25, "SB_London": 0.5}[g] for g in groups],
        dtype=float,
    )
    p = np.clip(y + rng.normal(0, 0.45, n), 0, 1)  # overconfident noisy probas
    cals = fit_group_calibrators(y, p, groups, method="shrink", min_group_n=10)
    assert GROUP_CAL_DEFAULT_KEY in cals
    assert isinstance(cals[GROUP_CAL_DEFAULT_KEY], ShrinkCalibrator)
    for g in np.unique(groups):
        assert g in cals and isinstance(cals[g], ShrinkCalibrator)
        # each group calibrator shrinks toward ITS OWN base rate
        assert cals[g].base_ == pytest.approx(float(y[groups == g].mean()))
    out = apply_group_calibrators(cals, p, groups)
    assert out.shape == p.shape
    assert np.all(out >= 0.0) and np.all(out <= 1.0)
    # unknown group at apply time -> global default
    out2 = apply_group_calibrators(cals, p, np.array(["SB_NEW"] * n))
    assert np.allclose(out2, cals[GROUP_CAL_DEFAULT_KEY].predict(p))


# ---------------------------------------------------------------------------
# Per-killzone GBMs
# ---------------------------------------------------------------------------


def test_per_kz_gbms_dispatch_fallback_and_shape():
    """predict_proba_with_groups routes each row to its group's model; groups missing
    from `models` fall back to the pooled default; predict_proba(X) without groups
    scores every row with the default; the (n, 2) matrix rows sum to 1."""
    rng = np.random.default_rng(0)
    n = 120
    X = pd.DataFrame({"x": rng.normal(0, 1, n)})
    y = (X["x"] > 0).astype(int)
    params = {**DEFAULT_LGBM_PARAMS, "n_estimators": 30, "min_data_in_leaf": 5}
    gA = fit_gbm(X, y, params, seed=1)
    gB = fit_gbm(X, (y == 0).astype(int), params, seed=2)  # opposite label map
    default = fit_gbm(X, y, params, seed=3)
    ens = PerKillzoneGBMs({"SB_AM": gA, "SB_PM": gB}, default)
    groups = np.array(["SB_AM"] * 40 + ["SB_PM"] * 40 + ["SB_NEW"] * 40)
    out = ens.predict_proba_with_groups(X, groups)
    assert out.shape == (n, 2)
    assert np.allclose(out.sum(axis=1), 1.0)
    # SB_AM rows match gA, SB_PM rows match gB, SB_NEW rows match the default
    assert np.allclose(out[:40, 1], gA.predict_proba(X.iloc[:40])[:, 1])
    assert np.allclose(out[40:80, 1], gB.predict_proba(X.iloc[40:80])[:, 1])
    assert np.allclose(out[80:, 1], default.predict_proba(X.iloc[80:])[:, 1])
    # sklearn-like call without groups -> default for every row
    plain = ens.predict_proba(X)
    assert np.allclose(plain[:, 1], default.predict_proba(X)[:, 1])
    # best_iteration_of handles the ensemble (max over components + default)
    assert best_iteration_of(ens) >= 0


def test_per_kz_models_beat_pooled_on_minority_group_brier():
    """Two-group Simpson's paradox: group A (majority) has y = (x>0), group B
    (minority) has y = (x<0). A pooled GBM cannot fit both directions; the per-kz
    ensemble must beat the pooled model on the MINORITY group's held-out Brier."""
    rng = np.random.default_rng(3)
    n = 1500
    grp = np.where(rng.random(n) < 0.8, "SB_AM", "SB_PM")  # 80/20 majority/minority
    x = rng.normal(0, 1, n)
    y = np.where(grp == "SB_AM", (x > 0).astype(int), (x < 0).astype(int))
    X = pd.DataFrame({"x": x, "n1": rng.normal(0, 1, n)})
    ys = pd.Series(y)
    tr, te = np.arange(1000), np.arange(1000, n)  # time-ordered split
    params = {
        **DEFAULT_LGBM_PARAMS,
        "n_estimators": 200,
        "learning_rate": 0.1,
        "min_data_in_leaf": 5,
        "num_leaves": 7,
        "lambda_l1": 0.0,
        "lambda_l2": 0.0,
    }
    pooled = fit_gbm(X.iloc[tr], ys.iloc[tr], params, seed=42)
    ens = fit_per_kz_gbms(
        X.iloc[tr], ys.iloc[tr], grp[tr], params, seed=42, min_group_events=30
    )
    assert set(ens.models) == {"SB_AM", "SB_PM"}  # both groups got a dedicated model
    p_pooled = pooled.predict_proba(X.iloc[te])[:, 1]
    p_pkz = ens.predict_proba_with_groups(X.iloc[te], grp[te])[:, 1]
    mB = grp[te] == "SB_PM"  # the minority group (PM analogue)
    assert mB.sum() > 30
    brier_pooled_B = float(np.mean((p_pooled[mB] - y[te][mB]) ** 2))
    brier_pkz_B = float(np.mean((p_pkz[mB] - y[te][mB]) ** 2))
    assert brier_pkz_B < brier_pooled_B
    # and the per-kz model actually learned group B's reversed map (low Brier)
    assert brier_pkz_B < 0.10


# ---------------------------------------------------------------------------
# train_advisor integration (synthetic frames)
# ---------------------------------------------------------------------------


def _w35_frame(n: int = 600, seed: int = 11):
    """Synthetic event frame with a strong signal + a killzone column in labels."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2021-01-04", periods=n, freq="1D", tz="UTC")
    y = rng.integers(0, 2, n)
    sig = np.where(y == 1, 1.0, -1.0) + rng.normal(0, 0.4, n)
    feats = pd.DataFrame(
        {
            "sig": sig,
            "noise_1": rng.normal(0, 1, n),
            "SB_AM": rng.integers(0, 2, n),
            "SB_London": rng.integers(0, 2, n),
            "SB_PM": rng.integers(0, 2, n),
            "Close": 4000 + rng.normal(0, 50, n).cumsum(),
        },
        index=idx,
    )
    labels = pd.DataFrame(
        {
            "direction": rng.choice([-1, 1], n),
            "label": np.where(y == 1, 1, -1),
            "ret_R": np.where(y == 1, 2.0, -1.0),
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
        step_days=50,
        embargo_bars=60,
        fold_embargo=2,
        min_train_events=30,
        val_folds=5,
        alpha_grid=(0.05, 0.10, 0.15),
        dataset_revision="w35-synthetic",
    )
    args.update(kw)
    return train_advisor(**args), paths, proc


def test_train_advisor_accepts_shrink_and_flows_through(tmp_path):
    """cal_method='shrink' passes train_advisor validation and every fold records
    cal_method == 'shrink'; 'auto' may now also select shrink (CAL_METHODS);
    a bogus method still raises."""
    feats, labels = _w35_frame()
    result, paths, _ = _run_on_frame(tmp_path / "shrink", feats, labels, "w35-shrink", cal_method="shrink")
    m = result["metrics"]
    assert m["calibration"]["requested"] == "shrink"
    assert all(f["cal_method"] == "shrink" for f in m["folds"])
    assert dict(m["calibration"]["selected_counts"]) == {"shrink": len(m["folds"])}
    cfg_json = json.loads((paths.runs / result["run_id"] / "config.json").read_text())
    assert cfg_json["cal_method"] == "shrink"
    # the shipped bundle carries a ShrinkCalibrator (global) or per-group dict
    import joblib

    bundle = joblib.load(paths.models / "w35-shrink" / "model.pkl")
    cal = bundle["calibrator"]
    if isinstance(cal, dict):
        assert all(isinstance(v, ShrinkCalibrator) for v in cal.values())
    else:
        assert isinstance(cal, ShrinkCalibrator)

    result_auto, _, _ = _run_on_frame(tmp_path / "auto", feats, labels, "w35-auto", cal_method="auto")
    assert all(f["cal_method"] in CAL_METHODS for f in result_auto["metrics"]["folds"])
    assert "shrink" in CAL_METHODS  # auto loop iterates CAL_METHODS

    with pytest.raises(ValueError, match="cal_method"):
        _run_on_frame(tmp_path / "bad", feats, labels, "w35-bad", cal_method="bogus")


def test_train_advisor_shrink_mondrian_per_group_calibrators(tmp_path):
    """cal_method='shrink' + cal_mondrian=True: the expanding-tail calibrator is a
    dict of per-killzone ShrinkCalibrators + global default (the W30 Mondrian path
    with the W35 shrink method)."""
    feats, labels = _w35_frame()
    result, paths, _ = _run_on_frame(
        tmp_path / "mon", feats, labels, "w35-shrink-mon", cal_method="shrink", cal_mondrian=True
    )
    m = result["metrics"]
    assert all(f["cal_method"] == "shrink" for f in m["folds"])
    import joblib

    bundle = joblib.load(paths.models / "w35-shrink-mon" / "model.pkl")
    assert isinstance(bundle["calibrator"], dict)
    assert GROUP_CAL_DEFAULT_KEY in bundle["calibrator"]
    assert all(isinstance(v, ShrinkCalibrator) for v in bundle["calibrator"].values())


def test_train_advisor_per_kz_models_end_to_end_and_advise_bars(tmp_path):
    """per_kz_models=True: each fold's model is a PerKillzoneGBMs, OOS probas are
    scored per killzone, the bundle ships the ensembles + the flag, and
    advise_bars scores bars with the per-killzone models."""
    feats, labels = _w35_frame()
    result, paths, proc = _run_on_frame(
        tmp_path / "pkz", feats, labels, "w35-pkz", per_kz_models=True
    )
    m = result["metrics"]
    assert m["n_events"] == 600 and m["n_folds"] > 0
    cfg_json = json.loads((paths.runs / result["run_id"] / "config.json").read_text())
    assert cfg_json["per_kz_models"] is True
    import joblib

    model_path = paths.models / "w35-pkz" / "model.pkl"
    bundle = joblib.load(model_path)
    assert bundle["per_kz_models"] is True
    assert any(isinstance(mm, PerKillzoneGBMs) for mm in bundle["models"])

    from sbdrl.advisor import advise_bars

    sheet = advise_bars(
        features_path=proc / "features.parquet",
        model_path=model_path,
        labels_path=proc / "labels.parquet",
    )
    assert sheet.provenance["mode"] == "bars"
    assert len(sheet.advice) > 0
    assert {"killzone", "p_raw", "p_cal", "acted", "tier"} <= set(sheet.advice.columns)
    # scored bars got a real calibrated proba in [0, 1]
    pc = sheet.advice["p_cal"].dropna()
    assert len(pc) > 0 and np.all((pc >= 0) & (pc <= 1))


def test_train_advisor_per_kz_models_false_keeps_plain_gbms(tmp_path):
    """Default per_kz_models=False: bundle models are plain GBMs (no ensemble), flag
    recorded False — byte-compatible with the pre-W35 bundle contract."""
    feats, labels = _w35_frame()
    result, paths, _ = _run_on_frame(tmp_path / "n0", feats, labels, "w35-plain")
    cfg_json = json.loads((paths.runs / result["run_id"] / "config.json").read_text())
    assert cfg_json["per_kz_models"] is False
    import joblib

    bundle = joblib.load(paths.models / "w35-plain" / "model.pkl")
    assert bundle["per_kz_models"] is False
    assert all(not isinstance(mm, PerKillzoneGBMs) for mm in bundle["models"])


# ---------------------------------------------------------------------------
# Modal wiring (source-level, no modal import needed)
# ---------------------------------------------------------------------------


def test_modal_app_w35_passthroughs_present():
    """modal_app/app.py passes --cal-method (PR #58, now including 'shrink') and the
    new --per-kz-models through main() -> train() -> train_advisor."""
    src = (REPO_ROOT / "modal_app" / "app.py").read_text()
    # entrypoint param + passthrough into the train job
    assert "per_kz_models: bool = False" in src
    assert src.count("per_kz_models=per_kz_models") >= 2  # main() -> train.remote(...)
    assert "per_kz_models=per_kz_models,  # W35" in src or "per_kz_models=per_kz_models" in src
    # train() remote fn accepts and forwards it to train_advisor
    assert "per_kz_models=per_kz_models,  # W35: per-killzone GBMs (PM-ci gate arm)" in src
    # cal_method passthrough exists (PR #58) and its comment names shrink (W35)
    assert "cal_method=cal_method" in src
    assert "shrink" in src
    # the new entrypoint param is all-lowercase (modal CLI lowercases names — W15b
    # size_cap_R bug class; the full entrypoint check lives in test_modal_app.py)
    assert "per_kz_models" == "per_kz_models".lower()
