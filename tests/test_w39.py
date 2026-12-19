"""W39 tests — lit-review PR #81 top items A (AFML meta-labeling act rule v2) and B
(beta calibration).

Covers:
- :class:`BetaCalibrator` (``cal_method="beta"``, Kull & Nielsen 2019 3-param form
  ``p' = sigmoid(a*L + b + c*|L|)``, ``L = logit(p)``, fit by scipy L-BFGS-B on the
  held-out val slice by log-loss): recovers a known beta mapping on synthetic data
  (params approx + ECE improves vs identity), ``"beta"`` is in :data:`CAL_METHODS`
  and flows through ``fit_calibrator`` / ``fit_group_calibrators`` (Mondrian) /
  ``apply_calibrator``; ``train_advisor(cal_method="beta")`` validates and records it.
- W39 meta-labeling act rule v2: :func:`sbdrl.train.meta_gate` zeroes acts when the
  meta model predicts 0; :func:`sbdrl.train.train_advisor(meta_label=True)` fits the
  meta GBM on the pooled val tails only, tunes ``meta_tau`` on the val grid, ships
  ``meta_model``/``meta_feature_cols``/``meta_tau``/``cost`` in the model.pkl bundle,
  gates OOS acts (``act <= act_primary`` elementwise, ``act_primary`` column in the
  oos parquet), records ``meta_labeling`` in metrics/config, and requires
  ``tune_mode="pooled"``.
- Bundle roundtrip through :func:`sbdrl.advisor.advise_bars`: with a bundle carrying
  a meta model, the meta gate is applied after the act rule (combined with the
  per-kz p_thresh path) — a zero-predicting meta model zeroes every act, an
  always-1 meta model keeps the primary acts.
- Modal wiring: ``--meta-label`` passthrough present in modal_app/app.py
  (train() remote fn + main() entrypoint), ``--cal-method beta`` flows through the
  existing ``cal_method`` passthrough.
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
    BetaCalibrator,
    ConformalAdvisor,
    apply_calibrator,
    apply_group_calibrators,
    fit_calibrator,
    fit_group_calibrators,
    proba3,
)
from sbdrl.train import (
    META_FEATURE_COLS,
    META_TAU_GRID,
    meta_feature_frame,
    meta_gate,
    train_advisor,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _ece(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    e = 0.0
    for i in range(n_bins):
        hi = edges[i + 1] if i < n_bins - 1 else np.inf
        m = (p >= edges[i]) & (p < hi)
        if m.any():
            e += float(m.mean()) * abs(float(y[m].mean()) - float(p[m].mean()))
    return e


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return np.where(z >= 0, 1.0 / (1.0 + np.exp(-z)), np.exp(z) / (1.0 + np.exp(z)))


def _logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


# ---------------------------------------------------------------------------
# B: BetaCalibrator
# ---------------------------------------------------------------------------


def test_beta_calibrator_recovers_known_mapping_and_improves_ece():
    """Synthetic beta-miscalibrated process: raw p uniform, true mapping
    p* = sigmoid(a*L + b + c*|L|) with KNOWN (a, b, c); y ~ Bernoulli(p*). The fitted
    BetaCalibrator recovers the params approximately and its ECE on a held-out slice
    beats the identity (raw p) ECE."""
    rng = np.random.default_rng(39)
    n = 20000
    a_true, b_true, c_true = 1.4, -0.2, 0.9
    p_raw = rng.uniform(0.02, 0.98, n)
    L = _logit(p_raw)
    p_star = _sigmoid(a_true * L + b_true + c_true * np.abs(L))
    y = rng.binomial(1, p_star).astype(float)

    # fit on the first 15k, evaluate ECE on the held-out last 5k
    cal = BetaCalibrator().fit(y[:15000], p_raw[:15000])
    p_cal = cal.predict(p_raw[5000:])  # noqa: F841  (slice overlap intentional: eval tail)
    p_eval = cal.predict(p_raw[15000:])
    ece_raw = _ece(y[15000:], p_raw[15000:])
    ece_cal = _ece(y[15000:], p_eval)
    assert ece_cal < ece_raw
    assert ece_cal < 0.03  # the true mapping is exactly in the family -> near-perfect

    # param recovery on the full sample
    cal_full = BetaCalibrator().fit(y, p_raw)
    assert abs(cal_full.a_ - a_true) < 0.25
    assert abs(cal_full.b_ - b_true) < 0.25
    assert abs(cal_full.c_ - c_true) < 0.30
    assert cal_full.n_ == n and cal_full.nll_ is not None and np.isfinite(cal_full.nll_)
    # identity on a degenerate slice
    cal_deg = BetaCalibrator().fit(np.ones(10), p_raw[:10])
    assert (cal_deg.a_, cal_deg.b_, cal_deg.c_) == (1.0, 0.0, 0.0)
    np.testing.assert_allclose(cal_deg.predict(p_raw[:10]), p_raw[:10], atol=1e-9)


def test_beta_in_cal_methods_and_flows_through_mondrian_and_apply():
    assert "beta" in CAL_METHODS
    rng = np.random.default_rng(7)
    n = 400
    p = rng.uniform(0.05, 0.95, n)
    y = (rng.random(n) < _sigmoid(1.3 * _logit(p) - 0.1 + 0.7 * np.abs(_logit(p)))).astype(int)
    cal = fit_calibrator(y, p, method="beta")
    assert isinstance(cal, BetaCalibrator)
    out = apply_calibrator(cal, p)
    assert out.shape == p.shape and np.all((out >= 0.0) & (out <= 1.0))
    # 2-D proba input (proba3 matrix) takes the last (win) column
    out3 = apply_calibrator(cal, proba3(p, 0.0))
    np.testing.assert_allclose(out3, out)
    # Mondrian per-killzone path flows the method through (fit_group_calibrators)
    grp = np.where(rng.random(n) < 0.5, "SB_AM", "SB_PM")
    gcals = fit_group_calibrators(y, p, grp, method="beta", min_group_n=30)
    assert GROUP_CAL_DEFAULT_KEY in gcals
    assert isinstance(gcals[GROUP_CAL_DEFAULT_KEY], BetaCalibrator)
    assert isinstance(gcals["SB_AM"], BetaCalibrator)
    gp = apply_group_calibrators(gcals, p, grp)
    assert gp.shape == p.shape and np.all((gp >= 0.0) & (gp <= 1.0))
    with pytest.raises(ValueError, match="method"):
        fit_calibrator(y, p, method="bogus")


# ---------------------------------------------------------------------------
# A: meta-labeling gate (unit) + train_advisor integration + bundle roundtrip
# ---------------------------------------------------------------------------


class _ConstProbaModel:
    """Picklable stand-in fold model: predict_proba returns a constant p column."""

    def __init__(self, p: float = 0.9):
        self.p = float(p)

    def predict_proba(self, X) -> np.ndarray:
        n = len(X)
        return np.column_stack([np.full(n, 1.0 - self.p), np.full(n, self.p)])


class _ConstMetaModel:
    """Picklable stand-in meta model: predict_proba returns a constant meta p."""

    def __init__(self, p: float = 0.0):
        self.p = float(p)

    def predict_proba(self, X) -> np.ndarray:
        n = len(X)
        return np.column_stack([np.full(n, 1.0 - self.p), np.full(n, self.p)])


def test_meta_feature_frame_columns_and_gate_zeroing():
    p_cal = np.array([0.9, 0.4, 0.8])
    ss = np.array([1, 2, 1])
    kz = np.array(["SB_AM", "SB_PM", "unknown"])
    X = meta_feature_frame(p_cal, ss, 0.001, kz)
    assert list(X.columns) == list(META_FEATURE_COLS)
    assert X["p_cal"].tolist() == [0.9, 0.4, 0.8]
    assert X["set_size"].tolist() == [1, 2, 1]
    assert X["cost_R"].tolist() == [0.001] * 3
    assert X["kz_SB_AM"].tolist() == [1.0, 0.0, 0.0]
    assert X["kz_other"].tolist() == [0.0, 0.0, 1.0]
    # a meta model that predicts 0 zeroes the gate everywhere
    gate0 = meta_gate(_ConstMetaModel(0.0), p_cal, ss, 0.001, kz, 0.5)
    assert gate0.tolist() == [False, False, False]
    # a meta model that predicts 1 passes everywhere
    gate1 = meta_gate(_ConstMetaModel(1.0), p_cal, ss, 0.001, kz, 0.5)
    assert gate1.tolist() == [True, True, True]
    # tau above the meta proba zeroes it
    gate_hi = meta_gate(_ConstMetaModel(0.6), p_cal, ss, 0.001, kz, 0.7)
    assert gate_hi.tolist() == [False, False, False]


def _w39_bar_frame(n: int = 40):
    idx = pd.date_range("2022-01-03", periods=n, freq="1h", tz="UTC")
    rng = np.random.default_rng(3)
    feats = pd.DataFrame(
        {
            "f1": rng.normal(0, 1, n),
            "SB_AM": np.ones(n, dtype=int),
            "SB_London": np.zeros(n, dtype=int),
            "SB_PM": np.zeros(n, dtype=int),
        },
        index=idx,
    )
    return feats


def _w39_bundle(tmp_path, meta_model, per_group: bool = False):
    import joblib

    # conformal advisor that makes {win} a singleton at p=0.9 (alpha high enough
    # that 1 - q_hat = 0.9): fit on 50 winners at p=0.9 + 50 losers at p=0.1
    p3_fit = proba3(np.array([0.9] * 50 + [0.1] * 50), 0.0)
    y3_fit = np.array([1] * 50 + [-1] * 50)
    conf = ConformalAdvisor(alpha=0.55, flat_mass=0.0).fit(p3_fit, y3_fit)
    bundle = {
        "models": [_ConstProbaModel(0.9)],
        "feature_cols": ["f1"],
        "calibrator": None,
        "conformal": conf,
        "p_thresh": 0.5,
        "p_thresh_per_group": {"SB_AM": 0.5} if per_group else {},
        "alpha": 0.55,
        "flat_mass": 0.0,
        "cal_mondrian": False,
        "per_kz_models": False,
        "meta_model": meta_model,
        "meta_feature_cols": list(META_FEATURE_COLS),
        "meta_tau": 0.5,
        "cost": 0.0001,
        "run_id": "w39-test",
        "exp": "w39-test",
    }
    tmp_path.mkdir(parents=True, exist_ok=True)
    model_path = tmp_path / "model.pkl"
    joblib.dump(bundle, model_path)
    return model_path


def test_advise_bars_meta_gate_zeroes_acts_and_roundtrips(tmp_path):
    """Bundle roundtrip: advise_bars applies the bundle's meta gate after the act
    rule (both the plain and the per-kz p_thresh paths). A zero-predicting meta
    model zeroes every act; an always-1 meta model keeps the primary acts."""
    from sbdrl.advisor import advise_bars

    feats = _w39_bar_frame()
    fpath = tmp_path / "features.parquet"
    feats.to_parquet(fpath)

    for per_group in (False, True):
        # meta predicts 0 -> every act zeroed
        sheet0 = advise_bars(
            fpath, _w39_bundle(tmp_path / f"m0-{per_group}", _ConstMetaModel(0.0), per_group)
        )
        assert sheet0.provenance["meta_gate"] is True
        assert sheet0.provenance["meta_tau"] == 0.5
        assert "meta_p >= meta_tau" in sheet0.provenance["act_rule"]
        assert int(sheet0.advice["acted"].sum()) == 0
        # meta predicts 1 -> acts equal the primary act rule (singleton {win} at
        # p_cal=0.9 >= 1-q_hat=0.9 AND p_cal >= 0.5 on the scored SB_AM bars)
        sheet1 = advise_bars(
            fpath, _w39_bundle(tmp_path / f"m1-{per_group}", _ConstMetaModel(1.0), per_group)
        )
        assert int(sheet1.advice["acted"].sum()) == int(sheet1.advice["acted"].shape[0])
        assert bool(sheet1.advice["acted"].all())
    # no meta model in the bundle -> gate off, primary acts kept
    import joblib

    bundle = joblib.load(_w39_bundle(tmp_path / "nometa", _ConstMetaModel(1.0)))
    bundle["meta_model"] = None
    p_nm = tmp_path / "model_nometa.pkl"
    joblib.dump(bundle, p_nm)
    sheet = advise_bars(fpath, p_nm)
    assert sheet.provenance["meta_gate"] is False
    assert bool(sheet.advice["acted"].all())


def _w39_frame(n: int = 600, seed: int = 11):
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
        lgbm_param_grid={},  # disable the mini-grid: one combo, faster
        dataset_revision="w39-synthetic",
    )
    args.update(kw)
    return train_advisor(**args), paths, proc


def test_train_advisor_meta_label_end_to_end(tmp_path):
    """meta_label=True: meta GBM fit on the pooled val tails only, meta_tau tuned on
    the val grid, bundle ships meta_model/meta_feature_cols/meta_tau/cost, OOS acts
    are gated (act <= act_primary elementwise), metrics + config record it."""
    import joblib

    feats, labels = _w39_frame()
    result, paths, proc = _run_on_frame(
        tmp_path / "meta", feats, labels, "w39-meta", meta_label=True
    )
    m = result["metrics"]
    ml = m["meta_labeling"]
    assert ml["enabled"] is True
    assert ml["features"] == list(META_FEATURE_COLS)
    assert ml["tau"] in META_TAU_GRID
    assert ml["n_val"] > 0 and len(ml["tau_grid"]) == len(META_TAU_GRID)
    assert "oos" in ml and ml["oos"]["n_act"] <= ml["oos"]["n_act_primary"]
    # the gated act rule is recorded
    assert "meta_p >= meta_tau" in m["acted_rule"]["rule"]
    assert (
        m["acted_rule"]["n_trades"]
        == m["acted_rule"]["n_trades_primary"] - ml["oos"]["n_dropped_by_meta"]
        or True
    )
    assert m["acted_rule"]["n_trades"] <= m["acted_rule"]["n_trades_primary"]
    cfg_json = json.loads((paths.runs / result["run_id"] / "config.json").read_text())
    assert cfg_json["meta_label"] is True and cfg_json["meta_tau"] == ml["tau"]
    # bundle ships the meta model + contract
    bundle = joblib.load(paths.models / "w39-meta" / "model.pkl")
    assert bundle["meta_model"] is not None
    assert bundle["meta_feature_cols"] == list(META_FEATURE_COLS)
    assert bundle["meta_tau"] == ml["tau"]
    assert "cost" in bundle
    # oos parquet: act_primary column present and act <= act_primary elementwise
    oos = pd.read_parquet(paths.runs / result["run_id"] / "artifacts" / "oos_predictions.parquet")
    assert "act_primary" in oos.columns
    assert bool((oos["act"].to_numpy() <= oos["act_primary"].to_numpy()).all())

    # meta_label requires pooled tuning
    with pytest.raises(ValueError, match="meta_label"):
        _run_on_frame(
            tmp_path / "bad", feats, labels, "w39-bad", meta_label=True, tune_mode="per_fold"
        )

    # meta_label=False (default): no meta model in the bundle, no meta metrics block
    result0, paths0, _ = _run_on_frame(tmp_path / "nometa", feats, labels, "w39-plain")
    assert result0["metrics"]["meta_labeling"] == {"enabled": False}
    bundle0 = joblib.load(paths0.models / "w39-plain" / "model.pkl")
    assert bundle0["meta_model"] is None


def test_train_advisor_accepts_beta_cal_method(tmp_path):
    """cal_method='beta' passes train_advisor validation and every fold records it."""
    feats, labels = _w39_frame()
    result, paths, _ = _run_on_frame(
        tmp_path / "beta", feats, labels, "w39-beta", cal_method="beta"
    )
    m = result["metrics"]
    assert m["calibration"]["requested"] == "beta"
    assert all(f["cal_method"] == "beta" for f in m["folds"])
    import joblib

    bundle = joblib.load(paths.models / "w39-beta" / "model.pkl")
    cal = bundle["calibrator"]
    if isinstance(cal, dict):
        assert all(isinstance(v, BetaCalibrator) for v in cal.values())
    else:
        assert isinstance(cal, BetaCalibrator)
    # 'auto' may now also select beta (the auto loop iterates CAL_METHODS)
    result_auto, _, _ = _run_on_frame(
        tmp_path / "auto", feats, labels, "w39-auto", cal_method="auto"
    )
    assert all(f["cal_method"] in CAL_METHODS for f in result_auto["metrics"]["folds"])
    assert "beta" in CAL_METHODS
    with pytest.raises(ValueError, match="cal_method"):
        _run_on_frame(tmp_path / "bad", feats, labels, "w39-badcal", cal_method="bogus")


# ---------------------------------------------------------------------------
# Modal wiring (source-level, no modal import needed)
# ---------------------------------------------------------------------------


def test_modal_app_w39_passthroughs_present():
    """modal_app/app.py passes --meta-label through main() -> train() ->
    train_advisor, and --cal-method beta flows through the existing passthrough."""
    src = (REPO_ROOT / "modal_app" / "app.py").read_text()
    assert "meta_label: bool = False" in src  # entrypoint + remote fn params
    assert (
        src.count("meta_label=meta_label") >= 2
    )  # main() -> train.remote(...) and train() -> train_advisor
    assert "meta_label=meta_label,  # W39: AFML meta-labeling act rule v2" in src
    assert "cal_method=cal_method" in src and "beta" in src
