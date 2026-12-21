"""W47 tests: APS / RAPS conformal sets (audit Q5 — Romano et al. 2020
arXiv:2006.02544; Angelopoulos et al. 2021 arXiv:2009.14715) as alternatives to
the threshold split-conformal set in ``models/calibration.py`` + the
``train.py``/``modal_app`` passthrough (``--conformal-mode {threshold,aps,raps}``,
``--raps-k-reg``, ``--raps-lambda``).

Pinned properties:
- APS marginal coverage >= 1 - alpha ON AVERAGE on synthetic skewed proba
  distributions (the finite-sample guarantee holds for any conformity score).
- RAPS sets are no larger than APS sets on average (size regularization).
- Default ``threshold`` mode is byte-identical (explicit vs default constructor
  AND through ``train_advisor``: identical OOS probas/sets/act flags).
- Zero NaN in the emitted sets/scores; deterministic (same input -> same sets).
- Leakage-free: ``q_hat`` depends only on the calibration slice (per group for
  Mondrian — mutating another group's cal rows leaves a group's quantile
  untouched; mutating TEST rows never changes the fitted quantile).
- Mondrian per-killzone is preserved for aps/raps (per-group coverage >= 1-alpha
  on each group's own points, up to the finite-sample slack).
- ACI (``adapt_aci``) is threshold-only: aps/raps raise ``ValueError``.
- Validation: bad mode / bad raps grid / aci+aps all raise ``ValueError``.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from sbdrl.models.calibration import (
    CONFORMAL_MODES,
    MondrianConformalAdvisor,
    RAPSConformalAdvisor,
    make_conformal_advisor,
    parse_raps_grid,
    predict_set,
    proba3,
    set_coverage,
)
from sbdrl.train import train_advisor, tune_act_rule


def _skewed_proba(n: int, rng: np.random.Generator, a: float = 2.0, b: float = 5.0):
    """Skewed P(win) draw + the 3-class matrix + the realized label."""
    p = rng.beta(a, b, n)
    P = proba3(p, 0.0)
    y = np.where(rng.random(n) < p, 1, -1)
    return p, P, y


# ---------------------------------------------------------------------------
# APS marginal coverage on synthetic skewed proba distributions
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("alpha", [0.05, 0.10, 0.15])
def test_aps_marginal_coverage_at_least_one_minus_alpha_on_average(alpha):
    """E[coverage] >= 1 - alpha over calibration draws (finite-sample guarantee).

    60 independent trials (cal n=2000, test n=4000) of a skewed Beta(2,5)
    P(win); the AVERAGE test coverage must be >= 1 - alpha - 0.005 (the
    guarantee is in expectation; the slack only absorbs Monte-Carlo noise of
    the average, not a systematic miss).
    """
    covs = []
    for s in range(60):
        rng = np.random.default_rng(10_000 + s)
        _, Pc, yc = _skewed_proba(2000, rng)
        _, Pt, yt = _skewed_proba(4000, rng)
        adv = make_conformal_advisor("aps", alpha).fit(Pc, yc)
        sets = adv.predict_set(Pt)
        assert not np.isnan(sets.astype(float)).any()
        covs.append(set_coverage(yt, sets))
    assert float(np.mean(covs)) >= 1.0 - alpha - 0.005


def test_raps_keeps_marginal_coverage_too():
    """RAPS is still a conformity score: average coverage >= 1 - alpha - slack."""
    alpha = 0.10
    covs = []
    for s in range(60):
        rng = np.random.default_rng(20_000 + s)
        _, Pc, yc = _skewed_proba(2000, rng)
        _, Pt, yt = _skewed_proba(4000, rng)
        adv = make_conformal_advisor("raps", alpha, raps_k_reg=1, raps_lambda=0.3).fit(Pc, yc)
        covs.append(set_coverage(yt, adv.predict_set(Pt)))
    assert float(np.mean(covs)) >= 1.0 - alpha - 0.005


# ---------------------------------------------------------------------------
# RAPS sets no larger than APS on average
# ---------------------------------------------------------------------------
def test_raps_sets_no_larger_than_aps_on_average():
    """On a FLAT proba distribution (mass spread over classes) with k_reg < K,
    the size penalty bites: mean RAPS set size <= mean APS set size."""
    rng = np.random.default_rng(7)
    n = 4000
    # near-uniform 3-class probas (Dirichlet with small concentration) — the
    # regime where APS sets are large and the RAPS penalty is informative
    P = rng.dirichlet([0.7, 0.7, 0.7], n)
    y = np.array([rng.choice(3, p=P[i]) for i in range(n)])
    y3 = np.where(y == 2, 1, -1)  # map class index 2 -> +1 win, else -1
    alpha = 0.10
    aps = make_conformal_advisor("aps", alpha).fit(P, y3)
    raps = make_conformal_advisor("raps", alpha, raps_k_reg=1, raps_lambda=0.5).fit(P, y3)
    size_aps = aps.predict_set(P).sum(axis=1).mean()
    size_raps = raps.predict_set(P).sum(axis=1).mean()
    assert size_raps <= size_aps + 1e-12
    # and on the skewed distribution the ordering also holds for k_reg < K
    rng = np.random.default_rng(11)
    _, Ps, ys = _skewed_proba(4000, rng)
    aps2 = make_conformal_advisor("aps", alpha).fit(Ps, ys)
    raps2 = make_conformal_advisor("raps", alpha, raps_k_reg=2, raps_lambda=0.4).fit(Ps, ys)
    assert raps2.predict_set(Ps).sum(axis=1).mean() <= aps2.predict_set(Ps).sum(axis=1).mean() + 1e-12


def test_raps_kreg_ge_K_degenerates_to_aps():
    """With K=3 classes and k_reg >= 3 the penalty is identically 0 -> RAPS == APS."""
    rng = np.random.default_rng(5)
    _, P, y = _skewed_proba(1500, rng)
    aps = make_conformal_advisor("aps", 0.10).fit(P, y)
    raps = make_conformal_advisor("raps", 0.10, raps_k_reg=5, raps_lambda=0.9).fit(P, y)
    assert raps.q_hat == pytest.approx(aps.q_hat)
    assert np.array_equal(raps.predict_set(P), aps.predict_set(P))


# ---------------------------------------------------------------------------
# Determinism + zero NaN
# ---------------------------------------------------------------------------
def test_aps_raps_deterministic_and_nan_free():
    rng = np.random.default_rng(13)
    _, P, y = _skewed_proba(800, rng)
    for mode, kw in [("aps", {}), ("raps", {"raps_k_reg": 1, "raps_lambda": 0.2})]:
        adv = make_conformal_advisor(mode, 0.10, **kw).fit(P, y)
        s1 = adv.predict_set(P)
        s2 = adv.predict_set(P.copy())
        assert np.array_equal(s1, s2)  # deterministic (seeded per call)
        assert not np.isnan(s1.astype(float)).any()
        assert np.isfinite(adv.q_hat)
        # degenerate all-zero row: no NaN, covered by any q_hat >= 0
        P0 = np.vstack([P, np.zeros((1, 3))])
        s0 = adv.predict_set(P0)
        assert not np.isnan(s0.astype(float)).any()
        assert s0[-1].sum() >= 1


# ---------------------------------------------------------------------------
# Default threshold mode byte-identical
# ---------------------------------------------------------------------------
def test_threshold_mode_explicit_equals_default():
    rng = np.random.default_rng(21)
    _, P, y = _skewed_proba(1200, rng)
    g = np.where(rng.random(len(y)) < 0.5, "SB_AM", "SB_PM")
    m_default = MondrianConformalAdvisor(alpha=0.10, alpha_margin=0.05).fit(P, y, g)
    m_explicit = MondrianConformalAdvisor(
        alpha=0.10, alpha_margin=0.05, conformal_mode="threshold",
        raps_k_reg=5, raps_lambda=0.1, conformal_seed=42,
    ).fit(P, y, g)
    assert np.array_equal(m_default.predict_set(P, g), m_explicit.predict_set(P, g))
    for gg in ("SB_AM", "SB_PM", "default"):
        assert m_default._q_hat(gg) == m_explicit._q_hat(gg)
    # pooled single advisor too
    from sbdrl.models.calibration import ConformalAdvisor

    a_default = ConformalAdvisor(alpha=0.10).fit(P, y)
    a_explicit = make_conformal_advisor("threshold", 0.10).fit(P, y)
    assert np.array_equal(a_default.predict_set(P), a_explicit.predict_set(P))
    assert a_default.q_hat == a_explicit.q_hat


def test_tune_act_rule_threshold_default_byte_identical():
    rng = np.random.default_rng(33)
    n = 1200
    p = rng.beta(2, 5, n)
    y01 = (rng.random(n) < p).astype(int)
    ret = np.where(y01 == 1, 1.5, -1.0)
    g = np.where(rng.random(n) < 0.5, "SB_AM", "SB_PM")
    kw = dict(
        cost=0.001, alpha_grid=(0.05, 0.10, 0.15), p_thresh_grid=(0.5, 0.6, 0.7),
        flat_mass=0.0, min_act_rate=0.05, coverage_band=(0.0, 1.0),
        groups=g, alpha_margin=0.05,
    )
    t_default = tune_act_rule(p, y01, ret, **kw)
    t_explicit = tune_act_rule(p, y01, ret, conformal_mode="threshold", **kw)
    assert t_default["alpha"] == t_explicit["alpha"]
    assert t_default["p_thresh"] == t_explicit["p_thresh"]
    assert t_default["conformal_mode"] == t_explicit["conformal_mode"] == "threshold"
    P = proba3(p, 0.0)
    assert np.array_equal(
        predict_set(t_default["conformal"], P, g), predict_set(t_explicit["conformal"], P, g)
    )


# ---------------------------------------------------------------------------
# Leakage-free: quantiles depend only on the calibration slice (per group)
# ---------------------------------------------------------------------------
def test_mondrian_quantiles_are_group_local_and_test_independent():
    rng = np.random.default_rng(41)
    n = 2400
    _, P, y = _skewed_proba(n, rng)
    g = np.where(rng.random(n) < 0.5, "SB_AM", "SB_PM")
    for mode in CONFORMAL_MODES:
        m = MondrianConformalAdvisor(alpha=0.10, conformal_mode=mode).fit(P, y, g)
        q_am_before = m._q_hat("SB_AM")
        # mutate the OTHER group's calibration rows + labels -> AM quantile unchanged
        P2, y2 = P.copy(), y.copy()
        msk = g == "SB_PM"
        P2[msk] = 1.0 - P2[msk]
        y2[msk] = -y2[msk]
        m2 = MondrianConformalAdvisor(alpha=0.10, conformal_mode=mode).fit(P2, y2, g)
        assert m2._q_hat("SB_AM") == q_am_before
        # mutating TEST rows never changes a fitted quantile
        q_before = m._q_hat("SB_AM")
        _ = m.predict_set(P[::-1] + 1e-9, g[::-1])  # arbitrary other rows
        assert m._q_hat("SB_AM") == q_before
    # pooled advisor: fit slice only
    adv = make_conformal_advisor("aps", 0.10).fit(P, y)
    q0 = adv.q_hat
    _ = adv.predict_set(proba3(rng.random(500), 0.0))
    assert adv.q_hat == q0


def test_mondrian_aps_per_group_coverage():
    """Per-group finite-sample guarantee: coverage_g >= 1 - alpha - slack on
    each group's own calibration points (fresh test points per group)."""
    rng = np.random.default_rng(43)
    alpha = 0.10
    g = np.where(rng.random(4000) < 0.5, "SB_AM", "SB_PM")
    _, Pc, yc = _skewed_proba(2000, rng)
    _, Pt, yt = _skewed_proba(2000, rng)
    m = MondrianConformalAdvisor(alpha=alpha, conformal_mode="aps").fit(Pc, yc, g[:2000])
    sets = predict_set(m, Pt, g[2000:])
    for gg in ("SB_AM", "SB_PM"):
        mm = g[2000:] == gg
        cov = set_coverage(yt[mm], sets[mm])
        assert cov >= 1.0 - alpha - 0.03, (gg, cov)


# ---------------------------------------------------------------------------
# Validation (loud, never silent)
# ---------------------------------------------------------------------------
def test_validation_raises():
    rng = np.random.default_rng(51)
    _, P, y = _skewed_proba(200, rng)
    with pytest.raises(ValueError):
        MondrianConformalAdvisor(alpha=0.1, conformal_mode="nope")
    with pytest.raises(ValueError):
        make_conformal_advisor("nope", 0.1)
    with pytest.raises(ValueError):
        parse_raps_grid("0", name="--raps-k-reg", integer=True)
    with pytest.raises(ValueError):
        parse_raps_grid("-0.1", name="--raps-lambda")
    with pytest.raises(ValueError):
        parse_raps_grid("abc", name="--raps-lambda")
    with pytest.raises(ValueError):
        RAPSConformalAdvisor(alpha=0.1, raps_k_reg=0)
    with pytest.raises(ValueError):
        RAPSConformalAdvisor(alpha=0.1, raps_lambda=-1.0)
    # ACI is threshold-only
    aps = make_conformal_advisor("aps", 0.1).fit(P, y)
    with pytest.raises(ValueError):
        aps.adapt_aci(P, y)
    m = MondrianConformalAdvisor(alpha=0.1, conformal_mode="raps").fit(
        P, y, np.array(["SB_AM"] * len(y))
    )
    with pytest.raises(ValueError):
        m.adapt_aci(P, y, np.array(["SB_AM"] * len(y)))
    # tune_act_rule: aci + aps rejected, bad mode rejected
    p = rng.beta(2, 5, 300)
    y01 = (rng.random(300) < p).astype(int)
    with pytest.raises(ValueError):
        tune_act_rule(
            p, y01, np.where(y01 == 1, 1.0, -1.0), cost=0.001, alpha_grid=(0.1,),
            p_thresh_grid=(0.5,), flat_mass=0.0, min_act_rate=0.0, coverage_band=(0.0, 1.0),
            conformal_mode="aps", adaptive_conformal=True,
        )
    with pytest.raises(ValueError):
        tune_act_rule(
            p, y01, np.where(y01 == 1, 1.0, -1.0), cost=0.001, alpha_grid=(0.1,),
            p_thresh_grid=(0.5,), flat_mass=0.0, min_act_rate=0.0, coverage_band=(0.0, 1.0),
            conformal_mode="bad",
        )


def test_parse_raps_grid_shapes():
    assert parse_raps_grid("5", name="k", integer=True) == (5,)
    assert parse_raps_grid("1,2,3,5", name="k", integer=True) == (1, 2, 3, 5)
    assert parse_raps_grid("0.05,0.1,0.2", name="l") == (0.05, 0.1, 0.2)
    assert parse_raps_grid(None, name="k", integer=True) == (5,)
    assert parse_raps_grid("", name="l") == (0.1,)
    assert parse_raps_grid((2, 4), name="k", integer=True) == (2, 4)
    assert parse_raps_grid("0.1,0.1,0.2", name="l") == (0.1, 0.2)  # dedupe


# ---------------------------------------------------------------------------
# train_advisor end-to-end: default byte-identical; aps/raps run + record
# ---------------------------------------------------------------------------
def _strong_frame(n: int = 240, seed: int = 11):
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


def _run(tmp_path, feats, labels, exp, **kw):
    from dataclasses import replace

    from sbdrl.config import Config, Paths

    proc = tmp_path / "processed"
    proc.mkdir(parents=True, exist_ok=True)
    feats.to_parquet(proc / "features.parquet")
    labels.to_parquet(proc / "labels.parquet")
    paths = replace(
        Paths(),
        runs=tmp_path / "runs",
        models=tmp_path / "models",
        raw=tmp_path / "raw",
        processed=proc,
    )
    cfg = replace(Config(), paths=paths)
    args = dict(
        features_path=proc / "features.parquet",
        labels_path=proc / "labels.parquet",
        cfg=cfg,
        paths=paths,
        exp=exp,
        train_size_days=60,
        test_size_days=30,
        step_days=30,
        embargo_bars=5,
        val_folds=3,
        min_train_events=10,
        alpha_grid=(0.05, 0.10, 0.15),
        p_thresh_grid=(0.5, 0.6),
        min_act_rate=0.0,
        coverage_band=(0.0, 1.0),
        cal_method="isotonic",
    )
    args.update(kw)
    return train_advisor(**args), paths


def _oos(result, paths):
    return pd.read_parquet(paths.runs / result["run_id"] / "artifacts" / "oos_predictions.parquet")


def test_train_advisor_threshold_default_byte_identical(tmp_path):
    feats, labels = _strong_frame()
    r_default, paths = _run(tmp_path, feats, labels, "w47-thr-default")
    r_explicit, _ = _run(tmp_path, feats, labels, "w47-thr-explicit", conformal_mode="threshold")
    p_default = _oos(r_default, paths)
    p_explicit = _oos(r_explicit, paths)
    assert list(p_default.columns) == list(p_explicit.columns)
    for c in ("proba_raw", "proba_cal", "act", "pos", "conformal_covered"):
        np.testing.assert_array_equal(
            p_default[c].to_numpy(), p_explicit[c].to_numpy(), err_msg=c
        )
    m1, m2 = r_default["metrics"], r_explicit["metrics"]
    assert m1["oos_classification"] == m2["oos_classification"]
    assert m1["acted_rule"]["n_trades"] == m2["acted_rule"]["n_trades"]
    assert m1["conformal_mode"] == m2["conformal_mode"] == "threshold"
    cfg = json.loads((paths.runs / r_explicit["run_id"] / "config.json").read_text())
    assert cfg["conformal_mode"] == "threshold"
    assert cfg["raps_k_reg"] == [5] and cfg["raps_lambda"] == [0.1] and cfg["conformal_seed"] == 42
    # default bundle has NO W47 keys (key-identical to pre-W47)
    import joblib

    b1 = joblib.load(paths.models / "w47-thr-default" / "model.pkl")
    assert "conformal_mode" not in b1


@pytest.mark.parametrize(
    "mode,kw",
    [
        ("aps", {}),
        ("raps", {"raps_k_reg": (1, 2, 3), "raps_lambda": (0.05, 0.1, 0.2)}),
    ],
)
def test_train_advisor_aps_raps_run_record_and_cover(tmp_path, mode, kw):
    feats, labels = _strong_frame()
    r, paths = _run(tmp_path, feats, labels, f"w47-{mode}", conformal_mode=mode, **kw)
    m = r["metrics"]
    assert m["conformal_mode"] == mode
    assert m["tuning"]["conformal_mode"] == mode
    cfg = json.loads((paths.runs / r["run_id"] / "config.json").read_text())
    assert cfg["conformal_mode"] == mode
    if mode == "raps":
        assert cfg["raps_k_reg"] == [1, 2, 3] and cfg["raps_lambda"] == [0.05, 0.1, 0.2]
        assert m["raps_k_reg"] in (1, 2, 3)
    oos = _oos(r, paths)
    assert np.isfinite(oos["proba_cal"].to_numpy()).all()
    assert not oos["act"].isna().any()
    # coverage recorded and finite on the OOS set
    cov = m["conformal_coverage_oos"]
    assert np.isfinite(cov)
    assert 0.0 <= cov <= 1.0
    # bundle carries the mode for non-default modes
    import joblib

    b = joblib.load(paths.models / f"w47-{mode}" / "model.pkl")
    assert b.get("conformal_mode") == mode
    # the shipped advisor is the right mode and reproduces the recorded sets
    conf = b["conformal"]
    assert getattr(conf, "conformal_mode", "threshold") == mode
    P = proba3(oos["proba_cal"].to_numpy(), 0.0)
    g = oos["killzone"].to_numpy()
    sets = predict_set(conf, P, g)
    assert not np.isnan(sets.astype(float)).any()
    # act rule unchanged: act => singleton {win} and p_cal >= p_thresh
    p_th = b["p_thresh"]
    act = oos["act"].to_numpy()
    win_idx = 2
    singleton_win = (sets.sum(axis=1) == 1) & (sets[:, win_idx] == 1)
    assert np.all(act <= (singleton_win & (oos["proba_cal"].to_numpy() >= p_th)).astype(bool))


def test_train_advisor_bad_mode_raises(tmp_path):
    feats, labels = _strong_frame()
    with pytest.raises(ValueError):
        _run(tmp_path, feats, labels, "w47-bad", conformal_mode="nope")
    with pytest.raises(ValueError):
        _run(tmp_path, feats, labels, "w47-bad2", conformal_mode="aps", raps_k_reg="0")
    with pytest.raises(ValueError):
        _run(tmp_path, feats, labels, "w47-bad3", conformal_mode="raps", adaptive_conformal=True)
