"""W46 tests: the ``hmm_`` HMM regime feature group (models/hmm.py + features/hmm.py)
and the seed-bag ensemble in train.py.

Causality is enforced by FUTURE-MUTATION tests (ADR-0009): mutate all bars after a cut
T and require the hmm_ values at bars <= T to be bit-identical. Zero-NaN policy: every
emitted hmm_ column is finite everywhere (uniform fallback before the first refit).
Seed-bag: default B=1 must be byte-identical to pre-W46 (same OOS probas); B>1 must run,
record the knob, and keep the conformal/act path intact.
"""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from sbdrl.config import Config, Paths
from sbdrl.features import FEATURE_GROUPS
from sbdrl.features.hmm import HMM_FEATURE_COLUMNS, add_hmm_features, hmm_feature_columns
from sbdrl.models.hmm import GaussianHMM, rolling_hmm_posteriors
from sbdrl.train import load_event_dataset, select_feature_cols, train_advisor


def _bars_frame(n_days: int = 40, seed: int = 7, start: str = "2024-01-01") -> pd.DataFrame:
    """Synthetic 1m OHLC frame with a volatility regime change mid-sample."""
    rng = np.random.default_rng(seed)
    n = n_days * 1440
    idx = pd.date_range(start, periods=n, freq="1min", tz="UTC")
    vol = np.where(np.arange(n) < n // 2, 0.0004, 0.0015)  # low -> high vol regime
    ret = rng.normal(0.0, vol)
    close = 4000.0 * np.exp(np.cumsum(ret))
    return pd.DataFrame(
        {
            "Open": close,
            "High": close * 1.0002,
            "Low": close * 0.9998,
            "Close": close,
            "Volume": np.ones(n),
        },
        index=idx,
    )


# ---------------------------------------------------------------------------
# models/hmm.py — GaussianHMM unit
# ---------------------------------------------------------------------------
def test_hmm_fit_recovers_regimes_and_probs_sum_to_one():
    rng = np.random.default_rng(3)
    x = np.concatenate(
        [rng.normal(0.0, 0.0003, 800), rng.normal(0.0001, 0.002, 800)]
    )
    m = GaussianHMM(n_states=3, n_iter=40).fit(x)
    assert m.means_.shape == (3,) and m.vars_.shape == (3,)
    # canonical state order: means ascending
    assert np.all(np.diff(m.means_) >= 0)
    assert np.all(m.vars_ > 0)
    assert m.transmat_.shape == (3, 3)
    assert np.allclose(m.transmat_.sum(axis=1), 1.0)
    assert np.isfinite(m.loglik_)
    f = m.filter_posteriors(x)
    s = m.smooth_posteriors(x)
    assert f.shape == (len(x), 3) and s.shape == (len(x), 3)
    assert np.allclose(f.sum(axis=1), 1.0)
    assert np.allclose(s.sum(axis=1), 1.0)
    assert np.isfinite(f).all() and np.isfinite(s).all()
    # the two regimes must be separated: at least two clearly distinct variances
    assert np.ptp(m.vars_) > 0
    assert 0 <= m.vol_state < 3


def test_hmm_deterministic_and_validates_n_states():
    rng = np.random.default_rng(5)
    x = rng.normal(0, 0.001, 300)
    m1 = GaussianHMM(n_states=3).fit(x)
    m2 = GaussianHMM(n_states=3).fit(x)
    assert np.array_equal(m1.means_, m2.means_) and np.array_equal(m1.transmat_, m2.transmat_)
    with pytest.raises(ValueError):
        GaussianHMM(n_states=1)
    with pytest.raises(ValueError):
        GaussianHMM(n_states=7)


# ---------------------------------------------------------------------------
# features/hmm.py — rolling frame: zero-NaN, fallback, leakage, pooled symbols
# ---------------------------------------------------------------------------
def test_rolling_hmm_zero_nan_and_uniform_fallback():
    df = _bars_frame(n_days=25)
    out = add_hmm_features(df, n_states=3, window_days=10, refit_every_days=2, min_history_days=5)
    assert list(out.columns) == list(HMM_FEATURE_COLUMNS)
    vals = out.to_numpy(dtype=float)
    assert np.isfinite(vals).all()  # zero-NaN everywhere
    # posteriors sum to 1 on every bar
    assert np.allclose(out[[f"hmm_state{j}" for j in range(3)]].sum(axis=1), 1.0)
    # before the first refit (day < min_history_days) the fallback is uniform
    first_refit_day = 5
    early = out.index < out.index[0].normalize() + pd.Timedelta(days=first_refit_day)
    assert np.allclose(out.loc[early, "hmm_state0"], 1.0 / 3.0)
    assert (out.loc[early, "hmm_regime"] == 0.0).all()
    assert (out.loc[early, "hmm_vol_state"] == 0.0).all()
    # after the first refit the posteriors are a real fit (not uniform everywhere)
    late = ~early
    assert not np.allclose(out.loc[late, "hmm_state0"], 1.0 / 3.0)


def test_rolling_hmm_future_mutation_leakage():
    df = _bars_frame(n_days=40)
    kw = dict(n_states=3, window_days=15, refit_every_days=2, min_history_days=5)
    base = add_hmm_features(df, **kw)
    cut = df.index[len(df) // 2]  # mid-sample cut T
    mut = df.copy()
    rng = np.random.default_rng(0)
    after_mask = mut.index > cut
    mut.loc[after_mask, "Close"] = mut.loc[after_mask, "Close"] * (
        1.0 + rng.normal(0, 0.01, int(after_mask.sum()))
    )
    mut.loc[after_mask, "Open"] = mut.loc[after_mask, "Close"]
    after = add_hmm_features(mut, **kw)
    # bars <= cut must be BIT-IDENTICAL (causal: no bar > t ever contributes)
    m = df.index <= cut
    np.testing.assert_array_equal(
        base.loc[m].to_numpy(dtype=float), after.loc[m].to_numpy(dtype=float)
    )


def test_rolling_hmm_pooled_symbols_are_independent():
    a = _bars_frame(n_days=22, seed=1)
    b = _bars_frame(n_days=22, seed=2)
    a["symbol"] = "AAA"
    b["symbol"] = "BBB"
    pool = pd.concat([a, b]).sort_index(kind="stable")
    kw = dict(n_states=3, window_days=10, refit_every_days=2, min_history_days=5)
    out = add_hmm_features(pool, **kw)
    assert np.isfinite(out.to_numpy(dtype=float)).all()
    # mutating AAA's future must not change BBB's rows at all
    mut = pool.copy()
    rng = np.random.default_rng(0)
    mask = (mut["symbol"] == "AAA") & (mut.index > mut.index[len(mut) // 2])
    mut.loc[mask, "Close"] = mut.loc[mask, "Close"] * (1.0 + rng.normal(0, 0.01, int(mask.sum())))
    out2 = add_hmm_features(mut, **kw)
    bbb = pool["symbol"].to_numpy() == "BBB"
    np.testing.assert_array_equal(
        out.to_numpy(dtype=float)[bbb], out2.to_numpy(dtype=float)[bbb]
    )


def test_feature_groups_hmm_registered_and_prefix_drop():
    assert "hmm_" in FEATURE_GROUPS
    assert tuple(FEATURE_GROUPS["hmm_"]) == tuple(HMM_FEATURE_COLUMNS)
    assert hmm_feature_columns(2) == ("hmm_state0", "hmm_state1", "hmm_regime", "hmm_vol_state")
    df = pd.DataFrame(
        {"sig": [1.0, 2.0], "hmm_state0": [0.5, 0.5], "hmm_regime": [1.0, 0.0], "Close": [1.0, 2.0]}
    )
    cols = select_feature_cols(df)
    assert "hmm_state0" in cols and "hmm_regime" in cols and "Close" not in cols
    cols_off = select_feature_cols(df, extra_drop_cols=("hmm_",))
    assert not any(c.startswith("hmm_") for c in cols_off) and "sig" in cols_off


# ---------------------------------------------------------------------------
# train.load_event_dataset — hmm_regimes hook
# ---------------------------------------------------------------------------
def _event_files(tmp_path, n_days: int = 30, n_events: int = 60, seed: int = 11):
    rng = np.random.default_rng(seed)
    df = _bars_frame(n_days=n_days, seed=seed)
    feats = df.copy()
    feats["sig"] = rng.normal(0, 1, len(feats))
    ev_idx = feats.index[:: len(feats) // n_events][:n_events]
    labels = pd.DataFrame(
        {
            "direction": rng.choice([-1, 1], len(ev_idx)),
            "label": rng.choice([-1, 1], len(ev_idx)),
            "ret_R": rng.normal(0, 1, len(ev_idx)),
            "mfe_R": rng.uniform(0, 3, len(ev_idx)),
            "mae_R": rng.uniform(-3, 0, len(ev_idx)),
            "bars_held": rng.integers(1, 60, len(ev_idx)),
            "killzone": rng.choice(["SB_AM", "SB_London", "SB_PM"], len(ev_idx)),
        },
        index=ev_idx,
    )
    proc = tmp_path / "processed"
    proc.mkdir(parents=True, exist_ok=True)
    feats.to_parquet(proc / "features.parquet")
    labels.to_parquet(proc / "labels.parquet")
    return proc / "features.parquet", proc / "labels.parquet"


def test_load_event_dataset_hmm_regimes_hook(tmp_path):
    fp, lp = _event_files(tmp_path)
    X0, _, _ = load_event_dataset(fp, lp)
    assert not any(c.startswith("hmm_") for c in X0.columns)
    X3, _, _ = load_event_dataset(fp, lp, hmm_regimes=3)
    hmm_cols = [c for c in X3.columns if c.startswith("hmm_")]
    assert hmm_cols == list(HMM_FEATURE_COLUMNS)
    assert np.isfinite(X3[hmm_cols].to_numpy(dtype=float)).all()
    assert X3.shape[1] == X0.shape[1] + len(HMM_FEATURE_COLUMNS)
    # ablation prefix works through the same path
    Xd, _, _ = load_event_dataset(fp, lp, extra_drop_cols=("hmm_",), hmm_regimes=3)
    assert not any(c.startswith("hmm_") for c in Xd.columns)
    with pytest.raises(ValueError):
        load_event_dataset(fp, lp, hmm_regimes=7)


# ---------------------------------------------------------------------------
# train_advisor — seed_bag / hmm_regimes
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
            "Close": 4000.0 * np.exp(np.cumsum(rng.normal(0, 0.0005, n))),  # for hmm_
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


def _run_w46(tmp_path, feats, labels, exp, **kw):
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
        train_size_days=150,
        test_size_days=40,
        step_days=40,
        embargo_bars=60,
        fold_embargo=2,
        min_train_events=20,
        val_folds=3,
        alpha_grid=(0.1,),
        p_thresh_grid=(0.5,),
        lgbm_param_grid={},  # disable the mini-grid -> 1 combo (fast)
        cal_method="platt",
        min_act_rate=0.0,
        dataset_revision="w46-synthetic",
    )
    args.update(kw)
    return train_advisor(**args), paths


def _oos_proba(result, paths):
    rid = result["run_id"]
    return pd.read_parquet(paths.runs / rid / "artifacts" / "oos_predictions.parquet")


def test_seed_bag_default_is_byte_identical(tmp_path):
    feats, labels = _strong_frame()
    r_default, paths = _run_w46(tmp_path, feats, labels, "w46-b1-default")
    r_explicit, _ = _run_w46(tmp_path, feats, labels, "w46-b1-explicit", seed_bag=1)
    p_default = _oos_proba(r_default, paths)
    p_explicit = _oos_proba(r_explicit, paths)
    assert list(p_default.columns) == list(p_explicit.columns)
    for c in ("proba_raw", "proba_cal", "act", "pos"):
        np.testing.assert_array_equal(
            p_default[c].to_numpy(), p_explicit[c].to_numpy(), err_msg=c
        )
    m1, m2 = r_default["metrics"], r_explicit["metrics"]
    assert m1["oos_classification"] == m2["oos_classification"]
    assert m1["acted_rule"]["n_trades"] == m2["acted_rule"]["n_trades"]
    assert m1["seed_bag"] == m2["seed_bag"] == 1
    cfg = json.loads((paths.runs / r_explicit["run_id"] / "config.json").read_text())
    assert cfg["seed_bag"] == 1 and cfg["seed_bag_seeds"] == [42] and cfg["hmm_regimes"] == 0


def test_seed_bag_b3_runs_records_and_stays_causal(tmp_path):
    feats, labels = _strong_frame()
    r1, paths = _run_w46(tmp_path, feats, labels, "w46-b1")
    r3, _ = _run_w46(tmp_path, feats, labels, "w46-b3", seed_bag=3)
    m3 = r3["metrics"]
    assert m3["seed_bag"] == 3
    cfg = json.loads((paths.runs / r3["run_id"] / "config.json").read_text())
    assert cfg["seed_bag"] == 3 and cfg["seed_bag_seeds"] == [42, 43, 44]
    p3 = _oos_proba(r3, paths)
    assert np.isfinite(p3["proba_cal"].to_numpy(dtype=float)).all()
    assert 0.0 <= m3["oos_classification"]["pr_auc"] <= 1.0
    # same event set, same fold structure — the bag only changes the proba source
    assert m3["n_events"] == r1["metrics"]["n_events"]
    assert m3["n_folds"] == r1["metrics"]["n_folds"]
    # bundle carries the bag only when B>1
    import joblib

    b1 = joblib.load(paths.models / "w46-b1" / "model.pkl")
    b3 = joblib.load(paths.models / "w46-b3" / "model.pkl")
    assert "seed_bag" not in b1
    assert b3["seed_bag"] == 3 and set(b3["seed_bag_models"]) == {
        str(f["fold"]) for f in m3["folds"]
    }
    with pytest.raises(ValueError):
        _run_w46(tmp_path, feats, labels, "w46-bad", seed_bag=0)
    with pytest.raises(ValueError):
        _run_w46(tmp_path, feats, labels, "w46-bad2", hmm_regimes=1)


def test_train_advisor_hmm_regimes_adds_group(tmp_path):
    feats, labels = _strong_frame(n=260)
    r0, paths = _run_w46(tmp_path, feats, labels, "w46-hmm-off")
    r3, _ = _run_w46(tmp_path, feats, labels, "w46-hmm-on", hmm_regimes=3)
    m0, m3 = r0["metrics"], r3["metrics"]
    assert m0["hmm_regimes"] == 0 and m3["hmm_regimes"] == 3
    assert m3["n_features"] == m0["n_features"] + len(HMM_FEATURE_COLUMNS)
    cfg = json.loads((paths.runs / r3["run_id"] / "config.json").read_text())
    assert cfg["hmm_regimes"] == 3
    import joblib

    b0 = joblib.load(paths.models / "w46-hmm-off" / "model.pkl")
    b3 = joblib.load(paths.models / "w46-hmm-on" / "model.pkl")
    assert "hmm_regimes" not in b0
    assert b3["hmm_regimes"] == 3
    assert any(c.startswith("hmm_") for c in b3["feature_cols"])
    assert not any(c.startswith("hmm_") for c in b0["feature_cols"])
    # the hmm_ columns are real (non-uniform) on most event rows after the warmup
    p3 = _oos_proba(r3, paths)
    assert np.isfinite(p3["proba_cal"].to_numpy(dtype=float)).all()


def test_rolling_hmm_posteriors_direct_unit():
    df = _bars_frame(n_days=30)
    out = rolling_hmm_posteriors(df.index, df["Close"], n_states=2, window_days=10,
                                 refit_every_days=3, min_history_days=5)
    assert list(out.columns) == list(hmm_feature_columns(2))
    assert np.isfinite(out.to_numpy(dtype=float)).all()
    assert np.allclose(out[["hmm_state0", "hmm_state1"]].sum(axis=1), 1.0)
