"""W15-b1 (ADR-0002/0012) tests for sbdrl/meta.py: reward/cost accounting known answers,
sizing bounds [0, cap_R], state construction, numpy PPO/SAC smoke tests (no abstain-collapse,
sizes in bounds), and an end-to-end replay + run_meta_train on a tiny synthetic
train_advisor run (meta run dir written, base metrics.json gains meta_metrics without
overwriting existing keys, meta never acts outside the GBM acted set)."""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from sbdrl.config import Config, Paths
from sbdrl.meta import (
    N_ACTIONS,
    STATE_DIM,
    action_to_size,
    build_state,
    meta_reward,
    replay_run_signals,
    run_meta_train,
    train_meta_policy,
)
from sbdrl.train import train_advisor

# ---- action / reward / state known answers -------------------------------------


def test_action_to_size_bounds():
    cap = 2.0
    for a in range(N_ACTIONS):
        s = action_to_size(a, cap)
        assert 0.0 <= s <= cap
    assert action_to_size(0, cap) == 0.0  # abstain
    assert action_to_size(1, cap) == 0.5
    assert action_to_size(2, cap) == 1.0
    assert action_to_size(3, cap) == 2.0
    # cap below the action size clips (sizing bounds [0, cap])
    assert action_to_size(3, 0.75) == 0.75
    assert action_to_size(3, 0.0) == 0.0
    assert all(action_to_size(a, 1.3) <= 1.3 for a in range(N_ACTIONS))


def test_meta_reward_accounting():
    # abstain (size=0) -> 0 even with a big ret_R; acted -> size*ret_R - cost*size
    size = np.array([0.0, 1.0, 1.0, 2.0, 0.5])
    ret_R = np.array([2.0, 2.0, -1.0, 2.0, -1.0])  # trade-signed (short winner is +2)
    cost = np.array([0.1, 0.1, 0.1, 0.1, 0.125])
    r = meta_reward(size, ret_R, cost)
    assert r[0] == 0.0
    assert r[1] == pytest.approx(2.0 - 0.1)  # winner: +1.9
    assert r[2] == pytest.approx(-1.0 - 0.1)  # loser: -1.1
    assert r[3] == pytest.approx(2.0 * 2.0 - 0.1 * 2.0)  # 2R winner: +3.8
    assert r[4] == pytest.approx(0.5 * -1.0 - 0.125 * 0.5)  # 0.5R loser: -0.5625
    # ret_R is trade-signed: a SHORT winner (ret_R=+2) must NOT be flipped again (ROUND5 F1)
    assert meta_reward(np.array([1.0]), np.array([2.0]), np.array([0.1]))[0] == pytest.approx(1.9)


def test_build_state_shape_normalization_and_nan_safety():
    n = 5
    p_cal = np.array([0.9, 0.1, np.nan, 0.5, 1.2])
    set_size = np.array([1, 3, 2, np.nan, 0])
    cost_R = np.array([0.112, 1.2, 0.0, np.nan, 5.0])
    kz = np.array(["SB_AM", "SB_PM", "SB_London", "SB_AM", "SB_AM"])
    dist = np.array([1.0, 20.0, 0.5, np.nan, 3.0])
    S = build_state(p_cal, set_size, cost_R, kz, dist)
    assert S.shape == (n, STATE_DIM)
    assert np.isfinite(S).all()  # NaN-safe
    assert (S[:, :3] >= 0).all() and (S[:, :3] <= 1).all()  # normalized
    # one-hot block — KILLZONE_NAMES order is (SB_London, SB_AM, SB_PM) -> cols 3,4,5
    assert S[0, 4] == 1.0 and S[0, 3] == 0.0 and S[0, 5] == 0.0  # SB_AM
    assert S[1, 5] == 1.0  # SB_PM
    assert S[2, 3] == 1.0  # SB_London
    # p_cal column clipped to [0,1], NaN -> 0.5
    assert S[0, 0] == 0.9 and S[2, 0] == 0.5 and S[4, 0] == 1.0
    # set_size/3, cost/2, dist/10 with clips
    assert S[1, 1] == 1.0 and S[1, 2] == 0.6 and S[1, 6] == 1.0


# ---- PPO / SAC smoke on synthetic signals ---------------------------------------


def _synthetic_signals(n_high=200, n_low=200, seed=0):
    rng = np.random.default_rng(seed)
    p_high = np.full(n_high, 0.9)
    p_low = np.full(n_low, 0.2)
    p_cal = np.concatenate([p_high, p_low])
    ret = np.concatenate([np.full(n_high, 2.0), np.full(n_low, -1.0)])
    cost = np.full(n_high + n_low, 0.1)
    kz = np.array(["SB_AM"] * (n_high + n_low))
    dist = np.ones(n_high + n_low)
    ss = np.ones(n_high + n_low)
    perm = rng.permutation(n_high + n_low)
    states = build_state(p_cal[perm], ss[perm], cost[perm], kz[perm], dist[perm])
    episode = np.zeros(n_high + n_low, dtype=int)
    return states, ret[perm], cost[perm], episode[perm]


def test_ppo_smoke_learns_to_size_favorable_and_abstain_unfavorable():
    states, ret, cost, episode = _synthetic_signals()
    agent, history = train_meta_policy(
        states, ret, cost, episode, algo="ppo", total_timesteps=8000, seed=1, size_cap_R=2.0
    )
    assert history["algo"] == "ppo" and len(history["updates"]) >= 1
    assert all(np.isfinite(v) for u in history["updates"] for v in u.values())
    # deterministic eval on the two groups: high p_cal group (first 200 rows pre-perm? rebuild)
    p_cal = np.concatenate([np.full(200, 0.9), np.full(200, 0.2)])
    S = build_state(p_cal, np.ones(400), np.full(400, 0.1), np.array(["SB_AM"] * 400), np.ones(400))
    actions = np.array([agent.act(s, deterministic=True)[0] for s in S])
    sizes = np.array([action_to_size(a, 2.0) for a in actions])
    assert (sizes >= 0).all() and (sizes <= 2.0).all()  # sizing bounds [0, cap]
    high, low = sizes[:200], sizes[200:]
    # no abstain-collapse (legacy DRL failure mode) and clear separation
    assert high.mean() > 0.3
    assert high.mean() > low.mean()


def test_sac_smoke_runs_updates_and_bounds():
    states, ret, cost, episode = _synthetic_signals(n_high=100, n_low=100, seed=2)
    agent, history = train_meta_policy(
        states, ret, cost, episode, algo="sac", total_timesteps=1500, seed=3, size_cap_R=2.0
    )
    assert history["algo"] == "sac" and history["updates"]
    assert 0.0 < history["final_alpha"] <= 10.0
    p_cal = np.concatenate([np.full(100, 0.9), np.full(100, 0.2)])
    S = build_state(p_cal, np.ones(200), np.full(200, 0.1), np.array(["SB_AM"] * 200), np.ones(200))
    sizes = np.array([action_to_size(agent.act(s, deterministic=True)[0], 2.0) for s in S])
    assert (sizes >= 0).all() and (sizes <= 2.0).all()


def test_train_meta_policy_rejects_unknown_algo():
    states, ret, cost, episode = _synthetic_signals(20, 20)
    with pytest.raises(ValueError):
        train_meta_policy(states, ret, cost, episode, algo="dqn")


# ---- end-to-end: replay a tiny train_advisor run + run_meta_train -----------------


def _strong_signal_frame(n: int = 600, seed: int = 11):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2021-01-04", periods=n, freq="1D", tz="UTC")
    y = rng.integers(0, 2, n)
    sig = np.where(y == 1, 1.0, -1.0) + rng.normal(0, 0.4, n)
    feats = pd.DataFrame(
        {
            "sig": sig,
            "noise_1": rng.normal(0, 1, n),
            "dist_dol_R": rng.uniform(0.5, 4.0, n),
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


def _tiny_run(tmp_path, exp="smoke-meta"):
    feats, labels = _strong_signal_frame()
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
    run_id = f"{exp}-20260101-000000"
    train_advisor(
        features_path=proc / "features.parquet",
        labels_path=proc / "labels.parquet",
        cfg=Config(),
        paths=paths,
        exp=exp,
        run_id=run_id,
        train_size_days=200,
        test_size_days=50,
        step_days=50,
        embargo_bars=60,
        min_train_events=30,
        val_folds=5,
        alpha_grid=(0.05, 0.10, 0.15),
        dataset_revision="w15b-synthetic",
    )
    return paths, run_id, proc


def test_replay_run_signals_aligns_with_stored_fold_models(tmp_path):
    paths, run_id, proc = _tiny_run(tmp_path)
    replay = replay_run_signals(
        paths.runs / run_id, paths.models, proc / "features.parquet", proc / "labels.parquet"
    )
    frame = replay["frame"]
    train_mask = frame["fold"].to_numpy() >= 0
    assert train_mask.any()
    assert np.isfinite(frame.loc[train_mask, "p_cal"]).all()
    assert np.isnan(frame.loc[~train_mask, "p_cal"]).all()
    assert frame["fold"].nunique() >= 2
    assert 0.0 <= replay["alpha"] <= 1.0


def test_run_meta_train_e2e_writes_meta_run_and_merges_metrics(tmp_path):
    paths, run_id, proc = _tiny_run(tmp_path)
    base_metrics_before = json.loads(((paths.runs / run_id) / "metrics.json").read_text())
    oos_before = pd.read_parquet(paths.runs / run_id / "artifacts" / "oos_predictions.parquet")

    result = run_meta_train(
        run_id,
        paths,
        algo="ppo",
        features_path=proc / "features.parquet",
        labels_path=proc / "labels.parquet",
        symbol="ES",
        total_timesteps=2000,
        seed=1,
        size_cap_R=2.0,
    )
    meta_run_id = f"{run_id}-meta-ppo"
    assert result["run_id"] == meta_run_id
    meta_dir = paths.runs / meta_run_id
    assert (meta_dir / "artifacts" / "oos_predictions.parquet").exists()
    assert (meta_dir / "metrics.json").exists()
    meta_oos = pd.read_parquet(meta_dir / "artifacts" / "oos_predictions.parquet")
    for c in ("act", "pos", "size", "meta_action"):
        assert c in meta_oos.columns
    # sizing bounds [0, cap]
    assert (meta_oos["size"].to_numpy() >= 0).all()
    assert (meta_oos["size"].to_numpy() <= 2.0 + 1e-12).all()
    # ADR-0002: the meta never acts outside the GBM acted set
    assert int((meta_oos["act"] & ~oos_before["act"]).sum()) == 0
    # pos is direction-signed only where acting
    acting = meta_oos["act"].to_numpy()
    assert np.allclose(meta_oos.loc[acting, "pos"], oos_before.loc[acting, "direction"])
    # base run metrics.json: meta_metrics merged in, existing keys untouched
    m = json.loads(((paths.runs / run_id) / "metrics.json").read_text())
    for k, v in base_metrics_before.items():
        assert m[k] == v
    assert "meta_metrics" in m and "ppo" in m["meta_metrics"]
    mm = m["meta_metrics"]["ppo"]
    assert set(mm["oos_comparison"]["variants"]) == {"gbm_act_only", "meta_acted"}
    assert set(mm["oos_comparison"]["variants"]["gbm_act_only"]["per_killzone"]) == {
        "SB_London",
        "SB_AM",
        "SB_PM",
    }
    # meta run metrics.json is self-contained
    meta_m = json.loads((meta_dir / "metrics.json").read_text())
    assert meta_m["base_run_id"] == run_id and meta_m["algo"] == "ppo"
    assert meta_m["size_cap_R"] == 2.0
    assert sum(meta_m["action_distribution_oos"].values()) == len(meta_oos)


def test_run_meta_train_rejects_unknown_algo(tmp_path):
    paths, run_id, proc = _tiny_run(tmp_path)
    with pytest.raises(ValueError):
        run_meta_train(
            run_id,
            paths,
            algo="a3c",
            features_path=proc / "features.parquet",
            labels_path=proc / "labels.parquet",
        )


def test_meta_exp_resolved_from_config_not_runid_dash_split(tmp_path):
    """run_id = <exp>-<sha>-<YYYYMMDD-HHMMSS>; ts contains a dash, so rsplit('-',2)
    leaves the sha attached and /models/<exp>/model.pkl 404s. exp must come from
    config.json (W15b meta-train FileNotFoundError)."""
    import json as _json

    from sbdrl.meta import replay_run_signals

    run_dir = tmp_path / "es-w15c-w45tpdol-f365-c9d4803-20261217-073613"
    run_dir.mkdir()
    (run_dir / "config.json").write_text(_json.dumps({"exp": "es-w15c-w45tpdol-f365"}))
    (run_dir / "metrics.json").write_text(_json.dumps({"n_folds": 1}))
    # no models dir entry -> should look under es-w15c-w45tpdol-f365, not ...-c9d4803
    try:
        replay_run_signals(run_dir, tmp_path / "models", None, None)
    except FileNotFoundError as e:
        assert (
            "es-w15c-w45tpdol-f365" in str(e) and "c9d4803" not in str(e).split("models")[-1][:40]
        ), str(e)
    else:
        raise AssertionError("expected FileNotFoundError for missing model bundle")
