"""Smoke test for the week-3 trainer on synthetic events (fast, CPU)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from sbdrl.config import Config, Paths
from sbdrl.train import train_advisor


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
    assert (paths.runs / result["run_id"] / "metrics.json").exists()
    assert (paths.models / "smoke" / "model.pkl").exists()
    assert 0.0 <= m["oos_classification"]["pr_auc"] <= 1.0
    # target is the win/loss label (random here) -> PR-AUC must NOT be trivially 1.0 (no direction leakage)
    assert m["oos_classification"]["pr_auc"] < 0.99
