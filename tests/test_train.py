"""Trainer tests: sign fix (known answer), exact-name feature drops, smoke + full
e2e synthetic pipeline (features -> confluence -> labels -> WFO train -> metrics.json)."""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pandas as pd

from sbdrl.config import Config, Paths
from sbdrl.train import select_feature_cols, strategy_pnl_R, train_advisor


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
