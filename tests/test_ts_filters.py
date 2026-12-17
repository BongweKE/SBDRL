"""W15-b2 (ADR-0012) tests for eval/ts_filters.py: known answers for the hand-rolled
GARCH(1,1) / ARIMA(1,0,1) / 2-state HMM, the strict-causality future-mutation test (filters at
events <= T must not change when bars after T are mutated), the comparison-table math, and
the run-level merge (ts_eval section in metrics.json, existing keys untouched)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from sbdrl.eval.ts_filters import (
    DEFAULT_HORIZON,
    arima101_event_car,
    attach_ts_filters,
    compare_filter_variants,
    garch11_fit_predict,
    hmm2_fit,
    run_ts_eval,
)


def _bars(n: int = 1500, seed: int = 7, start: str = "2024-01-02") -> pd.DataFrame:
    """Synthetic bar frame: 1-min UTC bars with Close/High/Low/ret_1/ATR."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, periods=n, freq="1min", tz="UTC")
    close = 4000 + np.cumsum(rng.normal(0, 0.4, n))
    high = close + np.abs(rng.normal(0, 0.2, n))
    low = close - np.abs(rng.normal(0, 0.2, n))
    df = pd.DataFrame({"Open": close, "High": high, "Low": low, "Close": close}, index=idx)
    df["ret_1"] = df["Close"].pct_change().fillna(0.0)
    df["ATR"] = (df["High"] - df["Low"]).rolling(14).mean().bfill()
    return df


def _events(df: pd.DataFrame, positions: list[int], seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = df.index[positions]
    return pd.DataFrame(
        {
            "direction": rng.choice([-1.0, 1.0], len(positions)),
            "y": rng.integers(0, 2, len(positions)),
            "ret_R": rng.normal(0, 1, len(positions)),
            "act": np.ones(len(positions), dtype=bool),
            "pos": rng.choice([-1.0, 1.0], len(positions)),
            "proba_cal": rng.uniform(0.3, 0.9, len(positions)),
            "killzone": rng.choice(["SB_AM", "SB_PM", "SB_London"], len(positions)),
        },
        index=idx,
    )


# ---- known answers ------------------------------------------------------------


def test_garch11_fit_predict_on_simulated_garch():
    rng = np.random.default_rng(0)
    n = 900
    omega, alpha, beta = 2e-8, 0.08, 0.90
    s2 = omega / (1 - alpha - beta)
    e = np.zeros(n)
    r = np.zeros(n)
    for t in range(n):
        e[t] = np.sqrt(s2) * rng.standard_normal()
        r[t] = e[t]
        s2 = omega + alpha * e[t] ** 2 + beta * s2
    out = garch11_fit_predict(r, horizon=DEFAULT_HORIZON, min_bars=100)
    assert np.isfinite(out["cumvol"]) and out["cumvol"] > 0
    assert 0.0 <= out["alpha"] < 1.0 and 0.0 <= out["beta"] < 1.0
    assert out["alpha"] + out["beta"] < 0.999
    # unconditional sd ~ sqrt(omega/(1-alpha-beta)) = 1e-3; cumvol over 60 bars ~ sqrt(60)*1e-3
    uncond = np.sqrt(omega / (1 - alpha - beta))
    assert (
        0.2 * np.sqrt(DEFAULT_HORIZON) * uncond
        < out["cumvol"]
        < 5.0 * np.sqrt(DEFAULT_HORIZON) * uncond
    )
    # persistence should be recovered reasonably (alpha+beta close to 0.98)
    assert out["alpha"] + out["beta"] > 0.7


def test_garch11_too_short_returns_nan():
    out = garch11_fit_predict(np.random.default_rng(1).normal(0, 1e-3, 50), min_bars=250)
    assert np.isnan(out["cumvol"]) and not out["converged"]


def test_arima101_car_sign_follows_drift():
    rng = np.random.default_rng(2)
    n = 600
    # AR(1) around a POSITIVE mean -> forecast CAR over the horizon must be positive
    mu, phi = 5e-4, 0.3
    r = np.zeros(n)
    for t in range(1, n):
        r[t] = mu + phi * (r[t - 1] - mu) + rng.normal(0, 1e-3)
    out = arima101_event_car(r, horizon=60, min_bars=100)
    assert np.isfinite(out["car"]) and out["car"] > 0
    # mirrored drift -> negative CAR
    out_neg = arima101_event_car(-r, horizon=60, min_bars=100)
    assert out_neg["car"] < 0
    # pure noise, zero mean -> |car| small relative to the drift case
    noise = rng.normal(0, 1e-3, n)
    out0 = arima101_event_car(noise, horizon=60, min_bars=100)
    assert abs(out0["car"]) < abs(out["car"])


def test_hmm2_detects_high_vol_regime():
    rng = np.random.default_rng(4)
    n = 800
    low = rng.normal(0, 2e-4, n // 2)
    high = rng.normal(0, 2e-3, n // 2)  # 10x vol
    r = np.concatenate([low, high])
    out = hmm2_fit(r, min_bars=100)
    assert out["var"][1] > out["var"][0]  # state 1 = high vol
    assert out["post_highvol_last"] > 0.5  # last bar is in the high-vol segment
    # mirrored: series ENDS in the low-vol segment -> posterior of high-vol state < 0.5
    out_end_low = hmm2_fit(np.concatenate([high, low]), min_bars=100)
    assert out_end_low["post_highvol_last"] < 0.5
    assert np.isfinite(out["loglik"])


def test_hmm2_too_short_returns_nan():
    out = hmm2_fit(np.random.default_rng(5).normal(0, 1, 40), min_bars=250)
    assert np.isnan(out["post_highvol_last"])


# ---- causality: future-mutation leak test --------------------------------------


def test_attach_ts_filters_future_mutation_no_lookahead():
    df = _bars(n=1200, seed=11)
    positions = [400, 700, 1000, 1150]
    events = _events(df, positions)
    T = 1000  # mutate everything strictly after bar T
    base = attach_ts_filters(df, events, min_bars=60, max_bars=500)
    mutated = df.copy()
    rng = np.random.default_rng(99)
    for col in ["Open", "High", "Low", "Close", "ret_1"]:
        mutated.loc[mutated.index[T + 1 :], col] = mutated.loc[
            mutated.index[T + 1 :], col
        ] + rng.normal(0, 5.0, len(mutated.index[T + 1 :]))
    mutated["ATR"] = (mutated["High"] - mutated["Low"]).rolling(14).mean().bfill()
    after = attach_ts_filters(mutated, events, min_bars=60, max_bars=500)
    cols = [c for c in base.columns if c not in events.columns]
    keep = events.index <= df.index[T]
    pd.testing.assert_frame_equal(
        base.loc[keep, cols].reset_index(drop=True),
        after.loc[keep, cols].reset_index(drop=True),
        check_dtype=False,
    )


def test_attach_ts_filters_min_bars_nan_and_columns():
    df = _bars(n=400, seed=13)
    events = _events(df, [50, 300])  # 50 < min_bars -> NaN filters
    out = attach_ts_filters(df, events, min_bars=100, max_bars=500)
    assert np.isnan(out["garch_cumvol_R"].iloc[0])
    assert np.isfinite(out["garch_cumvol_R"].iloc[1])
    for c in ("garch_highvol", "car_agree", "hmm_highvol", "car_sign", "hmm_regime"):
        assert c in out.columns
    # car_agree requires sign agreement with direction
    agree = out["car_agree"].to_numpy()
    expect = (out["car_sign"].to_numpy() == out["direction"].to_numpy()) & (
        out["car_sign"].to_numpy() != 0
    )
    assert np.array_equal(agree, expect)


# ---- comparison table -----------------------------------------------------------


def test_compare_filter_variants_known_answer():
    df = _bars(n=900, seed=17)
    events = _events(df, [300, 500, 700, 850], seed=5)
    # hand-built filter columns: event 0 garch-high, event 1 car-agree, event 2 hmm, event 3 none
    filt = events.copy()
    filt["garch_highvol"] = [True, False, False, False]
    filt["car_agree"] = [False, True, False, False]
    filt["hmm_highvol"] = [False, False, True, False]
    oos = filt.copy()
    table = compare_filter_variants(
        oos, filt, cost_R_by_killzone={"SB_AM": 0.112, "SB_PM": 0.125, "SB_London": 1.2}
    )
    v = table["variants"]
    assert set(v) == {"gbm_act_only", "garch_highvol", "car_agree", "hmm_highvol", "all_three"}
    # gbm_act_only acts on all 4 events (act all True)
    assert v["gbm_act_only"]["pooled"]["n_trades"] == 4
    assert v["garch_highvol"]["pooled"]["n_trades"] == 1
    assert v["all_three"]["pooled"]["n_trades"] == 0  # no event has all three
    # precision of gbm_act_only = mean y over all events
    assert v["gbm_act_only"]["pooled"]["precision"] == pytest.approx(float(oos["y"].mean()))
    # expectancy of gbm_act_only at cost 0 (no cost model match for random killzones -> default 0.1)
    # recompute manually for one event set: net = sum(ret_R where acted) - sum(cost*|pos|)
    cost_map = {"SB_AM": 0.112, "SB_PM": 0.125, "SB_London": 1.2}
    cost = oos["killzone"].map(lambda k: cost_map.get(k, 0.1)).to_numpy()
    manual = float((oos["ret_R"] * oos["act"] - cost * np.abs(oos["pos"]) * oos["act"]).sum() / 4)
    assert v["gbm_act_only"]["pooled"]["expectancy_R"] == pytest.approx(manual)
    # per-killzone keys present
    for name in v:
        assert set(v[name]["per_killzone"]) == {"SB_London", "SB_AM", "SB_PM"}
    # PR-AUC is filter-invariant
    assert 0.0 <= table["pr_auc_oos"] <= 1.0


# ---- run-level driver ------------------------------------------------------------


def test_run_ts_eval_writes_artifacts_and_merges_metrics(tmp_path):
    df = _bars(n=900, seed=23)
    events = _events(df, [300, 500, 700, 850], seed=9)
    # oos frame needs the run-artifact columns
    oos = events.copy()
    oos["conformal_covered"] = np.ones(len(oos))
    oos["fold"] = np.zeros(len(oos), dtype=int)
    run_dir = tmp_path / "runs" / "exp-abc-20260101-000000"
    art = run_dir / "artifacts"
    art.mkdir(parents=True)
    (run_dir / "metrics.json").write_text(
        json.dumps({"oos_trading": {"expectancy_R": 0.2}, "n_events": 4})
    )
    oos.to_parquet(art / "oos_predictions.parquet")
    feats_path = tmp_path / "processed" / "features_ES.parquet"
    feats_path.parent.mkdir(parents=True)
    df.to_parquet(feats_path)

    summary = run_ts_eval(run_dir, feats_path, horizon=60, min_bars=60, max_bars=500)
    assert summary["run_id"] == run_dir.name
    assert summary["n_events_oos"] == 4
    assert (art / "ts_filters.parquet").exists()
    assert (art / "ts_eval_summary.json").exists()
    filt = pd.read_parquet(art / "ts_filters.parquet")
    assert "garch_cumvol_R" in filt.columns and len(filt) == 4
    # metrics.json: ts_eval section added, existing keys untouched
    m = json.loads((run_dir / "metrics.json").read_text())
    assert m["oos_trading"]["expectancy_R"] == 0.2
    assert m["n_events"] == 4
    assert "ts_eval" in m and "comparison" in m["ts_eval"]
    assert set(m["ts_eval"]["comparison"]["variants"]) >= {"gbm_act_only", "all_three"}
