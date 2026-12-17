"""W16 (ADR-0013) tests for eval/ts_bias.py: NY-hour-aligned 1h resample (DST known answers,
UTC storage), ADF/KPSS d, ARIMA grid on synthetic AR(1), GARCH/EGARCH on synthetic ARCH(1),
HAR-RV, the strict-causality future-mutation test at 1h granularity (mutate 1m bars after T ->
bias/htf columns at bars <= T bit-identical), the shift(1)+merge_asof known answer, arm row
counts, and the run-level drivers (ts-bias features, ts-arms metrics merge)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from sbdrl.eval.ts_bias import (
    ARMS,
    adf_kpss_d,
    apply_arms,
    bias_at_events,
    egarch11_mle,
    expanding_bias_table,
    fit_arima_grid,
    garch11_mle,
    har_rv_fc,
    merge_bias_causal,
    resample_1h_ny,
    run_ts_arms,
    run_ts_bias_features,
)


def _bars(
    n: int, start: str = "2024-06-03 13:00", freq: str = "1min", seed: int = 7
) -> pd.DataFrame:
    """Synthetic 1m OHLCV frame (UTC index)."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, periods=n, freq=freq, tz="UTC")
    close = 4000.0 + np.cumsum(rng.normal(0, 0.4, n))
    high = close + np.abs(rng.normal(0, 0.2, n))
    low = close - np.abs(rng.normal(0, 0.2, n))
    return pd.DataFrame(
        {"Open": close, "High": high, "Low": low, "Close": close, "Volume": 10.0}, index=idx
    )


def _multi_day(
    n_days: int = 8, bars_per_day: int = 200, start: str = "2024-06-03 14:00"
) -> pd.DataFrame:
    """1m bars over several days with overnight gaps (so NY sessions/blocks separate)."""
    frames = []
    day0 = pd.Timestamp(start, tz="UTC")
    for d in range(n_days):
        s = day0 + pd.Timedelta(days=d)
        frames.append(_bars(bars_per_day, start=str(s), seed=7 + d))
    return pd.concat(frames)


# ---- 1h resample: alignment, empty-bin drop, UTC storage, DST known answers -------------


def test_resample_1h_ny_alignment_and_utc_storage():
    df = _bars(180, start="2024-06-03 13:07")  # 09:07 NY (EDT) -> blocks start on the NY hour
    h = resample_1h_ny(df)
    assert str(h.index.tz) == "UTC"  # stored UTC (ADR-0003)
    # NY-hour aligned: every block label is a whole UTC hour (NY offset is a whole hour)
    assert (h.index.minute == 0).all() and (h.index.second == 0).all()
    # first block [13:00, 14:00) UTC = [09:00, 10:00) NY: Open = first, Close = last, H/L extremes
    first = df.iloc[:53]  # bars 13:07..13:59
    assert h.index[0] == pd.Timestamp("2024-06-03 13:00", tz="UTC")
    assert h["Open"].iloc[0] == first["Open"].iloc[0]
    assert h["Close"].iloc[0] == first["Close"].iloc[-1]
    assert h["High"].iloc[0] == first["High"].max()
    assert h["Low"].iloc[0] == first["Low"].min()
    assert h["Volume"].iloc[0] == first["Volume"].sum()
    # closed="left", label="left": block [b, b+1h) labeled b (180 bars from 13:07 -> 4 blocks)
    assert len(h) == 4 and h.index[1] == pd.Timestamp("2024-06-03 14:00", tz="UTC")


def test_resample_1h_ny_drops_empty_bins():
    df = pd.concat([_bars(30, start="2024-06-03 13:00"), _bars(30, start="2024-06-03 16:00")])
    h = resample_1h_ny(df)
    # the 14:00 and 15:00 UTC bins contain no bars -> dropped (overnight/weekend gaps carry
    # no information — same as temporal.add_htf_context)
    labels = list(h.index)
    assert pd.Timestamp("2024-06-03 14:00", tz="UTC") not in labels
    assert pd.Timestamp("2024-06-03 15:00", tz="UTC") not in labels
    assert labels == [
        pd.Timestamp("2024-06-03 13:00", tz="UTC"),
        pd.Timestamp("2024-06-03 16:00", tz="UTC"),
    ]


def test_resample_1h_ny_dst_known_answer():
    # Spring forward 2024-03-10: NY has no 02:00 local hour. Aware resample skips it.
    df = _bars(8 * 60 + 1, start="2024-03-10 05:00")  # 05:00..13:00 UTC
    h = resample_1h_ny(df)
    ny_labels = h.index.tz_convert("America/New_York")
    wall = [t.strftime("%H:%M") for t in ny_labels]
    assert "02:00" not in wall  # nonexistent NY hour skipped (IANA tz, not fixed offsets)
    assert wall[0] == "00:00" and wall[1] == "01:00" and wall[2] == "03:00"  # 00,01,(02 gone),03
    assert str(h.index.tz) == "UTC"
    # stored UTC labels are the true UTC hours 05:00..12:00
    assert h.index[0] == pd.Timestamp("2024-03-10 05:00", tz="UTC")
    assert h.index[2] == pd.Timestamp("2024-03-10 07:00", tz="UTC")  # 03:00 EDT

    # Fall back 2024-11-03: NY 01:00 occurs TWICE (01:00 EDT = 05:00 UTC, 01:00 EST =
    # 06:00 UTC) — the two hours must stay DISTINCT blocks (naive wall-clock resampling
    # would merge them into one bin).
    df2 = _bars(8 * 60 + 1, start="2024-11-03 05:00")
    h2 = resample_1h_ny(df2)
    assert len(h2) == 9  # 05:00..13:00 UTC, one block per UTC hour
    assert list(h2.index) == list(
        pd.date_range("2024-11-03 05:00", "2024-11-03 13:00", freq="1h", tz="UTC")
    )
    wall2 = [t.strftime("%H:%M %z") for t in h2.index.tz_convert("America/New_York")]
    assert wall2[0].startswith("01:00 -0400") and wall2[1].startswith("01:00 -0500")


# ---- stationarity / ARIMA grid / GARCH / HAR known answers --------------------------------


def test_adf_kpss_d_white_noise_vs_random_walk():
    rng = np.random.default_rng(0)
    wn = rng.normal(0, 1, 400)  # stationary -> d=0
    d, adf_p, kpss_p = adf_kpss_d(wn)
    assert d == 0 and adf_p < 0.05
    rw = np.cumsum(rng.normal(0, 1, 400))  # unit root -> d=1
    d2, adf_p2, _ = adf_kpss_d(rw)
    assert d2 == 1 and adf_p2 >= 0.05


def test_fit_arima_grid_on_synthetic_ar1():
    # logp = cumsum of AR(1) returns with phi=0.5 -> 1-step return forecast must be > 0
    rng = np.random.default_rng(3)
    n = 400
    e = rng.normal(0, 0.01, n)
    r = np.zeros(n)
    for t in range(1, n):
        r[t] = 0.5 * r[t - 1] + e[t]
    r[-1] = 0.05  # last block return clearly positive -> ARIMA(.,1,.) forecast must be > 0
    logp = np.cumsum(r)
    d, _, _ = adf_kpss_d(logp)
    out = fit_arima_grid(logp, d)
    assert np.isfinite(out["aic"]) and np.isfinite(out["bic"])
    assert out["ret_fc"] > 0  # positive autocorrelation -> positive 1-step forecast
    assert out["sigma_fc"] > 0
    p, dd, q = (int(v) for v in out["order"].split(","))
    assert dd == d and p in (0, 1, 2) and q in (0, 1, 2)


def test_garch11_and_egarch11_mle_on_simulated_arch1():
    rng = np.random.default_rng(0)
    n = 900
    omega, alpha, beta = 2e-8, 0.10, 0.85
    s2 = omega / (1 - alpha - beta)
    e = np.zeros(n)
    r = np.zeros(n)
    for t in range(n):
        e[t] = np.sqrt(s2) * rng.standard_normal()
        r[t] = e[t]
        s2 = omega + alpha * e[t] ** 2 + beta * s2
    g = garch11_mle(r, min_bars=100)
    assert np.isfinite(g["sigma_fc"]) and g["sigma_fc"] > 0
    assert np.isfinite(g["aic"])
    uncond = np.sqrt(omega / (1 - alpha - beta))
    assert 0.2 * uncond < g["sigma_fc"] < 5.0 * uncond
    assert 0.2 * uncond < g["uncond_sigma"] < 5.0 * uncond
    eg = egarch11_mle(r, min_bars=100)
    assert np.isfinite(eg["sigma_fc"]) and eg["sigma_fc"] > 0
    assert np.isfinite(eg["aic"])  # AIC-comparable with GARCH (expanding_bias_table picks min)


def test_har_rv_fc_known_answer():
    rng = np.random.default_rng(1)
    n = 200
    rv = np.zeros(n)
    for t in range(1, n):
        rv[t] = 0.01 + 0.6 * rv[t - 1] + abs(rng.normal(0, 0.005))
    fc = har_rv_fc(rv)
    assert np.isfinite(fc) and fc > 0
    assert np.isnan(har_rv_fc(rv[:20]))  # too short for the 22-block monthly leg


# ---- causal merge known answer + 1h-granularity future mutation ------------------------


def test_merge_bias_causal_shift1_known_answer():
    # 1m bars over 4 hours; bias frame with distinct values per block label.
    df = _bars(240, start="2024-06-03 13:00")
    labels = pd.date_range("2024-06-03 13:00", "2024-06-03 16:00", freq="1h", tz="UTC")
    bias = pd.DataFrame(
        {
            "bias_1h_sign": [1.0, -1.0, 1.0, -1.0],
            "bias_1h_strength": [0.5, 1.5, 2.5, 3.5],
            "garch_sigma_fc": [0.01, 0.02, 0.03, 0.04],
            "vol_regime": [0.0, 1.0, 0.0, 1.0],
            "har_rv_fc": [1.0, 2.0, 3.0, 4.0],
            "arima_order": ["1,1,0"] * 4,
            "arima_aic": [1.0, 2.0, 3.0, 4.0],
            "arima_bic": [1.1, 2.1, 3.1, 4.1],
            "arima_d": [1.0] * 4,
            "garch_aic": [5.0, 6.0, 7.0, 8.0],
            "garch_model": ["garch11"] * 4,
        },
        index=labels,
    )
    merged = merge_bias_causal(df, bias)
    # shift(1): the row at label L carries the block that CLOSED at L. A 1m bar t carries
    # the bias of the last block that closed at or before t.
    # bar 13:00 (block [13:00,14:00) not yet closed) -> NaN
    assert np.isnan(merged["h1_bias"].iloc[0])
    # bars 14:00..14:59 -> block [13:00,14:00) closed at 14:00 -> sign 1.0
    assert merged["h1_bias"].iloc[60:120].eq(1.0).all()
    assert merged["h1_bias_conf"].iloc[60] == 0.5
    # bars 15:00..15:59 -> block [14:00,15:00) -> sign -1.0
    assert merged["h1_bias"].iloc[120:180].eq(-1.0).all()
    # bars 16:00..16:59 -> block [15:00,16:00) -> sign 1.0
    assert merged["h1_bias"].iloc[180:240].eq(1.0).all()
    assert merged["h1_vol_regime"].iloc[120] == 1.0
    assert "h1_bias" in merged.columns and "bias_1h_sign" not in merged.columns
    # original columns preserved
    assert "Close" in merged.columns and len(merged) == len(df)


def test_expanding_bias_table_and_merge_future_mutation_no_lookahead():
    # ADR-0009 contract at 1h granularity: mutate ALL 1m bars after T (T on a block boundary);
    # every bias row with label <= T and every h1_* column at bars <= T must be bit-identical.
    df = _multi_day(n_days=8, bars_per_day=200)  # 14:00 UTC start -> NY 10:00 EDT
    df_1h = resample_1h_ny(df)
    bias = expanding_bias_table(df_1h, refit_sessions=1, max_blocks=100, min_blocks=10)
    merged = merge_bias_causal(df, bias)
    # pick T on a whole-hour boundary (block boundary): position of an exact UTC hour
    hour_positions = [i for i, t in enumerate(df.index) if t.minute == 0 and t.second == 0]
    T = hour_positions[len(hour_positions) // 2]
    T_time = df.index[T]
    mutated = df.copy()
    rng = np.random.default_rng(123)
    for col in ["Open", "High", "Low", "Close"]:
        mutated.loc[mutated.index[T + 1 :], col] = mutated.loc[
            mutated.index[T + 1 :], col
        ] + rng.normal(0, 3.0, len(mutated.index[T + 1 :]))
    bias2 = expanding_bias_table(
        resample_1h_ny(mutated), refit_sessions=1, max_blocks=100, min_blocks=10
    )
    merged2 = merge_bias_causal(mutated, bias2)
    # bias rows with label <= T unchanged (their fits used only blocks strictly before them)
    b_rows = bias.index <= T_time
    pd.testing.assert_frame_equal(bias.loc[b_rows], bias2.loc[b_rows], check_dtype=False)
    # merged h1_* columns at bars <= T unchanged
    h1_cols = [c for c in merged.columns if c.startswith("h1_")]
    assert h1_cols
    pd.testing.assert_frame_equal(
        merged[h1_cols].iloc[: T + 1], merged2[h1_cols].iloc[: T + 1], check_dtype=False
    )
    # sanity: the mutation DID change something after T (the test is not vacuous) — the
    # continuous audit/vol columns move with the mutated bars (signs may stay 0 on
    # random-walk-like synthetic blocks, where the AIC-best ARIMA(0,1,0) forecasts 0)
    a_rows = bias.index > T_time
    assert (
        not bias.loc[a_rows, "garch_sigma_fc"]
        .fillna(0.0)
        .equals(bias2.loc[a_rows, "garch_sigma_fc"].fillna(0.0))
    )


def test_expanding_bias_table_columns_and_refits():
    df = _multi_day(n_days=10, bars_per_day=240)
    df_1h = resample_1h_ny(df)
    bias = expanding_bias_table(df_1h, refit_sessions=2, max_blocks=100, min_blocks=10)
    assert len(bias) == len(df_1h)
    for c in (
        "bias_1h_sign",
        "bias_1h_strength",
        "garch_sigma_fc",
        "vol_regime",
        "har_rv_fc",
        "arima_order",
        "arima_aic",
        "arima_bic",
        "arima_d",
        "garch_aic",
        "garch_model",
    ):
        assert c in bias.columns
    assert bias["bias_1h_sign"].dropna().isin([-1.0, 0.0, 1.0]).all()
    assert set(bias["vol_regime"].dropna().unique()) <= {0.0, 1.0}
    assert bias["bias_1h_sign"].notna().sum() > 0  # refits happened
    assert (bias["arima_order"].ne("")).sum() >= 1
    # ffill between refits: once non-NaN, stays non-NaN
    s = bias["bias_1h_sign"]
    first = s.first_valid_index()
    assert s.loc[first:].notna().all()


# ---- arms ------------------------------------------------------------------------------


def _oos() -> pd.DataFrame:
    idx = pd.DatetimeIndex(pd.date_range("2024-06-03 14:00", periods=6, freq="1min", tz="UTC"))
    return pd.DataFrame(
        {
            "direction": [1.0, 1.0, -1.0, -1.0, 1.0, -1.0],
            "act": [True, True, True, True, False, True],
            "y": [1, 0, 1, 0, 1, 0],
            "ret_R": [2.0, -1.0, 2.0, -1.0, 2.0, -1.0],
            "pos": [1.0, 1.0, -1.0, -1.0, 0.0, -1.0],
            "proba_cal": [0.7, 0.6, 0.7, 0.6, 0.5, 0.8],
            "killzone": ["SB_AM"] * 6,
            "fold": [0] * 6,
        },
        index=idx,
    )


def test_apply_arms_row_counts_and_files(tmp_path):
    oos = _oos()
    sign = pd.Series([1.0, -1.0, 1.0, -1.0, 1.0, 0.0], index=oos.index)  # h1_bias at events
    mindol = pd.Series([True, True, False, True, True, True], index=oos.index)
    counts = apply_arms(oos, sign, arms=ARMS, mindol_mask=mindol, out_dir=tmp_path, mindol_r=2.0)
    # none = identity: n_acted == base (act True on 5 of 6)
    assert counts["arms"]["none"]["n_acted"] == 5
    # same = act & sign==direction: events 0 (1==1 act), 3 (-1==-1 act), 4 (sign 1 == dir 1 but
    # act False) -> acted: 0 and 3 -> 2
    assert counts["arms"]["same"]["n_acted"] == 2
    # opp = act & sign==-direction: event 1 (sign -1 == -dir -1, act) -> 1; event 2 (sign 1 ==
    # -dir 1, act) -> 1; event 5 sign 0 -> no -> total 2
    assert counts["arms"]["opp"]["n_acted"] == 2
    # mindol20_none: mindol False on event 2 only, but event 2 not acted in none? act[2]=True
    # -> mindol cuts it: 5 - 1 = 4
    assert counts["arms"]["mindol20_none"]["n_acted"] == 4
    files = sorted(p.name for p in tmp_path.glob("*.parquet"))
    assert "oos_predictions_bias_none.parquet" in files
    assert "oos_predictions_bias_same.parquet" in files
    assert "oos_predictions_bias_opp.parquet" in files
    assert "oos_predictions_mindol20_bias_same.parquet" in files
    same = pd.read_parquet(tmp_path / "oos_predictions_bias_same.parquet")
    assert same["act"].sum() == 2
    assert list(same.columns) == list(oos.columns)  # gate-compatible: same schema, act AND-ed
    with pytest.raises(ValueError):
        apply_arms(oos, sign, arms=("bogus",))


def test_bias_at_events_asof():
    df = _bars(240, start="2024-06-03 13:00")
    labels = pd.date_range("2024-06-03 13:00", "2024-06-03 16:00", freq="1h", tz="UTC")
    bias = pd.DataFrame({"bias_1h_sign": [1.0, -1.0, 1.0, -1.0]}, index=labels)
    bias = bias.assign(
        **{
            c: 0.0
            for c in [
                "bias_1h_strength",
                "garch_sigma_fc",
                "har_rv_fc",
                "arima_aic",
                "arima_bic",
                "arima_d",
                "garch_aic",
            ]
        },
        vol_regime=0.0,
        arima_order="1,1,0",
        garch_model="garch11",
    )
    merged = merge_bias_causal(df, bias)
    ev = pd.DatetimeIndex([df.index[0], df.index[60], df.index[119], df.index[239]])
    s = bias_at_events(merged, ev)
    assert np.isnan(s.iloc[0])  # 13:00 — no closed block yet
    assert s.iloc[1] == 1.0 and s.iloc[2] == 1.0 and s.iloc[3] == 1.0  # closed block [13,14)


# ---- run-level drivers -----------------------------------------------------------------


def test_run_ts_bias_features_writes_h1_and_bias(tmp_path):
    df = _multi_day(n_days=6, bars_per_day=240)
    df["ATR"] = (df["High"] - df["Low"]).rolling(14).mean().bfill()
    fp = tmp_path / "features_ES.parquet"
    df.to_parquet(fp)
    out_h1 = tmp_path / "features_ES_h1.parquet"
    out_bias = tmp_path / "ts_bias_1h_ES.parquet"
    summ = tmp_path / "ts_bias_summary_ES.json"
    summary = run_ts_bias_features(
        fp,
        out_features_h1=out_h1,
        out_bias=out_bias,
        summary_path=summ,
        refit_sessions=1,
        max_blocks=100,
        min_blocks=10,
    )
    assert out_h1.exists() and out_bias.exists() and summ.exists()
    h1 = pd.read_parquet(out_h1)
    assert "h1_bias" in h1.columns and "h1_vol_regime" in h1.columns
    assert len(h1) == len(df)
    b = pd.read_parquet(out_bias)
    assert len(b) == summary["n_1h_blocks"]
    assert summary["n_blocks_with_bias"] > 0
    assert json.loads(summ.read_text())["n_1h_blocks"] == len(b)


def test_run_ts_arms_writes_arm_parquets_and_merges_metrics(tmp_path):
    # tiny synthetic run dir + h1 features frame
    run_dir = tmp_path / "runs" / "es-x-abc-20260101-000000"
    (run_dir / "artifacts").mkdir(parents=True)
    (run_dir / "metrics.json").write_text(
        json.dumps({"existing_key": 42, "cost_model": {"SB_AM": 0.1}})
    )
    oos = _oos()
    oos.to_parquet(run_dir / "artifacts" / "oos_predictions.parquet")
    feats = _multi_day(n_days=4, bars_per_day=240)
    feats["h1_bias"] = np.resize([1.0, -1.0], len(feats))
    feats["dist_dol_buy_R"] = 5.0
    feats["dist_dol_sell_R"] = 0.5  # sell-side DoL close -> mindol cuts direction -1
    fp = tmp_path / "features_ES_h1.parquet"
    feats.to_parquet(fp)
    summary = run_ts_arms(run_dir, fp, arms=ARMS, mindol_r=2.0)
    arts = run_dir / "artifacts"
    for arm in ARMS:
        assert (arts / f"oos_predictions_bias_{arm}.parquet").exists()
        assert (arts / f"oos_predictions_mindol20_bias_{arm}.parquet").exists()
    assert (arts / "ts_arms_summary.json").exists()
    metrics = json.loads((run_dir / "metrics.json").read_text())
    assert metrics["existing_key"] == 42  # untouched
    assert "ts_arms" in metrics and metrics["ts_arms"]["run_id"] == run_dir.name
    assert summary["counts"]["arms"]["none"]["n_acted"] == 5
    # same arm: events 0 (dir 1, bias at bar0?) — just check counts are consistent with the
    # written parquet
    same = pd.read_parquet(arts / "oos_predictions_bias_same.parquet")
    assert int(same["act"].sum()) == summary["counts"]["arms"]["same"]["n_acted"]
    # mindol20_none cuts the direction -1 events (dist_dol_sell_R=0.5 < 2.0): events 2,3,5
    # -> none arm 5 acted minus acted direction -1 (2,3,5 all act) = 5-3 = 2
    assert summary["counts"]["arms"]["mindol20_none"]["n_acted"] == 2


def test_same_soft_arm_uses_conf_threshold():
    import pandas as pd

    from sbdrl.eval.ts_bias import apply_arms

    idx = pd.date_range("2026-01-05 14:30", periods=6, freq="min", tz="UTC")
    oos = pd.DataFrame({"direction": [1, 1, -1, -1, 1, -1], "act": [True] * 6}, index=idx)
    sign = pd.Series([1, 1, -1, 1, -1, -1], index=idx, dtype=float)
    conf = pd.Series([0.9, 0.1, 0.9, 0.9, 0.1, 0.9], index=idx, dtype=float)
    counts = apply_arms(
        oos, sign, arms=("none", "same", "same_soft", "opp"), bias_conf_at_events=conf
    )
    # median |conf| = 0.9 -> same_soft keeps only conf>=0.9 rows with sign==direction
    assert counts["arms"]["same"]["n_acted"] == 4  # rows 0,1,2,5
    assert counts["arms"]["same_soft"]["n_acted"] == 3  # rows 0,2,5 (row1 conf 0.1 dropped)
    assert counts["arms"]["opp"]["n_acted"] == 2  # rows 3,4 (row5 sign==direction)
