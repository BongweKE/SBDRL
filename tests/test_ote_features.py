"""W41 OTE / session / dealing-range feature tests (src/sbdrl/features/ote.py).

Known-answer tests on hand-computed frames (fib position, FVG CE distance, DoL distance,
previous day/session levels, current-week open, DST session assignment), the zero-NaN
policy, the future-mutation no-lookahead test (mutate all bars after T; every ote_/sess_
value at bars <= T must be bit-identical — both standalone and through
``pipeline.build_features``), and the FEATURE_GROUPS registration / train-side prefix
ablation (``--extra-drop-cols ote_`` / ``sess_``).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from sbdrl.features import FEATURE_GROUPS
from sbdrl.features.ict import detect_fvg, detect_swings, draw_on_liquidity_levels
from sbdrl.features.microstructure import _atr
from sbdrl.features.ote import (
    OTE_FEATURE_COLUMNS,
    SESS_FEATURE_COLUMNS,
    add_ote_session_features,
)

ALL_COLS = tuple(OTE_FEATURE_COLUMNS) + tuple(SESS_FEATURE_COLUMNS)


def _df(rows, start="2023-01-03 15:00", freq="1min"):
    idx = pd.date_range(start, periods=len(rows), freq=freq, tz="UTC")
    return pd.DataFrame(rows, index=idx, columns=["Open", "High", "Low", "Close", "Volume"]).astype(
        float
    )


def _prep(df: pd.DataFrame, atr_window: int = 14) -> pd.DataFrame:
    """Attach the causal inputs add_ote_session_features expects (as pipeline.build_features does)."""
    df = df.copy()
    df["ATR"] = _atr(df, atr_window)
    df = pd.concat([df, detect_fvg(df), detect_swings(df)], axis=1)
    df = pd.concat([df, draw_on_liquidity_levels(df)], axis=1)
    return df


def _hand_frame(closes, start="2023-01-03 15:00"):
    """Frame with hand-set swing/FVG columns and constant ATR=2 for exact arithmetic."""
    closes = np.asarray(closes, dtype=float)
    df = _df([[c, c + 0.5, c - 0.5, c, 1.0] for c in closes], start=start)
    df["ATR"] = 2.0
    df["swing_high"] = np.nan
    df["swing_low"] = np.nan
    for c in ("fvg_bull", "fvg_bear"):
        df[c] = 0
    for c in ("fvg_bull_bot", "fvg_bull_top", "fvg_bear_bot", "fvg_bear_top"):
        df[c] = np.nan
    df["dol_buy"] = np.nan
    df["dol_sell"] = np.nan
    return df


# ---------------------------------------------------------------------------
# known answers: fib position within the last impulse leg
# ---------------------------------------------------------------------------


def test_fib_position_up_leg_known_answer():
    # closes: 100..109 up (bars 0-9), then 109, 107.5, ... down (bars 10-19)
    closes = list(range(100, 110)) + [109 - 1.5 * (i - 10) for i in range(10, 20)]
    df = _hand_frame(closes)
    df.loc[df.index[9], "swing_high"] = 109.5  # confirmed swing high (last pivot)
    df.loc[df.index[4], "swing_low"] = 104.0  # confirmed swing low before it
    out = add_ote_session_features(df, df["ATR"])
    # up leg 104 -> 109.5; fib = (high - close) / (high - low)
    assert out["ote_leg_dir"].iloc[19] == 1
    assert out["ote_has_leg"].iloc[19] == 1
    assert out["ote_fib_pos"].iloc[19] == pytest.approx((109.5 - 95.5) / 5.5)  # > 1 (overshoot)
    assert out["ote_fib_pos"].iloc[15] == pytest.approx((109.5 - 101.5) / 5.5)
    # band flags: fib at bar 12 = (109.5-106)/5.5 = 0.6364 -> inside 0.62 +/- 0.03
    assert out["ote_fib_pos"].iloc[12] == pytest.approx((109.5 - 106.0) / 5.5)
    assert out["ote_fib_62"].iloc[12] == 1
    assert out["ote_fib_705"].iloc[12] == 0
    assert out["ote_fib_79"].iloc[12] == 0
    # no bar in this frame reaches the 70.5% / 79% bands
    assert out["ote_fib_705"].sum() == 0
    assert out["ote_fib_79"].sum() == 0


def test_fib_position_down_leg_known_answer():
    closes = list(range(100, 110)) + [109 - 1.5 * (i - 10) for i in range(10, 20)]
    df = _hand_frame(closes)
    df.loc[df.index[4], "swing_high"] = 104.5  # confirmed swing high before the last pivot
    df.loc[df.index[9], "swing_low"] = 99.5  # confirmed swing low (last pivot)
    out = add_ote_session_features(df, df["ATR"])
    # down leg 104.5 -> 99.5; fib = (close - low) / (high - low)
    assert out["ote_leg_dir"].iloc[19] == -1
    assert out["ote_fib_pos"].iloc[19] == pytest.approx((95.5 - 99.5) / 5.0)  # < 0 (overshoot)
    assert out["ote_fib_pos"].iloc[12] == pytest.approx((106.0 - 99.5) / 5.0)  # = 1.3


def test_fib_no_leg_flag_zero():
    df = _hand_frame([100.0 + 0.1 * i for i in range(30)])
    out = add_ote_session_features(df, df["ATR"])
    assert (out["ote_has_leg"] == 0).all()
    assert (out["ote_fib_pos"] == 0.0).all()
    assert (out["ote_leg_dir"] == 0).all()


# ---------------------------------------------------------------------------
# known answers: FVG consequent-encroachment distance + DoL distance
# ---------------------------------------------------------------------------


def test_fvg_ce_distance_known_answer():
    closes = list(range(100, 110)) + [109 - 1.5 * (i - 10) for i in range(10, 20)]
    df = _hand_frame(closes)
    df.loc[df.index[12], "fvg_bull"] = 1
    df.loc[df.index[12], "fvg_bull_bot"] = 106.0
    df.loc[df.index[12], "fvg_bull_top"] = 108.0  # CE = 107.0
    out = add_ote_session_features(df, df["ATR"])
    # signed distance (CE - close)/ATR, ATR=2; bar 15 close = 101.5
    assert out["ote_has_fvg"].iloc[15] == 1
    assert out["ote_fvg_dir"].iloc[15] == 1
    assert out["ote_dist_to_fvg_ce"].iloc[15] == pytest.approx((107.0 - 101.5) / 2.0)
    # bars before the first FVG: flag 0, value 0
    assert out["ote_has_fvg"].iloc[5] == 0
    assert out["ote_dist_to_fvg_ce"].iloc[5] == 0.0


def test_fvg_ce_stale_fvg_invalid():
    closes = [100.0 + 0.1 * i for i in range(30)]
    df = _hand_frame(closes)
    df.loc[df.index[2], "fvg_bear"] = 1
    df.loc[df.index[2], "fvg_bear_bot"] = 100.0
    df.loc[df.index[2], "fvg_bear_top"] = 102.0  # CE = 101
    out = add_ote_session_features(df, df["ATR"], fvg_max_age=10)
    # bar 2+10 = 12 is the last valid bar; bar 13 is stale -> flag 0, value 0
    assert out["ote_has_fvg"].iloc[12] == 1
    assert out["ote_fvg_dir"].iloc[12] == -1
    assert out["ote_has_fvg"].iloc[13] == 0
    assert out["ote_dist_to_fvg_ce"].iloc[13] == 0.0
    assert out["ote_fvg_dir"].iloc[13] == 0


def test_dol_distance_nearest_side_known_answer():
    df = _hand_frame([100.0 + 0.1 * i for i in range(20)])
    df["dol_buy"] = 110.0  # 10 above close@19=101.9 -> dist +10/2 = +5
    df["dol_sell"] = 100.0  # 1.9 below close -> dist (100-101.9)/2 = -0.95 (nearest)
    out = add_ote_session_features(df, df["ATR"])
    assert out["ote_has_dol"].iloc[19] == 1
    assert out["ote_dol_side"].iloc[19] == -1  # nearest is the sell-side level
    assert out["ote_dist_to_dol"].iloc[19] == pytest.approx((100.0 - 101.9) / 2.0)
    # only a buy-side candidate: sign +
    df2 = _hand_frame([100.0 + 0.1 * i for i in range(20)])
    df2["dol_buy"] = 110.0
    out2 = add_ote_session_features(df2, df2["ATR"])
    assert out2["ote_dol_side"].iloc[19] == 1
    assert out2["ote_dist_to_dol"].iloc[19] == pytest.approx((110.0 - 101.9) / 2.0)
    # no candidates at all: flag 0, value 0
    out3 = add_ote_session_features(
        _hand_frame([100.0] * 5), pd.Series(2.0, index=_hand_frame([100.0] * 5).index)
    )
    assert (out3["ote_has_dol"] == 0).all()
    assert (out3["ote_dist_to_dol"] == 0.0).all()


# ---------------------------------------------------------------------------
# known answers: previous day / session levels, week open
# ---------------------------------------------------------------------------


def _two_ny_days():
    """Two NY sessions (15:00-15:59 UTC = 10:00-10:59 EST) on 2023-01-03 and 2023-01-04."""
    idx1 = pd.date_range("2023-01-03 15:00", periods=60, freq="1min", tz="UTC")
    idx2 = pd.date_range("2023-01-04 15:00", periods=60, freq="1min", tz="UTC")
    idx = idx1.append(idx2)
    rows = []
    p = 5000.0
    for i in range(len(idx)):
        h = p + (1.0 if i < 60 else 2.0)  # day1 high = 5000+..., day2 high offset
        l = p - 1.0
        c = p + 0.1
        rows.append([p, h, l, c, 10.0])
        p = c
        if i == 59:
            p += 5.0  # overnight jump
    df = pd.DataFrame(rows, index=idx, columns=["Open", "High", "Low", "Close", "Volume"]).astype(
        float
    )
    return _prep(df)


def test_prev_day_levels_known_answer():
    df = _two_ny_days()
    out = add_ote_session_features(df, df["ATR"])
    day1_high = df["High"].iloc[:60].max()
    day1_low = df["Low"].iloc[:60].min()
    i = 70  # second day
    a = df["ATR"].iloc[i]
    c = df["Close"].iloc[i]
    o = df["Open"].iloc[i]
    assert out["sess_has_prev_day"].iloc[i] == 1
    assert out["sess_prev_day_high"].iloc[i] == pytest.approx((day1_high - c) / a)
    assert out["sess_prev_day_low"].iloc[i] == pytest.approx((day1_low - c) / a)
    assert out["sess_prev_day_mid"].iloc[i] == pytest.approx(((day1_high + day1_low) / 2 - c) / a)
    assert out["sess_prev_day_high_from_open"].iloc[i] == pytest.approx((day1_high - o) / a)
    # first day: no previous day -> flag 0, value 0
    assert out["sess_has_prev_day"].iloc[0] == 0
    assert out["sess_prev_day_high"].iloc[0] == 0.0
    # previous NY session == previous day here (only NY bars exist)
    assert out["sess_has_prev_ny"].iloc[i] == 1
    assert out["sess_prev_ny_high"].iloc[i] == pytest.approx((day1_high - c) / a)
    # week open = first Open of the ISO week (2023-01-02 Monday; data starts Tue 01-03)
    assert out["sess_has_week_open"].iloc[i] == 1
    assert out["sess_week_open"].iloc[i] == pytest.approx((df["Open"].iloc[0] - c) / a)


def test_prev_session_not_current_session():
    # A London-session bar on day 2 (08:00 UTC = 03:00 EST) must see day 1's NY session as
    # "prev NY", never day 2's (not-yet-started) NY session.
    idx1 = pd.date_range("2023-01-03 15:00", periods=60, freq="1min", tz="UTC")  # NY day 1
    idx_l = pd.date_range("2023-01-04 08:00", periods=3, freq="1min", tz="UTC")  # London day 2
    idx2 = pd.date_range("2023-01-04 15:00", periods=60, freq="1min", tz="UTC")  # NY day 2
    idx = idx1.append(idx_l).append(idx2)
    rows = []
    p = 5000.0
    for i in range(len(idx)):
        rows.append([p, p + 1.0, p - 1.0, p + 0.1, 10.0])
        p += 0.1
        if i == 59:
            p += 5.0
    df = _prep(
        pd.DataFrame(rows, index=idx, columns=["Open", "High", "Low", "Close", "Volume"]).astype(
            float
        )
    )
    out = add_ote_session_features(df, df["ATR"])
    day1_high = df["High"].iloc[:60].max()
    i_london = 60  # first London bar on 2023-01-04
    assert out["sess_has_prev_ny"].iloc[i_london] == 1
    assert out["sess_prev_ny_high"].iloc[i_london] == pytest.approx(
        (day1_high - df["Close"].iloc[i_london]) / df["ATR"].iloc[i_london]
    )
    # the NY bar later that day still sees day 1's NY session (own session never visible)
    i_ny2 = 63
    assert out["sess_prev_ny_high"].iloc[i_ny2] == pytest.approx(
        (day1_high - df["Close"].iloc[i_ny2]) / df["ATR"].iloc[i_ny2]
    )


def test_dst_session_assignment_spring_forward():
    # 2024-03-10 springs forward (EST->EDT): NY session shifts from 15:00 UTC to 14:00 UTC.
    # 2024-03-07 (Thu, EST) NY bars 15:00-15:29 UTC high 5100;
    # 2024-03-08 (Fri, EST) NY bars 15:00 UTC high 5200, plus a London bar 13:30 UTC;
    # 2024-03-11 (Mon, EDT) a London bar at 13:30 UTC (09:30 EDT) and NY bar 14:00 UTC (10:00 EDT).
    idx = (
        pd.date_range("2024-03-07 15:00", periods=30, freq="1min", tz="UTC")
        .append(pd.date_range("2024-03-08 13:30", periods=1, freq="1min", tz="UTC"))
        .append(pd.date_range("2024-03-08 15:00", periods=5, freq="1min", tz="UTC"))
        .append(pd.date_range("2024-03-11 13:30", periods=1, freq="1min", tz="UTC"))
        .append(pd.date_range("2024-03-11 14:00", periods=5, freq="1min", tz="UTC"))
    )
    rows = []
    p = 5000.0
    for i, _t in enumerate(idx):
        h = p + (100.0 if i < 30 else 200.0)  # 03-07 NY high ~5100+, 03-08 NY high ~5200+
        rows.append([p, h, p - 1.0, p + 0.1, 10.0])
        p += 0.1
    df = pd.DataFrame(rows, index=idx, columns=["Open", "High", "Low", "Close", "Volume"]).astype(
        float
    )
    df = _prep(df)
    out = add_ote_session_features(df, df["ATR"])
    d07_high = df["High"].iloc[:30].max()
    d08_high = df["High"].iloc[31:36].max()
    # 2024-03-11 13:30 UTC = 09:30 EDT -> London session; prev NY = 2024-03-08 NY (DST-shifted)
    i_london_mon = 36
    assert out["sess_has_prev_ny"].iloc[i_london_mon] == 1
    assert out["sess_prev_ny_high"].iloc[i_london_mon] == pytest.approx(
        (d08_high - df["Close"].iloc[i_london_mon]) / df["ATR"].iloc[i_london_mon]
    )
    # 2024-03-08 13:30 UTC = 08:30 EST -> London session; prev NY = 2024-03-07 NY
    i_london_fri = 30
    assert out["sess_prev_ny_high"].iloc[i_london_fri] == pytest.approx(
        (d07_high - df["Close"].iloc[i_london_fri]) / df["ATR"].iloc[i_london_fri]
    )
    # 2024-03-11 14:00 UTC = 10:00 EDT -> NY session already; prev NY is still 03-08 (own
    # session never visible): proves the lookup uses session order, not the current one
    i_ny_mon = 37
    assert out["sess_prev_ny_high"].iloc[i_ny_mon] == pytest.approx(
        (d08_high - df["Close"].iloc[i_ny_mon]) / df["ATR"].iloc[i_ny_mon]
    )


def test_dst_session_assignment_fall_back():
    # 2024-11-03 falls back (EDT->EST). 07:00 UTC is 03:00 EDT (London) on 11-02 but
    # 02:00 EST (Asian) on 11-03. Build frames around both and compare the session the
    # module assigns via the Asia-session reference existing/not.
    from sbdrl.features.ict_ext import _ny_parts

    for ts, expected in [("2024-11-02 07:00", "London"), ("2024-11-03 07:00", "Asian")]:
        df = _df([[100.0, 101.0, 99.0, 100.5, 1.0]], start=ts)
        _date, _hour, sess = _ny_parts(df)
        assert sess.iloc[0] == expected


# ---------------------------------------------------------------------------
# zero-NaN policy
# ---------------------------------------------------------------------------


def test_zero_nan_policy_all_columns_finite():
    df = _prep(
        _df([[100 + 0.3 * i, 101 + 0.3 * i, 99 + 0.3 * i, 100.5 + 0.3 * i, 10] for i in range(50)])
    )
    out = add_ote_session_features(df, df["ATR"])
    assert set(out.columns) == set(ALL_COLS)
    assert np.isfinite(out.to_numpy(dtype=float)).all()
    # first atr_window-1 bars have ATR=NaN -> all distances 0 with flags 0
    first = out.iloc[0]
    assert (first[[c for c in out.columns if c.startswith("sess_has_")]] == 0).all()
    assert (first[[c for c in out.columns if c.startswith("ote_has_")]] == 0).all()
    assert (
        first[
            [
                c
                for c in out.columns
                if "dist" in c or c.startswith(("sess_prev", "sess_asia", "sess_week"))
            ]
        ]
        == 0
    ).all()


# ---------------------------------------------------------------------------
# causality: future-mutation no-lookahead (standalone + through the pipeline)
# ---------------------------------------------------------------------------


def _ohlc_days(n_per_day=180, days=3, seed=3):
    idxs = [
        pd.date_range(f"2023-01-{3 + d} 14:00", periods=n_per_day, freq="1min", tz="UTC")
        for d in range(days)
    ]
    idx = idxs[0]
    for x in idxs[1:]:
        idx = idx.append(x)
    rng = np.random.default_rng(seed)
    rows = []
    p = 5000.0
    for i in range(len(idx)):
        o = p
        h = p + 0.5 + 0.2 * rng.random()
        l = p - 0.5 - 0.2 * rng.random()
        c = p + 0.3 * rng.standard_normal()
        rows.append([o, h, l, c, 10.0])
        p = c
        if i % n_per_day == n_per_day - 1:
            p += 3.0
    return pd.DataFrame(rows, index=idx, columns=["Open", "High", "Low", "Close", "Volume"]).astype(
        float
    )


def test_future_mutation_no_lookahead_standalone():
    raw = _ohlc_days()
    T = 250
    base = add_ote_session_features(_prep(raw), raw.assign(ATR=_atr(raw, 14))["ATR"])
    mutated = raw.copy()
    rng = np.random.default_rng(42)
    for col in ["Open", "High", "Low", "Close"]:
        mutated.loc[mutated.index[T + 1 :], col] = mutated.loc[
            mutated.index[T + 1 :], col
        ] + rng.normal(0, 5.0, len(mutated.index[T + 1 :]))
    prepped = _prep(mutated)
    after = add_ote_session_features(prepped, prepped["ATR"])
    b = base.iloc[: T + 1]
    a = after.iloc[: T + 1]
    pd.testing.assert_frame_equal(b, a, check_dtype=False)


def test_future_mutation_no_lookahead_pipeline():
    from sbdrl.config import Config
    from sbdrl.pipeline import build_features

    df = _ohlc_days(n_per_day=150, days=3, seed=11)
    cfg = Config()
    news = pd.DataFrame(columns=["news"])
    base = build_features(df, cfg, news_events=news)
    assert set(ALL_COLS) <= set(base.columns)
    T = 200
    mutated = df.copy()
    rng = np.random.default_rng(7)
    for col in ["Open", "High", "Low", "Close"]:
        mutated.loc[mutated.index[T + 1 :], col] = mutated.loc[
            mutated.index[T + 1 :], col
        ] + rng.normal(0, 4.0, len(mutated.index[T + 1 :]))
    after = build_features(mutated, cfg, news_events=news)
    b = base[list(ALL_COLS)].iloc[: T + 1]
    a = after[list(ALL_COLS)].iloc[: T + 1]
    pd.testing.assert_frame_equal(b, a, check_dtype=False)
    # zero-NaN on the full pipeline frame too
    assert np.isfinite(base[list(ALL_COLS)].to_numpy(dtype=float)).all()


# ---------------------------------------------------------------------------
# FEATURE_GROUPS registration + train-side prefix ablation
# ---------------------------------------------------------------------------


def test_feature_groups_registered_and_ablate():
    from sbdrl.train import select_feature_cols

    assert FEATURE_GROUPS["ote_"] == tuple(OTE_FEATURE_COLUMNS)
    assert FEATURE_GROUPS["sess_"] == tuple(SESS_FEATURE_COLUMNS)
    df = _prep(_ohlc_days(n_per_day=60, days=2, seed=5))
    feats = pd.concat([df, add_ote_session_features(df, df["ATR"])], axis=1)
    feats["foo"] = 1.0
    kept = select_feature_cols(feats)
    assert all(c in kept for c in ALL_COLS)  # on by default
    assert "foo" in kept
    dropped_ote = select_feature_cols(feats, extra_drop_cols=("ote_",))
    assert not any(c.startswith("ote_") for c in dropped_ote)
    assert all(c in dropped_ote for c in SESS_FEATURE_COLUMNS)  # sess_ survives an ote_ drop
    assert "foo" in dropped_ote
    dropped_sess = select_feature_cols(feats, extra_drop_cols=("sess_",))
    assert not any(c.startswith("sess_") for c in dropped_sess)
    assert all(c in dropped_sess for c in OTE_FEATURE_COLUMNS)
    dropped_both = select_feature_cols(feats, extra_drop_cols=("ote_", "sess_"))
    assert not any(c.startswith(("ote_", "sess_")) for c in dropped_both)
    assert "foo" in dropped_both
    assert "Open" not in dropped_both  # DROP_COLS still applies
