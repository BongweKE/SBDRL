"""W46 news2_ features + news2 calendar ingest (src/sbdrl/features/news2.py, data/news.py).

Hermetic tests for the extended ForexFactory calendar pipeline and the causal ``news2_``
group (spec: docs/research/w46-news2-2026-12-19.md): number parsing, event taxonomy,
canonical NY re-anchoring of all-day placeholder rows, the surprise columns, the embargo
contract (an event at 14:00 never flags the 13:59 bar — occurrence features are gated by
``event_time + embargo <= bar time``), surprise decay + the "last event WITH a surprise"
rule (a 14:00 FOMC statement without actual/consensus must not wipe the 08:30 CPI surprise),
no NaN anywhere, the ``news2_``/``news_`` prefix-ablation independence
(FEATURE_GROUPS["news2_"] / select_feature_cols), and the pool join positional alignment.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from sbdrl.data.news import (
    NEWS2_EVENTS_PARQUET,
    build_news2_events,
    canonical_ny_time,
    classify_event2,
    parse_ff_number,
)
from sbdrl.features import FEATURE_GROUPS
from sbdrl.features.news2 import (
    EVENT2_TYPES,
    NEWS2_FEATURE_COLUMNS,
    NEWS2_HORIZON_MIN,
    add_news2_features,
    add_news2_features_to_pool,
)
from sbdrl.train import select_feature_cols


def _bars(start: str, periods: int, freq: str = "1min") -> pd.DataFrame:
    idx = pd.date_range(start, periods=periods, freq=freq, tz="UTC")
    return pd.DataFrame(
        {"Open": 100.0, "High": 101.0, "Low": 99.0, "Close": 100.5, "Volume": 1.0}, index=idx
    )


def _events2(rows: list[tuple[str, str, str, float]]) -> pd.DataFrame:
    """(time, event_type, impact, surprise) -> news2 events frame (UTC index)."""
    idx = pd.DatetimeIndex([pd.Timestamp(t, tz="UTC") for t, *_ in rows])
    return pd.DataFrame(
        {
            "event_type": [r[1] for r in rows],
            "impact": [r[2] for r in rows],
            "surprise": [r[3] for r in rows],
            "fomc_statement": [r[1] == "fomc" for r in rows],
        },
        index=idx,
    )


# ---------------------------------------------------------------------------
# parsing / taxonomy / canonical times


def test_parse_ff_number():
    assert parse_ff_number("1.4%") == 1.4
    assert parse_ff_number("-0.2%") == -0.2
    assert parse_ff_number("210K") == 210_000.0
    assert parse_ff_number("5.2M") == 5_200_000.0
    assert parse_ff_number("1.1B") == 1.1e9
    assert parse_ff_number("0.25%") == 0.25
    assert parse_ff_number("1,234.5") == 1234.5
    assert np.isnan(parse_ff_number(""))
    assert np.isnan(parse_ff_number("-"))
    assert np.isnan(parse_ff_number(None))
    assert np.isnan(parse_ff_number("abc"))


def test_classify_event2_and_canonical_ny_time():
    assert classify_event2("FOMC Statement") == "fomc"
    assert classify_event2("Federal Funds Rate") == "fomc"
    assert classify_event2("FOMC Meeting Minutes") == "fomc_minutes"
    assert classify_event2("FOMC Member Evans Speaks") == "speech"
    assert classify_event2("Non-Farm Employment Change") == "nfp"
    assert classify_event2("CPI y/y") == "cpi"
    assert classify_event2("Core PPI m/m") == "ppi"
    assert classify_event2("Unemployment Claims") == "unemployment"
    assert classify_event2("Advance GDP q/q") == "gdp"
    assert classify_event2("Retail Sales m/m") == "retail_sales"
    assert classify_event2("ISM Manufacturing PMI") == "ism"
    assert classify_event2("Crude Oil Inventories") == "oil"
    assert classify_event2("Something Unheard Of") == "other"
    assert canonical_ny_time("FOMC Statement") == "14:00"
    assert canonical_ny_time("FOMC Press Conference") == "14:30"
    assert canonical_ny_time("CPI y/y") == "08:30"
    assert canonical_ny_time("ISM Manufacturing PMI") == "10:00"
    assert canonical_ny_time("Crude Oil Inventories") == "10:30"
    assert canonical_ny_time("10-y Bond Auction") == "13:00"


def test_build_news2_events_synthetic_csv(tmp_path):
    ff_csv = tmp_path / "ff.csv"
    ff_csv.write_text(
        "DateTime,Currency,Impact,Event,Actual,Forecast,Previous,Detail\n"
        # timed NFP row: 17:00+04:30 == 12:30 UTC == 08:30 EDT
        "2023-06-02T17:00:00+04:30,USD,High Impact Expected,Non-Farm Employment Change,223K,200K,185K,x\n"
        # midnight placeholder FOMC statement -> canonical 14:00 NY (18:00 UTC, EDT)
        "2023-06-14T00:00:00+04:30,USD,High Impact Expected,FOMC Statement,,, ,x\n"
        # non-USD / low-impact rows are dropped
        "2023-06-02T17:00:00+04:30,EUR,High Impact Expected,CPI y/y,3.0%,3.0%,3.1%,x\n"
        "2023-06-02T17:00:00+04:30,USD,Low Impact Expected,Some Minor Thing,,, ,x\n"
    )
    xoomar_csv = tmp_path / "xoomar.csv"
    xoomar_csv.write_text(
        "source,event_name,scheduled_at,period_label\n"
        "fed,FOMC Rate Decision,2023-07-26T18:00:00Z,July meeting\n"
        "bls,CPI (Consumer Price Index),2023-07-12T12:30:00Z,June 2023\n"
    )
    ev = build_news2_events(ff_csv, xoomar_csv)
    assert len(ev) == 4  # 2 FF + 2 XOOMAR (tail is NOT filtered by `after` here)
    nfp = ev[ev["event"] == "Non-Farm Employment Change"].iloc[0]
    assert nfp.name == pd.Timestamp("2023-06-02 12:30:00", tz="UTC")  # 08:30 EDT
    assert nfp["event_type"] == "nfp"
    assert nfp["impact"] == "high"
    assert nfp["actual"] == 223_000.0 and nfp["consensus"] == 200_000.0
    assert nfp["surprise_rel"] == pytest.approx(23_000.0 / 200_000.0)
    assert nfp["forecast"] == nfp["consensus"]
    fomc = ev[ev["event"] == "FOMC Statement"].iloc[0]
    assert fomc.name == pd.Timestamp("2023-06-14 18:00:00", tz="UTC")  # 14:00 EDT
    assert fomc["event_type"] == "fomc" and bool(fomc["fomc_statement"])
    assert np.isnan(fomc["surprise"])  # no actual/consensus -> no surprise
    assert ev.index.is_monotonic_increasing
    assert (ev["currency"] == "USD").all()
    assert set(ev["impact"].unique()) <= {"high", "medium"}


def test_build_news2_events_xoomar_tail_only_after_ff_max(tmp_path):
    ff_csv = tmp_path / "ff.csv"
    ff_csv.write_text(
        "DateTime,Currency,Impact,Event,Actual,Forecast,Previous,Detail\n"
        "2025-05-01T17:00:00+04:30,USD,High Impact Expected,CPI y/y,2.4%,2.5%,2.4%,x\n"
    )
    xoomar_csv = tmp_path / "xoomar.csv"
    xoomar_csv.write_text(
        "source,event_name,scheduled_at,period_label\n"
        "fed,FOMC Rate Decision,2025-04-30T18:00:00Z,April meeting\n"  # before FF max -> dropped
        "fed,FOMC Rate Decision,2025-05-07T18:00:00Z,June meeting\n"  # after -> kept
    )
    ev = build_news2_events(ff_csv, xoomar_csv)
    assert len(ev) == 2
    tail = ev[ev["source"] == "xoomar"]
    assert len(tail) == 1 and tail.index[0] == pd.Timestamp("2025-05-07 18:00:00", tz="UTC")
    assert tail.iloc[0]["event_type"] == "fomc" and bool(tail.iloc[0]["fomc_statement"])
    assert np.isnan(tail.iloc[0]["surprise"])


# ---------------------------------------------------------------------------
# causality / embargo


def test_fomc_1400_event_not_visible_before_embargo():
    # FOMC statement 2023-06-14 14:00 NY = 18:00 UTC
    df = _bars("2023-06-14 17:00", 3 * 60)  # 17:00 -> 20:00 UTC
    ev = _events2([("2023-06-14 18:00", "fomc", "high", np.nan)])
    feats = add_news2_features(df, ev, embargo_min=5)
    at = feats.loc[pd.Timestamp("2023-06-14 17:59", tz="UTC")]
    assert at["news2_ev_fomc"] == 0
    assert at["news2_high_impact_within_2h"] == 0
    assert at["news2_n_events_last_4h"] == 0
    assert at["news2_surprise_last_event"] == 0.0
    # schedule feature: next event is 1 minute away (public schedule, no outcome info)
    assert at["news2_minutes_to_next_event"] == 1.0
    # 18:04 — embargo (5 min) not yet passed -> still invisible
    at = feats.loc[pd.Timestamp("2023-06-14 18:04", tz="UTC")]
    assert at["news2_ev_fomc"] == 0
    # 18:05 — visible now; the 14:00 event falls in the PM killzone (14:00-15:00 NY)
    at = feats.loc[pd.Timestamp("2023-06-14 18:05", tz="UTC")]
    assert at["news2_ev_fomc"] == 1
    assert at["news2_high_impact_within_2h"] == 1
    assert at["news2_n_events_last_4h"] == 1
    # next-event killzone flag: at 17:00 the next event (18:00 UTC = 14:00 NY) is in SB_PM
    assert feats.loc[pd.Timestamp("2023-06-14 17:00", tz="UTC"), "news2_event_in_killzone"] == 1
    # fomc_today: 2023-06-14 is a scheduled FOMC statement day (schedule-only flag)
    assert at["news2_fomc_today"] == 1
    other_day = add_news2_features(_bars("2023-06-15 17:00", 60), ev)
    assert (other_day["news2_fomc_today"] == 0).all()


def test_surprise_decay_and_fomc_does_not_wipe_cpi_surprise():
    # CPI 08:30 NY = 12:30 UTC with surprise +1.0; FOMC statement 18:00 UTC (NaN surprise)
    df = _bars("2023-06-14 12:00", 8 * 60)  # 12:00 -> 20:00 UTC
    ev = _events2(
        [
            ("2023-06-14 12:30", "cpi", "high", 1.0),
            ("2023-06-14 18:00", "fomc", "high", np.nan),
        ]
    )
    feats = add_news2_features(df, ev, embargo_min=5, decay_halflife_min=60.0)
    # 12:35: visible, 5 min since event -> decay 0.5**(5/60)
    at = feats.loc[pd.Timestamp("2023-06-14 12:35", tz="UTC")]
    assert at["news2_surprise_last_event"] == pytest.approx(1.0 * 0.5 ** (5 / 60), rel=1e-6)
    assert at["news2_surprise_abs_last"] == pytest.approx(abs(at["news2_surprise_last_event"]))
    # 13:30: exactly one half-life after 12:30 -> 0.5
    at = feats.loc[pd.Timestamp("2023-06-14 13:30", tz="UTC")]
    assert at["news2_surprise_last_event"] == pytest.approx(0.5, rel=1e-6)
    # 18:05: the FOMC statement is visible but has NO surprise -> the CPI surprise
    # (335 min old) is still the last one WITH a surprise, decayed — not wiped to 0
    at = feats.loc[pd.Timestamp("2023-06-14 18:05", tz="UTC")]
    assert at["news2_ev_fomc"] == 1
    assert at["news2_surprise_last_event"] == pytest.approx(1.0 * 0.5 ** (335 / 60), rel=1e-6)
    assert at["news2_surprise_last_event"] > 0.0


def test_no_nan_and_caps_with_empty_events():
    df = _bars("2023-06-01 09:00", 2 * 24 * 60)
    feats = add_news2_features(df, None)
    for c in NEWS2_FEATURE_COLUMNS:
        assert c in feats.columns
        assert np.isfinite(feats[c].to_numpy(dtype="float64")).all(), c
    assert (feats["news2_minutes_to_next_event"] == NEWS2_HORIZON_MIN).all()
    assert (feats["news2_ev_fomc"] == 0).all()
    assert (feats["news2_surprise_last_event"] == 0).all()
    assert (feats["news2_fomc_today"] == 0).all()
    assert (feats["news2_n_events_last_4h"] == 0).all()
    # empty frame also fine
    empty = add_news2_features(df.iloc[:0], None)
    assert len(empty) == 0 and all(c in empty.columns for c in NEWS2_FEATURE_COLUMNS)


def test_leakage_mutating_events_after_cut_does_not_change_past_bars():
    df = _bars("2023-06-01 09:00", 3 * 24 * 60)
    ev_before = _events2([("2023-06-01 10:00", "cpi", "high", 0.5)])
    base = add_news2_features(df, ev_before)
    # add events AFTER a cut T; bars <= T must be bit-identical
    ev_after = pd.concat(
        [
            ev_before,
            _events2(
                [
                    ("2023-06-02 10:00", "nfp", "high", -1.0),
                    ("2023-06-03 14:00", "fomc", "high", np.nan),
                ]
            ),
        ]
    )
    after = add_news2_features(df, ev_after)
    T = pd.Timestamp("2023-06-02 00:00", tz="UTC")
    # OCCURRENCE columns must be bit-identical at bars <= T (embargo contract); the
    # schedule columns (minutes_to_next_event / event_in_killzone / fomc_today) are
    # public-schedule-only by contract and MAY change when future events are added.
    occ = [
        c
        for c in NEWS2_FEATURE_COLUMNS
        if c.startswith("news2_ev_")
        or c in ("news2_n_events_last_4h", "news2_high_impact_within_2h")
        or c.startswith("news2_surprise")
    ]
    b = base.loc[:T, occ].to_numpy(dtype="float64")
    a = after.loc[:T, occ].to_numpy(dtype="float64")
    assert np.array_equal(b, a)


# ---------------------------------------------------------------------------
# registration / ablation / pool join


def test_feature_groups_registration_and_prefix_ablation_independence():
    assert "news2_" in FEATURE_GROUPS
    assert tuple(NEWS2_FEATURE_COLUMNS) == FEATURE_GROUPS["news2_"]
    # "news_" prefix does NOT match news2_ columns and vice versa
    assert not any(c.startswith("news_") for c in FEATURE_GROUPS["news2_"])
    assert not any(c.startswith("news2_") for c in FEATURE_GROUPS["news_"])
    df = _bars("2023-06-01 09:00", 60)
    ev = _events2([("2023-06-01 10:00", "cpi", "high", 0.5)])
    feats = add_news2_features(df, ev)
    feats["news_minutes_to_next_event"] = 1.0  # stand-in news_ column
    keep_news2 = select_feature_cols(feats, extra_drop_cols=("news_",))
    keep_news = select_feature_cols(feats, extra_drop_cols=("news2_",))
    assert any(c.startswith("news2_") for c in keep_news2) and "news_minutes_to_next_event" not in keep_news2
    assert any(c.startswith("news_") for c in keep_news) and not any(
        c.startswith("news2_") for c in keep_news
    )


def test_add_news2_features_to_pool_positional_alignment():
    # two symbols sharing the same timestamps (pooled index has duplicates)
    idx = pd.date_range("2023-06-14 17:00", periods=180, freq="1min", tz="UTC")
    pool = pd.concat(
        [
            pd.DataFrame({"symbol": "ES", "x": np.arange(180.0)}, index=idx),
            pd.DataFrame({"symbol": "NQ", "x": np.arange(180.0) + 1000.0}, index=idx),
        ]
    )
    ev = _events2([("2023-06-14 18:00", "fomc", "high", 2.0)])
    out = add_news2_features_to_pool(pool, ev)
    assert all(c in out.columns for c in NEWS2_FEATURE_COLUMNS)
    # per-symbol blocks must equal a direct per-symbol call (positional, not label-based)
    for sym in ("ES", "NQ"):
        pos = np.flatnonzero((pool["symbol"] == sym).to_numpy())
        direct = add_news2_features(pd.DataFrame(index=pool.index[pos]), ev)
        for c in NEWS2_FEATURE_COLUMNS:
            assert np.array_equal(
                out[c].to_numpy()[pos], direct[c].to_numpy()
            ), (sym, c)
    # the FOMC event at 18:00 UTC is visible from 18:05 in BOTH symbol blocks
    at = out.loc[pd.Timestamp("2023-06-14 18:05", tz="UTC"), "news2_ev_fomc"]
    assert (at == 1).all()
    assert np.isfinite(out[list(NEWS2_FEATURE_COLUMNS)].to_numpy(dtype="float64")).all()


def test_news2_events_parquet_name_constant():
    assert NEWS2_EVENTS_PARQUET == "news2_events.parquet"
    assert "fomc" in EVENT2_TYPES and "cpi" in EVENT2_TYPES


def test_zero_std_surprise_window_stays_finite(tmp_path):
    # a year of unchanged Fed rates -> trailing 1y std of fomc surprises is 0 ->
    # the z-score would be +-inf; the builder must fall back to the clipped rel surprise
    rows = ["DateTime,Currency,Impact,Event,Actual,Forecast,Previous,Detail"]
    for i in range(8):
        d = f"2024-{(i % 12) + 1:02d}-{(i % 27) + 1:02d}"
        rows.append(f"{d}T18:30:00+04:30,USD,High Impact Expected,Federal Funds Rate,5.25%,5.25%,5.25%,x")
    # one surprise at the end (distinct timestamp)
    rows.append("2024-12-20T18:30:00+04:30,USD,High Impact Expected,Federal Funds Rate,5.00%,5.25%,5.25%,x")
    ff_csv = tmp_path / "ff.csv"
    ff_csv.write_text("\n".join(rows) + "\n")
    ev = build_news2_events(ff_csv, None)
    s = ev["surprise"].to_numpy(dtype="float64")
    assert np.isfinite(s).all() or np.isnan(s).all()
    assert not np.isinf(s).any()
    # the surprise event itself carries the clipped relative surprise (-0.0476), not inf
    sur = ev[ev["actual"] != ev["consensus"]]
    assert len(sur) >= 1
    assert np.isfinite(sur["surprise"].to_numpy(dtype="float64")).all()
