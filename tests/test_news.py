"""W40 news features (src/sbdrl/features/news.py) — hermetic tests.

Covers the leakage contract (docs/research/news-features-2026-12-19.md §3): an event at 10:00
never flags the 09:59 bar (occurrence features are gated by event_time + embargo <= bar time),
headline flow only counts once the day-granular effective time (date + 24h) has elapsed,
one-hots / minutes_to_next_event / killzone flag / fomc_day correctness, no NaN anywhere, and
the train-side ``--extra-drop-cols news_`` prefix ablation (FEATURE_GROUPS["news_"]).
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sbdrl.config import Paths
from sbdrl.data.news import (
    NEWS_EVENTS_PARQUET,
    NEWS_HEADLINES_PARQUET,
    ingest_news_files,
    load_cached_news_events,
    load_cached_news_headlines,
    load_news_headlines_raw,
)
from sbdrl.features import FEATURE_GROUPS
from sbdrl.features.news import (
    EVENT_TYPES,
    NEWS_FEATURE_COLUMNS,
    NEWS_HORIZON_MIN,
    add_news_features,
    classify_event,
    headline_sentiment,
    is_market_relevant,
    prepare_headlines,
)


def _bars(start: str, periods: int, freq: str = "1min") -> pd.DataFrame:
    idx = pd.date_range(start, periods=periods, freq=freq, tz="UTC")
    return pd.DataFrame(
        {"Open": 100.0, "High": 101.0, "Low": 99.0, "Close": 100.5, "Volume": 1.0}, index=idx
    )


def _events(rows: list[tuple[str, str]], tz: str = "UTC") -> pd.DataFrame:
    idx = pd.DatetimeIndex([pd.Timestamp(t, tz=tz) for t, _ in rows])
    return pd.DataFrame({"news": [n for _, n in rows]}, index=idx)


# ---------------------------------------------------------------------------
# causality / embargo


def test_event_at_1000_does_not_flag_0959_bar():
    df = _bars("2023-06-01 09:00", 2 * 24 * 60)  # two days of 1m bars
    ev = _events([("2023-06-01 10:00", "CPI")])
    feats = add_news_features(df, ev, embargo_min=5)
    at = feats.loc[pd.Timestamp("2023-06-01 09:59", tz="UTC")]
    # occurrence features: nothing visible yet
    assert at["news_ev_cpi"] == 0
    assert at["news_high_impact_within_2h"] == 0
    assert at["news_n_events_last_4h"] == 0
    assert at["news_minutes_since_last_event"] == NEWS_HORIZON_MIN
    # schedule feature: next event is 1 minute away (public schedule, no outcome info)
    assert at["news_minutes_to_next_event"] == 1.0
    # 10:04 — embargo (5 min) not yet passed -> still invisible
    at = feats.loc[pd.Timestamp("2023-06-01 10:04", tz="UTC")]
    assert at["news_ev_cpi"] == 0
    assert at["news_high_impact_within_2h"] == 0
    # 10:05 — visible now; minutes_since counts from the EVENT time (5 min)
    at = feats.loc[pd.Timestamp("2023-06-01 10:05", tz="UTC")]
    assert at["news_ev_cpi"] == 1
    assert at["news_high_impact_within_2h"] == 1  # CPI is high-impact
    assert at["news_n_events_last_4h"] == 1
    assert at["news_minutes_since_last_event"] == 5.0
    # 12:00 still within 2h (dt=120 <= 120); 12:01 is not
    assert feats.loc[pd.Timestamp("2023-06-01 12:00", tz="UTC"), "news_high_impact_within_2h"] == 1
    assert feats.loc[pd.Timestamp("2023-06-01 12:01", tz="UTC"), "news_high_impact_within_2h"] == 0
    # one-hot lookback is 24h: 2023-06-02 10:00 (dt=1440) still 1, 10:04 (dt=1444) is 0
    assert feats.loc[pd.Timestamp("2023-06-02 10:00", tz="UTC"), "news_ev_cpi"] == 1
    assert feats.loc[pd.Timestamp("2023-06-02 10:04", tz="UTC"), "news_ev_cpi"] == 0


def test_minutes_to_next_event_and_since():
    df = _bars("2023-06-01 09:00", 7 * 60 + 1)  # 09:00 -> 16:00
    ev = _events([("2023-06-01 10:00", "NFP"), ("2023-06-01 15:00", "PPI")])
    feats = add_news_features(df, ev, embargo_min=0)
    assert (
        feats.loc[pd.Timestamp("2023-06-01 09:00", tz="UTC"), "news_minutes_to_next_event"] == 60.0
    )
    assert (
        feats.loc[pd.Timestamp("2023-06-01 10:00", tz="UTC"), "news_minutes_to_next_event"] == 0.0
    )
    assert (
        feats.loc[pd.Timestamp("2023-06-01 10:01", tz="UTC"), "news_minutes_to_next_event"] == 299.0
    )
    assert (
        feats.loc[pd.Timestamp("2023-06-01 14:59", tz="UTC"), "news_minutes_to_next_event"] == 1.0
    )
    # after the last event there is no next event -> horizon cap
    assert (
        feats.loc[pd.Timestamp("2023-06-01 15:01", tz="UTC"), "news_minutes_to_next_event"]
        == NEWS_HORIZON_MIN
    )
    # since last event: 1 minute after 15:00
    assert (
        feats.loc[pd.Timestamp("2023-06-01 15:01", tz="UTC"), "news_minutes_since_last_event"]
        == 1.0
    )
    # before any event -> cap
    assert (
        feats.loc[pd.Timestamp("2023-06-01 09:00", tz="UTC"), "news_minutes_since_last_event"]
        == NEWS_HORIZON_MIN
    )


# ---------------------------------------------------------------------------
# event-type one-hots + classifier


def test_classify_event():
    assert classify_event("NFP") == "nfp"
    assert classify_event("Nonfarm Payrolls") == "nfp"
    assert classify_event("Unemployment Claims") == "nfp"
    assert classify_event("CPI") == "cpi"
    assert classify_event("Core CPI y/y") == "cpi"
    assert classify_event("PPI") == "ppi"
    assert classify_event("FOMC Rate Decision") == "fomc"
    assert classify_event("GDP") == "gdp"
    assert classify_event("Core PCE") == "pce"
    assert classify_event("Retail Sales") == "retail_sales"
    assert classify_event("ISM Manufacturing PMI") == "ism"
    assert classify_event("Housing Starts") == "other"


def test_event_type_onehots():
    df = _bars("2023-06-01 09:00", 120)  # 09:00 -> 10:59
    ev = _events(
        [
            ("2023-06-01 08:00", "NFP"),
            ("2023-06-01 08:30", "FOMC"),
            ("2023-06-01 08:45", "Retail Sales"),
            ("2023-06-01 09:00", "ISM Manufacturing"),
            ("2023-06-01 09:30", "Housing Starts"),
        ]
    )
    feats = add_news_features(df, ev, embargo_min=0)
    at = feats.loc[pd.Timestamp("2023-06-01 10:00", tz="UTC")]
    assert at["news_ev_nfp"] == 1
    assert at["news_ev_fomc"] == 1
    assert at["news_ev_retail_sales"] == 1
    assert at["news_ev_ism"] == 1
    assert at["news_ev_other"] == 1  # Housing Starts
    assert at["news_ev_cpi"] == 0
    assert at["news_ev_ppi"] == 0
    assert at["news_n_events_last_4h"] == 5
    # one column per canonical type
    assert {f"news_ev_{t}" for t in EVENT_TYPES} <= set(feats.columns)


# ---------------------------------------------------------------------------
# killzone relevance + fomc day


def test_event_in_killzone_flag():
    # 2023-01-04 is EST (UTC-5): 15:00 UTC == 10:00 NY -> inside SB_AM (10-11)
    df = _bars("2023-01-04 13:00", 180)  # 13:00 -> 15:59 UTC
    ev_kz = _events([("2023-01-04 15:00", "CPI")])
    feats = add_news_features(df, ev_kz, embargo_min=0)
    at = feats.loc[pd.Timestamp("2023-01-04 14:00", tz="UTC")]  # 09:00 NY
    assert at["news_event_in_killzone"] == 1
    assert at["news_minutes_to_next_event"] == 60.0
    # an 08:30 NY (13:30 UTC) event — like every news.csv row — is NOT inside a killzone
    ev_off = _events([("2023-01-04 13:30", "CPI")])
    feats2 = add_news_features(df, ev_off, embargo_min=0)
    at2 = feats2.loc[pd.Timestamp("2023-01-04 13:00", tz="UTC")]
    assert at2["news_event_in_killzone"] == 0
    assert at2["news_minutes_to_next_event"] == 30.0


def test_fomc_day_flag():
    # 2023-09-20 was a FOMC statement day (14:00 ET); 2023-09-19 was not
    df = _bars("2023-09-19 13:00", 24 * 60 * 2)  # two NY days
    feats = add_news_features(df, None)  # no events — static calendar only
    assert feats.loc[pd.Timestamp("2023-09-19 18:00", tz="UTC"), "news_fomc_day"] == 0  # 14:00 NY
    assert feats.loc[pd.Timestamp("2023-09-20 18:00", tz="UTC"), "news_fomc_day"] == 1
    # an event literally named FOMC also sets the flag on its day (via the one-hot)
    df2 = _bars("2023-05-02 17:00", 240)
    ev = _events([("2023-05-02 18:00", "FOMC Rate Decision")])
    feats2 = add_news_features(df2, ev, embargo_min=5)
    assert feats2.loc[pd.Timestamp("2023-05-02 18:05", tz="UTC"), "news_fomc_day"] == 1
    assert feats2.loc[pd.Timestamp("2023-05-02 18:04", tz="UTC"), "news_fomc_day"] == 0


# ---------------------------------------------------------------------------
# headline flow (day-granular dates -> 24h effective-time embargo)


def _headlines_raw() -> pd.DataFrame:
    idx = pd.DatetimeIndex(
        [pd.Timestamp("2023-06-01 00:00", tz="UTC")] * 2
        + [pd.Timestamp("2023-06-02 00:00", tz="UTC")]
    )
    return pd.DataFrame(
        {
            "headline": [
                "S&P 500 surges to record high as Fed holds rates steady",  # relevant (SPY + keywords)
                "zzz plunge crash in obscure microcap",  # NOT relevant (no ticker/keyword)
                "Dow Jones drops on weak retail sales",  # relevant via keywords
            ],
            "stock": ["SPY", "XYZ", "MSFT"],
            "publisher": ["Reuters", "Zacks", "Zacks"],
        },
        index=idx,
    )


def test_prepare_headlines_effective_time_and_relevance():
    prep = prepare_headlines(_headlines_raw(), headline_embargo_h=24)
    # raw date 2023-06-01 00:00 -> effective 2023-06-02 00:00 UTC
    assert prep.index[0] == pd.Timestamp("2023-06-02 00:00", tz="UTC")
    assert prep.index[2] == pd.Timestamp("2023-06-03 00:00", tz="UTC")
    assert prep["relevant"].tolist() == [True, False, True]
    assert prep["sentiment"].iloc[0] > 0  # surges / record high / holds
    assert prep["sentiment"].iloc[2] < 0  # drops / weak


def test_headline_flow_causality_and_windows():
    df = _bars("2023-06-01 12:00", 2 * 24 * 60)  # -> 2023-06-03 11:59
    feats = add_news_features(df, None, headlines=_headlines_raw(), headline_embargo_h=24)
    ts = lambda s: pd.Timestamp(s, tz="UTC")  # noqa: E731
    # before the effective time (2023-06-02 00:00 UTC) nothing is counted — no leakage
    assert feats.loc[ts("2023-06-01 23:59"), "news_headline_count_last_1h"] == 0
    assert feats.loc[ts("2023-06-01 23:59"), "news_headline_sentiment_last_1h"] == 0.0
    # at the effective time the relevant headline (h1 only — h2 is filtered out) enters
    at = feats.loc[ts("2023-06-02 00:00")]
    assert at["news_headline_count_last_1h"] == 1
    assert at["news_headline_count_last_4h"] == 1
    assert at["news_headline_sentiment_last_1h"] == pytest.approx(
        headline_sentiment("S&P 500 surges to record high as Fed holds rates steady"), abs=1e-6
    )
    assert at["news_headline_sentiment_last_1h"] > 0
    # 1h window slides: at 01:00 the 00:00 headline has left the 1h window, still in 4h
    at = feats.loc[ts("2023-06-02 01:00")]
    assert at["news_headline_count_last_1h"] == 0
    assert at["news_headline_count_last_4h"] == 1
    # next day's headline (effective 2023-06-03 00:00) enters on 06-03
    at = feats.loc[ts("2023-06-03 00:30")]
    assert at["news_headline_count_last_1h"] == 1
    assert at["news_headline_sentiment_last_1h"] == pytest.approx(
        headline_sentiment("Dow Jones drops on weak retail sales"), abs=1e-6
    )
    assert at["news_headline_sentiment_last_1h"] < 0
    # 4h window: still contains it at 03:59, drops it at exactly 04:00 (window is (t-4h, t])
    assert feats.loc[ts("2023-06-03 03:59"), "news_headline_count_last_4h"] == 1
    assert feats.loc[ts("2023-06-03 04:00"), "news_headline_count_last_4h"] == 0


def test_lexicon_and_relevance_helpers():
    assert headline_sentiment("Beats estimates, upgraded to buy") > 0
    assert headline_sentiment("Misses, downgraded, plunges on weak outlook") < 0
    assert headline_sentiment("Company announces annual shareholder meeting") == 0.0
    assert is_market_relevant("SPY", "anything at all") is True
    assert is_market_relevant("aapl", "Dow Jones falls sharply") is True
    assert is_market_relevant("AAPL", "zzz qqq unreadable") is False


# ---------------------------------------------------------------------------
# shape / dtype / no-NaN contract + drop-cols ablation


def test_horizon_clip_for_far_events():
    # events only on 2023-06-10; bars a week earlier -> both proximity features capped
    df = _bars("2023-06-01 09:00", 120)
    ev = _events([("2023-06-10 10:00", "CPI")])
    feats = add_news_features(df, ev, embargo_min=0)
    assert (feats["news_minutes_to_next_event"] == NEWS_HORIZON_MIN).all()
    assert (feats["news_minutes_since_last_event"] == NEWS_HORIZON_MIN).all()
    # and bars long after the last event are capped too
    df2 = _bars("2023-06-20 09:00", 120)
    feats2 = add_news_features(df2, ev, embargo_min=0)
    assert (feats2["news_minutes_since_last_event"] == NEWS_HORIZON_MIN).all()
    assert (feats2["news_minutes_to_next_event"] == NEWS_HORIZON_MIN).all()


def test_no_nan_and_column_contract_with_and_without_inputs():
    df = _bars("2023-06-01 09:00", 24 * 60)
    ev = _events([("2023-06-01 10:00", "CPI"), ("2023-06-01 14:00", "FOMC")])
    for feats in (
        add_news_features(df, ev, headlines=_headlines_raw()),
        add_news_features(df, None, None),  # empty events + no headlines
        add_news_features(df, pd.DataFrame(columns=["news"]), None),  # empty frame (tests/offline)
    ):
        for c in NEWS_FEATURE_COLUMNS:
            assert c in feats.columns
            assert not feats[c].isna().any(), c
        assert feats["news_minutes_to_next_event"].dtype == np.float32
        assert feats["news_event_in_killzone"].dtype == np.int8
        assert feats["news_n_events_last_4h"].dtype == np.int32
        assert feats["news_headline_sentiment_last_1h"].dtype == np.float32
    # empty events -> capped minutes, zero flags
    feats = add_news_features(df, None, None)
    assert (feats["news_minutes_to_next_event"] == NEWS_HORIZON_MIN).all()
    assert (feats["news_minutes_since_last_event"] == NEWS_HORIZON_MIN).all()
    assert (feats["news_event_in_killzone"] == 0).all()
    assert (feats["news_n_events_last_4h"] == 0).all()
    assert (feats[[f"news_ev_{t}" for t in EVENT_TYPES]] == 0).all().all()


def test_drop_cols_prefix_ablates_news_group():
    from sbdrl.train import select_feature_cols

    df = _bars("2023-06-01 09:00", 120)
    feats = add_news_features(df, _events([("2023-06-01 10:00", "CPI")]))
    feats["foo"] = 1.0  # a non-news numeric column that must survive
    assert FEATURE_GROUPS["news_"] == tuple(NEWS_FEATURE_COLUMNS)
    kept = select_feature_cols(feats)
    assert all(c in kept for c in NEWS_FEATURE_COLUMNS)
    assert "foo" in kept
    dropped = select_feature_cols(feats, extra_drop_cols=("news_",))
    assert not any(c.startswith("news_") for c in dropped)
    assert "foo" in dropped
    assert "Open" not in dropped  # DROP_COLS still applies


# ---------------------------------------------------------------------------
# data layer: headline parsing + idempotent ingest (hermetic, no network)


def test_load_news_headlines_raw_from_parquet(tmp_path: Path):
    raw = pd.DataFrame(
        {
            "headline": ["S&P 500 surges", "Microcap zzz", "Dow drops", "dup"],
            "url": ["u1", "u2", "u3", "u4"],
            "publisher": ["Reuters", "Zacks", "GuruFocus", "Zacks"],
            "date": [
                "2020-06-01 00:00:00",
                "2020-05-18 00:00:00",
                "2020-05-19 00:00:00",
                "2020-05-18 00:00:00",  # same day-granular instant as row 2 -> KEPT (headlines share days)
            ],
            "stock": ["spy", "XYZ", "msft", "DUP"],
        }
    )
    p = tmp_path / "headlines.parquet"
    raw.to_parquet(p, index=False)
    hl = load_news_headlines_raw(p)
    assert hl.index.name == "utc"
    assert str(hl.index.tz) == "UTC"
    assert hl.index.is_monotonic_increasing
    assert len(hl) == 4  # day-granular timestamps: duplicate instants are legitimate, all kept
    assert set(hl["stock"]) == {"XYZ", "MSFT", "SPY", "DUP"}
    assert set(hl.columns) == {"headline", "stock", "publisher"}
    assert hl["stock"].str.isupper().all()
    assert hl.index[0] == pd.Timestamp("2020-05-18", tz="UTC")


def test_ingest_news_files_idempotent_cached(tmp_path: Path):
    paths = replace(
        Paths(),
        raw=tmp_path / "raw",
        processed=tmp_path / "processed",
        runs=tmp_path / "runs",
        models=tmp_path / "models",
    )
    paths.ensure()
    # pre-seed the processed outputs (as a previous ingest-news run would have)
    ev = _events([("2023-06-01 10:00", "CPI")])
    ev.to_parquet(paths.processed / NEWS_EVENTS_PARQUET)
    hl = _headlines_raw()
    hl.to_parquet(paths.processed / NEWS_HEADLINES_PARQUET)
    # bogus base URL: if the function tried to download, it would raise -> proves idempotency
    from sbdrl.config import DataConfig

    cfg = replace(DataConfig(), hf_base_url="https://invalid.example.invalid/")
    summary = ingest_news_files(cfg, paths, force=False)
    assert summary["news_events_rows"] == 1
    assert summary["news_headlines_rows"] == 3
    assert summary["news_events_cached"] is True
    assert summary["news_headlines_cached"] is True
    # cache helpers round-trip
    assert load_cached_news_events(paths) is not None
    assert load_cached_news_headlines(paths) is not None
    assert len(load_cached_news_events(paths)) == 1
    assert len(load_cached_news_headlines(paths)) == 3
    # missing cache -> None (features job falls back / emits zeros)
    paths2 = replace(paths, processed=tmp_path / "empty_processed")
    paths2.ensure()
    assert load_cached_news_events(paths2) is None
    assert load_cached_news_headlines(paths2) is None


def test_naive_event_index_is_treated_as_utc():
    df = _bars("2023-06-01 09:00", 120)
    ev = _events([("2023-06-01 10:00", "CPI")], tz="UTC")
    ev_naive = ev.copy()
    ev_naive.index = ev_naive.index.tz_localize(None)  # naive index -> interpreted as UTC
    a = add_news_features(df, ev, embargo_min=0)
    b = add_news_features(df, ev_naive, embargo_min=0)
    pd.testing.assert_frame_equal(a[list(NEWS_FEATURE_COLUMNS)], b[list(NEWS_FEATURE_COLUMNS)])
