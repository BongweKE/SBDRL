"""Data layer tests: MT4 parsing, tz/DST safety, killzones, sessions, news flags."""

from __future__ import annotations

import numpy as np
import pandas as pd

from sbdrl.data.loaders import load_mt4_csv, validate_1m
from sbdrl.data.news import add_news_flags
from sbdrl.data.sessions import add_killzone_flags, add_session_flags, to_new_york


def _write_mt4_csv(path, rows):
    # rows: list of (date, time, o, h, l, c, v)
    with open(path, "w") as fh:
        for r in rows:
            fh.write(",".join(str(x) for x in r) + "\n")


def test_load_mt4_csv_headerless_utc(tmp_path):
    p = tmp_path / "DAT_MT_SPXUSD_M1_2023.csv"
    _write_mt4_csv(
        p,
        [
            ("2023.01.02", "18:00", 3872.998, 3877.176, 3863.860, 3865.983, 0),
            ("2023.01.02", "18:01", 3866.128, 3867.372, 3865.378, 3865.980, 0),
        ],
    )
    df = load_mt4_csv(p, source_tz="America/New_York")
    assert str(df.index.tz) == "UTC"
    assert len(df) == 2
    assert list(df.columns) == ["Open", "High", "Low", "Close", "Volume"]
    # 18:00 NY in January (EST, UTC-5) -> 23:00 UTC
    assert df.index[0] == pd.Timestamp("2023-01-02 23:00", tz="UTC")


def test_load_mt4_csv_with_header_row(tmp_path):
    p = tmp_path / "x.csv"
    with open(p, "w") as fh:
        fh.write("Date,Time,Open,High,Low,Close,Volume\n")
        fh.write("2023.06.01,10:00,4500.0,4501.0,4499.0,4500.5,100\n")
    df = load_mt4_csv(p, source_tz="America/New_York")
    assert len(df) == 1
    assert df.iloc[0]["Close"] == 4500.5


def test_dst_spring_forward_no_crash(tmp_path):
    # 2023-03-12 02:00 EST -> 03:00 EDT (nonexistent 02:00-02:59 NY). Use UTC input tz to avoid ambiguity.
    p = tmp_path / "dst.csv"
    _write_mt4_csv(
        p,
        [
            ("2023.03.12", "01:59", 100, 101, 99, 100.5, 1),
            ("2023.03.12", "03:00", 100.5, 102, 100, 101.5, 1),  # 02:00-02:59 does not exist
        ],
    )
    df = load_mt4_csv(p, source_tz="America/New_York")
    assert len(df) == 2  # no crash; nonexistent handled
    assert str(df.index.tz) == "UTC"


def test_validate_1m_reports_gaps():
    idx = pd.to_datetime(["2023-01-02 23:00", "2023-01-02 23:02"], utc=True)
    df = pd.DataFrame(
        {"Open": [1, 1], "High": [1, 1], "Low": [1, 1], "Close": [1, 1], "Volume": [0, 0]},
        index=idx,
    )
    v = validate_1m(df)
    assert v["missing_1m_bars"] == 1
    assert v["monotonic"] is True


def _day_df():
    # one full NY day in UTC: 2023-06-01 (EDT, UTC-4). NY 00:00 = 04:00 UTC.
    start = pd.Timestamp("2023-06-01 04:00", tz="UTC")
    idx = pd.date_range(start, periods=24 * 60, freq="1min", tz="UTC")
    return pd.DataFrame(
        {"Open": 1.0, "High": 1.0, "Low": 1.0, "Close": 1.0, "Volume": 1.0}, index=idx
    )


def test_killzone_flags_match_ny_hour():
    df = _day_df()
    df = add_killzone_flags(df)
    ny_hour = to_new_york(df.index).hour
    for name, (s, e) in {"SB_London": (3, 4), "SB_AM": (10, 11), "SB_PM": (14, 15)}.items():
        expected = pd.Series(
            np.asarray((ny_hour >= s) & (ny_hour < e)).astype("int8"), index=df.index, name=name
        )
        pd.testing.assert_series_equal(df[name], expected)
    assert df["In_SB_Window"].sum() == 180  # 3 killzones * 60 min


def test_session_flags_wrap_asian():
    df = _day_df()
    df = add_session_flags(df)
    ny_hour = to_new_york(df.index).hour
    asian = pd.Series(
        np.asarray((ny_hour >= 20) | (ny_hour < 3)).astype("int8"),
        index=df.index,
        name="Session_Asian",
    )
    pd.testing.assert_series_equal(df["Session_Asian"], asian)


def test_news_flags_window():
    df = _day_df()
    ev = pd.DataFrame(
        {"news": ["CPI"]}, index=pd.DatetimeIndex([pd.Timestamp("2023-06-01 12:30", tz="UTC")])
    )
    out = add_news_flags(df, ev, before_min=15, after_min=30)
    # window 12:15-13:00 UTC
    assert out.loc["2023-06-01 12:15":"2023-06-01 13:00", "News_Impact"].sum() == 46
    assert out["News_High_Impact"].sum() == 46
    assert out["News_Impact"].sum() == 46
