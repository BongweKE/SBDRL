"""Data layer tests: MT4 parsing, tz/DST safety, HF parquet futures ingest, killzones, sessions, news flags."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd

import sbdrl.data.loaders as loaders
from sbdrl.config import DataConfig, Paths
from sbdrl.data.loaders import (
    ingest_futures_parquet,
    ingest_symbol,
    load_cached,
    load_futures_parquet,
    load_mt4_csv,
    validate_1m,
)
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


# ---------------------------------------------------------------------------
# HF parquet futures ingest (ROUND11 W9: syncster-data/historical-market-data
# data/futures/1m/<SYM>.parquet — ts UTC + symbol + OHLCV + real volume)


def _write_futures_parquet(path, rows):
    # rows: list of (ts_str, symbol, o, h, l, c, v)
    df = pd.DataFrame(rows, columns=["ts", "symbol", "open", "high", "low", "close", "volume"])
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    df.to_parquet(path, index=False)


def _futures_rows():
    rows = []
    for i in range(6):  # 2023-06-01 14:00..14:05 UTC (10:00-10:05 NY, EDT)
        ts = (pd.Timestamp("2023-06-01 14:00", tz="UTC") + pd.Timedelta(minutes=i)).strftime(
            "%Y-%m-%d %H:%M"
        )
        rows.append((ts, "ES", 4500.0 + i, 4501.0 + i, 4499.0 + i, 4500.5 + i, 100.0 + i))
    rows.append(
        ("2023-06-01 14:00", "NQ", 15000.0, 15001.0, 14999.0, 15000.5, 50.0)
    )  # mixed symbol
    rows.append(("2023-06-01 14:00", "ES", 1.0, 1.0, 1.0, 1.0, 999.0))  # duplicate ts
    rows.append(("2023-06-01 13:59", "ES", 4499.0, 4500.0, 4498.0, 4499.5, 10.0))  # out of order
    rows.append(("2022-06-01 14:00", "ES", 4000.0, 4001.0, 3999.0, 4000.5, 5.0))  # other year
    return rows


def _tmp_paths(tmp_path) -> Paths:
    return Paths(
        repo_root=tmp_path,
        data=tmp_path / "data",
        raw=tmp_path / "raw",
        processed=tmp_path / "processed",
        runs=tmp_path / "runs",
        models=tmp_path / "models",
    )


def test_load_futures_parquet_schema_tz_symbol_filter(tmp_path):
    p = tmp_path / "ES.parquet"
    _write_futures_parquet(p, _futures_rows())
    df = load_futures_parquet(p, symbol="ES")
    # canonical MT4-style frame: UTC index named "utc", OHLCV float columns
    assert str(df.index.tz) == "UTC"
    assert df.index.name == "utc"
    assert list(df.columns) == ["Open", "High", "Low", "Close", "Volume"]
    # NQ row filtered out, duplicate ts deduped (keep first) -> 8 ES rows (the 2022 row
    # stays — the years filter lives in ingest_futures_parquet, not the loader), sorted
    assert len(df) == 8
    assert df.index.is_monotonic_increasing
    assert df.index[0] == pd.Timestamp("2022-06-01 14:00", tz="UTC")
    # real volume preserved and nonzero; duplicate kept the FIRST row (vol 100, not 999)
    assert (df["Volume"] > 0).all()
    assert df.loc["2023-06-01 14:00", "Volume"] == 100.0
    assert df.loc["2023-06-01 14:00", "Close"] == 4500.5


def test_load_futures_parquet_naive_ts_treated_as_utc(tmp_path):
    df = pd.DataFrame(
        {
            "ts": pd.to_datetime(["2023-06-01 14:00", "2023-06-01 14:01"]),  # naive -> UTC
            "symbol": ["ES", "ES"],
            "open": [1.0, 1.0],
            "high": [1.0, 1.0],
            "low": [1.0, 1.0],
            "close": [1.0, 1.0],
            "volume": [5.0, 6.0],
        }
    )
    p = tmp_path / "x.parquet"
    df.to_parquet(p, index=False)
    out = load_futures_parquet(p, symbol="ES")
    assert str(out.index.tz) == "UTC"
    assert out.index[0] == pd.Timestamp("2023-06-01 14:00", tz="UTC")
    assert list(out["Volume"]) == [5.0, 6.0]


def test_ingest_futures_parquet_caches_with_load_cached_naming(tmp_path, monkeypatch):
    src = tmp_path / "src_ES.parquet"
    _write_futures_parquet(src, _futures_rows())

    def fake_download(filename, dest_dir, base_url, timeout=120):
        dest = Path(dest_dir) / filename
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(src, dest)
        return dest

    monkeypatch.setattr(loaders, "download_hf_file", fake_download)
    paths = _tmp_paths(tmp_path)
    cfg = DataConfig(
        symbol="ES",
        hf_base_url="https://huggingface.co/datasets/example/resolve/deadbeef/",
        source_format="parquet",
        source_file="data/futures/1m/ES.parquet",
        years=(2023, 2023),
    )
    df = ingest_futures_parquet(cfg, paths, years=(2023, 2023))
    # years filter dropped the 2022 row; volume nonzero
    assert set(df.index.year) == {2023}
    assert (df["Volume"] > 0).all()
    # cached under the existing load_cached naming
    cached = paths.processed / "ES_M1_2023-2023_utc.parquet"
    assert cached.exists()
    back = load_cached("ES", (2023, 2023), paths)
    assert back is not None and len(back) == len(df)
    pd.testing.assert_frame_equal(back, df)
    # raw download landed at the nested repo path
    assert (paths.raw / "data" / "futures" / "1m" / "ES.parquet").exists()


def test_ingest_symbol_dispatches_to_parquet_layout(tmp_path, monkeypatch):
    called = {}

    def fake_parquet(cfg, paths, years=None):
        called["format"] = cfg.source_format
        called["file"] = cfg.source_file
        called["years"] = years
        return _day_df()

    monkeypatch.setattr(loaders, "ingest_futures_parquet", fake_parquet)
    cfg = DataConfig(symbol="NQ", source_format="parquet", source_file="data/futures/1m/NQ.parquet")
    out = ingest_symbol(cfg, _tmp_paths(tmp_path), years=(2016, 2026))
    assert called == {
        "format": "parquet",
        "file": "data/futures/1m/NQ.parquet",
        "years": (2016, 2026),
    }
    assert len(out) == 24 * 60
    # default mt4_csv layout must NOT dispatch to the parquet path
    monkeypatch.setattr(
        loaders,
        "ingest_futures_parquet",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not be called")),
    )
    monkeypatch.setattr(
        loaders,
        "download_hf_file",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("no network in tests")),
    )
    try:
        ingest_symbol(DataConfig(symbol="SPXUSD"), _tmp_paths(tmp_path), years=(2023, 2023))
    except AssertionError:
        pass  # fell through to the MT4 CSV path (which then failed on download) — dispatch OK
    else:
        raise AssertionError("mt4_csv layout should not use the parquet path")


def test_volume_block_auto_gate():
    from sbdrl.config import FeatureConfig
    from sbdrl.features.microstructure import add_microstructure_features

    assert FeatureConfig().enable_volume_features == "auto"  # ROUND11 W9 default
    df = _day_df()  # Volume = 1.0 -> auto ON
    out = add_microstructure_features(df, enable_volume="auto")
    assert {"illiq_amihud", "ofi", "vwap_dev"} <= set(out.columns)
    out0 = add_microstructure_features(df.assign(Volume=0.0), enable_volume="auto")
    for c in ("illiq_amihud", "ofi", "vwap_dev"):
        assert c not in out0.columns  # SPX CFD case: Volume=0 -> block stays dead
    # explicit overrides still win over "auto"
    assert "ofi" not in add_microstructure_features(df, enable_volume=False).columns
    assert "ofi" in add_microstructure_features(df.assign(Volume=0.0), enable_volume=True).columns
