"""Hugging Face ingestion + tz-safe parsing of MetaTrader 1-minute exports.

Canonical internal representation: a ``DataFrame`` indexed by a UTC
``DatetimeIndex`` (name ``"utc"``) with float columns ``Open, High, Low, Close,
Volume``. The CSV ``Time`` column is localised to ``source_tz`` (config) using
the IANA tz database (DST-safe) and converted to UTC. See ADR-0003.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import requests

from sbdrl.config import DataConfig, Paths

OHLCV_COLUMNS = ["Open", "High", "Low", "Close", "Volume"]


def hf_file_url(filename: str, base_url: str) -> str:
    """Direct resolve URL for a file in the HF dataset repo."""
    return base_url.rstrip("/") + "/" + filename


def download_hf_file(
    filename: str,
    dest_dir: Path,
    base_url: str,
    timeout: int = 120,
) -> Path:
    """Download a file from the HF dataset into ``dest_dir`` (cached)."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / filename
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    url = hf_file_url(filename, base_url)
    resp = requests.get(url, stream=True, timeout=timeout)
    resp.raise_for_status()
    tmp = dest.with_suffix(dest.suffix + ".part")
    with open(tmp, "wb") as fh:
        for chunk in resp.iter_content(chunk_size=1 << 20):
            if chunk:
                fh.write(chunk)
    tmp.replace(dest)
    return dest


def _parse_mt4_datetime(date: pd.Series, time: pd.Series) -> pd.Series:
    return pd.to_datetime(
        date.astype(str).str.strip() + " " + time.astype(str).str.strip(),
        format="%Y.%m.%d %H:%M",
        errors="coerce",
    )


def load_mt4_csv(path: Path, source_tz: str = "America/New_York") -> pd.DataFrame:
    """Load one headerless MT4 ``DAT_MT_*_M1_*.csv`` into a UTC-indexed OHLCV frame.

    Handles an optional header row and the 6- or 7-column layout. DST-ambiguous
    bars are dropped; nonexistent bars (spring-forward) are shifted forward.
    """
    raw = pd.read_csv(path, header=None)
    # Drop a header row if present (first cell non-numeric like "Date"/"<DATE>").
    first = str(raw.iloc[0, 0]).strip()
    if not any(ch.isdigit() for ch in first):
        raw = raw.iloc[1:].reset_index(drop=True)
    # Keep Date, Time, O, H, L, C [, Vol]
    raw = raw.iloc[:, :7]
    n = raw.shape[1]
    cols = ["Date", "Time", "Open", "High", "Low", "Close"] + (["Volume"] if n >= 7 else [])
    raw.columns = cols

    dt = _parse_mt4_datetime(raw["Date"], raw["Time"])
    df = pd.DataFrame({"dt": dt})
    for c in OHLCV_COLUMNS:
        if c in raw.columns:
            df[c] = pd.to_numeric(raw[c], errors="coerce")
        else:
            df[c] = 0.0 if c == "Volume" else float("nan")
    df = df.dropna(subset=["dt", "Open", "High", "Low", "Close"]).copy()

    # localise source tz -> UTC (DST-safe via tz database)
    df["dt"] = df["dt"].dt.tz_localize(source_tz, ambiguous="NaT", nonexistent="shift_forward")
    df = df.dropna(subset=["dt"]).set_index("dt").sort_index()
    df.index = df.index.tz_convert("UTC")
    df.index.name = "utc"
    # DST fall-back can duplicate wall-clock instants after tz conversion — keep the first
    df = df[~df.index.duplicated(keep="first")]
    return df[OHLCV_COLUMNS].astype(float)


def validate_1m(df: pd.DataFrame) -> dict:
    """Sanity checks on a 1-minute series: frequency, gaps, duplicates, ordering."""
    full = pd.date_range(df.index.min(), df.index.max(), freq="1min", tz="UTC")
    missing = full.difference(df.index)
    return {
        "rows": int(len(df)),
        "start": str(df.index.min()),
        "end": str(df.index.max()),
        "duplicate_index": int(df.index.duplicated().sum()),
        "monotonic": bool(df.index.is_monotonic_increasing),
        "missing_1m_bars": int(len(missing)),
        "expected_1m_bars": int(len(full)),
        "nan_cells": int(df.isna().sum().sum()),
    }


def ingest_symbol(
    cfg: DataConfig | None = None,
    paths: Paths | None = None,
    years: tuple[int, ...] | None = None,
) -> pd.DataFrame:
    """Download + parse + combine all yearly files for the symbol.

    Caches the combined frame as parquet under ``data/processed``. Returns a
    single UTC-indexed OHLCV DataFrame.
    """
    cfg = cfg or DataConfig()
    paths = paths or Paths()
    paths.ensure()
    years = years or cfg.years

    frames: list[pd.DataFrame] = []
    for year in years:
        fname = f"DAT_MT_{cfg.symbol}_M1_{year}.csv"
        try:
            local = download_hf_file(fname, paths.raw, cfg.hf_base_url)
        except requests.HTTPError as exc:
            if exc.response is not None and exc.response.status_code == 404:
                print(f"[data] {fname}: not in dataset (404), skipping")
                continue
            raise
        part = load_mt4_csv(local, source_tz=cfg.source_tz)
        part["year"] = year
        frames.append(part)
        print(f"[data] {fname}: {len(part):,} bars")

    if not frames:
        raise RuntimeError("no data files downloaded — check HF repo/files/years")

    df = pd.concat(frames).sort_index()
    df = df[~df.index.duplicated(keep="first")]
    df = df.drop(columns=["year"], errors="ignore")

    out = paths.processed / f"{cfg.symbol}_M1_{years[0]}-{years[-1]}_utc.parquet"
    df.to_parquet(out)
    print(f"[data] cached -> {out}")
    print("[data] validation:", validate_1m(df))
    return df


def load_cached(
    symbol: str = "SPXUSD", years: tuple[int, ...] | None = None, paths: Paths | None = None
) -> pd.DataFrame | None:
    """Load the cached parquet if present, else None."""
    paths = paths or Paths()
    years = years or tuple(DataConfig().years)
    out = paths.processed / f"{symbol}_M1_{years[0]}-{years[-1]}_utc.parquet"
    if out.exists():
        return pd.read_parquet(out)
    return None


def load_news_csv(path: Path) -> pd.DataFrame:
    """Parse news.csv (Date,Time,News) into UTC event timestamps (source tz)."""
    raw = pd.read_csv(path)
    raw.columns = [str(c).strip().lower() for c in raw.columns]
    dt = _parse_mt4_datetime(raw["date"], raw["time"])
    ev = pd.DataFrame({"dt": dt, "news": raw["news"].astype(str).str.strip()})
    ev = ev.dropna(subset=["dt"])
    ev["dt"] = ev["dt"].dt.tz_localize(
        DataConfig().source_tz, ambiguous="NaT", nonexistent="shift_forward"
    )
    ev = ev.dropna(subset=["dt"]).set_index("dt").sort_index()
    ev.index = ev.index.tz_convert("UTC")
    ev.index.name = "utc"
    return ev
