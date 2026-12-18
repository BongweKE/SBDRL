#!/usr/bin/env python3
"""Fetch recent market data from Yahoo Finance (via yfinance) and save it as
parquet under dashboard/data/recent/, plus a summary JSON at
dashboard/public/data/recent.json.

What is fetched (probed against Yahoo on 2026-12-18, see
dashboard/data/recent/README.md for exact limits):

  - 1m,  period=7d  : ES=F, NQ=F, GC=F, SI=F, ^GSPC, ^IXIC, ^DJI
                      (Yahoo allows ~8 days of 1m per request, ~30d per symbol;
                       indices return RTH-only 1m bars 09:30-15:59 America/New_York)
  - 5m,  period=60d : ES=F, NQ=F, GC=F
  - 1d,  start=2000-01-01 : ES=F  (period=max returns nothing for ES=F;
                      full parquet saved because it is < 5 MB)

Each parquet has a tz-aware DatetimeIndex (intraday: America/New_York as
returned by Yahoo; daily: localized to UTC) and columns
Open/High/Low/Close/Adj Close/Volume (NaN-only columns dropped).

Files are named <SANITIZED>_<interval>.parquet where SANITIZED strips '^'
and '=F' (ES=F -> ES, ^GSPC -> GSPC). The raw Yahoo symbol is recorded in
recent.json and in the parquet's attrs.

No API keys, no paid APIs. Rate-limit politeness: small sleep between
requests, retry with backoff on failure.
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yfinance as yf

REPO = Path(__file__).resolve().parents[2]
OUT_DIR = REPO / "dashboard" / "data" / "recent"
SUMMARY_PATH = REPO / "dashboard" / "public" / "data" / "recent.json"

SYMS_1M = ["ES=F", "NQ=F", "GC=F", "SI=F", "^GSPC", "^IXIC", "^DJI"]
SYMS_5M = ["ES=F", "NQ=F", "GC=F"]
ES_1D_START = "2000-01-01"  # ES=F period=max returns nothing; start= works
MAX_FULL_PARQUET_BYTES = 5 * 1024 * 1024
SLEEP_S = 2.0
RETRIES = 3


def sanitize(sym: str) -> str:
    return sym.replace("^", "").replace("=F", "")


def fetch(sym: str, interval: str, *, period: str | None = None,
          start: str | None = None) -> pd.DataFrame:
    last_err: Exception | None = None
    for attempt in range(1, RETRIES + 1):
        try:
            kw: dict = dict(interval=interval, progress=False,
                            auto_adjust=False, actions=False)
            if period:
                kw["period"] = period
            if start:
                kw["start"] = start
            df = yf.download(sym, **kw)
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            df = df.dropna(axis=1, how="all")
            if df.empty:
                raise ValueError("empty dataframe (Yahoo returned no rows)")
            return df
        except Exception as e:  # noqa: BLE001
            last_err = e
            wait = SLEEP_S * attempt
            print(f"  retry {attempt}/{RETRIES} for {sym} {interval} "
                  f"after {type(e).__name__}: {str(e)[:120]} (sleep {wait}s)",
                  file=sys.stderr, flush=True)
            time.sleep(wait)
    raise RuntimeError(f"failed to fetch {sym} {interval}: {last_err}")


def ensure_tz_aware(df: pd.DataFrame) -> pd.DataFrame:
    if df.index.tz is None:
        # daily bars come back tz-naive (UTC dates) -> make tz-aware
        df = df.copy()
        df.index = df.index.tz_localize("UTC")
    df.index.name = "Datetime"
    return df


def save_parquet(df: pd.DataFrame, path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, engine="pyarrow")
    return path.stat().st_size


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    fetched_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    summary: dict = {"fetched_at": fetched_at,
                     "source": "Yahoo Finance via yfinance (no API key)",
                     "symbols": {}}

    jobs: list[tuple[str, str, dict]] = (
        [(s, "1m", {"period": "7d"}) for s in SYMS_1M]
        + [(s, "5m", {"period": "60d"}) for s in SYMS_5M]
        + [("ES=F", "1d", {"start": ES_1D_START})]
    )

    for sym, interval, kw in jobs:
        label = f"{sym} {interval} {kw}"
        print(f"fetching {label} ...", flush=True)
        df = fetch(sym, interval, **kw)
        df = ensure_tz_aware(df)
        df.attrs["symbol"] = sym
        df.attrs["interval"] = interval
        df.attrs["source"] = "yahoo_finance/yfinance"
        df.attrs["fetched_at"] = fetched_at

        base = f"{sanitize(sym)}_{interval}"
        path = OUT_DIR / f"{base}.parquet"
        nbytes = save_parquet(df, path)
        extra: dict = {}

        if interval == "1d" and nbytes >= MAX_FULL_PARQUET_BYTES:
            # policy: for the long daily history only keep head/tail + stats
            head_tail = pd.concat([df.head(250), df.tail(250)])
            ht_path = OUT_DIR / f"{base}_headtail.parquet"
            save_parquet(head_tail, ht_path)
            path.unlink()  # do not keep the full file
            stats = {
                "rows": int(len(df)),
                "from": str(df.index[0]),
                "to": str(df.index[-1]),
                "close_first": float(df["Close"].iloc[0]),
                "close_last": float(df["Close"].iloc[-1]),
                "close_min": float(df["Close"].min()),
                "close_max": float(df["Close"].max()),
                "volume_mean": float(df["Volume"].mean()),
                "file": ht_path.name,
                "note": "full history > 5MB; saved first/last 250 rows + stats only",
            }
            (OUT_DIR / f"{base}_stats.json").write_text(json.dumps(stats, indent=2))
            extra = {"file": ht_path.name, "stats_file": f"{base}_stats.json",
                     "full_rows": int(len(df)), "mode": "headtail+stats"}
            path = ht_path
            nbytes = ht_path.stat().st_size
        else:
            extra = {"file": path.name, "bytes": nbytes, "mode": "full"}

        entry = summary["symbols"].setdefault(sym, {})
        entry[interval] = {
            "rows": int(len(df)),
            "from": str(df.index[0]),
            "to": str(df.index[-1]),
            "tz": str(df.index.tz),
            **extra,
        }
        print(f"  -> {path.name}: {len(df)} rows "
              f"{df.index[0]} .. {df.index[-1]} ({nbytes/1024:.0f} KB)",
              flush=True)
        time.sleep(SLEEP_S)

    SUMMARY_PATH.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nwrote {SUMMARY_PATH}", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
