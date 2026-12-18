#!/usr/bin/env python3
"""Probe what Yahoo Finance actually returns per interval/symbol via yfinance.

Prints one JSON record per request (rows, from, to, tz, columns, errors) so
the exact behavior can be documented in dashboard/data/recent/README.md.
Run:  /path/to/.venv/bin/python dashboard/scripts/probe_yahoo_limits.py
"""
import json
import time

import pandas as pd
import yfinance as yf


def probe(sym, interval, **kw):
    t0 = time.time()
    try:
        df = yf.download(sym, interval=interval, progress=False,
                         auto_adjust=False, **kw)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        n = len(df)
        out = {"symbol": sym, "interval": interval,
               "kwargs": {k: str(v) for k, v in kw.items()},
               "rows": n, "elapsed_s": round(time.time() - t0, 1)}
        if n:
            out["from"] = str(df.index[0])
            out["to"] = str(df.index[-1])
            out["tz"] = str(df.index.tz)
            out["cols"] = [str(c) for c in df.columns]
            out["nan_close"] = int(df["Close"].isna().sum()) if "Close" in df else None
        return out
    except Exception as e:  # noqa: BLE001
        return {"symbol": sym, "interval": interval,
                "kwargs": {k: str(v) for k, v in kw.items()},
                "error": f"{type(e).__name__}: {e}"}


def main():
    results = []
    for sym in ["ES=F", "^GSPC"]:
        for period in ["5d", "7d", "8d", "1mo"]:
            results.append(probe(sym, "1m", period=period))
            time.sleep(1.0)
    for sym in ["ES=F", "GC=F"]:
        for interval in ["5m", "15m"]:
            results.append(probe(sym, interval, period="60d"))
            time.sleep(1.0)
            results.append(probe(sym, interval, period="1mo"))
            time.sleep(1.0)
    for sym in ["GC=F", "ES=F"]:
        for period in ["730d", "1mo", "60d"]:
            results.append(probe(sym, "1h", period=period))
            time.sleep(1.0)
    for sym in ["ES=F", "^GSPC"]:
        results.append(probe(sym, "1d", period="max"))
        time.sleep(1.0)
        results.append(probe(sym, "1d", start="2000-01-01"))
        time.sleep(1.0)
    print(json.dumps(results, indent=1, default=str))


if __name__ == "__main__":
    main()
