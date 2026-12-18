# dashboard/data/recent — recent market data package

Recent OHLCV data fetched from **Yahoo Finance via `yfinance`** (free, no API
key, no paid API, no secrets). Saved as parquet with a **tz-aware
DatetimeIndex** (intraday: `America/New_York` exactly as Yahoo returns it;
daily bars come back tz-naive and are localized to `UTC`).

- Fetched at: **2026-12-18T10:23:30+00:00** (see `dashboard/public/data/recent.json`)
- Regenerate data: `.venv/bin/python dashboard/scripts/fetch_recent.py`
- Regenerate charts: `.venv/bin/python dashboard/scripts/make_eda_charts.py`
- Re-probe Yahoo limits: `.venv/bin/python dashboard/scripts/probe_yahoo_limits.py`
- Dependencies: `yfinance`, `pandas`, `pyarrow` (data); `matplotlib`, `mplfinance` (charts)

## Files

| File | Symbol | Interval | Request | Rows | From | To |
|---|---|---|---|---|---|---|
| `ES_1m.parquet` | ES=F | 1m | period=7d | 7,143 | 2026-12-11 00:09 -05:00 | 2026-12-18 05:11 -05:00 |
| `NQ_1m.parquet` | NQ=F | 1m | period=7d | 7,143 | 2026-12-11 00:09 -05:00 | 2026-12-18 05:11 -05:00 |
| `GC_1m.parquet` | GC=F | 1m | period=7d | 7,184 | 2026-12-11 00:00 -05:00 | 2026-12-18 05:11 -05:00 |
| `SI_1m.parquet` | SI=F | 1m | period=7d | 7,037 | 2026-12-11 00:00 -05:00 | 2026-12-18 05:11 -05:00 |
| `GSPC_1m.parquet` | ^GSPC | 1m | period=7d | 2,730 | 2026-12-09 09:30 -05:00 | 2026-12-17 15:59 -05:00 |
| `IXIC_1m.parquet` | ^IXIC | 1m | period=7d | 2,729 | 2026-12-09 09:30 -05:00 | 2026-12-17 15:59 -05:00 |
| `DJI_1m.parquet` | ^DJI | 1m | period=7d | 2,729 | 2026-12-09 09:30 -05:00 | 2026-12-17 15:59 -05:00 |
| `ES_5m.parquet` | ES=F | 5m | period=60d | 13,347 | 2026-10-09 00:05 -04:00 | 2026-12-18 05:10 -05:00 |
| `NQ_5m.parquet` | NQ=F | 5m | period=60d | 13,345 | 2026-10-09 00:05 -04:00 | 2026-12-18 05:10 -05:00 |
| `GC_5m.parquet` | GC=F | 5m | period=60d | 13,382 | 2026-10-09 00:00 -04:00 | 2026-12-18 05:10 -05:00 |
| `ES_1d.parquet` | ES=F | 1d | start=2000-01-01 | 6,629 | 2000-09-18 UTC | 2026-12-18 UTC |

File naming: `<SANITIZED>_<interval>.parquet` where SANITIZED strips `^` and
`=F` (ES=F → `ES`, ^GSPC → `GSPC`, …). The raw Yahoo symbol is recorded in
`dashboard/public/data/recent.json`. Columns: `Open, High, Low, Close,
Adj Close, Volume` (`auto_adjust=False`; NaN-only columns dropped).

`ES_1d.parquet` is the **full** daily history (258 KB < 5 MB, so saved in
full). If it ever grows past 5 MB, `fetch_recent.py` instead writes
`ES_1d_headtail.parquet` (first/last 250 rows) + `ES_1d_stats.json`
(rows, from/to, close first/last/min/max, mean volume).

`dashboard/public/data/recent.json` schema:
`{fetched_at, source, symbols: {sym: {interval: {rows, from, to, tz, file,
bytes, mode}}}}`.

## What Yahoo actually returns (probed 2026-12-18 with yfinance 1.9.0)

Observed via `dashboard/scripts/probe_yahoo_limits.py` (chart API v8):

- **1m → ~8 days per request, ~30 days per symbol (rolling).**
  `period=7d` works (ES=F: 7,121 rows from 2026-12-11); `period=8d` also
  returned (8,491 rows from 2026-12-10); `period=1mo` returns **0 rows** with
  the error *"1m data not available … Only 8 days worth of 1m granularity data
  are allowed to be fetched per request."* So: max ~8 days per 1m request, and
  only the last ~30 days of 1m exist per symbol.
- **Indices give RTH-only 1m.** ^GSPC 1m period=7d → 2,730 rows = 7 × 390,
  all between 09:30 and 15:59 `America/New_York` (no overnight bars).
  Futures (ES=F, NQ=F, GC=F, SI=F) include overnight sessions: ~7,100 rows/7d.
- **5m / 15m → 60d per request.** `period=60d` works (ES=F 5m: 13,342 rows
  back to 2026-10-09, ≈70 calendar days); `period=1mo` is silently capped to
  ~30 calendar days (5,608 rows from 2026-11-18).
- **1h → up to 730d.** `period=730d` works for GC=F and ES=F (13,781 rows from
  2024-07-29, i.e. 2 years of hourly bars).
- **1d → max.** `period=max` works for indices (^GSPC: 24,851 rows from
  1928-01-12) but returns **0 rows for ES=F** (*"possibly delisted; no price
  data found (1d 1928-01-12 -> 2026-12-18)"*). Workaround: `start=2000-01-01`
  → 6,629 daily rows from **2000-09-18** (earliest Yahoo has for ES=F).
- Daily bars are tz-naive (UTC dates); intraday bars are tz-aware
  `America/New_York`.

## Rate limits & access notes

- Yahoo Finance has **no official public API**. `yfinance` scrapes the
  internal chart API (cookie + crumb auth, handled by the library) — it is the
  practical free option. **Google Finance has no public API either**, so
  yfinance/Yahoo is what we use. No keys, no paid tier.
- Unofficial limits: 1m data only exists for the last ~30 days per symbol and
  ~8 days per request (above); beyond that you get empty frames or 429
  ("Too Many Requests") when polling aggressively. Be polite: cache results,
  sleep ≥1–2 s between requests, few symbols per run, retry with backoff
  (`fetch_recent.py` does exactly this).
- **ES=F / NQ=F are CME Globex continuous front-month futures** (Yahoo's
  roll-adjusted continuous contract), not the cash index; GC=F = COMEX gold
  futures, SI=F = COMEX silver futures. ^GSPC/^IXIC/^DJI are index levels
  (RTH-only intraday).

## EDA charts (dashboard/public/assets/)

Minimalist style (white bg, light/no grid, accent `#2563eb`, 150 dpi,
~1200×600, caption with source + fetched-at in the corner):

- `eda-es-1m-7d.png` — ES=F 1m last 7d; candles aggregated 1m→30m for
  legibility (7,143 raw 1m bars) + volume panel; Silver Bullet windows
  (10:00–11:00 and 14:00–15:00 America/New_York) shaded.
- `eda-session-stats.png` — avg true range and avg volume per 1m bar by session
  (Asia 16:01–02:59, London 03:00–09:29, NY 09:30–16:00, all NY time).
- `eda-killzone-events.png` — per-day count of SB-window events for ES=F
  (event = 1m bar inside a Silver Bullet window with true range ≥ that day's
  75th percentile; stacked by window).
- `eda-5m-60d-trend.png` — ES=F 5m close over 60d with 20/50 EMA (on 5m bars).
