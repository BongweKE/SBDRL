# ADR-0018: W46 extended macro-event calendar (`news2_events.parquet`) + `news2_` feature group
- **Status:** accepted
- **Date:** 2026-12-21

## Context
The shipped calendar (`h0d4r1/SPX` `news.csv` → `processed/news_events.parquet`) has **108
rows, all 08:30 NY NFP/CPI/PPI, 2021–2023 only** — no 14:00 FOMC statements, nothing after
2023 — while the pool bars (syncster 5sym) span **2016-05 → 2026-10**. The W40 `news_` group
is therefore blind exactly where the gate blockers live (PM killzone opens at 14:00 NY = the
FOMC statement time; the 2021–23 OOS tail has only 08:30 events; 2024–2026-10 has none).
`docs/research/sizing-risk-news-2026-12-19.md` §3/§4 rows 6–8 (news utilization) call for
intraday-timestamped consensus calendars with actual/forecast/previous and surprise features
(`news_surprise_z_*`, FOMC surprise), tagged as a new-dataset decision → ADR per AGENTS.md §4.

HF probe 2026-12-21 (public datasets, API + direct download):
- `Ehsanrs2/Forex_Factory_Calendar@5cf3d34` (**MIT**), one 68 MB CSV, 83,427 rows
  **2007-01-01 → 2025-04-07**, columns `DateTime` (ISO with explicit +03:30/+04:30 offset —
  DST-safe via `utc=True`), `Currency`, `Impact`, `Event`, `Actual`, `Forecast`, `Previous`,
  `Detail`. USD high/medium = 12,540 rows (~500–800/yr, ~75% with actual+forecast). Mode NY
  times match the real releases (NFP/CPI/PPI/GDP/claims 08:30, ISM/PMI 10:00, EIA 10:30,
  auctions 13:00, FOMC statement/rate/projections/minutes 14:00, press conference 14:30).
  ~44% of USD high/med rows are midnight-local all-day placeholders → re-anchored to the
  canonical NY time per event type (`sbdrl.data.news.canonical_ny_time`). FOMC statements
  have no actual/forecast (text) but `Federal Funds Rate` does (the decision surprise).
- `XOOMAR/us-economic-release-calendar@7e4ae20` (**US public domain**, BLS/BEA/Census/Fed):
  schedule-only UTC `scheduled_at` 2021-01 → 2028-02, no actuals — fills the tail
  2025-04 → 2026-10 (467 rows) where the FF snapshot ends.
- Other HF mirrors (stephanyuran/Tropstan/… = byte-copies of the same CSV; THULab TsFile;
  Keel-data sample) add nothing. No randelltsen Kaggle mirror on HF. `forexuro`/
  `TradingLookup` calendars are UK-time multi-central-bank, no actual/forecast history —
  not needed.

## Decision
1. **New processed dataset** `processed/news2_events.parquet` (index `event_time_utc` UTC;
   `event, currency, impact, event_type, fomc_statement, actual, consensus, forecast,
   previous, surprise_rel, surprise_z, surprise, source`), built idempotently by
   `sbdrl.data.news.ingest_news2_files` + Modal `--job ingest-news2` (CPU, both sources
   public — no secret), USD high/medium only. `surprise = ` trailing-1y per-type z
   (shift(1), min_periods=5) else clipped `(actual−consensus)/|consensus|`. All-day
   placeholders re-anchored to canonical NY times; timed rows keep their scraped instant.
   Dedup on `(event_time_utc, event)`.
2. **New feature group `news2_`** (`features/news2.py`, registered as
   `FEATURE_GROUPS["news2_"]` immediately after `"news_"` — prefixes do not collide):
   schedule features `news2_minutes_to_next_event` / `news2_event_in_killzone` /
   `news2_fomc_today` (public schedule only); occurrence features embargo-gated at
   `event_time + 5min <= bar close` (same contract as `news_`): `news2_ev_<type>` one-hots,
   `news2_n_events_last_4h`, `news2_high_impact_within_2h`, and the decayed surprise pair
   `news2_surprise_last_event` / `news2_surprise_abs_last` (last visible event WITH a
   non-NaN surprise, half-life 60 min — a surprise-less 14:00 FOMC statement must not wipe
   the 08:30 CPI surprise in the PM killzone). Zero NaN (caps/zeros), leakage-tested in
   `tests/test_news2.py`.
3. **Delivery**: `pipeline.build_features` adds the group via `load_cached_news2_events`;
   Modal `--job news2-join` joins it onto the existing pool parquet (per-symbol positional
   blocks, zero-NaN asserted) → `features_pool_..._v2_news2.parquet`. Train arms use
   `--features-file <joined>`; ablation is the train-side prefix drop `--extra-drop-cols
   news2_`, fully independent of `news_`.
4. **Scope**: USD high/medium only; no GDELT/FinBERT (separate backlog rows 6–7); no gate
   or label-contract change (v1–v5 untouched); `news.csv`/`news_` left as-is for
   reproduction arms.

## Consequences
- The PM killzone and the 2024–2026-10 tail gain real event context (14:00 FOMC flags,
  surprise decay, schedule countdowns) without touching the gating contract.
- `news2_` adds 22 columns to pool parquets built after this ADR; older pool parquets are
  extended by `--job news2-join` (no features rebuild needed — the group is a pure function
  of the bar timestamps).
- FF snapshot ends 2025-04-07: 2025-04 → 2026-10 rows are schedule-only (surprise = 0) —
  documented in `docs/data.md`; refresh path = bump `FF_NEWS2_REVISION` / add a newer source.
