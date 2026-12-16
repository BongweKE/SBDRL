# Data

## Source of truth
Hugging Face dataset **[`h0d4r1/SPX`](https://huggingface.co/datasets/h0d4r1/SPX)** — public,
Apache-2.0, ~232 MB. Files:
- `DAT_MT_SPXUSD_M1_YYYY.csv` for 2010–2023 (no 2013) — MetaTrader 1-minute export, **headerless**,
  columns `Date,Time,Open,High,Low,Close,Volume`, e.g. `2023.01.02,18:00,3872.998,3877.176,3863.860,3865.983,0`.
- `news.csv` — `Date,Time,News`; ~105 macro events 2021–2023 (NFP/CPI/PPI/…), all stamped 08:30.

The same data also exists at GitHub `BongweKE/Hist_Data_SPX` and a GCS bucket (legacy). **HF is the
primary** (avoids GitHub 429s). `src/sbdrl/data/loaders.py` downloads via the resolve URL
(`https://huggingface.co/datasets/h0d4r1/SPX/resolve/main/<file>`) and caches locally.

## Canonical internal format
A `DataFrame` indexed by a **UTC** `DatetimeIndex` (name `"utc"`) with float columns
`Open, High, Low, Close, Volume`. Everything downstream reads/writes this (parquet in
`data/processed/`).

## Timezones & DST (ADR-0003)
- Store **UTC** internally. Convert to **America/New_York** only to derive sessions/killzones, via
  the IANA tz database (`zoneinfo`) — **never fixed UTC offsets** (DST handled).
- The CSV `Time` column is in the broker's server tz. This is an **assumption** (`config.SOURCE_TZ`,
  default `America/New_York`) that **must be validated in EDA** (step 1 of research-plan): after
  conversion we expect volatility/volume to peak in the NY session (esp. 09:30–16:00 NY). If the
  EDA shows the peak elsewhere, flip `SOURCE_TZ` and re-ingest. The legacy code's bug was treating
  the raw hour as NY hour with no localisation.
- **Validated 2026-03-30 (full multi-year, Modal EDA — `docs/council/ROUND2_EDA.md`):** ingested
  **3,497,069** 1-min bars (2010-11-14 → 2023-12-29, no 2013), 0 dup/NaN, monotonic. Volatility by
  NY hour is elevated 08:00–17:00 (peak 17:00 close / 18:00 CFD reset) and quiet overnight → **CSV
  `Time` is America/New_York**; killzones aligned. Killzone counts: SB_London 176,057 · SB_AM 181,700 ·
  SB_PM 170,015. `missing_1m_bars` 3.4M/6.9M = nights+weekends (CFD ~20 h/day) — reported, not filled.
- DST edge bars: `tz_localize(..., ambiguous="NaT", nonexistent="shift_forward")` then drop NaT.

## Killzones & sessions (NY local)
- Killzones: `SB_London` 03:00–04:00, `SB_AM` 10:00–11:00 (primary), `SB_PM` 14:00–15:00 → flags +
  `In_SB_Window`. (`data/sessions.py`)
- Sessions: Asian 20:00–24:00 (wraps), London 03:00–11:00, NY 10:00–17:00.
- News: `News_Impact` = any event in `[t−15m, t+30m]`; `News_High_Impact` for NFP/CPI/PPI/FOMC/…

## Ingestion & validation
`sbdrl ingest --years ...` → downloads, parses, concatenates, dedupes, sorts, and writes
`data/processed/SPXUSD_M1_<y0>-<y1>_utc.parquet`. `validate_1m` reports rows, start/end, duplicates,
monotonicity, **missing 1-min bars**, NaNs. Expect weekend/session gaps in a CFD feed — gaps are
reported, not silently filled (fill policy decided in EDA).

## EDA plan (run via `sbdrl eda` / Modal `eda` job → `runs/eda/`)
1. **Validate source tz**: per-NY-hour volatility & volume profiles; confirm NY-session peak.
2. Bar-count per year, gap distribution (weekend, session breaks, holidays), duplicate check.
3. Killzone bar counts per session (`SB_AM` should be ~60 bars/day × trading days).
4. Return distribution per bar / per killzone; news-event vs non-event volatility.
5. Price-level sanity: SPXUSD ~ 3800–4800 over 2021–2023; flag outliers.
6. News coverage: events per year, overlap with killzones.
Outputs: `runs/eda/eda_summary.json` + `eda_by_hour.png` (hourly killzone/vol/volume).

## Feature cache
`sbdrl features` writes the full feature matrix to `data/processed/features.parquet` (see
`docs/features.md`). Labels to `data/processed/labels.parquet`.

## Data validation in CI
`pr.yml` runs a data-validation step against the HF dataset **pinned by revision** (schema, row
counts, no-NaN in OHLC, tz round-trip) so a dataset change is caught before training.

## Future data
Research recommends adding **ES futures 1-min** (Databento GLBX.MDP3 / IQFeed `@ES`) — real volume,
overnight sessions, cleaner RTH/ETH — rather than the SPX cash CFD. The data layer is
source-agnostic (`DataConfig`), so ES can be added as another source without refactoring.
