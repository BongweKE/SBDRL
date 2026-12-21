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

## Second source: ES/NQ futures 1-min (ROUND11 W9, live since 2026-12-16)
Hugging Face dataset **[`syncster-data/historical-market-data`](https://huggingface.co/datasets/syncster-data/historical-market-data)**
— public, **pinned revision `eff0dac55d843b3b83caec819efa213021a3e3e5`** (verified by
direct download 2026-12-16; research: `docs/research/inbox/data-options-es.md` §3.1).
Single parquet per symbol:
- `data/futures/1m/ES.parquet` — 35 MB, **3,645,280 bars**, 2016-05-29 → 2026-10-20, ~23 h/day
- `data/futures/1m/NQ.parquet` — 41 MB, 3,622,049 bars, same range

Schema: `ts` (`datetime64[us, UTC]`), `symbol`, `open/high/low/close`, `volume` (float64 —
**real volume, nonzero on 100% of rows**; SPX CFD was 0 everywhere). URL pattern:
`https://huggingface.co/datasets/syncster-data/historical-market-data/resolve/eff0dac55d843b3b83caec819efa213021a3e3e5/data/futures/1m/ES.parquet`.

**License note:** the dataset card says `license: other` (no explicit license) —
**internal training use only, do not redistribute the raw files** (options brief §7).

**Ingest:** `DataConfig.source_format="parquet"` + `source_file="data/futures/1m/ES.parquet"`
→ `loaders.ingest_futures_parquet` downloads the pinned file to `data/raw/` (nested path
preserved), reads it with pandas, filters to the symbol if the file mixes symbols, restricts
to the requested years, applies the same tz/dedupe/sort finalisation as `load_mt4_csv`
(shared `_finalize_utc` — `ts` is already UTC, no source-tz localisation), and caches as
`data/processed/{SYMBOL}_M1_{y0}-{y1}_utc.parquet` via the existing `load_cached` naming.
On Modal, `--dataset syncster-data/historical-market-data --symbol ES` resolves through the
`HF_DATASETS` registry (`modal_app/app.py`, entries carry `format: "parquet"` + a per-symbol
`symbols` file map) and the features job ingests automatically via `load_ohlcv` on cache
miss. SPX/NSX (`mt4_csv`) entries are unchanged.

**Volume features are now live:** `FeatureConfig.enable_volume_features` defaults to
`"auto"` — the volume block (`illiq_amihud`, `ofi`, `vwap_dev`) is computed **iff the cached
frame has nonzero volume** (ES/NQ futures: yes; SPX CFD `Volume=0`: stays off, ROUND5 P0-6).
Resolved against the frame in `features/microstructure.py`.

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

## News / macro-event calendars (W40 `news_`, W46 `news2_` — ADR-0018)
Modal `--job ingest-news` writes `processed/news_events.parquet` (from `h0d4r1/SPX` `news.csv`:
108 rows, all 08:30 NY NFP/CPI/PPI 2021–2023 — no 14:00 FOMC, nothing after 2023) and
`processed/news_headlines.parquet` (ashraq headline flow). Modal `--job ingest-news2` (W46)
writes **`processed/news2_events.parquet`** — the extended calendar, index `event_time_utc`
(UTC), columns `event, currency, impact ('high'/'medium'), event_type, fomc_statement
(bool), actual, consensus, forecast, previous, surprise_rel, surprise_z, surprise, source`:
- source `ff` = `Ehsanrs2/Forex_Factory_Calendar@5cf3d34732b7995b3bc455139495257e64b2e1b4`
  (MIT) `forex_factory_cache.csv`: 83,427 rows 2007-01-01 → 2025-04-07, all currencies; USD
  high/medium kept (~12.5k rows). `DateTime` carries an explicit +03:30/+04:30 offset →
  parsed `utc=True` (DST-safe); midnight-local all-day placeholders are re-anchored to the
  canonical NY release time of the event type (see `sbdrl.data.news.canonical_ny_time`).
  `Actual/Forecast/Previous` parsed by `parse_ff_number` (`%`, `K/M/B`, `$`); `consensus` =
  FF `Forecast`; `surprise_rel = (actual−consensus)/|consensus|`; `surprise_z` = trailing-1y
  per-`event_type` z (shift(1), min 5 obs); `surprise` = z, else clipped rel.
- source `xoomar` = `XOOMAR/us-economic-release-calendar@7e4ae2088cec74375b082e19d9ab9b4ee324201a`
  (US public domain, BLS/BEA/Census/Fed schedules in UTC) tail after the FF snapshot max —
  fills the schedule 2025-04 → 2028 (no actual/consensus → `surprise` NaN → features treat
  as 0). Pool bars span 2016-05 → 2026-10, so coverage is full schedule 2016→2026-10 and
  actual/consensus 2016→2025-04.
Consumed by `sbdrl.features.news2.add_news2_features` (via `load_cached_news2_events` in
`pipeline.build_features`) and by Modal `--job news2-join` (joins the `news2_` group onto an
existing pool parquet). Idempotent like `ingest-news` (`--force` rebuilds). Design/coverage:
`docs/research/w46-news2-2026-12-19.md`.

## Pooled multi-symbol frames (W19, ADR-0014)
`modal run modal_app/app.py --job features-pool --symbols ES,NAS100USD[,NQ] [--label-suffix
w45_slsweep_tpdol] --dataset syncster-data/historical-market-data` (CPU) reads the per-symbol
`processed/features_<SYM>.parquet` + the requested label variant `processed/labels_<SYM>[_<suffix>].parquet`
and writes, via `src/sbdrl/pool.py::build_pool`:
- `processed/features_pool[_<suffix>].parquet` — concat of the per-symbol feature frames with a
  `symbol` string column plus one `sym_<SYM>` one-hot per pooled symbol (exactly one hot per row,
  asserted; the raw `symbol` column is dropped from the training matrix by `train.DROP_COLS`, the
  `sym_*` one-hots are the symbol signal and are kept);
- `processed/labels_pool[_<suffix>].parquet` — concat of the per-symbol label frames, carrying
  `symbol` too (so the run's OOS parquet has a `symbol` column and the gate can price each row
  per symbol — see `docs/evaluation.md`);
- `runs/features_label_summary_POOL.json` — the per-symbol `cost_model`s merged under each symbol
  (`cost_model = {SYM: {kz: {r_size_pt, spread_pts, cost_R}}}`, `cost_model_kind:
  "pooled_by_symbol"`), which the eval job (`--symbol POOL`) copies into `metrics.json["cost_model"]`.

Causality contract: per-symbol frames are already causal (ADR-0009); pooling is a pure row-wise
concat asserted over IDENTICAL columns and UTC-only indexes (ADR-0003 — no timezone mixing), with
per-column NaN counts asserted unchanged (no NaN mixing). Event times coincide across symbols, so
the pooled index has duplicates — `train.load_event_dataset` aligns pooled frames on
`(event_time, symbol)` (`merge(validate="one_to_one")`), never by index label. Train on the pool
with `--symbol POOL --features-file features_pool_<suffix>.parquet --labels-file
labels_pool_<suffix>.parquet`; `runs/<run_id>/config.json` records the `symbols` list.

## Data validation in CI
`pr.yml` runs a data-validation step against the HF dataset **pinned by revision** (schema, row
counts, no-NaN in OHLC, tz round-trip) so a dataset change is caught before training.

## Future data
**Landed (W9):** free ES/NQ futures 1-min from `syncster-data/historical-market-data` (above) —
real volume, full Globex overnight (~23 h/day), pinned revision, zero cost. Paid fallbacks
for deeper history / exchange-grade provenance stay on the table
(`docs/research/inbox/data-options-es.md` §2): Databento GLBX.MDP3 1-min from 2010-06
(~$0.50/GB pay-as-you-go or $199/mo Standard), MarketParquet continuous ES from 2008 ($79
one-time), IQFeed `@ES` from 2005 (~$108/mo + live). The data layer is source-agnostic
(`DataConfig.source_format`), so any of them drops in as another registry entry.
