# Council Round 2 — Week-1 EDA on Modal (2026-03-30)

Verdict: **DATA LAYER CONFIRMED.** The ephemeral Modal pipeline works end-to-end and the source
timezone is validated on the full multi-year dataset.

## Evidence (from the Modal `eda` run, artifacts: `runs/eda/eda_summary.json`, volume `sbdrl-runs`)
- Ingested **3,497,069** 1-min bars, 2010-11-14 → 2023-12-29 UTC (all HF years 2010–2023 except 2013,
  which is absent in the dataset). 0 duplicate index, monotonic, 0 NaN cells.
  Cached to volume `sbdrl-data` → `/data/processed/SPXUSD_M1_2010-2023_utc.parquet`.
- Killzone bar counts (NY time): `SB_London` 176,057 · `SB_AM` 181,700 · `SB_PM` 170,015
  (≈ 60 bars/day × trading days × 3 windows). `In_SB_Window` ≈ 528k bars (~15% of rows).
- **Source tz validated:** volatility (std of 1-min returns) by NY hour is elevated 08:00–17:00
  (peak 17:00 close bar = 0.00076, 18:00 CFD daily reset = 0.00093) and quiet overnight
  19:00–07:00 → **the MT4 CSV `Time` is already America/New_York**. `config.SOURCE_TZ` stays
  `America/New_York`; killzones (03/10/14 NY) are aligned. (The `CSV=UTC` hypothesis gives a flat
  profile — rejected.) See `docs/data.md`.
- `missing_1m_bars` = 3.4M of 6.9M expected minutes = nights + weekends (CFD trades ~20 h/day).
  These are real gaps, reported not silently filled.

## Modal pipeline verified
- `modal run modal_app/app.py --job ingest --years 2023` → `{'rows': 291380}` written to the volume.
- `modal run modal_app/app.py --job eda` → full ingest + EDA summary → `{'rows': 3497069, ...}`.
- Volumes: `sbdrl-data` (raw/ processed/), `sbdrl-runs` (artifacts), `sbdrl-models`,
  `sbdrl-hf-cache`. Secret: `acaicia-llm-secrets` (HF_TOKEN). Ephemeral: pay only while running.
- Gotchas fixed en route (recorded in `docs/sops.md` / commits): Modal `Secret.from_name` has no
  `required` kwarg (1.7); entrypoint can't take `list[int]` (use csv string); image `add_local_dir`
  must be the last build step; `xgboost` wheel pulls 206 MB `nvidia-nccl-cu13` → dropped xgboost
  from Modal images (LightGBM is primary); `fracdiff` not on PyPI for py3.12 → numpy FFD fallback;
  frozen `Paths` dataclass → use `dataclasses.replace`; missing HF year (2013) → skip 404.

## CRITICAL for week 2
- Same-bar confluence (sweep+MSS+FVG in one bar) is **too strict** → 0 events on a 150k-bar slice.
  Week 2 must define a **windowed confluence** (sweep → MSS → FVG within N bars, in order) and
  count events per killzone on the full 3.5M bars on Modal before any training.

## Next (week 2)
Detectors + triple-barrier labels on the full cached data (Modal), event counts per killzone,
sanity vs literature (~50% raw FVG win rate after costs — confluence is the hypothesis).
