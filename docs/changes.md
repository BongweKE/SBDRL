# Changelog

Newest first. Code releases = SemVer tags; model versions tracked in `docs/models.md`.

## [0.1.0] — 2026-03-30 — Groundwork
- Repo restructured: legacy scripts/notebooks/app → `archive/legacy/`; new `src/sbdrl/` package
  (config, data, features, labels, models, eval, CLI), `modal_app/`, `tests/`, `docs/`.
- **Pushed to GitHub:** `main` + `feat/groundwork-v2`, PR #1 opened (CI running). Local history had a
  stray committed `venv/` (1 GB TF `.so`) that blocked any push to the empty remote; stripped with
  git-filter-repo (largest blob now 8 MB; current tree has no binaries).
- **Source tz validated:** CSV `Time` is America/New_York (vol-by-NY-hour peaks 8–17, peak 17:00) —
  killzones aligned (see `docs/data.md`).
- **Week-1 EDA on Modal OK** (`docs/council/ROUND2_EDA.md`): 3,497,069 bars 2010–2023 ingested to the
  `sbdrl-data` volume; killzone counts SB_London 176k / SB_AM 182k / SB_PM 170k; ephemeral Modal
  ingest+eda verified (artifacts on `sbdrl-runs`, pulled to `runs/eda/`).
- HF `h0d4r1/SPX` is the primary data source; UTC-internal, IANA-tz NY killzones (ADR-0001, 0003).
- Decision: supervised GBM signals, not DRL (ADR-0002); confidence via calibration + conformal
  (ADR-0005); walk-forward eval + PBO/DSR (ADR-0007).
- Ephemeral Modal compute + Volumes (ADR-0004); run/model versioning on HF Hub (ADR-0006).
- **Checkpoint/resume for long runs** (`models/checkpoint.py`, `modal run ... --resume`): checkpoint to
  `/models/<exp>/checkpoint_latest.pkl` + `metrics.jsonl` append, so overruns can be stopped and resumed
  (owner rule 2026-03-30). Modal images now ship the `sbdrl` package (`add_local_dir ./src`).
- CI skeleton `pr.yml`, pre-commit, pre-push guard, ADRs 0001–0008, docs set, council ROUND1.
- Tests: data schema/DST, killzone alignment, FVG/MSS known-answer, triple-barrier no-lookahead,
  backtest shift, eval splits. Owner decisions recorded in `docs/council/ROUND1_GROUNDWORK.md`.
