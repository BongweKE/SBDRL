# Changelog

Newest first. Code releases = SemVer tags; model versions tracked in `docs/models.md`.

## W15a code PR — 2026-12-17 — branch `fix/w15a-impl` (ADR-0011)
- **Labels/variants (W15-a1)**: new capped-DoL TP mode `tp_mode="dol_r"` (`"dol_cap"` alias;
  TP = min(DoL, `tp_r`·R), `tp_source="dol_r"` + `ret_R == tp_r` exactly when capped; suffix
  token `tpdolr`); `VariantsConfig.tp_rs` gains 1.0, `tp_modes` gains `"dol_r"`, and 11 new
  `extra_combos` = the 12-cell TP:SL sweep matrix (`tp_r {1.0,1.5,2.0} × window {45,60} × exit
  {slsweep, slsweep+dol_r}`) — emitted by `features --variants` with no Modal change
  (54-cell matrix now; default runs unchanged).
- **Sizing (W15-a3, eval-side only)**: new `src/sbdrl/eval/sizing.py`
  (`fixed_fractional`, `half_kelly_from_val_tails` — fit on pooled purged val tails only, cap
  5R, min 0 — `sized_pnl_R`); optional `size=` kwarg on `eval.backtest.run_backtest` and
  `train.strategy_pnl_R` (`size=None` byte-identical to before, regression-tested);
  `train_advisor(sizing="none"|"fixed"|"half_kelly")` writes a causal `size` column into
  `oos_predictions.parquet` + `metrics.json["sizing"]/["oos_trading_sized"]`;
  `scripts/eval_gate.py --oos` recomputes the sized advisory (`pos*size`) under
  `cost_sweep_sized`/`oos_trading_sized` — gated rows and thresholds unchanged.
- **Features (W15-a4/f)**: 5 new causal microstructure groups — session-anchored VWAP dev in
  ATR (`vwap_session_dev_atr`, typical-price fallback when Volume=0), volume-profile POC +
  session volume percentile (`poc_dist_atr`, `vol_pctile_session`, volume-gated), overnight
  range/gap in ATR vs the previous completed session (`add_overnight_features`), Parkinson +
  Garman-Klass range vol (`parkinson_vol_20`, `gk_vol_20`), OFI slope + signed volume +
  ret skew/kurt (`ofi_slope_20`, `signed_vol_20`, `ret_skew_60`, `ret_kurt_60`). Volume-based
  ones auto-skip when Volume=0 (SPX). All covered by future-mutation leak tests.
- Tests: `tests/test_labels.py` (54-cell matrix round-trip + dol_r known answers + leak),
  `tests/test_sizing.py` (new), `tests/test_features.py` (known answers + leak on/off volume).

## [0.1.0] — 2026-03-30 — Groundwork
- Repo restructured: legacy scripts/notebooks/app removed from the tree (kept in **git history** only —
  recover via `git checkout <pre-groundwork-sha> -- archive/legacy/`; learnings captured in
  `docs/research/inbox/` + `docs/council/`, so removing them simplified CI/gitleaks with no context loss);
  new `src/sbdrl/` package
  (config, data, features, labels, models, eval, CLI), `modal_app/`, `tests/`, `docs/`.
- **Pushed to GitHub:** `main` + `feat/groundwork-v2`, PR #1 opened (CI running). Local history had a
  stray committed `venv/` (1 GB TF `.so`) that blocked any push to the empty remote; stripped with
  git-filter-repo (largest blob now 8 MB; current tree has no binaries).
- **Source tz validated:** CSV `Time` is America/New_York (vol-by-NY-hour peaks 8–17, peak 17:00) —
  killzones aligned (see `docs/data.md`).
- **Week-1 EDA on Modal OK** (`docs/council/ROUND2_EDA.md`): 3,497,069 bars 2010–2023 ingested to the
  `sbdrl-data` volume; killzone counts SB_London 176k / SB_AM 182k / SB_PM 170k; ephemeral Modal
  ingest+eda verified (artifacts on `sbdrl-runs`, pulled to `runs/eda/`).
- **Week-2 labels on full data** (`docs/council/ROUND3_LABELS.md`): fixed liquidity pools to prior-day H/L
  (all-time running extreme starved one direction); windowed confluence (60) → **3,912 events**, balanced
  (−2113/+1799), SB_AM 2077; triple-barrier labels 32.5% win, mean_ret_R −0.024 (raw confluence ≈ breakeven).
- **Week-3 GBM baseline** (`docs/council/ROUND4_BASELINE.md`): LightGBM P(win) under 131-fold anchored WFO +
  purged/embargoed folds + isotonic + conformal; OOS PR-AUC 0.318 (< base 0.325, no ranking edge yet),
  acted 918/3912 trades, expectancy +0.033R/trade, cum_R +29.9R, DSR≈1.0; R-multiple metrics + checkpoint/resume.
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
