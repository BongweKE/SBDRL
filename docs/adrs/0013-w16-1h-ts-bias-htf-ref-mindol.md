# ADR-0013: W16 — 1h TS-bias filter layer (causal resample-merge contract), HTF/session reference features, `mindol` label axis
- **Status:** accepted
- **Date:** 2026-12-17

## Context
Experiment wave W16 (`docs/plans/W16.md`, designed 2026-12-17) adds three things on top of W15c
(`c9d4803`): (1) a **1h-bar time-series bias layer** (ARIMA-by-AIC + GARCH(1,1)/EGARCH + optional HAR-RV,
NY-hour-aligned blocks) used as a **filter on the frozen GBM act rule** at Silver Bullet events, evaluated in
3 pre-registered arms (same-direction / opposite-direction / none); (2) **HTF/session reference features**
(`src/sbdrl/features/htf.py`: last-3-sessions OHLC distances, weekly/monthly opens, previous-3-weeks
highs/lows, all in ATR); (3) a **`mindol` label axis** (drop events whose opposing-DoL distance < k·R at
entry — the ICT 10-pt/40-tick minimum trade, `docs/strategy.md`). These change data/feature/label contracts
and introduce a new resample+merge surface, so they are recorded here per the ADR rule (AGENTS.md §4).
Leak rules ADR-0007/0009 apply unchanged; ADR-0002 (GBM-only signals) is respected: the 1h bias is a
post-hoc deterministic filter on frozen OOS predictions, never a co-signal and never a side.

## Decision
1. **1h bars are resampled from the 1m frame, NY-hour-aligned** (no separate 1h source exists): UTC index →
   `America/New_York` → naive → `resample("1h", closed="left", label="left")` OHLCV → drop empty bins →
   re-localize NY → UTC (ADR-0003). Block `[b, b+1h)` closes at `b+1h`; each killzone is exactly one block.
2. **Causal merge contract** (same as `temporal.add_htf_context`): per-1h-block bias table, each block's model
   fit on blocks with label **strictly before** that block's open (expanding, refit every 5 sessions, window
   capped at 500 blocks); the bias frame is `shift(1)`-ed and pulled onto the 1m index with
   `pd.merge_asof(direction="backward")` — a 1m bar `t` carries the bias of the last 1h block that closed at or
   before `t`. No lookahead; enforced by future-mutation tests at 1h granularity (`tests/test_ts_bias.py`).
3. **Model selection is fixed and cheap**: ADF/KPSS → `d ∈ {0,1}`; ARIMA(p,d,q) grid `p,q ∈ {0,1,2}` by AIC
   (BIC tie-break) via pinned `statsmodels`; GARCH(1,1) vs EGARCH(1,1) by AIC, hand-rolled MLE on pinned
   `scipy` (no new dependency); optional HAR-RV(1,5,22). All fits on closed blocks only.
4. **Filter-only use (ADR-0002)**: arms `none/same/opp` are written as `oos_predictions_bias_<arm>.parquet`
   with the `act` column ANDed by the pre-registered bias mask; gated through the existing
   `--oos` recompute (`scripts/eval_gate.py:557`). The bias never enters the GBM side; HAR/GARCH stay out of
   the feature set as co-signals (lit-synthesis §8/§9 ADR flag). Arms and the `mindol` threshold are
   pre-registered before any run and counted in the Holm ledger (N = M = 36/42).
5. **`src/sbdrl/features/htf.py`** emits only scale-free `htf_`-prefixed `*_atr` columns (raw levels to
   `train.DROP_COLS`), computed from completed sessions/weeks/months only (shift(1) on the period frame +
   backward asof, the `atr_pctile_20d` pattern); `FeatureConfig.enable_htf_ref_features` (default True);
   the off arm uses the train-side `--extra-drop-cols htf_` prefix drop (`select_feature_cols`), so features
   and train-days are never confounded (W15c lesson, ROUND15 §3.2).
6. **`mindol` label axis**: `ConfluenceConfig.min_dol_r` (default 0 = off) + `VariantSpec`/`VariantCombo`
   field + suffix token `mdol<r*10>` + `VariantsConfig.enable_filter_variants` lever; W16 evaluates it
   eval-side on existing runs (zero retrain); the label variant exists for reproducible W17 retrains.
7. **Modal wiring is additive on `fix/w15b-impl`**: new `--job ts-bias` function + entrypoint branch; train
   gains `--extra-drop-cols`; w15b's `ts-eval`/`meta-train` are not modified.

## Consequences
- Positive: a cheap (CPU-only) event-conditional filter family with an honest causal contract; HTF reference
  features complete the ICT DoL hierarchy; `mindol` tests the strategy's own minimum-trade rule.
- Negative/risks: filter arms cut n_trades (gate #4 n ≥ 300 tension — pre-registered both directions); TS fits
  add a CPU cost to the ts-bias job (capped $0.13/run at 3600 s); N grows to 36/42, tightening DSR/Holm.
- Tests required before any run: future-mutation (1h granularity) for `ts_bias`/`htf.py`, DST alignment
  known-answer, synthetic AR/ARCH known-answers, suffix round-trip for `mdol*`, extended label future-mutation.
