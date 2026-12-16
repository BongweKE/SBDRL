# ADR-0009: P0 leak fixes (causal pivots, causal OB, HTF asof-join, FFD orientation, WFO embargo) + Silver Bullet confluence spec
- **Status:** accepted
- **Date:** 2026-12-16

## Context
Council ROUND5 (2026-03-30, `docs/council/ROUND5_COUNCIL.md` P0 items 1–6, evidence in
`REVIEW_2026-03-30_{data-features,ict-domain,model-eval,antioverfit}.md`) confirmed with repros:
(1) `detect_swings` used a **centered** window and `detect_mss` ffilled it un-shifted ⇒ up to
`swing_n` bars of lookahead in every MSS/confluence event and hence in triple-barrier labels;
`detect_order_blocks` used `shift(-1)` (explicit next-bar leak); the HTF `join` left HTF columns
~93–99% NaN; the FFD fallback convolved with `w[::-1]` (time-mirrored weights) and chose `d` by
ADF on the full sample; walk-forward had **zero embargo** while labels carry a 60-bar vertical
horizon; (2) `train.py` computed `pos * ret_R` although `ret_R` is already trade-signed (shorts
double-flipped; payoff_ratio 0.967 instead of 2.0); (3) the per-fold act rule (conformal singleton
∧ p≥0.5) differed from the aggregate rule (p≥0.5 only); (4) isotonic + conformal were fit on
the model's own training data (`cal_brier=0` in 129/131 folds); (5) the confluence ignored the
canonical ICT causal order and the 30-vs-60 window drifted between `pipeline.py` and `cli.py`;
(6) the volume block is NaN on all bars (SPX CFD `Volume=0`) and the substring feature drop `"atr"`
killed `range_atr_ratio`.

## Decision
**Causality contract (enforced by future-mutation tests — mutate all bars after `T`, every feature
at `<= T` must be unchanged):**
- `detect_swings` computes the centered fractal pivot at bar `i` (window `[i−swing_n, i+swing_n]`)
  but returns it **`shift(swing_n)`**: a pivot at `i` is only *confirmed* at `i+swing_n` and is
  usable only at `t >= i+swing_n`. `detect_mss` ffills **only confirmed pivots**.
- `detect_mss` is trend-aware (BOS/CHoCH state machine): `trend` from the last two confirmed
  pivot pairs (HH+HL → +1, LL+LH → −1, carried forward); `MSS_*` = counter-trend break with
  displacement > k·ATR (CHoCH); `BOS_*` = with-trend break. Raw pivot breaks are not MSS.
- `detect_order_blocks` flags the OB at the **displacement bar**: `strong_up & ~up.shift(1)` —
  never `shift(-1)`.
- HTF context: `resample(closed='left', label='left').shift(1)` then **`pd.merge_asof`
  (direction='backward')** on the 1-min index (unpopulated HTF bins dropped first), so HTF
  columns are populated on ~100% of bars; bar `t` still only sees HTF bars closed at/before `t`.
- FFD: `np.convolve(series, w)` (w[0]=1 on the current bar, decaying into the past; the old
  `w[::-1]` mirrored it) with `d` **pinned** in config (`FeatureConfig.fracdiff_d=0.4`) — no
  full-sample ADF search.
- Walk-forward: `anchored_walk_forward(..., embargo=...)` puts `test_start = train_end + embargo`
  (`WalkForwardConfig.embargo_bars` defaults to `BarrierConfig.vertical_bars` = 60 one-minute
  bars = the label vertical horizon); `tests/test_eval.py` asserts `train_end + embargo <=
  test_start`.

**Confluence spec (`ConfluenceConfig` in `config.py`, single source of truth — removes the
pipeline.py/cli.py 30-vs-60 drift):**
- strict causal order **`idx_sweep < idx_mss < idx_fvg`**, all inside the killzone and within
  `window` bars (default 30; 15–30 per ICT); bull = `sweep_SSL → MSS_up → fvg_bull`, bear mirrored;
- event anchored at the FVG bar, **entry on retrace into the FVG** within `retrace_bars`
  (default 10): first `j` with `Low[j] <= fvg_top` (bull); fill rule `entry = min(Close[j], top)`
  (zone edge if the bar closed above the gap), mirrored for bears; no retrace ⇒ no event.
  `entry_mode="fvg_bar"` keeps the v2 FVG-bar-close entry;
- events are indexed at the entry time and carry `sweep_time/mss_time/fvg_time/entry_price/killzone`.

**Labels (`BarrierConfig` in `config.py`):** triple barrier from the entry bar (post-entry bars
only) stays the default — TP=2R, SL=1×ATR, vertical=60 bars. Variants behind flags:
`sl_mode="sweep_extreme"` (SL beyond the swept extreme) and `tp_mode="dol"` (TP at the opposing
draw-on-liquidity; DoL = min/max of prev-day / prev-ISO-week / current-session H-L beyond price,
`draw_on_liquidity_levels` in `features/ict.py`; `2R_fallback` when no DoL on that side).
`ret_R` is trade-signed and recorded with `mfe_R/mae_R/bars_held/killzone/sl_source/tp_source`.

**Training (`train.py`):** per-trade P&L = `ret_R − cost·|pos|` when acted (`strategy_pnl_R`) —
`ret_R` is already trade-signed, so it is **not** multiplied by `pos` (sign fix; short trades
were double-flipped). ONE act rule everywhere — **conformal singleton ∧ p_cal ≥ p_thresh**,
per fold and in the aggregate; `(alpha, p_thresh)` are tuned per fold on a purged/embargoed
validation tail of the train fold (objective: cost-aware net R on that tail), and isotonic +
the conformal quantile are fit on that same **held-out** tail (never on the model's fit data);
the calibrated proba is used for the conformal set, the act threshold and the reported OOS
metrics. OOS conformal coverage, per-fold `(alpha, p_thresh)`, honest `cal_brier` (val-heldout)
and `act_rate` are recorded in `metrics.json`; per-event OOS predictions go to
`artifacts/oos_predictions.parquet`. Feature drops are **exact names** (`DROP_COLS`), so
`range_atr_ratio` survives. Run artifacts record `dataset_revision`
(`h0d4r1/SPX@283f84cfd31abd344a9899ec5efdba2f3660f902`, overridable via CLI/env
`SBDRL_DATASET_REVISION`) and sha256 data hashes in `runs/<run_id>/config.json`.

**Dead features:** the volume block (`illiq_amihud`, `ofi`, `vwap_dev`) is gated behind
`FeatureConfig.enable_volume_features` (**default OFF** — SPX CFD `Volume=0` makes them
all-NaN). News flags are constant-0 on all events (all news stamped 08:30, never overlapping a
killzone) — documented in `docs/features.md`; scheduling fix deferred.

## Consequences
- Event times and labels are lookahead-free (pivot/OB/HTF/FFD fixes + tests), so the
  3,912-event baseline must be **re-baselined** after these fixes before comparing PR-AUC.
- HTF context is actually present (~100% populated) and FFD is the real filter; MSS is rarer but
  faithful (counter-trend only) — expect fewer, higher-quality confluence events.
- Reported trading numbers become sign-correct and produced by the advisor's own unified act
  rule; calibration/conformal metrics (`cal_brier`, `act_rate`, `coverage`) are honest
  (held-out), and runs are pinned to a dataset revision + data hash.
- Week-4 training runs must re-run detectors and re-baseline event counts before any edge claim
  (ROUND5 plan adjustment).
