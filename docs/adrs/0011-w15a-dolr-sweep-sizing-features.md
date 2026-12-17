# ADR-0011: W15a — TP:SL sweep label cells (capped-DoL `dol_r`), eval-side position sizing, top-5 causal microstructure features
- **Status:** accepted
- **Date:** 2026-12-17

## Context
Experiment wave W15 (`docs/plans/W15.md`, designed 2026-12-17) needs, as code prerequisites
before any Modal run: (a) the 12-cell TP:SL ratio-sweep label matrix, including a capped-DoL TP
mode so the `tpdol × tp_r` cells are non-degenerate; (c) WFO-honest position sizing (eval-side
only); (f) five additional microstructure features. All three change label/eval/feature
contracts, so they are recorded here per the ADR rule (AGENTS.md §4). Leak rules ADR-0007/0009
apply unchanged: labels use only bars after entry; sizing params fit on pooled purged val tails
only; features use closed bars ≤ t only.

## Decision
1. **Capped-DoL TP mode `tp_mode="dol_r"`** (`"dol_cap"` accepted as an alias, normalized to
   `"dol_r"`; suffix token `tpdolr`) in `labels.triple_barrier_label`: TP at the opposing DoL
   level **capped at `tp_r * risk`** — `tp_price = clip(dol_level, entry ± tp_r·risk)`. When the
   cap binds, `tp_source="dol_r"` and the TP `ret_R` is **exactly `tp_r`**; when the DoL is
   nearer than the cap, `tp_source="dol"` and `ret_R = dist/risk` (uncapped `"dol"` behaviour
   byte-unchanged; `"2R_fallback"` when no DoL on that side). The cap uses only the entry-time
   DoL level and entry-time risk — no post-entry information.
2. **W15-a1 label matrix** in `VariantsConfig`: `tp_rs = (1.0, 1.5, 2.0, 3.0)` (adds 1.0),
   `tp_modes = ("2R", "dol", "dol_r")`, and 11 new `extra_combos` — the 12-cell matrix
   `tp_r {1.0,1.5,2.0} × window {45,60} × exit {slsweep+fixed-R, slsweep+dol_r}` (one cell,
   `w45_slsweep`, already existed from W11) → suffixes `w45_tp10_slsweep`, …,
   `w60_slsweep_tpdolr` (`labels_<SYM>_<suffix>.parquet`, decodable via
   `labels.variant_spec`/`suffix_for_spec`). Combos ride on the window+barrier enable levers,
   so `modal run … --job features --variants` (all levers on) emits them with **no Modal change**.
   Default all-flags-off runs are unchanged (`labels_<sym>.parquet` only, byte-compatible).
3. **Eval-side sizing** (new `src/sbdrl/eval/sizing.py`): `fixed_fractional(equity_R, frac,
   floor_R, cap_R)` and `half_kelly_from_val_tails(ret_R, …)` (half-Kelly
   `f* = 0.5·(p·b − q)/b`, min 0, cap `cap_R = 5R` by default) fit **on the pooled purged
   val tails only**; `sized_pnl_R(pos, ret_R, size, cost_R) =
   where(pos≠0, size·ret_R, 0) − cost_R·size·|pos|`. Wiring: `eval.backtest.run_backtest(...,
   size=None)` and `train.strategy_pnl_R(..., size=None)` gain an optional size — **`size=None`
   reproduces the pre-W15 results byte-identically** (regression-tested). `train_advisor(...,
   sizing="none"|"fixed"|"half_kelly")` (default `"none"`) writes a causal `size` column
   (equity path shifted: size at t uses equity up to t−1) into `artifacts/oos_predictions.parquet`
   and records `metrics.json["sizing"]` + `["oos_trading_sized"]` (advisory). `scripts/eval_gate.py
   --oos` recomputes the **sized advisory** series with `pos*size` under `cost_sweep_sized` /
   `oos_trading_sized` when the column is present; the gated `cost_sweep` rows stay unit-size and
   **gate thresholds are unchanged**.
4. **Five new causal microstructure feature groups** (`features/microstructure.py`,
   `features/temporal.py`, wired in `pipeline.build_features`): session-anchored VWAP distance
   in ATR units (`vwap_session_dev_atr`, volume-weighted with a typical-price fallback when
   Volume=0), volume-profile POC distance + session volume percentile (`poc_dist_atr`,
   `vol_pctile_session`, volume-gated), overnight range/gap in ATR vs the previous completed
   session (`overnight_range_atr`, `gap_open_atr`, `dist_onh_atr`, `dist_onl_atr` via
   `add_overnight_features`), Parkinson + Garman-Klass range vol (`parkinson_vol_20`,
   `gk_vol_20`), and flow persistence / higher moments (`ofi_slope_20`, `signed_vol_20`,
   volume-gated; `ret_skew_60`, `ret_kurt_60`, always on). Volume-based features auto-skip when
   Volume=0 (SPX case). Raw `prev_sess_*` levels join `train.DROP_COLS`. All are rolling /
   within-segment cumulative / segment-shifted — strictly bars ≤ t — covered by
   future-mutation leak tests (volume on and off).

## Consequences
- The `--variants` features run emits the full 54-cell matrix (was 31); trains consume any cell
  via `--labels-file labels_ES_<suffix>.parquet`; variant selection happens after WFO on OOS
  metrics and is accounted for in DSR (N=M) and Holm, per W15.md §10.
- Unit-size metrics/gates are untouched; sized numbers are advisory under separate keys, so no
  gate threshold moves mid-wave (a threshold change would need its own ADR).
- New features land in `features_ES.parquet` on the next features run at no extra features cost;
  they are covered by the ADR-0009 future-mutation contract.

## Note on numbering
Filed as `0011` (next sequential number after `0010`; `scripts/check_adrs.sh` enforces it).
Naming note: the task brief called the capped-DoL mode `dol_cap`; W15.md §2 names it `dol_r`
(suffix `tpdolr`) — implemented as `dol_r` with `dol_cap` accepted as an alias so both the
W15.md §8 Modal commands and the brief's name work unchanged.
