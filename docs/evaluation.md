# Evaluation — anti-overfitting protocol

Goal: metrics we can trust, and a confidence statement per decision. Primary risk in trading ML is
**backtest overfitting / lookahead**, so evaluation is walk-forward + purged, never a single
in-sample split (the legacy runs all evaluated in-sample — see prior-experiments report).

## Splits
- **Anchored walk-forward** (`eval/walkforward.py`): expanding train (≥1–2y) → test (1–3 months),
  step 1 month. Primary protocol. Train/test are disjoint **plus an embargo ≥ the label horizon**
  (vertical barrier, default 60 bars) — ROUND5 P0.
- **Purged/embargoed k-fold** inside each training block: embargo ≥ label horizon (triple-barrier
  vertical barrier, default 60 bars) so overlapping labels don't leak across folds.
- **Combinatorial purged CV (CPCV)** on the WFO blocks → **PBO** (probability of backtest
  overfitting) and **deflated Sharpe (DSR)** — see below.

## Metrics
Classification (per killzone and overall), `eval/metrics.py`:
- **PR-AUC** (not ROC-AUC, under imbalance) with **by-day block-bootstrap CI** (fixed seed),
  **Brier** vs the base-rate constant predictor (`brier_base_rate = base·(1−base)`, useful only if
  `brier < brier_base_rate`), **ECE** + reliability diagram, **MCC** — computed as
  `matthews_corrcoef(y_bin, (p>0.5).astype(int))`, both sides in {0,1} (ROUND5 F4 fix).
Trading (cost-aware, `eval/costs.py` + `eval/backtest.py` — bar-level backtest executes at t+1,
cost per |Δposition|):
- **Expectancy** = hit_rate·avg_win − loss_rate·avg_loss (in R, per trade, **after** cost),
  hit rate, payoff ratio, max drawdown, Sharpe/Sortino; per-killzone and per-year breakdowns;
  trade count. `ret_R` is trade-signed — never multiply by position again (ROUND5 F1).
Overfitting (`eval/overfit.py`):
- **PBO via real CPCV** and **corrected DSR** — definitions and formulas below.
- Cost-sensitivity sweep; drop features that only help in-sample.

## PBO (probability of backtest overfitting) — `eval/overfit.py::pbo_from_returns`

Given the time-ordered WFO **block** return series (one series per fold), draw `n_configs` random
CPCV configurations: choose `n_test_blocks` of `n_blocks` blocks as OOS, purge from IS every block
within `embargo_blocks` (block-index distance ≈ time adjacency) of an OOS block
(`cpcv_partitions`, seeded + deduplicated, capped at C(n_blocks, k)). Per configuration compute
per-observation Sharpe `sr = mean(r)/std(r)` on the pooled IS and OOS returns (no √n scaling) for
each strategy; the **IS-best** strategy is the one with max IS Sharpe.

**PBO = fraction of configurations where the IS-best strategy's OOS Sharpe < reference**
(standard reference = 0, Bailey et al.: "the best in-sample performer fails out-of-sample").
Also reported: `n_configs` actually used, median OOS Sharpe, and the per-config arrays. A mapping
`{name: [block series, …]}` evaluates several strategy configurations at once. Pure noise gives
PBO ≈ 0.5; a real persistent edge gives PBO ≈ 0. Target: **PBO ≤ 0.10**.

## Corrected DSR (deflated Sharpe) — `eval/overfit.py::deflated_sharpe_corrected`

Per-observation Sharpe `SR = mean(r)/std(r)` — **no √n pre-scaling** (the variance formula already
carries 1/n; pre-scaling and then dividing by n again is the week-3 double-count artifact, F6).
With empirical skew γ₃ and Pearson kurtosis γ₄ of the pooled OOS return series (n = number of
return observations):

```
Var[SR] = var_sr · (1 − γ₃·SR + (γ₄−1)/4 · SR²) / n
SR*     = √Var[SR] · [ (1−γ)·Φ⁻¹(1−1/N) + γ·Φ⁻¹(1−1/(N·e)) ]     (γ = Euler–Mascheroni 0.5772…)
DSR     = Φ( (SR − SR*) / √Var[SR] )        = P(true SR > 0 | N trials searched)
```

`N` (`n_trials`) = number of strategy configurations actually searched (logged in the run
artifact) — **not** the number of overlapping WFO folds. Compute DSR on the **single pooled OOS
return series** and per killzone (`dsr_per_group`), and also at N=1 for reference. The legacy
`metrics.deflated_sharpe` (no benchmark term, √n double-count) is retained **only** behind the
explicit `artifact=True` flag, warns otherwise, and its value may be reported only under the key
`dsr_naive_artifact`. Week-3 recomputed honestly: DSR ≈ 0.76 at N=1, ≈ 0.03 at N=131 → no edge.
Target: **corrected DSR ≥ 0.95**.

## Cost model & sweep — `eval/costs.py`

Per-trade cost in R (spread + commission + slippage), applied as `cost_R · |Δpos|` exactly like
`eval/backtest.py:23` (at event level pass `dpos=pos.abs()` to charge once per round trip).
`ret_R` is trade-signed (`labels.py`: +2 TP / −1 SL) — the strategy P&L is
`ret_R.where(acted) − cost_R·|Δpos|`, never `pos·ret_R` (F1 sign bug).

```python
from sbdrl.eval.costs import cost_sweep_with_ci, DEFAULT_COST_GRID_R  # (0, 0.02, 0.05, 0.1, 0.2) R
rows = cost_sweep_with_ci(ret_R=oos_ret_R, pos=acted_pos, dpos=acted_pos.abs(), n_boot=2000, seed=42)
# rows[i] = {"cost_R", n_trades, cum_R, expectancy_R, expectancy_ci, expectancy_ci_lower, …, breakeven_cost_R}
```

**Call contract for `train.py`**: after the WFO loop, build the pooled OOS acted-rule series
(`oos_ret_R`, `acted_pos`, indexed by event timestamps), persist the per-event frame to
`runs/<run_id>/artifacts/oos_predictions.parquet`, and store `cost_sweep_with_ci(...)` as
`cost_sweep` plus `breakeven_cost_R` (= gross_R / Σ|Δpos|, the cost at which cum_R = 0) in
`metrics.json`. The default grid is `DEFAULT_COST_GRID_R` = `(0, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5,
0.75, 1.0)` R — **1.0 is the realistic per-killzone cost** when the sweep is run with
`cost_R_by_killzone=cost_model` (each grid value is then a multiplier on the per-killzone
base; gate v2 gates on the 1.0 row). **breakeven must be shown, not hidden** (week-3 breakeven
was ≈ 0.033R/trade → realistic costs flip cum_R negative).

## Bootstrap CIs — `eval/metrics.py`

`block_bootstrap_ci` / `block_bootstrap_stat_ci` / `expectancy_ci_by_day` resample **whole days**
(not events — intraday events are correlated), `n_boot=2000`, fixed `seed=42`, 95% percentile CI.
`classification_metrics_with_ci` adds `pr_auc_ci` / `pr_auc_ci_lower` to the pooled and
per-killzone classification metrics. Decisions use CI **lower bounds** only.

## metrics.json key contract (produced by `train.py`, consumed by `scripts/eval_gate.py`)

```jsonc
{
  "run_id": "…", "dataset_revision": "h0d4r1/SPX@<sha>", "git_sha": "…",
  "n_events": 3912, "n_folds": 131, "base_rate_win": 0.3254,
  "oos_classification": {"pr_auc": …, "pr_auc_ci": [lo, hi], "brier": …, "brier_base_rate": …,
                         "base_rate": …, "ece": …, "mcc": …},          // fixed MCC (F4)
  "per_killzone": {"SB_London": {"n": …, "base_rate": …, "pr_auc": …, "pr_auc_ci": [lo, hi],
                                 "pr_auc_ci_lower": lo, "brier": …, "ece": …, "mcc": …}, …},
  "overfit": {"pbo": …, "n_configs": …, "n_test_blocks": …, "embargo_blocks": …,
              "oos_sharpe_median": …,
              "dsr_corrected": …,          // pooled OOS, N = n_trials logged below
              "dsr_corrected_n1": …,       // same series at N=1
              "dsr_per_killzone": {"SB_AM": {"dsr": …, "sr": …, "n_obs": …}, …},
              "n_trials": …,               // configs actually searched — NOT the fold count
              "dsr_naive_artifact": …},    // legacy formula, artifact only (F6)
  "oos_trading": {"n": …, "n_trades": …, "cum_R": …, "expectancy_R": …, "hit_rate": …,
                  "payoff_ratio": …, "sharpe_per_trade": …, "max_drawdown_R": …},
  "acted_rule": {"n_trades": …, "act_rate": …, "n_events_oos": …, "sum_fold_n_act": …,
                 "aggregate_equals_sum_folds": true},  // conformal singleton {win} ∧ p̂_cal ≥ tuned p_thresh
  "tuning": {"mode": "pooled", "alpha": …, "p_thresh": …, "n_val_pooled": …,
             "val_act_rate": …, "val_coverage": …, "val_net_R": …, "constraints_met": …,
             "min_act_rate": 0.10, "coverage_band": [0.85, 0.95], "flat_mass": 0.0,
             "grid": [{alpha, p_thresh, act_rate, coverage, net_R, feasible}, …],  // week-5 (ROUND6)
             // week-7 (ROUND8, Mondrian): grid rows also carry coverage_per_group; plus
             "mondrian": true, "min_group_cal": 10,
             "val_coverage_per_group": {"SB_AM": …, …}, "groups_n_cal": {"SB_AM": …, …},
             "alpha_grid_extended": [0.25, 0.30, 0.35],  // [] unless coverage at the smallest
             "alpha_grid_max": 0.20,                    // grid alpha was still < band lower
             "grid": [{…, "coverage_per_group": {…}}, …],
             // W11 (w11-coverage): per-killzone alpha margin + optional ACI
             "alpha_margin": 0.05,                       // scalar or {killzone: margin}
             "alpha_eff_per_killzone": {"SB_AM": …, …, "default": …},  // max(alpha-margin, 0.02)
             "coverage_band_effective": [0.90, 1.0],    // band shifted by the margin
             "alpha_eff_min": 0.02,
             "adaptive_conformal": false, "aci": null,   // ACI record when enabled (val only)
             "grid": [{…, "coverage_per_group": {…}}, …]},
  "lgbm_tuning": {"criterion": "max pooled val PR-AUC (pooled purged val tails only, never OOS); "
                  "tie-break val net R @ p_cal>=0.5",
                  "selected": {num_leaves, min_data_in_leaf, …},   // week-6 (ROUND7) mini-grid
                  "selected_params": {…full effective LGBM params…},
                  "n_combos": 16, "n_val_pooled": …, "early_stopping_rounds": 50,
                  "grid": [{num_leaves, …, val_pr_auc, val_net_R, val_act_rate_p05, n_val_pooled}, …]},
  "oos_proba_nunique": …,        // week-6 (ROUND7) constant-model detector, pooled
  "n_constant_folds": …, "constant_model_folds": [fold, …],
  "cost_model": {"SB_AM": {"r_size_pt": …, "spread_pts": …, "cost_R": …}, …},  // W9-B features run
                  // (pipeline.py -> label_summary), copied here by the eval job; gate v2 reads it
                  // (or a --costs file) and gates on the cost_sweep row cost_R == 1.0 =
                  // multiplier 1.0 on this per-killzone model (ES: AM 0.112R / PM 0.125R /
                  // London 1.2R, sbdrl.eval.costs.ES_COST_MODEL_R); the eval job must compute
                  // cost_sweep with cost_R_by_killzone=cost_model over a grid containing 1.0
  "n_configs_effective": …,     // W11 gate v2: matrix size M = configs searched, logged for the
                  // DSR N=M check (overfit.n_trials is the legacy alias; the gate also accepts
                  // dsr_corrected_detail.pooled.n_trials)
  "killzone_filter": {"excluded": ["SB_London"], "source": "oos:…|metrics-rows", …},  // W13: set by
                  // scripts/eval_gate.py --exclude-killzones [--oos …] — the gate evaluated the
                  // FILTERED event set (AM/PM-only ES advisor, ROUND13)
  "holm_p_value": …,           // optional explicit one-sided p (expectancy>0 at gated cost) for
                  // --matrix Holm; else derived from the gated cost_sweep row's CI
  "cost_sweep": [{"cost_R": 0.1, "n_trades": …, "cum_R": …, "expectancy_R": …,
                  "expectancy_ci": [lo, hi], "expectancy_ci_lower": lo, …}, …],
  "breakeven_cost_R": …,
  "per_year": {"2012": {"n_trades": …, "cum_R": …, "expectancy_R": …}, …},
  "positive_year_fraction": …,                    // fraction of years with expectancy_R > 0
  "conformal_coverage_oos": …,                    // pooled OOS coverage (gate key; per-fold in folds[].coverage)
  "conformal_coverage_oos_per_killzone": {"SB_AM": …, "SB_London": …, "SB_PM": …},  // week-7 (ROUND8) Mondrian audit
  "conformal_alpha_eff_per_killzone": {"SB_AM": …, …, "default": …},   // W11: alpha_eff actually used per group
  "conformal_coverage_oos_by_year": {"2021": …, "2022": …, …},        // W11: regime-drift diagnostic
  "conformal_coverage_oos_per_killzone_by_year": {"SB_AM": {"2021": …, …}, …},  // W11 nested audit
  "calibration": {"requested": "isotonic", "tail": "val_expanding",             // week-7 (ROUND8)
                  "selected_counts": {"isotonic": …, "platt": …}},           // cal_method="auto" picks per fold on val Brier only
  "oos_reliability": [{"bin": …, "lo": …, "hi": …, "n": …, "mean_p": …, "frac_pos": …}, …],
  "folds": [{"fold": 0, "train": […], "test": […], "n_test": …, "alpha": …, "p_thresh": …,
             "alpha_eff_per_killzone": {"SB_AM": …, …} | null,        // W11: per-group alpha_eff used
             "act_rate": …, "n_act": …, "coverage": …, "cal_brier": …,
             "cal_brier_scope": "val_heldout",
             "coverage_per_killzone": {"SB_AM": …, …},                 // week-7 (ROUND8) per-fold Mondrian audit
             "cal_scope": "val_expanding", "cal_method": "isotonic", // week-7: calibrator fit on all
             "cal_n": …, "val_n": …,                                  // purged val up to this fold
             "proba_nunique": …, "proba_cal_nunique": …,     // week-6 (ROUND7) detector
             "constant_model": false, "warnings": [],          // ["CONSTANT_MODEL"] when constant
             "best_iteration": …,                               // trees used after early stopping
             …}]
}
```

## W15b additive sections (ADR-0012) — `ts_eval` / `meta_metrics`

Written by the Modal jobs `--job ts-eval` / `--job meta-train` into an existing run's
`metrics.json` as NEW sections (never overwriting existing keys; absent = not run, the gate
treats a missing key as not-gated, never as passed):

```jsonc
{
  "ts_eval": {                       // eval/ts_filters.py::run_ts_eval — TS filter baselines at
    "run_id": "…", "horizon": 60,    // confluence events ONLY (no standalone trading); all fits
    "n_events_oos": …, "n_acted_gbm": …, "n_filters_computed": …,   // strictly pre-event (bars < t)
    "comparison": {"pr_auc_oos": …,  // filter-invariant, reported once
                   "variants": {"gbm_act_only": {"pooled": {"n_trades", "precision",
                     "expectancy_R", "expectancy_ci", "cum_R", "hit_rate", "payoff_ratio",
                     "sharpe_per_trade"}, "per_killzone": {"SB_AM": {…}, …}},
                     "garch_highvol": {…}, "car_agree": {…}, "hmm_highvol": {…},
                     "all_three": {…}}}}},   // expectancy net of realistic per-kz cost (×1.0)
  "meta_metrics": {                  // meta.py::run_meta_train — ADR-0002 filter/sizer on frozen
    "ppo": {"run_id": "<base>-meta-ppo", "base_run_id": "…", "algo": "ppo",   // signals; meta acts
             "size_cap_R": 2.0, "action_sizes_R": [0, 0.5, 1, 2],              // ONLY on the OOS
             "action_distribution_oos": {"0": …, "1": …, "2": …, "3": …},     // acted set
             "n_train_events": …, "oos_comparison": {"pr_auc_oos": …, "variants":
               {"gbm_act_only": {…}, "meta_acted": {…}}}}                      // sized, cost×size
  }
}
```
Artifacts: `artifacts/ts_filters.parquet`, `artifacts/ts_eval_summary.json`, and
`runs/<run_id>-meta-<algo>/artifacts/oos_predictions.parquet` (adds `meta_action` + `size`; `act`/
`pos` set by the meta — gate-compatible via `--job eval --run-id <run_id>-meta-<algo>`).

## W16 additive sections (ADR-0013) — 1h TS-bias filter arms + `ts_arms`

Two new CPU jobs, additive on the W15b ones (`ts-eval` / `meta-train` untouched):

- `--job ts-bias --symbol ES --dataset syncster-data/historical-market-data
  [--features-file features_ES.parquet] [--refit-sessions 5] [--max-blocks 500]`
  (`eval/ts_bias.py::run_ts_bias_features`, 3600 s cap, CPU): resamples the cached 1m
  features parquet to **NY-hour-aligned 1h blocks** (UTC index -> America/New_York ->
  `resample("1h", closed="left", label="left")` on the tz-aware index so DST is handled by
  the IANA tz; empty overnight/weekend bins dropped; stored back in UTC), then computes the
  expanding per-block bias table (`expanding_bias_table`: refit at the first block of every
  `refit_sessions` sessions, expanding window capped at `max_blocks` closed blocks, fits use
  ONLY blocks with label strictly before the refit block's open; per fit: ADF/KPSS -> d in
  {0,1}, ARIMA(p,d,q) p,q in {0,1,2} by min AIC / BIC tie-break (pinned statsmodels) ->
  `bias_1h_sign` = sign of the 1-block return forecast + `bias_1h_strength`, GARCH(1,1) vs
  EGARCH(1,1) by AIC (hand-rolled MLE on pinned scipy, GARCH reuses
  `ts_filters.garch11_fit_predict`) -> `garch_sigma_fc` + `vol_regime` (high/low vs the
  model's unconditional sigma), HAR-RV(1,5,22) cross-check, audit columns
  `arima_order/aic/bic/d`, `garch_aic/model`). The bias frame is merged onto the 1m index
  with `shift(1)` + `merge_asof(direction="backward")` — the identical causal contract as
  `temporal.add_htf_context`: a 1m bar `t` carries the bias of the last 1h block that
  closed at or before `t`. Writes `/data/processed/features_<sym>_h1.parquet` (features +
  `h1_bias`, `h1_bias_conf`, `h1_vol_regime`, `h1_garch_sigma_fc`, `h1_har_rv_fc`, audit
  `h1_*` columns), `/data/processed/ts_bias_1h_<sym>.parquet` (per-block frame) and
  `/runs/ts_bias_summary_<sym>.json`. (Image note: the job runs on TRAIN_IMAGE, not
  BASE_IMAGE, because statsmodels is pinned in the image-train section of
  requirements-modal.txt; the job itself is CPU-only.)
- `--job ts-arms --run-id <id> --symbol ES [--features-file features_ES_h1.parquet]
  [--arms none,same,opp] [--mindol-r 2.0]` (`eval/ts_bias.py::run_ts_arms`, 1800 s, CPU):
  applies the 3 pre-registered arms to the run's **frozen** OOS act rule — `none` = identity,
  `same` = `act AND sign(h1_bias) == direction`, `opp` = `act AND sign == -direction`
  (sanity control) — plus the `mindol<k>` arms (`act AND opposing-DoL distance at entry >=
  mindol_r`, entry-time `dist_dol_*_R`), writing gate-compatible
  `artifacts/oos_predictions_bias_<arm>.parquet` and
  `artifacts/oos_predictions_mindol<k>_bias_<arm>.parquet` (same schema, `act` AND-ed) plus
  `artifacts/ts_arms_summary.json`, and merging a `ts_arms` section into the run's
  `metrics.json` (existing keys untouched):

```jsonc
{
  "ts_arms": {                       // eval/ts_bias.py::run_ts_arms — deterministic post-hoc
    "run_id": "…", "arms": ["none","same","opp"], "mindol_r": 2.0,
    "n_bias_nan_at_events": …,      // events before the first closed block (sign 0 -> excluded
                                     // from same/opp, kept in none)
    "counts": {"n_events": …, "n_acted_base": …,
               "arms": {"none": {"n_rows": …, "n_acted": …},
                        "same": {…}, "opp": {…},
                        "mindol20_none": {…}, "mindol20_same": {…}, "mindol20_opp": {…}}}}
  }
}
```

Gate each arm through the existing `--oos` path (same as the W13 killzone filter):
`PYTHONPATH=src python scripts/eval_gate.py runs/<run_id>/metrics.json --profile v2
--exclude-killzones SB_London --oos runs/<run_id>/artifacts/oos_predictions_bias_same.parquet`
(and `_bias_opp`, `oos_predictions_mindol20_bias_*`). The bias is a **filter on the frozen
GBM act rule, never a co-signal** (ADR-0002); arms and the mindol threshold are
pre-registered and counted in the Holm ledger (N = M = 36/42, W16.md §5.2). No standalone
trading. Causality is enforced by 1h-granularity future-mutation tests + DST known answers
(`tests/test_ts_bias.py`).

## W20 additive sections (ADR-0015) — owner spec levers: `kz_control`, `gap930`, `--fill-prob`

Two new CPU jobs (BASE_IMAGE, 1800 s caps), additive on all previous ones (none modified), plus a
gate flag. All default-off / byte-identical unless invoked (ADR-0015):

- `--job kz-control --run-id <id> --symbol ES [--labels-file labels_ES_kzall.parquet]`
  (`eval/kz_control.py::run_kz_control`, CPU): the **killzone control** (spec Part C-2). Joins the
  run's `artifacts/oos_predictions.parquet` to the **all-day** label file
  `labels_<SYM>_kzall.parquet` (the `kzall` variant, `killzone=None`, from
  `--job features --variants`) by `event_time`, masks events by **NY time of day**
  (03-04 / 10-11 / 14-15, IANA tz — `in_sb_window_mask`), and computes gate-style metrics per arm
  (the `--oos` machinery: cost sweep at the run's per-killzone realistic cost + day-block bootstrap
  CIs) for acts INSIDE vs OUTSIDE the SB windows. Writes gate-compatible
  `artifacts/oos_predictions_kz_{inside,outside}.parquet` (same schema + `in_sb_window`),
  `artifacts/kz_control_summary.json`, and merges a `kz_control` section into the run's
  `metrics.json` (existing keys untouched):

```jsonc
{
  "kz_control": {                  // eval/kz_control.py::run_kz_control — inside-vs-outside arms
    "run_id": "…", "labels_path": "…labels_ES_kzall.parquet",
    "join": "oos_predictions.parquet joined to the all-day (kzall) label file by event_time",
    "window_mask": {"killzones_ny": {"SB_London": [3, 4], "SB_AM": [10, 11], "SB_PM": [14, 15]},
                    "rule": "event_time NY time-of-day inside any SB window (start <= hour < end)"},
    "arms": {"inside":  {"n_events": …, "n_acted": …, "act_rate": …,
                         "parquet": "artifacts/oos_predictions_kz_inside.parquet",
                         "cost_sweep": […], "realistic_cost_row": {…cost_R == 1.0…},
                         "oos_trading_gross": {…}},
             "outside": {…same…}}}
  }
}
```

  Gate an arm: `PYTHONPATH=src python scripts/eval_gate.py runs/<run_id>/metrics.json
  --profile v2 --oos runs/<run_id>/artifacts/oos_predictions_kz_inside.parquet`.
  Interpretation: inside arm clears and outside does not → the time constraint adds genuine edge
  (falsifiability). Needs a run trained on the `kzall` labels for a non-empty outside arm.
- `--job gap930 --symbol ES [--dataset syncster-data/historical-market-data] [--gap-years 2016,…]`
  (`eval/gap930.py::run_gap930`, CPU): the **9:30 opening-gap claim** (spec Part A/B-3/C-1),
  standalone — NO trading, no labels, no model. Per NY session: `open930` = open of the first
  bar with NY time >= 09:30; `gap = open930 − prev_close` with **prev_close = the prior NY
  session's last 1m bar close** (documented choice — covers both the 16:00-close and
  17:00-settle readings on the 1m frame); CE = `prev_close + 0.5·gap`; touched = any bar with NY
  time in [09:30, 10:00] touches the CE. Per "large" threshold (top-quartile |gap|;
  |gap| >= k·ATR(14) at 09:30 for k in {0.25, 0.5, 1.0}) the hit-rate of "CE touched by 10:00"
  with a **Wilson 95% CI**, plus the ~70% claim verdict. Writes `/runs/gap930_<SYM>.json`:

```jsonc
{
  "symbol": "ES", "n_sessions": …, "prev_close_choice": "prior NY session's last 1m bar close",
  "open_choice": "first bar with NY time >= 09:30", "ce_definition": "prev_close + 0.5*gap",
  "touch_window": "NY time in [09:30, 10:00] inclusive",
  "gap_stats": {"mean_abs": …, "q75": …, …},
  "thresholds": {"top_quartile_abs_gap": {"n_sessions": …, "n_touched": …, "hit_rate": …,
                  "ci95_lower": …, "ci95_upper": …}, "abs_gap_ge_0.25_atr": {…}, …},
  "claim_70pct_by_1000": {"text": "large 09:30 NY gap vs prior settlement -> 50% CE touched by
    10:00 NY ~70%", "per_threshold_vs_0.70": {…}}
}
```
- `--fill-prob P` (gate flag, default **1.0 = off = byte-identical**): on the `--oos` recompute
  path only, applies the **limit-fill probability EV haircut** (`sbdrl.eval.costs` `p_fill`, spec
  Part B-7): every acted retrace/limit entry's net is scaled by `P` (`strat = P·(ret − cost·|dpos|)`;
  a limit order that fills with probability `P` realizes `P`× net — the spread is paid only on a
  fill). Threaded through `cost_sweep_with_ci` rows, the per-kz bootstrap CIs, the sized advisory,
  and the gross `per_year`/`oos_trading` series; the filtered metrics get a `fill_prob` stamp and
  a note. Example: `python scripts/eval_gate.py runs/<run_id>/metrics.json --profile v2 --oos
  runs/<run_id>/artifacts/oos_predictions.parquet --fill-prob 0.8`. In code:
  `cost_sweep_with_ci(ret_R, pos, dpos=pos.abs(), p_fill=0.8)` (`p_fill=None`/1.0 = unchanged).

W20 label-variant axes (all off by default; see docs/features.md §Labels and ADR-0015):
`kzall` (all-day, killzone=None), `dr<pts>`/`drw<pts>` (`dolrange`: DOL pool RANGE ≥ k points,
spec 2.2 — corrects the failed W16 `mindol` distance axis; combos `w45_slsweep_tpdol_dr10` /
`w60_slsweep_tpdol_dr10`), `etick<n>` (`tick<n>` limit entry at FVG edge + n ticks), `ote62`/
`ote705`/`ote79` (fib entries, OTE window 08:30-11:00 NY), `fvgbody`/`fvgwick` (body-close vs wick
invalidation, spec 2.3). Emitted by `--job features --variants` like the other axes.

## Act rule (week-5, ROUND6 diagnosis items 1+2)

- **One rule, identical per fold and in the aggregate:** act iff the conformal set is the singleton
  `{win}` **and** `p̂_cal ≥ p_thresh` (`train.py::act_rule`). The aggregate metrics reuse the per-event
  act flags, so with **disjoint test windows** (`step == test_size`) `oos_trading.n_trades ==
  n_acted_trades == Σ folds[].n_act` exactly — asserted by `tests/test_train.py`
  (`aggregate_equals_sum_folds`). With overlapping windows (step < test) the aggregate counts each
  event once (last writer wins) while folds double-count it; both numbers are reported.
- **(α, p_thresh) tuned ONCE on the POOLED purged/embargoed val tails of all folds**
  (`tune_mode="pooled"`, default). Per-fold tuning on a ~20–40-event tail picks extremes and the
  singleton rule never fires (gbm-v3: **0/858 events acted**). Feasibility filter on the pooled val:
  `val act_rate ≥ min_act_rate` (default **0.10** — aim ≥ 10% of events acted; **W13: raise it,
  e.g. `--min-act-rate 0.30` on `sbdrl train` / the Modal train job, to target the gate's
  n_trades ≥ 300 acted-trade floor**) **and** `val coverage ∈
  coverage_band` (default **[0.85, 0.95]**); objective = cost-aware net R on the pooled val tail;
  tie-break = fewer trades. If no grid point is feasible, fall back to max net R and record
  `constraints_met: false` (never silently relax the coverage band). `tune_mode="per_fold"` keeps the
  week-4 behavior. The chosen pair + full grid are recorded in `config.json` (`tuned_alpha`,
  `tuned_p_thresh`, `tuning`) and `metrics.json["tuning"]`.
- **Calibration honesty:** isotonic (default) or Platt-on-logit (`cal_method="isotonic"|"platt"|"auto"`;
  `"auto"` fits both and picks per fold on **val Brier only**). Week-7 (ROUND8): the calibrator is
  fit on the **expanding val tail** — all purged val events up to the fold (pooled last-slices of
  WFO windows 0..wi, each held out from its own window's model), not just the last slice — while
  `cal_brier` stays on the fold's held-out tail (`cal_brier_scope: "val_heldout"`,
  `cal_scope: "val_expanding"`, `cal_n`/`val_n` recorded) — not the in-sample 0.0 fingerprint;
  OOS reliability curve (`oos_reliability`) + ECE + Brier vs base-rate on the pooled OOS calibrated
  proba. At n=858 week-4 was overconfident (Brier 0.264 > base 0.240), so GBM defaults are
  regularized — and **fold-size-aware since week-6 (ROUND7)**: train folds carry only 35–56 events,
  so `min_data_in_leaf=50` forbade every split (constant-0.5 model, gbm-v4 root cause). Defaults
  are now `min_data_in_leaf=10`, `num_leaves=7`, `lambda_l1=0.1`, `lambda_l2=1.0`,
  `feature_fraction=0.8`, `bagging 0.8/1`, `n_estimators=400` as a cap with **early stopping
  (50 rounds) on the purged/embargoed val tail** (`DEFAULT_LGBM_PARAMS` in `models/gbm.py`).
  A 16-combo mini-grid (`LGBM_PARAM_GRID`) is selected once per run on the **pooled val tails only**
  by val PR-AUC (tie-break val net R) — never on OOS; chosen combo + grid recorded under
  `lgbm_tuning` in config.json/metrics.json; `lgbm_params` pins override the grid. With a
  non-constant model the tuned `(alpha, p_thresh)` should satisfy `val_act_rate ≥ min_act_rate`
  whenever a feasible grid point exists (`constraints_met: true`); otherwise the fallback records
  `constraints_met: false` (never silently relaxing the coverage band).
- **Constant-model detector (week-6, ROUND7):** after each fold, a constant OOS proba
  (`nunique ≤ 1`) logs `CONSTANT_MODEL` in the fold row (`warnings`, `constant_model: true`) and
  warns; pooled `oos_proba_nunique` / `n_constant_folds` / `constant_model_folds` are reported in
  metrics.json. A run with `n_constant_folds > 0` has folds where the "model" is just the base rate —
  do not read PR-AUC there as edge. Tests: non-informative features → warning; informative → none;
  sparse (~60 events/fold) strong signal → `oos_proba_nunique > 5`, PR-AUC > 0.8.
- **Conformal:** 3-class sets over `{loss, flat, win}` with an explicit `flat_mass` knob (default 0.0,
  recorded in `config.json`; the silent `1e-6` is gone). Week-7 (ROUND8, `mondrian=True` default):
  the quantiles are **per killzone** (Mondrian) on the pooled purged val tails
  (`models/calibration.py::MondrianConformalAdvisor`; events carry `killzone`), so coverage is
  honest within each killzone — gbm-v5-w45's single pooled quantile under-covered OOS at 0.68.
  Feasibility on the pooled val additionally requires every group with ≥ `min_group_cal` (default 10)
  pooled val events to have per-group coverage in the band; if coverage at the smallest grid alpha is
  still below the band lower bound, the alpha grid is extended up to 0.35 and recorded
  (`tuning.alpha_grid_extended`). OOS coverage is reported per fold (`folds[].coverage` +
  `folds[].coverage_per_killzone`), per killzone (`conformal_coverage_oos_per_killzone`) and pooled
  (`conformal_coverage_oos`, gate check #11) and must stay in [0.85, 0.95].
- **W11 (ROUND12 follow-up, `w11-coverage`): OOS under-coverage fix.** ROUND12 ES runs still showed
  pooled OOS coverage 0.72–0.77 < 0.85 even with Mondrian quantiles — exchangeability is violated
  OOS by regime shifts between the pooled val tails and the test windows. Three additions:
  - **Per-killzone alpha margin** (`train_advisor(alpha_margin=0.05)` default, scalar or
    `{killzone: margin}` dict): each group's quantile is fit at
    `alpha_eff = max(alpha - margin, ALPHA_EFF_MIN=0.02)` on the pooled val tails (target per-group
    val coverage `1 - alpha + margin`); the per-killzone `alpha_eff` is recorded in
    `tuning.alpha_eff_per_killzone` / `conformal_alpha_eff_per_killzone` / `folds[].alpha_eff_per_killzone`
    / `config.json`, and the tuner feasibility band shifts by the margin (`tuning.coverage_band_effective`).
  - **Optional ACI** (`adaptive_conformal=True`, default OFF; step `aci_gamma=0.02`): per-group
    quantiles refined online over the pooled val tail in time order
    (`q <- clip(q + gamma*(err - alpha_eff_g), 0, 1)`; val events only, never OOS labels), record in
    `tuning.aci`.
  - **Coverage-by-year drift diagnostics**: `conformal_coverage_oos_by_year` and
    `conformal_coverage_oos_per_killzone_by_year` (killzone → year → coverage) — drift across years
    is the visible signature of the val→OOS exchangeability violation.
  - **ECE / Platt-auto audit**: `calibration.selected_counts` reports per-fold isotonic-vs-Platt picks
    under `cal_method="auto"` (val Brier only). On the synthetic n≈600 run (expanding tail cal_n
    40–280) auto picked isotonic 7/7 folds — the expanding val tail already prevents isotonic
    overfitting; the residual ECE 0.05–0.09 there is label noise (Platt-only: Brier 0.107 vs 0.111 but
    ECE 0.097 vs 0.088). More val data (expanding tail) is the fix for ECE, not a simpler
    calibrator; `auto` remains the fallback for small/step-like tails.

`evals/baseline.json` wraps the same object under `"metrics"` plus an `"unavailable"` map
(`{"<dotted.path or glob>": "reason"}`) for fields a run could not produce — the gate prints the
reason on the FAIL line. **A missing key is an explicit FAIL, never a pass.**

## Edge gate — `scripts/eval_gate.py` (profiles v1 / v2 / v3 / v4 / v5)

```
PYTHONPATH=src python scripts/eval_gate.py runs/<run_id>/metrics.json                 # default profile v1
PYTHONPATH=src python scripts/eval_gate.py runs/<run_id>/metrics.json --profile v2 --costs evals/es_costs.json
PYTHONPATH=src python scripts/eval_gate.py runs/<run_id>/metrics.json --profile v2 --costs evals/es_costs.json \
    --exclude-killzones SB_London --oos runs/<run_id>/artifacts/oos_predictions.parquet   # W13 AM/PM-only ES gate
PYTHONPATH=src python scripts/eval_gate.py runs/<run_id>/metrics.json --profile v4 \
    --exclude-killzones SB_London --oos runs/<run_id>/artifacts/oos_predictions.parquet   # W42: v2 + three-valued per-kz (ADR-0016)
PYTHONPATH=src python scripts/eval_gate.py runs/<run_id>/metrics.json --profile v5 \
    --exclude-killzones SB_London --oos runs/<run_id>/artifacts/oos_predictions.parquet   # W44: v4 + trading ext on SIZED rows (ADR-0017)
PYTHONPATH=src python scripts/eval_gate.py --matrix matrix.json --profile v2             # matrix + Holm
```

Exit 0 = PASS, 1 = FAIL with a readable per-check report, 2 = unreadable input. A missing key is
an explicit FAIL, never a pass. **v1 is the default and is byte-for-byte the ROUND5 gate** so
all existing evals stay comparable; **v2 is the pre-registered ROUND11_next-phase §5 Tier-1
gate** (W11-gate); **v3** = v2 + the additive W40 trading-metric gates; **v4** (W42, ADR-0016) = v2
with a **three-valued per-killzone expectancy verdict** (see below); **v5** (W44, ADR-0017) = v4 +
the trading ext, re-run on the **sized** rows (see below). v1/v2/v3/v4 output is unchanged by
v5. **Promotion policy: unchanged** — the CI `model-eval-gate` job still runs the default (v1) gate on
`evals/baseline.json`, and promoting a run still requires the **v2** gate (ROUND31 §5: "v2 stays the
promotion gate"; `evals/README.md`). v4 and v5 are reported **alongside** v2 in future waves, never
instead of it.

### Profile v1 (ROUND5 P1, default — unchanged)

All of the following must hold on the pooled OOS set of the pinned dataset:

| # | Check | Threshold |
|---|---|---|
| 1 | `overfit.pbo` (CPCV) | ≤ 0.10 |
| 2 | `overfit.dsr_corrected` (pooled OOS, N = logged trials) | ≥ 0.95 |
| 3 | `oos_classification.pr_auc` (pooled OOS) | ≥ 0.36 |
| 4 | `per_killzone.<kz>.pr_auc_ci_lower` in **every** killzone | > 0.325 (base rate) |
| 5 | `oos_classification.mcc` (fixed label) | ≥ 0.05 |
| 6 | `cost_sweep` @ 0.1R: `expectancy_R` / `expectancy_ci_lower` | ≥ 0.05R / > 0 |
| 7 | `n_trades` (acted rule) | ≥ 300 |
| 8 | `positive_year_fraction` | ≥ 0.70 |
| 9 | `oos_classification.ece` | ≤ 0.05 |
| 10 | `oos_classification.brier` | ≤ 0.2195 (= base·(1−base) at base 0.3254) |
| 11 | `conformal_coverage_oos` at α=0.10 | ∈ [0.85, 0.95] |

### Profile v2 (ROUND11_next-phase §5 Tier-1, `--profile v2`)

Differences vs v1 (everything else identical: PBO ≤ 0.10 primary, MCC ≥ 0.05, ECE ≤ 0.05,
pooled coverage ∈ [0.85, 0.95], n_trades ≥ 300, missing key = FAIL):

| # | Check | Threshold v2 |
|---|---|---|
| 1 | pooled PR-AUC **CI lower** (`pooled_oos_pr_auc_ci[0]` / `oos_classification.pr_auc_ci[0]`) | > pooled `base_rate` (not the fixed 0.36/0.325) |
| 2 | `per_killzone.<kz>.pr_auc_ci_lower` > max(0.325, kz `base_rate`) | in **≥ 2 of 3** killzones (≥ 2/3 of those present) |
| 3 | `cost_sweep` row **cost_R = 1.0** (multiplier on `cost_model` = realistic per-killzone cost): `expectancy_R` / `expectancy_ci_lower` | ≥ 0.05R / > 0 |
| 4 | `n_trades` at that row | ≥ 300 |
| 5 | `overfit.pbo` | ≤ 0.10 primary / ≤ 0.35 matrix (matrix mode) |
| 6 | `overfit.dsr_corrected` **with N = M logged** (`n_configs_effective` / `overfit.n_trials` / `dsr_corrected_detail.pooled.n_trials`) | ≥ 0.90; missing N = FAIL |
| 7 | `oos_classification.mcc` | ≥ 0.05 |
| 8 | `oos_classification.ece` | ≤ 0.05 |
| 9 | `oos_classification.brier` | < `brier_base_rate` (dynamic; fallback base·(1−base)) |
| 10 | `conformal_coverage_oos` **and** `conformal_coverage_oos_per_killzone.<kz>` | ∈ [0.85, 0.95] each |
| 11 | `positive_year_fraction` | ≥ 0.60 (was 0.70) |
| 12 | `breakeven_cost_R` (top-level or `cost_sweep[0].breakeven_cost_R`) | ≥ 0.20R |
| 13 | `n_constant_folds` / `n_folds` | < 50% of folds |
| 14 | W13: `per_kz_expectancy.<kz>@1.0R` — per-killzone `expectancy_R` **and** `expectancy_ci_lower` on the `cost_sweep[1.0]` realistic-cost row's `per_killzone` breakdown | each: exp ≥ 0.05R **and** CI lower > 0 (v4/ADR-0016: PASS/FAIL/**INSUFFICIENT** when `n_kz < 40`) |
| 15 | W13: summary `per_kz_expectancy>=2/3` | ≥ 2/3 of the killzones present (after `--exclude-killzones`) pass #14 (v4: `#PASS/(#PASS+#FAIL) ≥ 2/3` with ≥ 1 PASS — INSUFFICIENT excluded from both terms) |

#### W13 killzone filter — `--exclude-killzones` / `--oos` (ROUND13, AM/PM-only ES advisor)

ROUND13 evidence net of the realistic per-killzone ES cost: AM +0.268R (n=84, CI
−0.012..+0.506), PM +0.158R (n=38), **London −1.040R (n=79, CI significantly negative —
1.2R spread cost)**. The advisor is therefore killzone-filtered (AM/PM) and the gate
must be able to evaluate the filtered advisor. `--exclude-killzones SB_London`
(comma list, default empty) makes the cost sweep / expectancy / n_trades /
positive-year checks run on the **filtered event set**:

- with `--oos runs/<run_id>/artifacts/oos_predictions.parquet`, the gate recomputes
  `cost_sweep` (same grid as the run, per-killzone multiplier costs, plus a per-killzone
  by-day bootstrap CI at the `cost_R == 1.0` realistic-cost row), `per_killzone`
  classification, `per_year` / `positive_year_fraction`, `acted_rule` / `oos_trading`,
  and stamps `metrics["killzone_filter"]` — using the same `sbdrl.eval.costs` /
  `sbdrl.eval.metrics` implementations as the eval job (event level: `dpos=|pos|`, one
  round trip per acted event). This path lazily imports pandas/numpy and the repo `src/`
  (added to `sys.path` automatically); the default path stays pure stdlib for CI;
- without `--oos`, the gate filters the `per_killzone` dict and each `cost_sweep` row's
  `per_killzone` breakdown, re-aggregating the pooled `n_trades` / `cum_R` /
  `expectancy_R` / `hit_rate` from the remaining killzones (n_trades-weighted). Pooled CIs
  and `per_year` are **not** recomputable from rows alone — the printed `[note]` says so;
  use `--oos` for the exact filtered recompute.

Checks #2 (per-kz PR-AUC CI) and #14/#15 (per-kz expectancy at realistic cost) then run
on the killzones that remain after the filter — e.g. with `--exclude-killzones
SB_London`, #15 needs 2/2 of {AM, PM}. A missing per-kz breakdown on the realistic-cost
row (or a missing per-kz CI) is an explicit FAIL, never a pass.

**W13 fix in the eval job** (`modal_app/app.py::evaluate`): the cost sweep now passes
`dpos=acted["pos"].abs()` at event level (one round trip per acted event, per the cost
contract above) — previously the default `|Δpos|` charged cost only on position
transitions within the acted frame.

**Per-killzone realistic cost.** v2 reads the per-killzone `cost_model` from
`metrics.json["cost_model"]` (the features run writes it via
`pipeline.py` → `label_summary["cost_model"] = {kz: {r_size_pt, spread_pts, cost_R}}`;
the eval job copies it into metrics) or from a `--costs` JSON file (plain `{kz: cost_R}`,
a summary with a `cost_model` key, or `{"cost_R_by_killzone": {…}}`). The eval job must run
the cost sweep with `cost_R_by_killzone=cost_model` over a grid containing 1.0
(`DEFAULT_COST_GRID_R` does): **each sweep `cost_R` is then a multiplier on the per-killzone
base cost, so the row `cost_R == 1.0` is the realistic per-killzone cost** and that is the row
v2 gates on (ES futures, `sbdrl.eval.costs.ES_COST_MODEL_R`: AM 0.112R, PM 0.125R,
London 1.2R). `sbdrl.eval.costs.cost_R_map` / `blended_cost_R` normalize and pool the model.

**W19 pooled multi-symbol cost contract (ADR-0014).** Pooled runs (`--job features-pool` →
`features_pool_<suffix>.parquet` / `labels_pool_<suffix>.parquet`, trained with `--symbol POOL`)
price each OOS row at its own symbol's realistic cost: the pool job writes
`runs/features_label_summary_POOL.json` with `cost_model = {SYM: {kz: {r_size_pt, spread_pts,
cost_R}}}` (the per-symbol models merged under each symbol, `cost_model_kind:
"pooled_by_symbol"`); the eval job with `--symbol POOL` copies it into
`metrics.json["cost_model"]` (nested form preserved, plus normalized `cost_model_pooled =
{SYM: {kz: cost_R}}`). The OOS parquet carries a `symbol` column, and
`cost_sweep` / `cost_sweep_with_ci` accept `symbol=` + `cost_R_by_symbol_killzone=pool` — the
per-event base cost is then `pool[symbol][killzone]` per row (missing pair → multiplier default
1.0) and each grid value stays a multiplier, so the `cost_R == 1.0` row is the realistic POOLED
cost. `is_pooled_cost_model` / `pooled_cost_R_map` / `symbol_killzone_cost_series`
(`sbdrl.eval.costs`) implement the shape detection/normalization; `cost_R_map` returns `{}` for a
pooled model, so **single-symbol behavior is unchanged**. Gate v2 `--oos` on a pooled run
(parquet has `symbol` + pooled cost model) recomputes the sweep, the per-killzone bootstrap CI at
the 1.0 row, and the sized advisory with the per-row (symbol, killzone) cost, and stamps
`metrics["killzone_filter"]["pooled_cost_model"] = true` + `symbols_present`; the v2
`cost_model_covers_killzones` check unions the per-symbol killzones. Usage:
`PYTHONPATH=src .venv/bin/python scripts/eval_gate.py runs/<run_id>/metrics.json --profile v2
--exclude-killzones SB_London --oos runs/<run_id>/artifacts/oos_predictions.parquet`.

**DSR with N = M.** The eval job writes `n_configs_effective` = the number of configurations
searched in the matrix (M) into metrics.json; the gate reads N from `n_configs_effective` →
`overfit.n_trials` → `n_trials` → `dsr_corrected_detail.pooled.n_trials` and requires it logged
(v2 check #6). In `--matrix` mode every run's logged N must equal M (the matrix file's
`"n_trials"` overrides M = len(runs)).

### Profile v4 (W42, ADR-0016) — three-valued per-killzone expectancy verdict

Motivation (eval-threshold change → ADR-0016 per AGENTS.md §4): the champion scores v2-excl-London
18/21, and one of the three failures is `per_kz_expectancy.SB_PM@1.0R` with point **+0.069R ≥ 0.05R but
`expectancy_ci_lower = −0.612` over n=30 acted PM trades** — the day-block bootstrap CI half-width
(~0.6–0.8R) is 2–10× the point estimate (Bailey–López de Prado MinTRL power wall;
`docs/research/council-critique-2026-12-19.md` §1). At that n the CI cannot resolve the point estimate
in either direction, so a FAIL there is statistically meaningless — a power wall, not evidence of no
edge. **v4 = the v2 check set** (all 21 checks identical, same names/thresholds/details) with ONLY the W13
per-killzone expectancy block (#14/#15) switched to a three-valued verdict:

- `per_kz_expectancy.<kz>@1.0R` emits **PASS / FAIL / INSUFFICIENT**, where **INSUFFICIENT** means
  the killzone's acted `n_kz` on the filtered OOS set (`cost_sweep[1.0].per_killzone.<kz>.n_trades`)
  is **< `MIN_N_KZ = 40`** and both `expectancy_R` and `expectancy_ci_lower` are present. Missing
  values stay an explicit FAIL (never a pass, never INSUFFICIENT).
- INSUFFICIENT is **reported but NOT gating**: printed as `[INSUFFICIENT] …`, excluded from the exit
  code.
- Summary `per_kz_expectancy>=2/3` in v4 = **`#PASS / (#PASS + #FAIL) ≥ 2/3` AND `#PASS ≥ 1`** —
  INSUFFICIENT killzones are excluded from **both** terms. With 2 killzones (London excluded) and PM
  INSUFFICIENT, AM PASS gives 1/1 = 100% ≥ 2/3 → PASS: a low-n killzone is **"not gating", not
  "passing"**. If every killzone is INSUFFICIENT (#PASS = 0) the summary FAILs.
- The RESULT line for v4 counts only PASS/FAIL checks (`x/y checks passed`) and appends
  `; k INSUFFICIENT reported separately (not gating, ADR-0016)`.
- `v4` is accepted everywhere profiles are parsed: `evaluate()`, `run_p_value` (gated row
  `cost_R == 1.0` like v3), `--matrix` (DSR N=M check + per-run INSUFFICIENT line), `--profile` choices.

**`MIN_N_KZ = 40` rationale (pre-registered in ADR-0016):** the repo already refuses a per-killzone
classification CI at n ≤ 30 (`_recompute_from_oos`), so 40 is the smallest floor above it — the trading
verdict abstains on samples comparable to where the classification verdict already abstains; with ~1
acted trade/day/killzone, n_kz ≈ the number of day-blocks, and below ~40 blocks the percentile block
bootstrap undercovers (SSRN 2507040) and cannot resolve the point estimate either way (champion PM:
n=30, half-width ~0.68R vs point +0.069R); 40 is far below the champion AM n=247, which resolves
(ci_lo +0.014). The critique's pre-registered n_min=50 was considered; 40 is adopted and both values are
recorded in the ADR. v1/v2/v3 are byte-identical (golden tests in `tests/test_eval_gate.py`); v4 is
reported alongside v2, and **promotion still requires v2** (`evals/baseline.json` policy).

### Profile v5 (W44, ADR-0017) — v4 checks re-run on SIZED returns (`ret_R*size`)

Motivation (eval-threshold/contract change → ADR-0017): W15-a3 (ADR-0011) sizing writes a causal
`size` column and the `--oos` recompute already emitted sized advisory keys
(`cost_sweep_sized` / `oos_trading_sized`), but the gated rows stayed unit-size, so sizing could
never affect a gate. W40's `kelly_p` shrank because the **pooled** val payoff b=0.557 blends TP/SL
outcomes; the per-event `b_e = min(dist_dol_R, 2.0)` may fix the Kelly sign per event
(`docs/research/sizing-risk-news-2026-12-19.md` §1.0) — testable only if sized returns are
**gateable**. **v5 = the v4 check set + the W40 trading-ext gates, with every trading quantity
read from the sized recompute**:

- when the `--oos` parquet has a `size` column, the recompute also emits
  `trading_metrics_ext_sized`, `per_year_sized`, `positive_year_fraction_sized`,
  `acted_rule_sized` (adds `n_trades_sized` = acted rows with size>0) alongside
  `cost_sweep_sized` / `oos_trading_sized`, and keeps the unit rows under `*_unit`
  (`cost_sweep_unit`, `oos_trading_unit`, `trading_metrics_ext_unit`, `per_year_unit`, …).
  `_sized_view(metrics)` re-points the trading keys at the sized blocks (incl.
  `breakeven_cost_R` ← the sized sweep's own breakeven multiplier); `evaluate(profile="v5")` =
  `_evaluate_v2(view, three_valued=True)` + `_evaluate_v3_trading_ext(view)`.
- **size absent → unit**: no `size` column (the unit champion) or no `--oos` ⇒ size treated as 1
  and v5 gates the unit rows (== v4 + unit trading ext); `main()` prints a `[note]` saying which
  rows v5 gates.
- classification checks (PR-AUC CI, MCC, ECE, Brier, coverage) are unchanged — sizing does not
  touch `y`/`proba_cal`. `n_trades>=300` on the sized sweep counts acted rows with size>0 (a
  size-0 row is not a trade). The v4 three-valued per-kz verdict applies to the sized per-kz
  cells (`cost_sweep_sized[1.0].per_killzone.<kz>`), INSUFFICIENT reported not gating.
- W44 fix in the sized path only: the sized `cost_sweep_with_ci` call now passes `dates=` (W33
  day-block fix was previously unit-only) — without it the sized pooled bootstrap CI degenerated
  to the point estimate on pooled (RangeIndex) parquets. Unit rows/notes untouched.
- `run_p_value` reads the sized gated row; `--matrix` runs the DSR N=M check for v5; `render()`
  titles v5 and tags INSUFFICIENT with ADR-0017.

**What does NOT change:** v1/v2/v3/v4 byte-identical (golden tests
`test_v1_v2_v3_golden_output_unchanged_by_v4`, `test_v1_v2_v3_v4_golden_output_unchanged_by_v5`);
promotion still requires **v2** — v5 is reported alongside v2/v4, never instead of them.
**Risks (ADR-0017):** sizing cannot create edge, only scale it (uniform size s scales cum_R and
its CI by s); **sized ci_lo>0 while unit ci_lo<0 on the same events = cost-model red flag**,
audit the cost model before believing it. W44 arm results: `docs/analysis/w44-sizing/`.

### Matrix mode + Holm (multiple-testing control, ROUND11_next-phase §4.2)

```
# matrix.json: a JSON list of metrics.json paths, or {"runs": [...], "alpha": 0.05, "n_trials": M}
PYTHONPATH=src python scripts/eval_gate.py --matrix matrix.json --profile v2 [--costs costs.json] [--alpha 0.05]
```

Prints per-run verdicts (each run evaluated with the chosen profile), each run's one-sided
p-value (`holm_p_value` key if present, else derived from the gated cost_sweep row's bootstrap
CI: SE = (hi−lo)/(2·z₀.₉₇₅), p = 1−Φ(expectancy/SE)), then `holm_adjust(results)` — Holm
step-down across the matrix: adjusted p_(i) = max_{j≤i} (m−j+1)·p_(j), monotone, reject iff
p_adj ≤ α. **Family-wise verdict** = PASS iff at least one run that passes its own gate is
Holm-rejected (an edge claim with family-wise error control at α; with M=24 uncorrected,
P(≥1 spurious pass) ≈ 71%). Also printed: the **matrix PBO note** (per-run `overfit.pbo` vs
the 0.35 matrix bar; the definitive matrix PBO is one `pbo_from_returns` call over all M
configs' block series with `n_trials=M` logged) and the **DSR N=M check** (v2).

Anything short = "no edge demonstrated"; the advisor abstains by default
(`docs/council/ROUND5_COUNCIL.md` P1, REVIEW_2026-03-30_antioverfit.md §5).
`evals/baseline.json` holds the PRE-FIX week-3 baseline and fails the default (v1) gate by
design until a fixed run passes it (see `evals/README.md`).

## Advisor-level reporting
For each killzone bar: direction, calibrated p̂, conformal set, tier. Aggregate: abstention rate,
PR-AUC/Brier/ECE per killzone, and trading metrics of the act-rule equity curve. A model is
"good" only if OOS expectancy > 0 after costs **and** PBO is low **and** calibration is honest.

## Lookahead audit checklist (hard gate before any result is believed)
- Features use closed bars only; HTF = `closed/label='left'` + `shift(1)`.
- Labels use only bars after the event; barriers evaluated forward.
- Backtest executes signal at t on return at t+1; costs on position change.
- No future data in scaling/normalisation (fit on train fold only, transform test).
- Dataset revision pinned; train/test time ranges disjoint (plus embargo).
- `tests/` encode the above (DST, FVG/MSS known-answer, triple-barrier no-lookahead, backtest shift).

## Baseline for the CI model-eval gate
`evals/baseline.json` (committed) holds the baseline model's metrics in the contract above;
`scripts/eval_gate.py` (wired into `pr.yml` as `model-eval-gate`) fails the build on any
edge-gate FAIL — see `docs/ci-cd.md` and `evals/README.md`.
