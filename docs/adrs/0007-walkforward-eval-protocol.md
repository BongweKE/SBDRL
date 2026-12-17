# ADR-0007: Walk-forward + purged/embargoed evaluation; PBO/DSR; no lookahead
- **Status:** accepted
- **Date:** 2026-03-30

## Context
All 21 legacy runs evaluated on in-sample splits of the training years, so "Sharpe" was meaningless
and overfitting was invisible. Trading-ML evaluation must be temporal and purged.

## Decision
- **Primary split = anchored walk-forward** (expanding train ≥1–2y, test 1–3 months, step 1 month).
- **Purged/embargoed k-fold** (embargo ≥ label horizon) inside each training block; **CPCV → PBO** and
  **deflated Sharpe (DSR)** on the equity curve. Metrics: PR-AUC/Brier/ECE/MCC + expectancy, hit rate,
  payoff ratio, max DD, Sharpe/Sortino, per-killzone, cost-aware backtest executing at t+1.
- **Hard no-lookahead rules** (enforced by tests): closed-bar features, HTF `shift(1)`, labels use
  only post-event bars, backtest executes next bar, scaling fit on train fold only, dataset revision
  pinned, disjoint train/test + embargo.
- CI model-eval gate compares against committed `evals/baseline.json`.

## Consequences
- Reported metrics become trustworthy; overfitting is measured (PBO/DSR), not assumed away.

## Amendment 2026-03-30 (ROUND5 P1 — honest overfitting statistics & the edge gate)

The week-3 run exposed that the protocol was wired but the statistics were not: PBO was never
computed (`pbo_from_returns` was a half-split stub) and DSR≈1.0 was a √n double-count artifact
(F6, REVIEW_2026-03-30_model-eval.md). This amendment fixes the definitions; implemented in
`src/sbdrl/eval/overfit.py`, `src/sbdrl/eval/costs.py`, `src/sbdrl/eval/metrics.py`,
`scripts/eval_gate.py`; full contract in `docs/evaluation.md`.

- **CPCV → PBO** (`overfit.pbo_from_returns`, `cpcv_partitions`): `n_configs` random seeded
  partitions of the time-ordered WFO blocks into IS/OOS with a block-level embargo
  (`embargo_blocks`); per-observation Sharpe `mean/std` (no √n) per side; **PBO = fraction of
  configurations where the IS-best strategy's OOS Sharpe < reference (0)**; `n_configs` actually
  used and median OOS Sharpe are reported alongside.
- **Corrected DSR** (`overfit.deflated_sharpe_corrected`): `Var[SR] = (1 − skew·SR + (kurt−1)/4·SR²)/n`
  enters exactly once; benchmark `SR* = √Var·[(1−γ)Φ⁻¹(1−1/N) + γΦ⁻¹(1−1/(Ne))]`; `DSR =
  Φ((SR−SR*)/√Var)`. Computed on the **single pooled OOS series** (and per killzone), with
  `N = n_trials` = logged configs searched — never the count of overlapping WFO folds. The legacy
  `metrics.deflated_sharpe` is kept **only behind an explicit `artifact=True` flag** (it warns
  otherwise) and may be reported only as `dsr_naive_artifact`.
- **Cost model** (`eval/costs.py`): per-trade cost in R on the default grid {0, 0.02, 0.05, 0.1,
  0.2}R applied as `cost_R·|Δpos|` (backtest.py:23; event level: `dpos=pos.abs()`), with
  `breakeven_cost_R` and a by-day block-bootstrap CI on per-trade expectancy; `ret_R` is
  trade-signed and is never multiplied by position again (F1).
- **Uncertainty**: pooled OOS PR-AUC and expectancy carry by-day block-bootstrap CIs
  (fixed seed 42, 2000 resamples); decisions use CI lower bounds. MCC fixed to
  `matthews_corrcoef(y_bin, (p>0.5).astype(int))` (F4); ECE last bin includes p=1.
- **Edge gate** encoded in `scripts/eval_gate.py` (reads `runs/<run_id>/metrics.json`, path as
  CLI arg, default `evals/baseline.json`; missing key = explicit FAIL): PBO ≤ 0.10; corrected
  DSR ≥ 0.95; pooled OOS PR-AUC ≥ 0.36 with per-killzone bootstrap CI lower > 0.325 in **every**
  killzone; MCC ≥ 0.05; acted-rule expectancy ≥ 0.05R at 0.1R cost with CI lower > 0; n_trades ≥
  300; positive in ≥ 70% of years; ECE ≤ 0.05; Brier ≤ 0.2195; OOS conformal coverage ∈
  [0.85, 0.95]. `evals/baseline.json` holds the PRE-FIX week-3 baseline and fails the gate by
  design until a corrected run passes it.

## Amendment 2026-12-16 (ROUND6 week-5, branch `fix/w5-actrule`) — pooled act-rule tuning, honest coverage, explicit flat-mass knob

Week-4 gbm-v3 (`evals/gbm-v3-leakfree.json`, 858 events / 33 folds) showed the act rule firing
**0/858 events** (PBO/DSR/cost-sweep undefined → gate FAIL) and overconfident calibration
(ECE 0.142, Brier 0.264 > base-rate 0.240). Diagnosis in `docs/council/ROUND6_WEEK4.md` items 1+2.
Decisions (implemented in `src/sbdrl/train.py`, `src/sbdrl/models/calibration.py`,
`src/sbdrl/eval/metrics.py`; tests in `tests/test_train.py`):

- **(α, p_thresh) tuned once on the POOLED purged/embargoed val tails of all WFO folds**
  (`tune_mode="pooled"`, default; per-fold tuning kept behind `tune_mode="per_fold"`). Rationale:
  a ~20–40-event per-fold val tail makes the (1−α) conformal quantile an extreme, so sets are never
  singletons and the rule never fires. Feasibility on the pooled val: `act_rate ≥ min_act_rate`
  (default 0.10) **and** coverage within `coverage_band` (default [0.85, 0.95]); objective =
  cost-aware net R; fallback = max net R with `constraints_met=false` recorded (the coverage band is
  never silently relaxed). The chosen pair and the full grid are recorded in `config.json`
  (`tuned_alpha`/`tuned_p_thresh`/`tuning`) and `metrics.json["tuning"]`. Known caveat, accepted for
  threshold stability: pooled val tails of overlapping windows share events across folds, so the
  chosen (α, p_thresh) is selected on data that is OOS for some folds — per-fold OOS coverage is
  still reported honestly and gates the run.
- **One act rule, identical per fold and in the aggregate**: `act = conformal set == {win} ∧
  p̂_cal ≥ p_thresh` (`train.py::act_rule`); the aggregate reuses per-event act flags, so with disjoint
  test windows `n_trades == Σ fold n_act` (tested).
- **Calibration honesty**: calibrator fit on each block's held-out val tail only; `cal_brier`
  reported on that tail (`cal_brier_scope="val_heldout"`, never the in-sample 0.0); OOS
  reliability curve (`oos_reliability`) + ECE on the pooled OOS calibrated proba. GBM defaults
  regularized for small n (`num_leaves=15`, `min_data_in_leaf=50`, `feature_fraction=0.8`,
  `bagging_fraction=0.8`, `bagging_freq=1`; ablatable via `lgbm_params`, recorded in `config.json`).
- **Flat-class mass is an explicit knob** `flat_mass` (default 0.0, in `config.json` and
  `train_advisor` kwargs) instead of the silent `1e-6` in the old `_proba3`
  (`models/calibration.py::proba3`); OOS conformal coverage reported per fold and pooled
  (`conformal_coverage_oos`, gate check #11, band [0.85, 0.95]).

## Amendment 2026-12-16 (ROUND7 week-6, branch `fix/w6-tune`) — fold-size-aware GBM; stop the constant-0.5 model

gbm-v4 (ROUND7, `docs/council/ROUND7_WEEK5.md`) showed the GBM emitting a **constant 0.5 on every
fold**: train folds carry only **35–56 events** (858 events / 145 anchored windows; 365-day train
≈ 56 events), so week-5's `min_data_in_leaf=50` forbids any split. PR-AUC 0.403 ≈ base 0.402 was
therefore "no model at all", not "no edge" (proba_raw was bit-identical across v3/v4 despite
48→92 features). Decisions (implemented in `src/sbdrl/models/gbm.py`, `src/sbdrl/train.py`; tests in
`tests/test_train.py`):

- **Fold-size-aware GBM defaults** (`models/gbm.py::DEFAULT_LGBM_PARAMS`, re-exported from
  `train.py`): `min_data_in_leaf=10`, `num_leaves=7`, `lambda_l1=0.1`, `lambda_l2=1.0` (plus
  `feature_fraction=0.8`, `bagging_fraction=0.8`, `bagging_freq=1`, `class_weight="balanced"`).
  `n_estimators=400` is a hard cap; the real iteration count comes from **early stopping on the
  purged/embargoed val tail** of each train block (`fit_gbm(eval_X=val, eval_y=val_y,
  callbacks=[lgb.early_stopping(early_stopping_rounds=50)])`) — the OOS test set is never used for
  fitting, stopping, calibration, or selection. `early_stopping_rounds` is a `train_advisor`
  kwarg (default 50), recorded in `config.json`; each fold row records `best_iteration`.
- **Hyperparameter mini-grid, selected on pooled val tails ONLY** (never OOS):
  `LGBM_PARAM_GRID = num_leaves {7,15} × min_data_in_leaf {10,20} × feature_fraction {0.7,1.0} ×
  lambda_l2 {0,1}` (16 combos; each fit is milliseconds at 858 events × 33 folds). Every combo is fit
  per fold on the purged fit part only (early stopping on that fold's val tail); the pooled val
  predictions are concatenated and each combo is scored by **val PR-AUC** with tie-break
  **val net R** at the reference rule `p_cal ≥ 0.5`. ONE param set per run; the chosen combo, the
  effective params, and the full scored grid are recorded in `config.json` (`lgbm_params`,
  `lgbm_tuning`) and `metrics.json["lgbm_tuning"]`. `train_advisor(lgbm_param_grid=...)` overrides
  the grid, `lgbm_param_grid={}` disables tuning, and `lgbm_params={...}` pins win over the grid
  (week-5 ablation semantics preserved). OOS proba is predicted only AFTER this selection.
- **Constant-model detector**: after each fold, `constant_proba_flag` returns `"CONSTANT_MODEL"`
  when the OOS proba has `nunique ≤ 1`; the fold row carries `warnings: ["CONSTANT_MODEL"]`,
  `constant_model: true`, `proba_nunique` / `proba_cal_nunique`, and a `UserWarning` is emitted;
  pooled `oos_proba_nunique`, `n_constant_folds`, `constant_model_folds` land in `metrics.json`
  (contract in `docs/evaluation.md`). A run with `n_constant_folds > 0` has base-rate-only folds —
  PR-AUC there is not edge. Tests: non-informative (all-constant) features ⇒ warning + flagged
  folds; informative features ⇒ none; sparse ~60-events/fold strong signal ⇒
  `oos_proba_nunique > 5` and pooled OOS PR-AUC > 0.8.
- **`min_train_events` default 50 → 30** (`train_advisor` kwarg, recorded in `config.json`) — the
  50 floor discarded usable folds at 858 events; event-count levers beyond that belong to
  w6-events (`labels.py`/`pipeline.py`/`config.py`).
- **Pooled act-rule tuning unchanged** (week-5 amendment above): with a now-non-constant model the
  tuned `(alpha, p_thresh)` should reach `val_act_rate ≥ min_act_rate` whenever a feasible grid point
  exists; `constraints_met` is reported either way (fallback never relaxes the coverage band).

## Amendment 2026-12-16 (ROUND8 week-7, branch `fix/w7-confidence`) — Mondrian per-killzone conformal + expanding-val-tail calibration

gbm-v5-w45 (ROUND8, `docs/council/ROUND8_WEEK6.md`) still failed the confidence checks:
**OOS conformal coverage 0.68** (below the [0.85, 0.95] band — the abstention rule
under-covers OOS), **ECE 0.159**, **Brier 0.265 > base 0.236**. Diagnosis: ONE pooled
conformal quantile cannot cover heterogeneous killzones (the harder killzone's
wrong-confident events all get large scores, and the pooled q_hat sits below them), and the
per-window last-slice val tail (~20–40 events) is too little data for a stable isotonic map.
Decisions (implemented in `src/sbdrl/train.py`, `src/sbdrl/models/calibration.py`,
`src/sbdrl/eval/metrics.py`; tests in `tests/test_train.py`):

- **Mondrian (per-killzone) conformal quantiles** (`models/calibration.py::MondrianConformalAdvisor`,
  `train_advisor(mondrian=True)` default; `mondrian=False` keeps the week-5/6 pooled quantile as
  an ablation knob). The quantiles are fit PER KILLZONE on the **pooled purged/embargoed val tails
  of all WFO folds** (events carry `killzone`; `train.py::killzone_array` resolves the labels'
  `killzone` column or the `SB_*` one-hot columns), so each group gets its own finite-sample
  guarantee `coverage_g ≥ 1−α` on its own calibration points; a pooled default advisor is the
  fallback for groups unseen at fit time. The **ONE act rule is unchanged** — singleton {win} ∧
  `p_cal ≥ p_thresh` (`train.py::act_rule`) — only the set membership now uses the per-group
  quantile (`predict_set(conformal, proba, groups)` dispatcher). `(alpha, p_thresh)` are still tuned
  ONCE on the pooled val; the feasibility filter additionally requires every group with
  ≥ `min_group_cal` (default 10) pooled val events to have per-group coverage inside the band
  (smaller groups are recorded in `coverage_per_group` but not gated). **If the val coverage at the
  smallest alpha in the grid is still below the band lower bound, the alpha grid is extended up to
  0.35 and the extension is recorded** (`tuning.alpha_grid_extended` / `alpha_grid_max`,
  `config.json["alpha_grid_extend_max"]`; constant `ALPHA_GRID_EXTEND_MAX` in train.py) — never
  silently. OOS coverage is reported per killzone (`conformal_coverage_oos_per_killzone`), pooled
  (`conformal_coverage_oos`, gate key #11) and per fold (`folds[].coverage`,
  `folds[].coverage_per_killzone`) via `eval/metrics.py::coverage_by_group`.
- **Calibration on the expanding val tail** (week-7): each WFO fold's calibrator is fit on ALL purged
  val events up to that fold — the pooled last-slices of windows 0..wi, each held out from its own
  window's model — instead of only the current window's last slice (`cal_scope: "val_expanding"`,
  fold rows record `cal_n` vs `val_n`); `cal_brier` stays on the fold's held-out tail
  (`cal_brier_scope: "val_heldout"`) — the ROUND5 F3 in-sample fingerprint stays excluded.
  `cal_method` kwarg: `"isotonic"` (default), `"platt"` (Platt scaling on the **logit** of p,
  `models/calibration.py::PlattCalibrator`), or `"auto"` — fits both on the expanding tail and picks
  per fold by **val Brier only** (never OOS), recorded as `folds[].cal_method` +
  `metrics.json["calibration"]`. OOS reliability curve (`oos_reliability`) + ECE are reported as
  before. Rationale: more calibration data attacks ECE/Brier (0.159 / 0.265 > base 0.236);
  if Brier is still above base, `cal_method="auto"` tries Platt, selected on val Brier only.
- **Tests** (`tests/test_train.py`): Mondrian per-group finite-sample guarantee on controlled
  groups + pooled quantile under-covers the wrong-confident group (unit); e2e synthetic where
  per-killzone OOS coverage lands in [0.85, 0.95] with pooled in band and the act rule unchanged in
  the aggregate (`n_trades == Σ folds[].n_act`); expanding-tail calibration (`cal_n ≥ val_n`, growing
  across folds) with `cal_brier` still held-out and NOT ~0 for isotonic and Platt on random labels;
  Platt-on-logit monotone unit test; alpha-grid extension to 0.35 recorded; `killzone_array`
  fallback chain. No Modal run from this branch (coordinator trains gbm-v6).

## Amendment 2026-12-16 (ROUND12 follow-up, W11 task `w11-coverage`, branch `fix/w11-coverage`) — OOS conformal under-coverage: per-killzone alpha margin, optional ACI, coverage-by-year

ROUND12 (ES futures runs, `docs/council/ROUND12_ES.md`) still measured pooled OOS conformal
coverage **0.72–0.77** against the [0.85, 0.95] gate band even with week-7 Mondrian per-killzone
quantiles: exchangeability is violated OOS by regime shifts between the pooled purged val tails
and the test windows, so a val-fit quantile under-covers OOS regardless of grouping. ECE was
0.07–0.12. Decisions (implemented in `src/sbdrl/train.py`, `src/sbdrl/models/calibration.py`,
`src/sbdrl/eval/metrics.py`; tests in `tests/test_train.py`):

- **Per-killzone effective alpha with a documented safety margin** — `train_advisor(alpha_margin=0.05)`
  (default; scalar or `{killzone: margin}` dict). Each killzone's Mondrian quantile is fit on the
  pooled purged val tails at `alpha_eff = max(alpha - margin, ALPHA_EFF_MIN=0.02)`, targeting
  per-group val coverage `1 - alpha + margin`; the floor 0.02 prevents the degenerate q=1
  cover-everything quantile. The per-killzone `alpha_eff` actually used is recorded in
  `metrics.json["tuning"]["alpha_eff_per_killzone"]`, `["conformal_alpha_eff_per_killzone"]`,
  `folds[].alpha_eff_per_killzone` and `config.json`; the tuner feasibility band is shifted by the
  margin (`tuning.coverage_band_effective`) since the margined quantile is supposed to cover more
  on val. Synthetic regime-shift test: plain alpha=0.20 under-covers OOS at 0.72 (the observed
  failure); margin 0.15 (alpha_eff=0.05) lands at 0.87 ∈ [0.85, 0.95].
- **Optional adaptive conformal inference (ACI, Gibbs & Candès 2021)** behind
  `train_advisor(adaptive_conformal=True)` (default OFF, step `aci_gamma=0.02`):
  `MondrianConformalAdvisor.adapt_aci` walks the pooled val tail **in time order** (fold_cache is
  window-ordered) and updates each group's quantile with `q <- clip(q + gamma*(err - alpha_eff_g),
  0, 1)` (a miss widens the set `{scores <= q}`). Held-out val events only — adapting on OOS/test
  labels would leak and is never done. Record in `tuning.aci` (gamma, n_steps, per-group
  alpha_eff/q0/q_final/n_err). Synthetic drift test: batch quantile 0.75 on the drifted tail,
  ACI-adapted 0.94 ∈ band.
- **Coverage-by-year regime-drift diagnostics** — `conformal_coverage_oos_by_year` and
  `conformal_coverage_oos_per_killzone_by_year` in metrics.json
  (`eval/metrics.py::coverage_by_year` / `coverage_by_group_year`), so a val→OOS exchangeability
  violation is visible as a coverage drift across calendar years instead of only in the pooled
  number.
- **ECE / Platt-auto audit** — `metrics.json["calibration"]["selected_counts"]` reports per-fold
  isotonic-vs-Platt picks under `cal_method="auto"` (val Brier only, never OOS). On the synthetic
  n≈600 run (expanding-tail cal_n 40–280) auto picked **isotonic 7/7 folds**: the week-7 expanding
  val tail already supplies enough calibration data that isotonic does not overfit at n~600; the
  residual ECE 0.05–0.09 there is label noise, not the calibrator (Platt-only: Brier 0.107 vs
  isotonic 0.111, but ECE 0.097 vs 0.088). Conclusion: more val data (expanding tail) is the ECE
  fix; `auto` stays as the simpler-calibrator fallback for small/step-like tails. Gate #9
  (ECE ≤ 0.05) is therefore attacked by label quality and tail size, not by switching calibrator.
- **Tests** (`tests/test_train.py`): regime-shift unit (pooled-alpha under-covers, margin lands in
  band, alpha_eff floor + per-group dict margin); ACI unit (drifted tail: batch < 0.85, ACI in band,
  record fields, validation errors); `tune_act_rule` margin/ACI records + shifted feasibility band;
  `coverage_by_year` unit; e2e margin run (alpha_eff recorded in metrics/config/folds,
  coverage-by-year keys present, per-killzone OOS coverage ≥ 0.85, ACI variant); synthetic n≈600
  `cal_method="auto"` run asserting `selected_counts` sums to n_folds with keys ⊆ {isotonic, platt}
  and per-fold min-val-Brier selection. No Modal run from this branch.

## Amendment 2026-12-17 (W13, branch `fix/w13-final`) — killzone-filtered gate + per-killzone expectancy checks + min_act_rate passthrough

ROUND13 evidence (ES futures, net of the realistic per-killzone cost AM 0.112R / PM 0.125R /
London 1.2R, `sbdrl.eval.costs.ES_COST_MODEL_R`): AM +0.268R (n=84, CI −0.012..+0.506),
PM +0.158R (n=38), **London −1.040R (n=79, CI significantly negative)**. The advisor is
therefore **killzone-filtered (AM/PM only on ES)** and needs more acted trades
(gate n_trades ≥ 300). Decisions (implemented in `scripts/eval_gate.py`,
`src/sbdrl/train.py` (kwargs only), `src/sbdrl/cli.py`, `modal_app/app.py`;
tests in `tests/test_eval_gate.py`, `tests/test_train.py`; contract in
`docs/evaluation.md`):

- **Gate v2 gains `--exclude-killzones` (comma list, default empty) and `--oos
  <oos_predictions.parquet>`** (`scripts/eval_gate.py::apply_killzone_filter`). With `--oos`
  the cost sweep (same grid, per-killzone multiplier costs, plus a per-killzone by-day
  block-bootstrap CI at the `cost_R == 1.0` realistic-cost row), `per_killzone`
  classification, `per_year` / `positive_year_fraction`, `acted_rule` / `oos_trading` are
  **recomputed on the filtered event set** from the parquet with the same
  `sbdrl.eval.costs` / `sbdrl.eval.metrics` implementations as the eval job (event level:
  `dpos = |pos|`, one round trip per acted event); the filtered metrics are stamped with
  `killzone_filter: {excluded, source: "oos:…", …}`. Without `--oos`, the `per_killzone`
  dict and each `cost_sweep` row's `per_killzone` breakdown are filtered and the pooled row
  fields re-aggregated (n_trades-weighted); pooled CIs / `per_year` are not recomputable from
  rows alone and a printed note says so. The default gate path stays **pure stdlib** (the
  `--oos` path lazily adds the repo `src/` to `sys.path` and imports pandas/numpy).
  Matrix mode applies the same filter per run.
- **Per-killzone expectancy checks at the realistic cost** (v2 checks #14/#15): each
  killzone on the `cost_sweep[1.0]` row's `per_killzone` breakdown must have
  `expectancy_R >= 0.05R` **and** `expectancy_ci_lower > 0`, reported per killzone, with
  the summary check **`per_kz_expectancy>=2/3`** (≥ 2/3 of the killzones present after
  `--exclude-killzones` — e.g. 2/2 of {AM, PM} when London is excluded). A missing
  per-kz breakdown or per-kz CI is an explicit FAIL (never a pass).
- **`min_act_rate` passthrough for the n ≥ 300 gate**: `train_advisor(min_act_rate=…)`
  (default 0.10, already the pooled-tuning feasibility floor, recorded in
  `config.json` + `metrics.json["tuning"]`) is now exposed end-to-end —
  `sbdrl train --min-act-rate 0.30` (cli.py) and the Modal train job
  `--min-act-rate` (modal_app/app.py) — so runs can target higher act rates.
- **Eval-job cost fix** (`modal_app/app.py::evaluate`): the cost sweep now passes
  `dpos=acted["pos"].abs()` at event level (one round trip per acted event, per the
  `docs/evaluation.md` cost contract); previously the default `|Δpos|` charged cost only
  on position transitions inside the acted frame.
- **Tests**: `tests/test_eval_gate.py` (parse list, row-based filter + re-aggregation,
  per-kz expectancy 2/3 semantics, `--oos` recompute incl. per-kz CI and London-negative
  unfiltered case, CLI with/without `--oos`, exit 2 on unreadable `--oos`),
  `tests/test_train.py` (min_act_rate default 0.10 + recorded passthrough + tuner floor),
  `tests/test_advisor.py` (see ADR-0010 amendment). No Modal run from this branch.
