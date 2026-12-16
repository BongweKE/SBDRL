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
