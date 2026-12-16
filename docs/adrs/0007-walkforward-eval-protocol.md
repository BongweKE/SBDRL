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
