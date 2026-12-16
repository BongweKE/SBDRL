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
