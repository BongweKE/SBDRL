# Evaluation — anti-overfitting protocol

Goal: metrics we can trust, and a confidence statement per decision. Primary risk in trading ML is
**backtest overfitting / lookahead**, so evaluation is walk-forward + purged, never a single
in-sample split (the legacy runs all evaluated in-sample — see prior-experiments report).

## Splits
- **Anchored walk-forward** (`eval/walkforward.py`): expanding train (≥1–2y) → test (1–3 months),
  step 1 month. Primary protocol.
- **Purged/embargoed k-fold** inside each training block: embargo ≥ label horizon (triple-barrier
  vertical barrier, default 60 bars) so overlapping labels don't leak across folds.
- **Combinatorial purged CV (CPCV)** on the full sample → **PBO** (probability of backtest
  overfitting) and **deflated Sharpe (DSR)** on the equity curve.

## Metrics
Classification (per killzone and overall), `eval/metrics.py`:
- **PR-AUC** (not ROC-AUC, under imbalance), **Brier**, **ECE** + reliability diagram, MCC.
Trading (cost-aware backtest, `eval/backtest.py` — executes at t+1, cost per |Δposition|):
- **Expectancy** = hit_rate·avg_win − loss_rate·avg_loss; hit rate; payoff ratio; max drawdown;
  Sharpe/Sortino (annualised at 390 min/day); per-killzone and per-year breakdowns; trade count.
Overfitting:
- **PBO** via CPCV; **DSR**; cost-sensitivity sweep; drop features that only help in-sample.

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
`evals/baseline.json` (committed) holds the baseline model's metrics; `pr.yml` fails if a PR's model
eval is worse than baseline on the pinned dataset (see `docs/ci-cd.md`).
