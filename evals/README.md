# evals/ — baseline for the CI model-eval gate

`baseline.json` is the committed baseline consumed by `scripts/eval_gate.py`
(ROUND5 edge gate, ADR-0007 + amendment 2026-03-30; contract in `docs/evaluation.md`).

## Current contents: PRE-FIX baseline (do not promote)

The file currently holds the **week-3 GBM v2** numbers from `runs/metrics_gbm_v2.json`,
marked `"status": "PRE-FIX baseline …"`. It **fails the edge gate by design**:

```
PYTHONPATH=src python scripts/eval_gate.py evals/baseline.json   # exit 1 (expected pre-fix)
```

Every gate field that can be computed from the old run is computed (incl. the
corrected DSR ≈ 0.028 at N=131 trials and ≈ 0.761 at N=1, and the derived cost
sweep with breakeven ≈ 0.0327R/trade); fields the week-3 run never produced
(PBO, per-killzone bootstrap CIs, expectancy CIs, per-year breakdown, conformal
coverage) are `null` with the reason recorded under `unavailable`, and the gate
treats them as explicit FAILs. `gate_snapshot` records the gate result at
population time.

## How to promote a new baseline

1. Train a fixed run → `runs/<run_id>/metrics.json` in the contract of
   `docs/evaluation.md` (per-event OOS frame persisted under `artifacts/`).
2. `PYTHONPATH=src python scripts/eval_gate.py runs/<run_id>/metrics.json`
   — must exit 0 (all ROUND5 edge-gate checks pass).
3. Copy the run's metrics into `evals/baseline.json` (keep `dataset_revision`,
   `model`, `source_run`, `updated`, and the `unavailable` reasons for anything
   still not produced), refresh `gate_snapshot`, and update `docs/models.md`.
4. CI's `model-eval-gate` job runs `python scripts/eval_gate.py` with no args,
   i.e. it evaluates this file — it will (correctly) fail until a gate-passing
   run is promoted here.
