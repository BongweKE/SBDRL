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

## gbm-v3-leakfree.json (2026-12-16)
- First leak-free run (ROUND5 P0 fixes + ADR-0009): 858 confluence events, 48 features, 33 WFO folds.
- Gate: FAIL 3/12 — pooled PR-AUC 0.403 ≈ base 0.402; PM clears CI, AM/London do not; act rule fired 0 trades (PBO/DSR/cost undefined); ECE 0.142, Brier 0.264 > base. See docs/council/ROUND6_WEEK4.md.

## Gate v2 (W11-gate, ROUND11_next-phase §5) — `--profile v2` / `--matrix`

`scripts/eval_gate.py` has two profiles. **v1 (default) is the unchanged ROUND5 gate** —
CI's `model-eval-gate` job runs it with no args on `evals/baseline.json`, so nothing changes
for existing evals. **v2** is the pre-registered Tier-1 gate:

```
PYTHONPATH=src python scripts/eval_gate.py evals/es-v1-w45-6b0e0f6-20261216-230628.json --profile v2 --costs <(echo '{"SB_AM":0.112,"SB_PM":0.125,"SB_London":1.2}')
# matrix mode: per-run verdicts + Holm family-wise verdict + matrix PBO note + DSR N=M check
PYTHONPATH=src python scripts/eval_gate.py --matrix matrix.json --profile v2 --costs es_costs.json
```

- **Per-killzone realistic costs**: v2 reads `cost_model` from metrics.json (the features run
  writes it; the eval job copies it in) or a `--costs` file, and gates expectancy on the
  `cost_sweep` row `cost_R == 1.0` — with the sweep run via
  `cost_sweep_with_ci(..., killzone=…, cost_R_by_killzone=cost_model)` that row is multiplier
  1.0 on the per-killzone model. ES futures model (`sbdrl.eval.costs.ES_COST_MODEL_R`):
  **AM 0.112R, PM 0.125R, London 1.2R** (0.3/1.5 pt spreads over measured ES R sizes
  2.68/2.40/1.25 pt).
- **Holm / multiple testing**: `--matrix` runs `holm_adjust` (step-down, family α=0.05) over
  every run's p-value (explicit `holm_p_value`, else derived from the gated cost_sweep row's
  bootstrap CI). Family-wise PASS requires a gate-passing run to be Holm-rejected; matrix PBO
  note vs the 0.35 bar; DSR checked with **N = M logged** (`n_configs_effective` written by the
  eval job = matrix size).
- v2 differences vs v1: pooled PR-AUC **CI lower > base** (not fixed 0.36), per-killzone CI
  lower > max(0.325, kz base) in **≥ 2/3 killzones**, DSR ≥ 0.90 (was 0.95), Brier <
  `brier_base_rate`, coverage pooled **and** per-kz in [0.85, 0.95], positive-year ≥ 0.60,
  breakeven ≥ 0.20R, constant folds < 50%. Full table: `docs/evaluation.md`.

ROUND12 status (es-v1-w45 under v2 + ES costs): 7/16 pass — still failing per-kz CIs vs kz
base, the per-kz realistic-cost row (current evals sweep a flat 0–0.2R grid; rerun with
`cost_R_by_killzone=cost_model`), DSR 0.853 < 0.90, ECE 0.071, Brier 0.249 > base 0.236,
coverage 0.748 (+ per-kz) < 0.85, n_trades 85 < 300. See `docs/council/ROUND12_ES.md`.
