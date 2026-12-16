# Council ROUND 8 — week-6 results: model is non-constant but still no ranking edge (2026-12-16)

Branch `feat/groundwork-v2` @ `fa3ac42`. Runs (L40S, artifacts in `evals/` + volume `sbdrl-runs`):

| run | labels | events | folds | pooled PR-AUC (base) | acted trades | expectancy@0.1R | gate |
|---|---|---|---|---|---|---|---|
| gbm-v5 | w30/v60 | 858 | 33 | 0.396 (0.402) | 16 | 0.031R | FAIL 1/14 |
| gbm-v5-w45 | w45/v60 | **1,155** | **96** | 0.384 (0.381) | 100 | **0.113R** | FAIL 3/14 |

## What week 6 delivered

- **w6-tune**: fold-size-aware GBM (min_data_in_leaf 10, num_leaves 7, λ-reg, early stopping on the
  purged val tail), 16-combo param grid selected on pooled val only, constant-model detector
  (26/33 folds still constant on w30 — fold starvation persists there; 0 on w45 presumably).
  Model is now non-constant (OOS proba nunique 55).
- **w6-events**: one features run now emits `labels.parquet` (w30), `labels_w45.parquet` (1,155
  events), `labels_v30/v20.parquet` (horizon sweep); `--variants` on the Modal features job;
  `--labels` on the train job (fixed a passthrough bug where the flag never reached `remote()`).

## Honest read of the gate (w45 run)

PASS: pooled PR-AUC ≥ 0.36, SB_AM CI lower > 0.325, expectancy@0.1R = 0.113 ≥ 0.05.
FAIL: PBO 0.28, DSR 0.24, London/PM CI lower ≤ 0.325, MCC −0.008, expectancy CI lower −0.17 (includes 0),
n_trades 100 < 300, positive years 0.44, ECE 0.159, Brier 0.265 > base 0.236, **conformal coverage 0.68
(below the [0.85, 0.95] band — the abstention rule is under-covering OOS)**.

Conclusion: the w45 confluence set has a positive gross/acted expectancy but **no demonstrated
ranking edge** (PR-AUC ≈ base in every killzone) and the confidence layer is not yet honest
(under-coverage). Both are now measurable — that is the win of this phase.

## Week-7 plan (spawned as w7-confidence + w7-events)

- **w7-confidence** (`train.py`, `models/*`, `eval/metrics.py`): Mondrian/per-killzone conformal so
  OOS coverage lands in [0.85, 0.95]; calibration with more val data (expanding val tail) to attack
  ECE/Brier; keep single act rule; report coverage per killzone.
- **w7-events** (`labels.py`, `pipeline.py`, `config.py`, `cli.py`): per-killzone label files
  (`labels_SB_{London,AM,PM}.parquet` at w45), window-60 variant, w45×v30 combo; run Modal features
  `--variants` and report counts — coordinator then trains per-killzone models and the densest combo.
- Coordinator then runs gbm-v6 (w45×v30, all + per-killzone) + eval + gate → ROUND9.
