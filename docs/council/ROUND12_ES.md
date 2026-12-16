# Council ROUND 12 — ES futures data flips the result: real signal found (2026-12-16/17)

main @ `b6eb5e7` + PR #12. Seven ES/NQ training runs on Modal L40S (run ids
`es-v1-…/nq-v1-…-6b0e0f6-20261216-23xxxx`, metrics in `evals/`). Data: free ES/NQ 1-min futures
from `syncster-data/historical-market-data@eff0dac5` (2016-05→2026-10, real volume — volume/OFI
feature block now live, 125 feature columns).

## Headline

| run (labels) | events | PR-AUC (base) | MCC | PBO | DSR | kz CI-lo | trades | exp@0.1R (CI-lo) | gate |
|---|---|---|---|---|---|---|---|---|---|
| **es-v1-w45** (w45×v60) | 869 | **0.431 (0.382)** | +0.085 | **0.003** | 0.853 | Lon 0.332 / AM 0.395 / PM 0.328 | 85 | **+0.455 (+0.149)** | **8/14 PASS** |
| **es-v1-slsweeptpdol** (SL=sweep, TP=DoL) | 650 | **0.595 (0.515)** | **+0.175** | 0.099 | 0.599 | Lon 0.582 / AM 0.558 / PM 0.246 | 224 | +0.129 (−0.056) | 7/14 |
| es-v1-sep5 | 777 | 0.420 (0.389) | −0.013 | 0.243 | 0.267 | AM 0.376 / PM 0.370 | 75 | +0.191 (−0.131) | 4/14 |
| es-v1 (w30 default) | 655 | 0.414 (0.382) | +0.032 | 0.35 | 0.069 | AM 0.389 | 46 | +0.046 | 2/14 |
| es-v1-w60 / labret | 982/655 | 0.405/0.417 | +0.067/+0.025 | 0.248/0.375 | 0.148/0.048 | AM ~0.39 | 90/45 | +0.099/+0.011 | 4/14, 2/14 |
| nq-v1-w60 | 1208 | 0.439 (0.413) | +0.070 | 0.096 | 0.63 | Lon 0.326 / AM 0.394 / PM 0.383 | 23 | +0.639 (+0.018) | 8/14 |

**vs SPX (ROUND10): PR-AUC was = base everywhere, PBO 0.28-0.5, DSR 0.04-0.24. On ES the same
pipeline shows real ranking edge** — the data was the binding constraint, exactly as
ROUND11_diagnosis predicted (Volume=0 + no overnight on the CFD killed the microstructure/London
signal; Boller et al. 2025's European-open window shows up as London CI-lo 0.582 on the
sweep-extreme/DoL label).

## What still fails the gate (es-v1-w45, 8/14)

DSR 0.853 < 0.95; n_trades 85 < 300; coverage 0.748 < 0.85; ECE 0.071 > 0.05; Brier 0.249 > 0.2195.
All five are addressable: more events (w60/sep5/combos, per-killzone models), coverage fix
(Mondrian is in but pooled-α tuning still under-covers OOS — needs per-killzone α or adaptive CP),
calibration (ECE), DSR rises with more acted trades (n≥300 ⇒ CI tighter ⇒ DSR up).

## W11 plan

1. w11-combos (code): extend `VariantsConfig` so the features run also emits **w45 × barrier
   cross** (slsweep/tpdol/tp15/tp30 at w45) + sep5 at w45/w60 — the two winning axes combined.
2. w11-coverage (train.py/calibration.py): per-killzone α selection or adaptive/online CP so OOS
   coverage lands in [0.85, 0.95]; ECE attack (Platt auto already there — check why ECE 0.07).
3. w11-gate (scripts/eval_gate.py + eval/costs.py): gate v2 per ROUND11_next-phase — per-killzone
   realistic cost (ES cost model already computed: AM 0.112R, PM 0.125R, London 1.2R), Holm over
   the matrix, N=M logged for DSR.
4. Coordinator: features run (ES, full matrix) → trains: es w45, w60, sep5, w45×slsweeptpdol,
   per-killzone (labels_ES_SB_{London,AM,PM}) with shorter train windows → eval all → gate v2 →
   ROUND13 decision (promote to evals/baseline.json + advisor, or iterate).
