# W47 APS/RAPS — arm results

*Status: arms PENDING — Modal workspace `ac-YoJ8uBRBXSUGhSYKvm4AdC` (profile
`ciforicraf-ai`) returned "has exceeded its spend limit" on every `modal run`
(2026-12-21 ~18:00 UTC; the W46 arms ran fine at 17:11 UTC the same day, so the
cap was hit in between). Volume reads still work. Code/tests/PR are done
(PR #117, branch `feat/w47-aps` @ `34c3bea`); the 4 train+eval runs launch as
soon as the workspace spend limit is raised.*

## Arm plan (≤4 train+eval, 5sym pool v2 news2-joined parquet, news-only cell)

Base (champion cell = W41 A4 / W37, on
`features_pool_ES-NAS100USD-NQ-GC-SI_w45_slsweep_tpdol_v2_news2.parquet` with
`--extra-drop-cols htf_,ote_,sess_,dl_,news2_` → 127 feats, identical feature set
to the champion's v2 cell):

```bash
modal run modal_app/app.py --job train --exp <EXP> --gpu L40S --symbol POOL \
  --dataset syncster-data/historical-market-data \
  --features-file features_pool_ES-NAS100USD-NQ-GC-SI_w45_slsweep_tpdol_v2_news2.parquet \
  --labels-file labels_pool_ES-NAS100USD-NQ-GC-SI_w45_slsweep_tpdol_v2.parquet \
  --train-days 365 --step-days 15 --val-folds 8 --min-train-events 30 \
  --alpha-margin 0.12 --min-act-rate 0.20 --cal-method shrink --cal-mondrian \
  --extra-drop-cols htf_,ote_,sess_,dl_,news2_ <ARM FLAGS>
modal run modal_app/app.py --job eval --run-id <RUN_ID> --matrix-size 95 --symbol POOL
```

| arm | exp | arm flags | question |
|---|---|---|---|
| R1 | `pool-w47-r1-aps` | `--conformal-mode aps` | do cumulative-proba sets lift singleton rate / n / pooled ci_lo? |
| R2 | `pool-w47-r2-raps` | `--conformal-mode raps --raps-k-reg 1,2,3,5 --raps-lambda 0.05,0.1,0.2` | size penalty (k_reg<3 bites; k_reg=5 ≡ APS sanity) vs plain APS |
| R3 | `pool-w47-r3-aps-bag5` | `--conformal-mode aps --seed-bag 5` | APS + seed-bag (W46: bag lifted PR-AUC ci_lo) |
| R4 | `pool-w47-r4-ctrl` | (none — default threshold) | control: must reproduce the W46 N3 / champion cell (v2 18/21, v4 19/20, n≈277-287) |

Gate per arm (local, after `modal volume get sbdrl-runs "/<run_id>/metrics.json" --force`
+ `"/<run_id>/artifacts/oos_predictions.parquet" --force`):

```bash
python scripts/eval_gate.py <m.json> --profile v2 --exclude-killzones SB_London --oos <oos.parquet>
python scripts/eval_gate.py <m.json> --profile v4 --exclude-killzones SB_London --oos <oos.parquet>
```

Recorded per arm: v2/v4 verdicts, n (AM/PM), pooled/AM/PM exp + ci_lo, ECE, OOS
coverage pooled + per-kz, PR-AUC (+ci), PBO, DSR, singleton rate.
Champion reference: `pool-w37-5sym-shrink-mon-s15-375a56f-20261218-212115`
(v2 18/21, v4 19/20, n=277 excl-London, pooled +0.278R ci +0.012, ECE 0.0487,
PM +0.069 ci −0.612 INSUFFICIENT n=30).

## Results table

(filled after the arms run)
