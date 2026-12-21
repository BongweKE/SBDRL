# W46 news2 arms — per-arm results and verdict (2026-12-21)

Base cell (all arms): `--symbol POOL --dataset syncster-data/historical-market-data --gpu L40S
--labels-file labels_pool_ES-NAS100USD-NQ-GC-SI_w45_slsweep_tpdol_v2.parquet --train-days 365
--step-days 15 --val-folds 8 --min-train-events 30 --alpha-margin 0.12 --min-act-rate 0.20
--cal-method shrink --cal-mondrian`, eval `--matrix-size 95 --symbol POOL`. Gate:
`scripts/eval_gate.py <metrics.json> --profile v2|v4 --exclude-killzones SB_London --oos
<run>/artifacts/oos_predictions.parquet` (per-kz realistic cost recompute; the gating numbers).
Champion reference re-gated identically from
`pool-w37-5sym-shrink-mon-s15-375a56f-20261218-212115` (18/21 v2, 19/20 v4, n=277 — matches the
W42 record).

## Arms

| arm | run_id | features-file | extra-drop-cols | n_feats |
|---|---|---|---|---|
| N1 | `pool-w46-n1-news2-83f332d-20261221-163129` | `..._v2_news2.parquet` | `htf_,ote_,sess_,dl_` (news-only cell) | 149 = 127+22 |
| N2 | `pool-w46-n2-full-news2-83f332d-20261221-164030` | `..._v2_news2.parquet` | `ote_,sess_,dl_` (htf_ kept) | 170 |
| N3 | `pool-w46-n3-control-83f332d-20261221-164928` | `..._v2.parquet` (control) | `htf_,ote_,sess_,dl_` | 127 |

## Gate table (v4, `--exclude-killzones SB_London --oos`; pooled/AM/PM at per-kz realistic cost)

| run | pooled exp_R | pooled ci_lo | n_trades | AM exp / ci_lo | PM exp / ci_lo / n | v2 | v4 |
|---|---|---|---|---|---|---|---|
| champion (ref) | +0.278 | **+0.012** | 277 | +0.304 / +0.014 | +0.069 / −0.612 / 30 INSUFF | 18/21 | 19/20 |
| N1 news-only+news2_ | +0.057 | **−0.095** | 265 | +0.052 / −0.099 | +0.117 / −0.608 / 19 INSUFF | 16/21 | 16/20 |
| N2 full-minus-ote/sess/dl+news2_ | +0.207 | −0.034 | 297 | +0.257 / −0.006 | −0.245 / −0.649 / 30 INSUFF | 16/21 | 16/20 |
| N3 control (news-only, no news2_) | +0.275 | **+0.004** | 287 | +0.316 / +0.038 | −0.047 / −0.674 / 33 INSUFF | **18/21** | **19/20** |

Classification side (metrics.json): pr_auc champ 0.6625 / N1 0.6735 / N2 0.6693 / N3 0.6604;
ECE 0.0487 / 0.0476 / 0.0351 / 0.0440; PBO 0.009 / 0.011 / 0.007 / 0.008; DSR 0.9998 / 0.9978 /
0.9999 / 0.9997; n_acted 408 / 375 / 421 / 414. N3 reproduces the W41 A4 / W42 B1 cell
(18/21, pooled ci_lo +0.004, AM +0.316 ci +0.038, PM −0.047 ci −0.674, n=287) — the wave is
clean and the N1 delta is attributable to `news2_`.

## Verdict

**`news2_` does NOT lift pooled ci_lo or the PM cell — it is gate-negative in the news-only
cell.** N1 (news-only + news2_) drops the pooled ci_lo from +0.004 (N3) to −0.095 and the gate
from 18/21 to 16/21; n_trades falls 287→265 and PM n collapses 33→19 (INSUFFICIENT). N2 keeps
more of the base (170 feats): pooled ci_lo −0.034 (vs champion +0.012), n=297 (closest to the
300 bar but still short), PM expectancy −0.245. Nothing promoted; `evals/baseline.json`
untouched. The surprise/FOMC features as built (decayed last-surprise, fomc_today, one-hots,
schedule countdowns) add classification signal (N1/N2 pr_auc up, ECE down) but the act rule
over-trades into them at the val-tuned thresholds, so the gated expectancy CI does not clear 0.

## Free diagnostic (backlog row #1): FOMC-window PM on the champion's frozen OOS

Joined `news2_` flags onto `pool-w37-...-375a56f` OOS (2,336 rows) at the event timestamps
(join 2336/2336, zero missing; saved as `champion-oos-news2.parquet` during analysis). PM acted
rows n=34: FOMC-statement day exp **+0.052** (n=8) vs non-FOMC +0.193 (n=26);
`news2_ev_fomc` (statement within 24h) exp **−0.110** (n=8); `news2_high_impact_within_2h`
exp +0.017 (n=7) vs +0.197; surprise-quartile split is counter-signed (neg surprise +0.55/+0.45,
pos surprise −0.25/−0.38) — consistent with the Saporosz post-FOMC reversal reading, but n≈8,
so diagnostic only, not a gate input. AM fomc_today: exp 0.309 (n=15) vs 0.438 (n=289).

## Repro

```
modal run modal_app/app.py --job ingest-news2 [--force]        # -> /data/processed/news2_events.parquet
modal run modal_app/app.py --job news2-join --news2-pool features_pool_ES-NAS100USD-NQ-GC-SI_w45_slsweep_tpdol_v2.parquet
modal run modal_app/app.py --job train --exp pool-w46-n1-news2 --gpu L40S --dataset syncster-data/historical-market-data \
  --symbol POOL --features-file features_pool_ES-NAS100USD-NQ-GC-SI_w45_slsweep_tpdol_v2_news2.parquet \
  --labels-file labels_pool_ES-NAS100USD-NQ-GC-SI_w45_slsweep_tpdol_v2.parquet \
  --train-days 365 --step-days 15 --val-folds 8 --min-train-events 30 --alpha-margin 0.12 \
  --min-act-rate 0.20 --cal-method shrink --cal-mondrian --extra-drop-cols htf_,ote_,sess_,dl_
modal run modal_app/app.py --job eval --run-id <run_id> --matrix-size 95 --symbol POOL
python scripts/eval_gate.py runs/<run_id>/metrics.json --profile v2 --exclude-killzones SB_London --oos runs/<run_id>/artifacts/oos_predictions.parquet
```
