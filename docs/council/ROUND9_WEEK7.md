# Council ROUND 9 — week-7 results + strategic decision point (2026-12-16)

Branch `feat/groundwork-v2` @ `d73601e`. All runs L40S on Modal, artifacts in `evals/gbm-v6*.json`
+ volume `sbdrl-runs`. Gate = `scripts/eval_gate.py` (14 checks).

## Week-7 delivery

- **w7-confidence**: Mondrian per-killzone conformal (quantiles per killzone on pooled purged val
  tails), expanding-val calibration (isotonic/platt/auto picked per fold on val Brier only), alpha
  grid extension to 0.35 as recorded fallback. **ECE fixed: 0.046 (was 0.159)** on gbm-v6.
- **w7-events**: 9 label files per features run: per-killzone w45 sets (298/544/313), w60 (1,274),
  w45×v30, horizon variants. `--labels`, `--train-days`, `--min-train-events`, `--val-folds`
  passthroughs on the Modal train job; purged-fold embargo now capped by fold size (sparse-killzone
  folds were being emptied by the 60-event default).

## Results (all leak-free, gate-checked)

| run | events | folds | PR-AUC (base) | kz CI lo | trades | exp@0.1R | gate |
|---|---|---|---|---|---|---|---|
| gbm-v5-w45 (w45×v60) | 1,155 | 96 | 0.384 (0.381) | AM 0.330 ✔ | 100 | **+0.113** | FAIL 3/14 |
| gbm-v6 (w45×v30) | 1,155 | 96 | 0.368 (0.379) | all ✘ | 17 | −0.171 | FAIL 2/14 |
| gbm-v6-am (w45, AM only) | 544 | 134 | 0.377 (0.365) | — | 0 | — | MCC **+0.062** |
| gbm-v6-london | 298 | 81 | 0.364 (0.376) | — | 3 | −1.0 | ✘ |
| gbm-v6-pm | 313 | 78 | 0.363 (0.384) | — | 3 | −1.0 | ✘ |

## Honest conclusion after weeks 4–7

The pipeline is now fully trustworthy (leak-free, embargoed, honest calibration/conformal, real
PBO/DSR/gate) — and the measured answer is: **the Silver Bullet confluence as operationalized on
SPX CFD 1-min shows no statistically solid ranking edge in any killzone** (PR-AUC ≈ base everywhere;
best case w45×v60 has positive acted expectancy +0.113R@0.1R but CI includes 0, n=100). Known data
limitations: SPX CFD has **Volume=0** (all volume features dead), a CFD-reset bar, and no real
overnight session — the 03:00 "London" killzone is the most affected. v30 horizon is worse than v60.

## Decision point for the owner (week 8 options)

1. **Add ES futures 1-min data** (Databento/IQFeed or another source): real volume, overnight
   session, fixes the London killzone and revives volume/OFI features. Cost/licensing TBD — needs
   owner decision. Highest expected value.
2. **Feature/label search on existing data**: SHAP ablation on the w45 runs (AM shows MCC +0.062 —
   dig into which features carry it), sweep TP/SL ratios (2R/1R is arbitrary), min-move filter,
   session/week H-L DoL only.
3. **Accept and package**: ship the honest advisor with abstain-heavy behavior (it acts rarely and
   only when conformal+p agree), document "no edge on SPX CFD" as the finding, keep the gate.

Recommendation: 1 if data budget allows, else 2 (targeted at AM, the only killzone with positive
MCC), and 3 as the fallback deliverable either way.

## Addendum 2026-12-16 (coordinator) — h0d4r1/NSX checked, not usable
- `h0d4r1/NSX` (public, pinned `a170f015…`, WTFPL) is `DAT_MT_NSXUSD_M1_2010..2024.csv` in the same
  MT4 format, but the yearly files are ~1.2 KB (headers only; 2010 is 301 B) — effectively no data.
  The NSX features run ingested only 381,781 bars and produced 100 (w30) / 133 (w45) confluence
  events — too sparse to train. Multi-symbol plumbing is in place (`HF_DATASETS` registry in
  modal_app, symbol-suffixed artifacts) for when a real second dataset exists.
- Conclusion stands: week 8 = package the honest advisor on SPX; the NSX check is documented as a
  dead end.
