# Council Round 4 — Week-3 GBM baseline under walk-forward (2026-03-30)

Run: Modal `train --exp gbm-baseline` (CPU), 131 anchored WFO folds (train 365d / test 90d / step 30d),
purged+embargoed calibration slice per fold, isotonic + conformal(α=0.10). Artifact:
`runs/metrics_gbm_v2.json` (from volume `sbdrl-runs/gbm-baseline-nogit-20261216-135048`).

## Headline metrics (OOS, 3,912 events, 45 features)
| Metric | Value | Read |
|---|---|---|
| base win rate (label=+1) | 0.325 | triple-barrier 2R:1R breakeven is 0.333 → all-events expectancy is **negative** (−0.024R) |
| PR-AUC (P(win) ranking) | **0.318** | **below base 0.325 → the 45 features do NOT rank winners** |
| Brier / ECE / MCC | 0.319 / 0.273 / −0.010 | poorly calibrated, no skill |
| acted trades | 918 / 3,912 | abstention works (conformal singleton + p≥0.5) |
| expectancy_R (acted) | **+0.033**/trade | vs −0.024 all-events → small positive selection |
| cum_R / maxDD_R | **+29.9R / −28R** | tiny over 13 yrs; path had a large drawdown |
| Sharpe per trade / DSR | 0.711 / ~1.0 | per-trade; PBO over folds still to compute |
| per-killzone PR-AUC | London 0.330, AM 0.315, PM 0.322 | none above base |

## Verdict
Honest baseline: **no convincing edge yet.** The GBM does not beat the base rate at ranking winners
(PR-AUC 0.318 < 0.325), and the small positive expectancy comes mostly from the 2R:1R payoff
asymmetry, not from selection. This is expected at week 3 with 45 basic features. The machinery
(WFO, purged folds, calibration, conformal abstention, R-metrics, checkpoint/resume, run artifacts,
HF-ready registry) is working and measured correctly.

## Critique / what must improve (week 4–5)
1. **Features:** add the ICT geometry that matters — distance-to-DoL, premium/discount, FVG
   size/age/mitigation, MSS displacement, more liquidity pools (prior session/week H-L, equal
   highs/lows), HTF trend, news flags. Current set drops all price levels (correct) but lacks DoL.
2. **Label:** binary win/loss may be too coarse — also try regression on `ret_R` / "DoL reached
   within N bars"; weight by uniqueness.
3. **PBO via CPCV** over the 131 folds + cost sensitivity; drop in-sample-only features.
4. **Costs:** current cost is flat 1e-4/|Δpos| on R; model real spread+slippage per bar.
5. **Confidence layer:** report reliability/ECE per killzone and conformal coverage; the act rule
   (singleton + p≥0.5) should be tuned on a validation slice, not hardcoded.
6. Direction is known at the event (we trade `direction`), so the model only needs P(win) — keep it.

## Next
Week 4: feature engineering (DoL/premium-discount/FVG-mitigation) + rerun; week 5: CPCV→PBO +
DSR + cost sensitivity + feature ablation; week 6: packaging (HF Hub model card + MLflow optional).
