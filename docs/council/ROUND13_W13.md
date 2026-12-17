# Council ROUND 13 — W13 results & decision point (2026-12-17)

main @ `3d8bee8` + PR #17. Final W13 runs: `es-v4-*` (L40S, min-act-rate 0.30, alpha-margin 0.08),
metrics in `evals/es-v4-*.json`. Gate v2 with `--exclude-killzones SB_London --oos …`.

## Best run: es-v4-w45sltpdol (ES, w45, SL=sweep-extreme, TP=DoL), London excluded

PASS (8/21): pooled PR-AUC CI-lo **0.529 > base 0.483**; PBO **0.059** ≤0.10; MCC **0.177**; expectancy
at realistic per-kz cost **+0.169R** (AM +0.203R, PM +0.080R); breakeven 2.45R; positive years 0.70;
constant folds 10%.
FAIL: per-kz PR-AUC CI (PM 0.258 miss), expectancy CI-lo −0.065 (needs n≥300; we have 168), DSR 0.795
<0.90 (N=14 logged), ECE 0.108, Brier 0.256 ≈ base 0.250, conformal coverage 0.80-0.82 < 0.85 band.

## Consolidated finding across ROUND12-13 (ES futures, leak-free WFO, gate v1/v2)

- **Ranking edge is real and concentrated**: with the ICT-faithful label (SL beyond sweep extreme,
  TP at opposing DoL), pooled OOS PR-AUC 0.59-0.60 vs base 0.47-0.52 (CI-lo 0.53-0.55 > base),
  MCC 0.18-0.21, PBO 0.06-0.16 — vs SPX CFD where PR-AUC = base everywhere. Killzones: AM and
  London show the strongest ranking (CI-lo 0.54-0.60); PM weaker.
- **Net of realistic per-killzone spread costs** (ES: AM 0.112R, PM 0.125R, London 1.2R):
  AM +0.20-0.34R/trade, PM +0.08-0.25R, **London −0.7 to −1.0R (CI significantly negative)** →
  London is no-trade on ES at this spread; the advisor filters to AM/PM
  (`ES_RECOMMENDED_KILLZONES`).
- **AM+PM-only advisor**: +0.17-0.23R at realistic cost, cumR +28, but CI-lo ≈ −0.07 at n=168 —
  not yet significant; power analysis: need n ≥ ~300 acted (AM-only ~300) for CI>0.

## Decision point (W14)

1. **Extend ES history 2016→2008** via MarketParquet continuous ES 1-min (**$79 one-time**,
   training-only license — data-options-es.md) ≈ 2.5x more events → n_acted ~400-500 → CIs tighten
   past the gate. Highest-EV, cheapest next step. **Needs owner approval (purchase).**
2. If not approved: promote `es-v4-w45sltpdol` to `evals/baseline.json` as the current best (partial
   gate pass documented), ship the AM/PM-only advisor with abstain, and record "edge positive but
   not yet significant at available n" as the honest finding.
3. Remaining hygiene regardless: conformal coverage 0.80 (raise margin per-kz or ACI), ECE/Brier
   (calibration magnitude, not ranking, is weak), DSR N=M accounting.
