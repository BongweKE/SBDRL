# Council ROUND 6 — week-4 fix-and-rebaseline results (2026-12-16)

Branch `feat/groundwork-v2` @ `55add7f`. Run: `gbm-v3` on Modal L40S (resumable, checkpointed,
run_id carries git sha), artifacts in `evals/gbm-v3-leakfree.json` (volume `sbdrl-runs`).

## What the ROUND5 P0 fixes changed

- **Re-baselined events: 3,912 → 858** (strict causal `sweep < MSS < FVG` inside killzone, 30-bar
  window, retrace entry). Direction balanced (451/407); killzones London 220 / AM 395 / PM 243;
  labels 536 down / 321 up / 1 flat; 76 features on all 3,497,069 bars (HTF join now ~100% populated).
- **Leak-free training**: causal pivots, no `shift(-1)`, WFO embargo = 60 bars, sign bug fixed,
  one act rule, calibration on held-out val tail. 33 usable WFO folds (min_train_events=50 filters
  the rest of 144 windows).
- **Pooled OOS PR-AUC 0.403 vs base 0.402** — at base, not below it (was 0.318 < 0.325 pre-fix).
  Per killzone: PM 0.506 (CI lower 0.336 — clears), AM 0.380 (CI lo 0.291), London 0.353 (CI lo 0.261).
- **Edge gate: FAIL 3/12** (`scripts/eval_gate.py` on the enriched metrics.json). Coverage 0.945 ✔,
  pooled PR-AUC ≥ 0.36 ✔. Failing: act rule fires **0/858 events** (PBO/DSR/cost-sweep/per-year
  undefined → FAIL), MCC −0.026, ECE 0.142, Brier 0.264 > base 0.240, AM/London CI lower ≤ 0.325.

## Diagnosis (for week 5)

1. **Act rule is over-strict**: per-fold tuning of (α, p_thresh) on a tiny purged val tail picks
   extremes; conformal singleton ∧ p≥thresh never fires → 0 trades → no trading evidence at all.
   Tune (α, p_thresh) on POOLED purged val across folds (or per-killzone), report coverage, and
   consider conformal set for sizing rather than hard gating.
2. **Calibration weak on 858 events**: ECE 0.14, Brier above base-rate → GBM overconfident at this n.
   Stronger regularization / fewer features / more val data for isotonic; check reliability curve.
3. **London & AM killzones below base** → add the week-4 feature layer (DoL distance in ATR,
   premium/discount, FVG size/age/mitigation, MSS displacement, sweep wick depth, equal H/L
   pools, HTF slopes now that the join is fixed, bars-since-killzone-open, ATR percentile) and
   consider per-killzone models or killzone-interaction features.
4. **Event scarcity**: 858 events / 33 folds is thin. Options: shorter train window (365→180d),
   lower min_train_events, confluence window 30→45, or label-horizon sweep — all under WFO, no
   peeking at test.

## Week-5 plan (spawned as w5-features + w5-actrule)

- **w5-features**: implement the week-4 feature layer in `features/**` (leak-free, known-answer
  tests), rerun Modal `features` job, report new event counts.
- **w5-actrule**: fix the confidence layer in `train.py`/`models/calibration.py` — pooled purged
  tuning of (α, p_thresh), honest coverage, enough acted trades; improve calibration (regularization,
  reliability/ECE); keep the single act rule identical per-fold and aggregate.
- Coordinator then reruns `train --exp gbm-v4` on Modal and re-runs the gate; council ROUND7
  reviews whether any killzone clears base with CI.
