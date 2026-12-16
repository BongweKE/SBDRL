# Research & build plan

Evidence base: `docs/research/inbox/ml-research.md` (19 searches + URLs), `prior-experiments.md`,
`codebase-analysis.md`, `modal-playbook.md`, `devops-playbook.md`. Dates: groundwork 2026-03-30.

## Build order (weeks)
1. **Data pipeline** — `sbdrl ingest`/`eda` on Modal; validate `SOURCE_TZ` (NY-session vol peak),
   gaps, killzone counts, news coverage. Add ingest tests (DST, gaps, alignment). Optionally add ES
   futures 1-min (Databento/IQFeed) as a second source.
2. **Detectors + labels** — finalize FVG/MSS/sweep/OB/DoL detectors (`features/ict.py`, adapt
   `smc-engine`); confluence events in killzones; triple-barrier labels + MFE/MAE (`labels.py`);
   sanity counts vs literature (~50% raw FVG win rate after costs — confluence is the hypothesis).
3. **Baseline model** — LightGBM on the feature set; purged/embargoed anchored WFO; PR-AUC/Brier +
   trading metrics per killzone; SHAP to confirm ICT-theory feature behaviour.
4. **Fix-and-rebaseline (ROUND5 gate)** — see `docs/council/ROUND5_COUNCIL.md` P0/P1. Fix all
   lookahead leaks (causal swing pivots, OB `shift(-1)`, HTF `merge_asof`, FFD weights, WFO embargo =
   vertical horizon), sign bug, unified act rule, in-sample-calibration leak, faithful confluence
   (`sweep < MSS < FVG` inside killzone, 15–30 bar window), drop dead volume/news features; fix Modal
   `--gpu`/checkpoint/resume/run_id/secrets/CI items. Re-run detectors, re-baseline events, train GBM
   v3 on Modal with per-N-fold checkpointing; report CPCV→PBO, corrected DSR, PR-AUC + bootstrap CI
   per killzone, realistic cost sweep. **Edge gate** (encoded in `scripts/eval_gate.py`): PBO ≤ 0.10,
   corrected DSR ≥ 0.95, pooled OOS PR-AUC ≥ 0.36 with CI > 0.325 in every killzone, MCC ≥ 0.05,
   acted expectancy ≥ 0.05R @0.1R cost with CI > 0, n ≥ 300, ≥ 70% of years positive, ECE ≤ 0.05,
   Brier ≤ 0.2195, conformal coverage ∈ [0.85, 0.95].
5. **Confidence layer (honest)** — calibration/conformal fit on purged tail of each train fold only;
   reliability/ECE + OOS conformal coverage reported; act/abstain `(α, p_thresh)` tuned on purged
   validation slice; ensemble std; week-4 feature additions (DoL distance, premium/discount, FVG
   mitigation, trend-aware MSS, equal H/L pools, HTF alignment).
6. **Overfitting audit + packaging** — CPCV→PBO/DSR/cost sweep/ablations vs the edge gate; then run
   dirs + Modal Volumes + HF Hub model registry (`h0d4r1/sbdrl-models`) + model card; advisor emits
   `{direction, p̂, conformal_set, tier}` per killzone bar.
7. **Optional hybrid** — small PPO/SAC meta-labeler for bet-sizing on frozen GBM signals
   (`requirements-drl.txt`), vs fixed-fraction sizing under the same WFO.

## Open research questions (track in council rounds)
- ~~Correct `SOURCE_TZ` for the MT4 SPXUSD export~~ **RESOLVED 2026-03-30** (ROUND2/ROUND5): CSV `Time`
  = `America/New_York`; validated on all 3.5M bars (vol peaks 17:00/18:00 NY). Automate the tz check in CI.
- Optimal confluence definition & label horizon (vertical barrier, TP/SL multiples) — sweep under WFO.
- Whether ES futures data materially improves over SPX CFD (volume/overnight) — decide after week 1.
- Conformal variant (APS vs RAPS vs temporal CP for time series) — compare coverage/ECE.
- Feature set ablations (which ICT geometry features actually carry edge).

## SOPs
See `docs/sops.md` (dev-vs-cloud, Modal, secrets, run storage, EDA/train/eval commands, CI).

## Phase 2 (weeks 9-14, decided 2026-12-16 ROUND11) — ES futures data + label/target matrix

Evidence: `docs/council/ROUND11_SYNTHESIS.md` + the four ROUND11 expert reports. Headline: on
SPX CFD 1-min (Volume=0, no overnight) we measure exactly "no edge" (PR-AUC = base, PBO 0.28-0.5,
DSR 0.04-0.24, best expectancy +0.113R@0.1R n=100 CI incl. 0). Next phase:
1. W9: ingest FREE ES/NQ futures 1-min from HF `syncster-data/historical-market-data` (config
   `futures`, 2016-2026, real volume) via the `HF_DATASETS` registry; run features+variants on ES;
   label-variant dump (TP/SL 1.5-3R, SL=sweep-extreme, TP=DoL, horizon 20/30/60, retrace vs
   next-bar, window 45/60/90, min_sep 5); per-killzone cost model.
2. W10-W13: grid trains (L40S, <=$11.94/run hard cap) on densest variants; per-killzone models;
   ablations; act-rule frontier; cost-realistic gate v2 (pooled PR-AUC CI > base, >=2/3
   killzones, n>=300 @0.15R, PBO<=0.10 primary, DSR>=0.90 with N=M logged, Holm over the matrix).
3. W14: pre-registered primary + matrix CPCV-PBO; decision point (edge -> promote to
   evals/baseline.json + ship advisor; no edge -> keep ROUND10 honest advisor).
Budget: <= ~$145 total. Kill-criteria in `docs/council/ROUND11_next-phase.md`.
