# Council ROUND 11 — synthesis: first-principles review & next phase (2026-12-16)

Inputs (merged to main in PR #9): `docs/research/inbox/lit-metrics-edge.md`,
`docs/council/ROUND11_diagnosis.md`, `docs/research/inbox/data-options-es.md`,
`docs/council/ROUND11_next-phase.md`. PRs #1, #3-#9 merged via gh; main @ 269fbbd.

## Answers to the owner's questions

**What is standing between our models and good performance?** Four compounding causes, ranked
by expected impact (ROUND11_diagnosis): (1) the **label** — TP=2R/SL=1×ATR(14) with
1-min ATR ≈ 0.3–0.7 pt makes "2R" a 2–5 pt move (well under ICT's own ES min-move), base win rate
38–40% vs the 33.3% null gives only ≈+0.16R gross before costs; (2) **costs** — gate's flat 0.1R is
3–13× optimistic vs the real SPX-CFD spread in R (≈0.16–0.35R RTH, ≈0.9–2.7R at the London open), so
the best result (+0.113R@0.1R) flips negative at realistic cost; (3) the **data** — SPX CFD has
Volume=0 (the entire order-flow feature block is dead) and no real overnight session, and the 1-min
literature (NBER w30366, Boller et al. 2025) says residual 1-min predictability lives in order
flow and in the ~4h around the European open — exactly what our data lacks; (4) **sample size** —
858–1,155 events / 13 years (≈1 per 3–4 days) with 92 features made early folds literally constant
(ROUND7), and the event definition is ~10× stricter than ICT's discretionary setup.

**What metrics are we getting, and what does the literature say?** Pooled OOS PR-AUC 0.368–0.403 vs
base 0.325–0.402 (i.e., chance — PR-AUC chance = base rate, Davis & Goadrich), MCC ±0.06 (noise),
Brier 0.24–0.28 vs base-rate 0.22–0.24, ECE 0.046 (good, after the week-7 fix), conformal coverage
0.68–0.95 (0.68 = classic exchangeability under-coverage; 0.92–0.95 per-killzone = honest),
PBO 0.28–0.50 (straddles the pure-noise 0.5), corrected DSR 0.04–0.24 (far below the 0.95 "true
Sharpe>0" bar), acted expectancy +0.113R@0.1R on n=100 with CI [−0.17, +0.40] — **not significant**;
CI-lower > 0 at our per-trade std (1.46R) needs n ≥ 645. Verdict: every number we have is exactly
what "no edge" looks like; nothing indicates a real signal yet, and nothing is broken — the
measurement is now trustworthy.

**Can we do better? How do we proceed?** Yes, in this order (ROUND11_next-phase + data-options):
1. **Free ES futures 1-min data exists and drops into our plumbing**: HF
   `syncster-data/historical-market-data` (config `futures`) has ES & NQ 1-min 2016-05→2026, 3.6M
   rows each, real volume, ~23h/day — zero cost, verified by direct download. Plus
   `Khanhpham1992/es-futures-1m` for a 2020-2023 head-to-head vs SPX CFD. This revives the volume/OFI
   block and gives the 03:00 London killzone real flow (where Boller et al. 2025 find the only
   surviving 1-min predictability, Sharpe ≈1.6 after costs around the European open).
2. **Label/target variants** (one cheap features run): TP/SL multiples 1.5–3R, SL=sweep-extreme /
   TP=DoL, hit vs sign(ret_R) vs MFE labels, horizon 20/30/60, entry retrace vs next-bar, confluence
   window 45/60/90, min_separation 5 — attack the target, the binding constraint.
3. **Cost realism**: per-killzone cost model from measured ATR + spread; gate at realistic cost;
   power analysis says we need n≥300 acted trades with CI>0 — denser variants + ES events (5–10k)
   make that feasible.
4. **Gate v2** (ROUND11_next-phase): pooled PR-AUC CI > base, ≥2/3 killzones, n≥300 @0.15R,
   PBO ≤0.10 primary (≤0.35 across the matrix), DSR ≥0.90 with N=M logged, Holm correction over
   the ~24-config matrix, ONE pre-registered primary experiment, CPCV-PBO over the whole matrix
   (PBO ≥ 0.5 ⇒ kill).

**How do initial plan and current results relate?** The original plan deferred the "ES futures
vs SPX CFD" decision to after week 1; ROUND11 shows the decision is now forced by evidence: SPX
CFD structurally cannot carry the microstructure/London-open edge the literature points to, and a
free ES source exists. So the plan's optional branch becomes the main line, while the SPX pipeline
stays as the honest-advisor fallback (ROUND10 deliverable).

**Wins to build on right now:** leak-free WFO machinery + real edge gate (PBO/DSR/CIs) — nothing
is overfit-able past it silently; Mondrian per-killzone conformal at honest coverage; resumable
sha-tagged Modal runs with cost caps; multi-symbol plumbing (HF_DATASETS registry); packaged
advisor with provenance + model card; 111 green tests + green CI. These make the next phase cheap:
every experiment is one features run (~$0.30 CPU) + one L40S train (≤$11.94 hard cap).

## Next phase (weeks 9–14, per ROUND11_next-phase)

- **W9**: ES/NQ ingest + features/variants on Modal (free HF source); label-variant dump
  (TP/SL × horizon × entry × window) on SPX and ES; per-killzone cost model.
- **W10–W13**: grid trains on the densest variants, per-killzone models, ablations, act-rule
  frontier, cost-realistic gates, WFO variants. Budget ≤ ~$145 total at L40S.
- **W14**: pre-registered primary + matrix PBO; decision: edge found → promote to evals/baseline
  and ship advisor; no edge → keep the ROUND10 honest advisor and document the finding.
