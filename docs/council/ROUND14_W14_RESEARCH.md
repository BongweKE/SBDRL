# Council ROUND 14 — W14 run results + research synthesis; W15 approved to start (2026-12-17)

main @ `fc45c5e` — merged research docs PR #20 (`docs/research/lit-synthesis-2026-12-17.md`), #21
(`docs/plans/W15.md`), #22 (`docs/analysis/factor-attribution.md` + `run-metrics.csv` +
`plan-vs-progress.md`); W14 runs `es-v5-*` @ `191a57c` (PR #19 flag passthroughs), metrics in
`runs/es-v5-*-metrics.json` (+ `-oos.parquet`). Gate v2 re-run for this round, read-only:
`scripts/eval_gate.py … --profile v2 --exclude-killzones SB_London --oos …` → **6/21** for the best run.

## 1. W14 runs — metrics table (ES, `syncster-data/historical-market-data@eff0dac5`, 2016-05→2026-10)

| run | labels / flags | events × folds | PR-AUC (base) | MCC | trades | cum_R | expectancy (gross) | PBO | DSR (corr / naive) | coverage OOS | gate v2 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **es-v5-w60sltpdol** | w60×v60, SL=sweep, TP=DoL, pooled | 973 × 112 | **0.602 (0.474)**, CI-lo 0.545 | **0.211** | **244** | **+47.6** | **+0.195R** (hit 0.652, payoff 0.883, Sharpe/trade 2.27, maxDD −13.1R) | **0.128** | **0.705** / 1.0 (N=18) | 0.832 (AM 0.844 / Lon 0.851 / PM 0.788) | **6/21 excl-London (oos recompute)** |
| es-v5-w45sltpdol-aci | w45×v60, slsweep/tpdol + ACI γ=0.02 | 861 × 112 | 0.589 (0.488) | 0.177 | 280 | +60.7 | +0.217R | — | — / 1.0 | **0.789** (AM 0.801 / Lon 0.789 / PM 0.771) | 2/20 row-based |
| es-v5-pm (per-kz PM only) | w45, SB_PM file, isolated model | 213 × 92 | 0.381 (0.374) ≈ base | 0.081 | **7** | +2.0 | +0.286R | — | — / 0.882 | 0.810 | 2/16 → **FAILS** |
| es-v5-am (per-kz AM only) | w45, SB_AM file, isolated model | 371 × 99 | 0.412 (0.406) ≈ base | −0.082 | **3** | −3.0 | −1.0R | — | — / 0.5 | 0.838 | 1/16 → **FAILS** |

Sources: `runs/es-v5-w60sltpdol-191a57c-20261217-013851-metrics.json`,
`runs/es-v5-w45sltpdol-aci-191a57c-20261217-013852-metrics.json`,
`runs/es-v5-pm-…-013855-metrics.json`, `runs/es-v5-am-…-013855-metrics.json`;
`docs/analysis/run-metrics.csv:33-37`; gate output re-run 2026-12-17.

### Gate v2 detail, es-v5-w60sltpdol with `--exclude-killzones SB_London --oos` (610/906 events kept) — 6/21 PASS

- **PASS:** cost model covers killzones (AM 0.112R / PM 0.125R / London 1.2R); #1 pooled PR-AUC
  CI-lo **0.545 > base 0.474**; #7 MCC 0.211; #10 London coverage 0.851 in band (the only kz that
  passes coverage); #12 **breakeven cost 1.10R ≥ 0.2R** (vs realistic 0.11–0.13R RTH, ~1.2R at 03:00 —
  huge margin); #13 constant folds 9/112 = 8%.
- **FAIL:** #2 PM PR-AUC CI-lo 0.298 < 0.325 (AM 0.541 clears, London 0.595); #3/#4 expectancy at
  realistic per-kz cost +0.012R pooled (AM +0.049, PM −0.066), CI-lo −0.211, n_trades 147 < 300;
  #5 PBO 0.128 > 0.10; #6 DSR 0.705 < 0.90 (N=18 logged); #8 ECE 0.121; #9 Brier 0.2495 ≈ base 0.2493;
  #10 pooled coverage 0.832, AM 0.844, PM 0.788 < 0.85; #11 positive-year fraction 0.5 < 0.6 on the
  London-excluded set (0.70 all-kz).

### Findings

- **Pooled model + Mondrian conformal + killzone exclusion (London no-trade) remains the path.** The
  per-killzone isolated models are fold-starved and fail outright: PM has only 213 events over 10.5 y
  (~20/yr), early anchored folds sit below `min_train_events` and are skipped, the act rule rarely
  fires (7 trades; AM 3 trades, MCC −0.08) — PR-AUC ≈ base in both. This confirms
  `docs/analysis/factor-attribution.md` §2.5: pooling + per-killzone *costs* beats per-killzone *models*.
- **w60 > w45 on PR-AUC** (0.602 vs 0.589, base 0.474 vs 0.488) at matched label; w45 retains the edge on
  robustness (v4 PBO 0.059 vs w60's 0.128) — the TP/SL sweep (W15a) is what should decide the window.
- **ACI did not move coverage**: es-v5-w45sltpdol-aci OOS coverage 0.789 vs 0.803 without ACI
  (γ=0.02, 1,819 steps; per-kz q drifted ≤0.036) — **deprioritize ACI**; the coverage fix stays with
  denser cells + `alpha-margin` (W15 §2/§7), matching factor-attribution §2.5.
- Ranking edge is real (CI-lo 0.545 > base; PBO/DSR above zero-skill); the economic gate (#3/#4/#14/#15)
  is still under-powered at n=244 (147 after London exclusion) — exactly the ROUND13 n≥300 gap.

## 2. Synthesis of the three merged research docs (PRs #20–#22) — where they reconcile

- **`docs/research/lit-synthesis-2026-12-17.md`** top-10, re-ranked by W14 evidence: (1) **TP/SL frontier
  sweep** `tp_r {1.0,1.5,2.0} × w {45,60} × {slsweep, tpdol}` + capped-DoL `dol_r`, select by
  **expectancy CI-lo at per-killzone cost** (breakeven p\* = (1+c)/(1+tp_r)): tp_r=2.0 predicted winner;
  (2) **meta-labeler as a filter** on frozen GBM signals (AFML ch.3 §3.6–3.7; ADR-0002-compliant —
  side stays GBM, meta-model only filters/sizes); (3) ~~ACI per killzone~~ — **now tested in W14, no
  coverage gain → dropped below the line~~; (4) embargo hardening (90 bars) + honest N=M trial
  ledger for DSR; (5) bar-level **microstructure features** (Kyle-λ, signed-volume OFI, volume-burst z,
  body/wick); (6) event-conditional features (mins-to-news, GARCH σ̂, 2-state HMM); (7) AFML z-map
  probability→size; (8) gate v2 hygiene (per-kz MCC, precision@acted, expectancy CI-lo>0 @n≥300);
  (9) HAR/GARCH residuals as **features only** (co-signal would conflict ADR-0002); (10) RL sizing
  sandbox (PPO size {0,½,1}, cost-aware reward) vs fractional-Kelly baseline.
- **`docs/analysis/factor-attribution.md` + `run-metrics.csv` (38 rows):** the two factors that moved
  every metric are **ES futures data** (ΔΔPR-AUC ≈ +0.04, PBO 0.28→0.003 vs SPX CFD) and the
  **SL=sweep-extreme + TP=DoL label** (ΔΔ ≈ +0.10–0.12, MCC doubled) — both necessary, partially
  confounded (label only ever run on ES). Levers that did **not** help: sep5 at w45, retrace entry,
  SL=sweep alone, per-kz isolated models, shorter train windows, ACI/alpha-margin on coverage,
  NQ (ranking replicates, robustness doesn't: PBO 0.79, DSR≈0). London is no-trade at the 1.2R spread
  (exp −0.7…−1.0R, CI significantly negative) → `ES_RECOMMENDED_KILLZONES = (SB_AM, SB_PM)`.
- **`docs/analysis/plan-vs-progress.md`:** the build followed the plan's structure; the results
  overturned its priors (SPX-CFD-first sequencing, gate v1 thresholds/flat 0.1R cost, MLflow default,
  DRL hybrid). The one open plan item was the W14 decision point — resolved below. Doc drift noted:
  `docs/architecture.md:62` still says "MLflow optional" (ADR-0006 amendment rejected it).
- **`docs/plans/W15.md`** turns the lit-synthesis top-10 into an ordered wave: **W15a** (cheap, first) =
  code PR → ONE `--variants` features run → **14 L40S trains** (12 TP:SL-sweep cells
  `tp_r{1.0,1.5,2.0} × w{45,60} × exit{slsweep, slsweep+dol_r}` + 2 per-kz diagnostic runs AM/PM with
  `min-train-events 10`) → evals → gate v2 per run + `--matrix` Holm (N=M=14); **sizing module is
  eval-side only** (no retrain); + **5 microstructure features** (session VWAP dev in ATR, volume
  profile POC/percentile, overnight range/gap, Parkinson/GK vol, OFI slope + higher moments).
  **W15b** (after W15a results) = event-conditional TS baselines (GARCH/ARIMA/HMM) **at confluence
  events only** as precision filters + ADR-0002-compliant RL meta-labeler (PPO/SAC on frozen GBM).
  Budget: W15 ≈ $30–50 expected, hard cap ≈ $190.
- **Reconciliation:** all three docs converge on the same ranking — TP/SL sweep selected by expectancy
  CI-lo at per-kz cost (lit #1 = W15 §2 = factor-attribution's "select on economics, not PR-AUC"),
  pooled model + Mondrian + London no-trade (factor-attribution §2.5/§2.7 = W15 §3 decision), sizing
  module (lit #7 = W15 §4), meta-labeler as filter (lit #2 = W15b §5), TS filters at confluence only
  (lit #6/§8 = W15 §6), microstructure top-5 (lit #5 = W15 §7), and ACI **deprioritized** (lit #3 vs
  the W14 ACI run result). No conflicts; the only ADR flag is HAR/GARCH as co-signal (lit #9) — kept
  as features.

## 3. Verdict + next phase (2026-12-17)

1. **W14 verdict:** best = `es-v5-w60sltpdol` (pooled w60 slsweeptpdol): PR-AUC 0.602 vs base 0.474
   (CI-lo 0.545), MCC 0.211, 244 trades, cum_R +47.6, expectancy +0.195R gross, breakeven cost 1.10R vs
   realistic 0.11–0.13R; gate v2 excl-SB_London **6/21 PASS** — ranking edge confirmed, economic
   significance still blocked on n≥300 and PM/coverage/ECE fails. Per-kz isolated models (am/pm) FAIL;
   ACI is a no-op on coverage.
2. **Approve W15a start** per `docs/plans/W15.md` ordering (§8 schedule): code PR (labels/config
   `dol_r` + 10 cells, `killzone_window=60`, sizing plumbing, features §7, tests) → 1 features run →
   14 trains → 14 evals → gate v2 + matrix Holm → sizing re-eval on the 2–3 best runs. W15b (TS filters,
   RL meta-labeler) only after W15a results.
3. **Pre-registered W15 decision point** (W15 §9): if ≥1 run passes gate v2 individually **and** the
   matrix Holm rejects at α=0.05 → promote the best run to `evals/baseline.json` and ship the AM/PM-only
   advisor with abstain; otherwise record "edge positive but not significant at available n" and take
   the ROUND13 item-1 data extension.
4. **Open owner decisions (unchanged, still blocking):**
   - **HF write token for the model registry `h0d4r1/sbdrl-models` is still missing** — push path
     exists (`models/registry.py:60`, `modal_app/app.py --push`, `docs/advisor.md:123-127` expects
     `modal secret create sbdrl-hf-write HF_TOKEN=…`) but no write token is provisioned
     (`REVIEW_2026-03-30_infra-ci.md` HIGH-5), so model promotion/packaging cannot complete.
   - **MarketParquet ES 2008–2016 extension ($79 one-time, training-only license)** deferred —
     ROUND13 item 1, `docs/research/inbox/data-options-es.md:53`, W15 §11 out of scope; fallback if
     W15 still fails #14/#15.
   - **`evals/baseline.json` still the pre-fix week-3 gbm-v2** ("do not promote a failing run",
     `evals/baseline.json:3`) — promotion of the best ES run is pending the W15 gate + the missing HF
     write token.

**Files cited:** `runs/es-v5-*-metrics.json` (4), `runs/es-v5-w60sltpdol-191a57c-20261217-013851-oos.parquet`,
`evals/baseline.json`, `docs/council/ROUND12_ES.md`, `ROUND13_W13.md`,
`docs/research/lit-synthesis-2026-12-17.md`, `docs/analysis/factor-attribution.md`,
`docs/analysis/run-metrics.csv`, `docs/analysis/plan-vs-progress.md`, `docs/plans/W15.md`,
`docs/research/inbox/data-options-es.md`, `docs/advisor.md`, `docs/council/REVIEW_2026-03-30_infra-ci.md`,
`scripts/eval_gate.py` (`--profile v2`, `--exclude-killzones`, `--oos`), `src/sbdrl/eval/costs.py`,
`src/sbdrl/advisor.py:90`.
