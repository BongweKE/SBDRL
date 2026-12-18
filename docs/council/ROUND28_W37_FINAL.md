# Council ROUND 28 — W37 FINAL readout: gate ceiling 18/21 confirmed across W21–W37 (67 pool runs); 6sym US30USD anti-predictive finding; dual-variant promotion record — 2026-12-18

Branch `fix/round28` on main @ `2f51730`, PR **#80**. Docs-only round: no code changed; this round
compiles the **W37 final pooled wave (3 runs)** and its verdicts. All gate numbers below are gate v2
= `scripts/eval_gate.py <metrics.json> --profile v2 --exclude-killzones SB_London --oos <oos.parquet>`,
**re-run in this worktree** on read-only copies of the artifacts (from the `sbdrl-runs` volume staging
`/tmp/w37/runs` into this worktree's `runs/`, gitignored) after copying
`runs/pool-w37-*-metrics.json` + `artifacts/oos_predictions.parquet` (+ `config.json`) here; the re-run is
**byte-identical on every check value to the wave-time gate outputs** (`/tmp/w37/logs/gate-w37-*.txt`,
diffed `[PASS]/[FAIL]` + `value=` lines on all 3 runs). "Net" = acted expectancy in R at the realistic
per-(symbol, killzone) cost (ADR-0014), excl-London, from the `--oos` recompute; per-kz values show
`exp (ci_lo)`. The row-based variants (no `--oos`) are in `docs/analysis/run-metrics.csv`.
New this round: **3 W37 run rows appended to `docs/analysis/run-metrics.csv` (136 → 139 data rows)**
(generator validated byte-for-byte against the existing W36 rows first) and **3 metrics files copied
verbatim into `evals/`** (`evals/*.json` **143 → 146 files**); the matching `-oos.parquet` frames are in
`runs/` (gitignored) with the re-run gate outputs (`*-gate-regate.txt`, plus `-gate-v1.txt` /
`-gate-v2.txt` / `-gate-v2-excl-rowbased.txt` for the CSV). Dashboard
`dashboard/public/data/metrics.json` extended: 3 W37 rows appended to `ledger` (68 → 71) and a `W37`
entry appended to `waves` (16 → 17), schema unchanged (verified against `dashboard/lib/metrics.ts`
`LedgerRow`/`WaveRow`; JSON round-trip byte-identical). `evals/baseline.json` gained a **`variants`**
key (all existing fields intact) recording the dual-variant promotion. Dataset for all trains:
`syncster-data/historical-market-data`, `--train-days 365 --min-train-events 30`,
`--val-folds 8 --alpha-margin 0.12 --extra-drop-cols htf_`, embargo 60 bars,
pooled cost model `cost_model_kind = "pooled_by_symbol"` (ADR-0014), `n_configs_effective` = 95,
`cal_method=shrink cal_mondrian=True` (PR #75). Pools: **5sym = ES+NAS100USD+NQ+GC+SI (2531 events,
108 feats)**; **6sym = +US30USD (2931 events, 109 feats; US30USD features rebuilt with `--variants`)**.
W37 grid: 5sym s15, 5sym s20 (control), 6sym s15 — all shrink-mon.

---

## 1. W37 pooled wave — gate v2, excl-London `--oos`, re-run in this worktree, 21 checks

Hypotheses (from ROUND27 §3): close the last n≥300 gap on top of the s15 lever by adding symbols —
do SI / US30USD add *acted* events, not just events?

| run (short) | step | gate | net expR (CIlo) | AM expR (ci_lo) | PM expR (ci_lo) | n | PBO | DSR (N) | ECE | breakeven | remaining fails |
|---|---|---|---|---|---|---|---|---|---|---|---|
| w37 `5sym-s15` ★ | 15 | **18/21** | **+0.278 (+0.012)** | **+0.304 (+0.014)** | +0.069 (−0.612) | 277 FAIL | 0.009 | 0.9998 (95) | **0.0487 PASS** | 3.48R | n, PM ci, ≥2/3 |
| w37 `6sym-s15` | 15 | **15/21** | +0.004 (**−0.147**) FAIL | **−0.002** (−0.148) FAIL | +0.080 (−0.690) | **302 PASS** | 0.063 | **0.809 FAIL** (95) | **0.0392 PASS** | 1.03R | pooled exp, pooled ci, AM, PM ci, ≥2/3, DSR |
| w37 `5sym-s20` (control) | 20 | **16/21** | +0.194 (**−0.052**) FAIL | +0.182 (−0.064) | +0.305 (−0.379) | 297 FAIL | 0.012 | 0.9996 (95) | 0.0454 PASS | 2.63R | pooled ci, n, AM ci, PM ci, ≥2/3 |

Full run ids: `runs/pool-w37-{5sym-shrink-mon-s15-375a56f-20261218-212115,
6sym-shrink-mon-s15-375a56f-20261218-212113,
5sym-shrink-mon-s20-375a56f-20261218-212115}-*` (each `-metrics.json` + `-oos.parquet` +
`config.json`). Row-based gate variants for the CSV: 13/14, 16/22, 14/20 (5sym-s15); 10/14, 14/22,
12/20 (6sym-s15); 13/14, 16/22, 14/20 (5sym-s20). Excl-London `--oos` event counts: 1717/2336
(5sym-s15), 2090/2736 (6sym-s15), 1712/2329 (5sym-s20). Acted PM trades: 30 (5sym-s15, PM base 0.2459),
23 (6sym, base 0.2384), 29 (5sym-s20, base 0.2479). The `5sym-s15` model artifacts were pushed to HF
`h0d4r1/sbdrl-models` commit **`e24726581eea8c11ad58e0cd489bfd4b93fa2d0c`** (`e2472658`, wave-time log
`train-5sym-s15.log`).

## 2. Verdicts

1. **Gate ceiling 18/21 is now confirmed across W21–W37 (67 pool runs).** The best W37 run
   (`5sym-s15`) again lands at **18/21** — same ceiling as W32/W33/W34/W36. Nothing in three waves of
   levers (step-days, min-act, pool size, calibrator) has beaten it.
2. **The trio n≥300 + ECE≤0.05 + pooled CI>0 never co-occurs — now mapped precisely.** The density
   lever moves n monotonically with pool size at fixed step: 265 (W36 3sym s15) → **277 (5sym s15)** →
   **302 (6sym s15, n PASS)** — but the 6sym pool **poisons the pooled CI** (+0.004, ci −0.147 FAIL) and
   drags AM negative and DSR to 0.809 FAIL. The 5sym s20 control lands at n=297 (3 short) with ci −0.052
   FAIL. Step 15 remains the right fold density (ECE 0.0487 PASS on 5sym; 0.0392 on 6sym).
3. **6sym finding — US30USD is anti-predictive out-of-pool at the act threshold.** Per-symbol acted
   trades excl-London (net of per-(symbol, killzone) realistic cost, recomputed from the
   `--oos` parquet): ES n=90 **+0.122R** each, NAS100USD n=71 **+0.159R**, NQ n=83 **+0.077R**,
   GC n=3 −0.005R, SI n=5 −3.44R (cost artifact: SI realistic cost is 3.56R AM / 5.03R PM, so 5 acted
   trades are dominated by cost, not signal), and **US30USD n=50 net −0.204R each (AM n=49: −0.216R
   each)** despite a cheap cost model (0.017R AM / 0.024R PM) — i.e. the model's *high-proba* US30USD
   signals lose money out-of-pool. This is consistent with the PR #73 zero-shot transfer finding
   (US30USD/GC $10k sim: no transfer edge — honest negative). Adding US30USD to the training pool
   imports that anti-predictive symbol into the pooled expectancy and flips the pooled CI negative.
   **6sym REJECTED.**
4. **PM per-kz ci>0 is unsolved in every run ever** — 30 acted PM trades at base 0.246 in the best W37
   run cannot clear a day-block bootstrap CI (ci_lo −0.612). Hard statistical blocker, documented
   since W35; no lever in the W36/W37 grids touches it.
5. **Next levers if the search continues** (none run in W37): (a) symbol-filtered act rule — train on
   6sym but act only on ES/NAS100USD/NQ (keeps n from the 6sym density, drops the US30USD poison);
   (b) label variants (e.g. tighter tp_dol); or (c) **accept 18/21** — the honest ceiling.

## 3. Promotion decision record (dual-variant)

- **PRIMARY baseline (unchanged):** `pool-w30-3sym-m12-vf8-s20-mon-auto-ma20-9bf6dd1-20261218-062000`
  — n=318, pooled CI +0.045R, PBO 0.011, DSR 0.9996, breakeven 5.36R; ECE 0.0698 FAIL, PM ci FAIL
  (documented hard blockers; re-gates 16/21 on the current `--oos` path — ROUND27 §2.6).
- **NEW CALIBRATED VARIANT:** `pool-w37-5sym-shrink-mon-s15-375a56f-20261218-212115` — **18/21**,
  **ECE 0.0487 PASS**, pooled **+0.278R CI +0.012 PASS**, AM +0.304R **CI +0.014 PASS**, n=277,
  PBO 0.009, DSR 0.9998, breakeven 3.48R; HF commit `e2472658`. Recommended for live use **when
  calibrated probabilities matter more than trade count** (ECE-pass + CI>0 co-occur; n=277 < 300).
  Neither variant dominates the other on the gate: primary wins on n (318 vs 277) and breakeven
  (5.36R vs 3.48R); calibrated variant wins on ECE (PASS vs FAIL) and AM ci (+0.014 vs the
  baseline's documented AM pass but with ECE fail). Both recorded under the `variants` key in
  `evals/baseline.json` (existing fields intact).

## 4. Files cited

`runs/pool-w37-{5sym-shrink-mon-s15-375a56f-20261218-212115,
6sym-shrink-mon-s15-375a56f-20261218-212113,
5sym-shrink-mon-s20-375a56f-20261218-212115}-*`
(each `-metrics.json` + `artifacts/oos_predictions.parquet` + `config.json`, copied read-only from the
`sbdrl-runs` volume staging `/tmp/w37/runs` into this worktree's `runs/`; gate outputs re-run here:
`*-gate-regate.txt` (v2 excl-London `--oos`, byte-identical check values to wave-time
`/tmp/w37/logs/gate-w37-*.txt`) plus `-gate-v1.txt` / `-gate-v2.txt` / `-gate-v2-excl-rowbased.txt` for
the CSV),
`evals/pool-w37-*-metrics.json` (3 new verbatim copies, 146 total),
`evals/baseline.json` (`variants` key added; existing fields intact),
`docs/analysis/run-metrics.csv` (139 data rows),
`dashboard/public/data/metrics.json` (ledger 71 rows, waves 17 incl. W37),
`dashboard/lib/metrics.ts` (schema contract), `docs/council/ROUND27_W36.md`,
`docs/council/ROUND25_W33-W34_FINAL.md`, `scripts/eval_gate.py`, PR #80. Date: 2026-12-18.
