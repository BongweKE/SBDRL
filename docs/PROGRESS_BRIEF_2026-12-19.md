# SBDRL progress brief for the owner — 2026-12-19 (W35 → W46, exit-sizing + feature-ablation + ceiling-attack + per-kz-alpha + EV-act-rule/FOMC/v5-sizing + label-sweep/SSL + alpha-above-floor/news2/hmm-bag waves; promoted pair unchanged)

Update to `docs/PROGRESS_BRIEF_2026-12-18.md` covering the twelve research waves W35–W46
(2026-12-18 → 2026-12-21). Plain language: what each wave changed, the W40–W46 verdicts, the
promoted model (unchanged), and what remains unproven. Detailed per-wave readouts are in
`docs/council/ROUND26…ROUND37*.md`, the run ledger in `docs/analysis/run-metrics.csv`
(195 rows) and `evals/*.json` (202 files).

---

## 1. The W35 → W41 arc (what changed, best result each wave)

| Wave | What changed | Best run | Gate v2 excl-London | Net expR (CIlo) | Key numbers |
|---|---|---|---|---|---|
| W35–W36 | shrink calibration + Mondrian, s15/s20, ma15/ma20 | `pool-w36-4sym-shrink-mon-ma20-s15` | 17/21 | +0.24R | ECE still failing on most arms |
| W37 FINAL | 5sym pool (add SI), shrink-mon-s15 | `pool-w37-5sym-shrink-mon-s15` | **18/21** | **+0.278R (CIlo +0.012)** | ECE **0.0487 PASS**, AM +0.304 (ci +0.014), PM +0.069 (ci −0.612), n=277, PBO 0.009, DSR 0.9998, HF `e2472658` — new calibrated variant |
| W38 | longer OOS span (train 300/330d), margin 0.10 | `td330` | 15/21 | +0.174R (ci −0.091) | longer span REJECTED (ECE/DSR degrade); fp08 haircut = pure 0.8× scale |
| W39 FINAL | AFML meta-label act rule, BetaCalibrator | `shrink-mon-s15-meta` | **18/21** (gate-identical to W37) | +0.278R | meta gate dropped **0/408** acts (near no-op); beta ECE 0.0563 loses to shrink — REJECTED |
| W40 | exit-time caps (timecap labels) + kelly_p/conf_kelly sizing; PR #86 gate v3 + trading_metrics_ext; PR #88 causal news_ features | `base` (= W37 champion, byte-identical) | **18/21** | +0.278R (CIlo +0.012) | caps REJECTED (default AM 12:30/PM 15:30 → 13/21, PM flips to **−0.218**); kelly sizing shrinks (+9.3R vs +77.1R unit, b≈0.557<1); PR #86/#88 code landed, news_ not yet in any wave (108 feats) |
| W41 | news_/ote_/sess_ ablation on the rebuilt 5sym pool v2 (239 cols: news_=19, ote_=12, sess_=31, 0 NaN; PR #90 + #93) | `a3dropotesess` (news-only) and `a4dropall` (control) | **18/21** | +0.275R (CIlo +0.004) | full 62-col set **17/21** (pooled CI flips to −0.039 though n=311 PASSES); ote_+sess_ alone worst 16/21; news-only keeps 18/21 with best AM CIlo +0.038; A4 control = W40 base; cap/min-act arms non-binding; **nothing promoted** |
| W42 | min-act sweep + symbol subsets + vf12 vs the 18/21 ceiling on the news-only cell (PR #96); gate v4 shipped (ADR-0016, PR #95) | `b4ma20` (3sym) strongest 18/21; `b1ma15`/`b2ma10` byte-identical to W41 A3 | **18/21** (B5 15/21) | +0.319R (CIlo +0.023, B4) | min-act 0.15/0.10 **byte-identical** to A3 (n=287) — floor non-binding both directions, density set by coverage band [0.97,1.0]; drop-SI collapses PM n 33→18 (ci −0.980) → PM blocker = **event-count power, not cost**; B4 3sym best quality (breakeven 6.22R, calmar 30.1) but n=247 → not promoted; vf12 15/21 rejected (n=294, CI −0.118, ECE 0.0510); **nothing promoted** |
| W43 | per-kz conformal alpha code (`--alpha-kz`, PR #99) + 7sym pool expansion + pure-SB falsification control; transfer-sim `/simulate` (PR #97) | `c2-pm15` best: 18/21 v2 / 19/20 v4, pooled CIlo +0.033 (best so far) | **18/21** (C1/C4 15/21, C3 17/21, C5 14/21) | +0.317R (CIlo +0.033, C2) | alpha direction pinned: **LARGER alpha → narrower sets → MORE acts**; PM override 0.15/0.12 < grid 0.2 → alpha_eff 0.03/0.02 < 0.08 floor → PM n 30→10/6 (wrong way); **PM acting needs SB_PM ≥ ~0.33**; C1 7sym n=335 (only n≥300 pass) but pooled CIlo −0.288 → pool expansion hurts; C5 pure-SB control 14/21 → volume-confluence block carries real signal; transfer-sim SPX500USD zero-shot +0.029R CI[−0.072,+0.093] at 4 acted, $10k sim ≈ flat ($10,067/$10,133) — no out-of-pool edge, `/simulate` live on Railway; **nothing promoted** |
| W44 | EV act rule (`--act-rule ev`, PR #105, arms D1–D5) + FOMC/PM conditioning (PR #104) + gate v5 sized (ADR-0017, PR #106, arms S1–S5) | `d4-ev-tp30` the only positive arm: 8/21 but pooled +0.104 CIlo −0.060, AM PASS +0.235/+0.005 (n=307) | **8–9/21 on all D arms** (row-based 3–9/14) | +0.104R (CIlo −0.060, D4) | EV at mult 1.0 **over-acts** (n 600–980 vs 277, PBO 0.63–0.74, breakeven ≤0) — the extra trades are net negative at realistic per-kz cost; **alpha-kz inert under ev (D2==D1)**; D4 labels `tp_r=3 sl=atr1.0` (window-30 cell, 1908 events) + ev = ONLY positive arm (breakeven 2.72R, val +514.9R) but PM still fails and ECE 0.101 → 8/21, confounded (window-30 + ev) → W45 clean tp×sl×act-rule sweep; FOMC: shipped calendar has no 14:00-NY events → ±30/60-min arms vacuous; **PM edge is non-FOMC technical** (+0.132R n=25 vs −0.250R n=5), no news filter lifts PM ci_lo>0; per-dow PM Wed +0.53/Fri +2.85 vs Mon −0.64/Thu −1.11/Tue −0.25; 2021 & 2024 zero acted PM; v5 on unit parquet **23/24** (only n_trades 277<300); sizing S1–S4 sized ci_lo<0, S5 uniform 0.5 = exactly half → **sizing cannot create edge, REJECTED again with per-event b_e**; **nothing promoted** |
| W45 | clean TP:SL label sweep × act-rule at fixed w30 (PR #108, L1–L6, de-confounds D4) + SSL `dl_` embeddings into the GBM (PR #109, X1–X3, pretrain on all 8.58M pool bars) | `l5-tp30-ev12` best pooled CIlo −0.030 (9/21); `x2-ctrl` 18/21 control | **no L cell ≥18/21** (max 11/21 L6); X1/X3 16/21 | +0.131R (CIlo −0.030, L5) | 3:1 R:R is an **ev-rule × label interaction, not robust**: threshold rule on w30 labels acts on 4 (L1) / 0 (L3) trades; L4 == D4 bit-identical (window confound excluded); L6 (1:1.5) positive point +0.068 but n=149, CIlo −0.157, best PR-AUC 0.483 — density ≠ edge; **dl_ REJECTED**: X1 worse than X2 control on every axis (pooled CIlo −0.083 vs +0.004, PR-AUC CIlo 0.587 vs 0.619) — redundant/harmful vs engineered features at n=2531 (lit §1.0 GBM≥DL); tp_r=4/sl=atr1.5 not emittable (tp_rs max 3.0) → one-line code change W46+; SSL pipeline (pretrain→embed→join, zero-NaN, leakage-tested) proven at ~$0.45; **nothing promoted** |
| W46 | alpha-kz ABOVE the floor to ADD acts (PR #113, P1–P6) + news2_ FF-calendar surprise/FOMC features (PR #112, ADR-0018, N1–N3) + HMM regime features + seed-bag B=5 (PR #111, H1–H4) — all on the champion news-only cell | `p6-ctrl` / `n3-control` / `h4-control` 18/21 controls reproduce the cell | **no treatment arm ≥18/21** (P1–P5 13–14/21; N1/N2 16/21; H1 15/21, H2/H3 16/21) | +0.275R (CIlo +0.004, controls only) | **n≥300 is an act-QUALITY bound, not quantity**: P1–P5 add acts (n 520–602, PM 33→57–88) but pooled CIlo flips negative (−0.105…−0.121) and coverage undercovers (0.60–0.78); PM expectancy NEGATIVE at n≥40 (−0.09…−0.21) → PM edge is top-confidence-slice only; P5==P3 (min-act non-binding); **news2_ REJECTED on pool** (N1 CIlo +0.004→−0.095, 16/21; N2 n=297 closest to 300 but CIlo −0.034; FOMC-day PM diagnostic +0.052 n=8 vs non-FOMC +0.193 — data kept on volume for frozen-OOS filters); **hmm_/bag not promoted** (PR-AUC CIlo up every arm 0.6195→0.6359 but pooled CIlo all negative; H1 ECE 0.0553 FAIL; code stays, ablatable); OOS already spans 2017-06→2026-10 (2,336 events) — no more data to add; **nothing promoted** |

**Honest ceiling: still 18/21 v2 / 19/20 v4 / 23/24 v5-unit, now confirmed across W21–W46 (123 pool runs).** The same three
checks fail on the champion under v2 every time: n≥300 (277), PM per-kz CI>0, and the ≥2/3-kz consequence.
Gate v4 (ADR-0016, PR #95 — three-valued per-kz verdict PASS/FAIL/INSUFFICIENT at MIN_N_KZ=40, v1/v2/v3
byte-untouched) re-gates the champion at **19/20: the ONLY remaining gating fail is n_trades 277<300**;
the PM cell is honestly reported **INSUFFICIENT** (n_PM=30<40, ci −0.612) instead of a fail.
Gate v5 (ADR-0017, PR #106 — v4 checks re-run on sized rows, size absent → unit; v1–v4 golden byte-identical)
re-gates the champion's unit parquet at **23/24: same single n_trades FAIL, PM INSUFFICIENT, all four
trading-ext checks PASS**.
Gate v3 (PR #86, additive trading-metrics block) passes all four new checks on every W40, **W41 and W42**
arm (W42: profit factor 1.98–2.75, Calmar 10.8–30.1, annualized Sortino 9.6–16.0, Kelly f 0.37–0.49).
PR #92's critique root-caused the two standing failures: n_trades 277<300 is act-rule density on the
5sym pool, and PM ci_lo is a **statistical-power wall** (n_PM≈30; MinTRL small-n block-bootstrap
undercoverage) — W42 proved the PM blocker is event-count power, not per-symbol cost (dropping SI
makes PM ci_lo worse, −0.674→−0.980, as PM n falls 33→18).

---

## 2. The promoted pair — unchanged by W40–W46 (`evals/baseline.json` untouched by all seven waves)

- **PRIMARY** `pool-w30-3sym-m12-vf8-s20-mon-auto-ma20-9bf6dd1-20261218-062000` — 3-symbol pooled
  (ES+NAS100USD+NQ), 18/21, n=318, pooled CI +0.045, PBO 0.011, DSR 0.9996, breakeven 5.36R
  (documented fails: ECE 0.0698, PM ci).
- **CALIBRATED** `pool-w37-5sym-shrink-mon-s15-375a56f-20261218-212115` — 5sym pooled, **18/21**,
  ECE 0.0487 PASS, pooled +0.278R CI +0.012, AM ci +0.014, PM +0.069 ci −0.612, n=277,
  HF `e2472658`. W40's `base` run reproduces this run byte-identically → the code is backward
  compatible across PR #86/#87/#88.

## 3. What W40–W45 proved — and what they did not

**Proved:**
- **PM winners arrive after 15:30 NY.** A hard exit cap at 15:30 (owner-rule default) turns the PM
  point from +0.069 to **−0.218** and fails ECE/DSR (13/21). Exit-time caps are the wrong lever;
  the loosest cap tried (PM 16:00) gives the best PM point so far (+0.391) but still ci −0.721
  on only 18 PM trades and pooled ci −0.024.
- **Kelly sizing shrinks at current calibration**: pooled val payoff b = 0.557 < 1, so half-Kelly
  sizes average 0.17R and sized cum_R drops from +77.1R (unit) to +9.3R (`kelly_p`) / +4.9R
  (`conf_kelly`). Sizing is parked until per-event b (distance-to-TP/DoL) exists.
- **New infrastructure is leak-free and additive**: 19 causal `news_` features (PR #88, pinned
  ashraq 1.85M-row dataset @ `7fedd76`, embargo contract tested), 43 `ote_`/`sess_` dealing-range
  features (PR #90, 0 NaN, leakage spot-check green) and the extended trading-metrics
  + gate v3 (PR #86) — v1/v2 gates unchanged, no goalpost moves.
- **Feature groups can dilute the gate (W41)**: the full 62-col set raises acted trades (n=311,
  the only arms passing n≥300) but halves pooled expectancy (+0.086 vs +0.278) and flips the
  pooled CI negative (17/21). ote_/sess_ without news_ is the worst arm (16/21). news_ alone keeps
  18/21 with the best AM CI of any wave (+0.038) — neutral, not promotable.
- **The min-act floor is non-binding in both directions (W42)**: min-act 0.15 and 0.10 on the
  news-only cell are **byte-identical** to the 0.20 base (n=287) — acted density is set by the
  margin-shifted coverage band [0.97, 1.0], not the floor. n≥300 cannot be reached by floor tweaks.
- **The PM blocker is event-count power, not cost (W42)**: dropping SI (3.6–5R/kz) keeps 18/21 but
  PM n collapses 33→18 and PM ci_lo worsens to −0.980 with a more negative point (−0.416). Symbol
  subsets (4sym/3sym) raise per-trade quality (B4: pooled CIlo +0.023, breakeven 6.22R, calmar 30.1)
  but shrink n to 250/247 — not promotable. vf12 (n=294) breaks pooled CI (−0.118) and ECE (0.0510)
  → 15/21, rejected.
- **Gate v4 (ADR-0016, PR #95) reframes the ceiling honestly**: champion = **19/20**, only
  n_trades 277<300 still gating; PM = INSUFFICIENT (n=30<40), reported not failed.
- **The per-kz alpha direction is pinned (W43, PR #99)**: larger conformal alpha → narrower sets →
  MORE acts. A PM override of 0.15/0.12 is below the tuned grid alpha 0.2, so after the 0.12 margin
  (alpha_eff floor 0.08) PM sets get wider and PM acting FALLS (n_PM 30→10/6) — the W42 hypothesis
  had the direction backwards. **Adding PM acts needs `SB_PM ≥ ~0.33`** (W44 hook ≥0.35).
- **Pool expansion hurts (W43 C1)**: 7sym (add SPX500USD, WTICO_USD; 3107 events) reaches n=335 —
  the only n≥300 pass of the wave — but pooled CIlo −0.288, DSR 0.898 → 15/21. More symbols add
  events but dilute expectancy at their per-symbol costs.
- **The volume-confluence block carries real signal (W43 C5)**: the pure-SB control (drop
  `illiq_/vwap_/ofi/vol_pctile_/signed_vol_/poc_`) degrades everything (pooled CIlo −0.129,
  DSR 0.880, breakeven 1.07R → 14/21). Best pooled CIlo of any wave came from the per-kz alpha arm
  instead: C2 `SB_PM=0.15` pooled CIlo **+0.033** (18/21 v2 / 19/20 v4) — but n falls 287→264 and
  PM n 30→10, so not promotable.
- **Zero-shot transfer is not an edge (W43, PR #97 `/simulate` on Railway)**: on untrained
  SPX500USD the act rate collapses ~17%→2–3%, acted n=4 in the 2021-23 span, +0.029R net with CI
  [−0.072, +0.093]; the $10k sim is 9 trades and basically flat ($10,067 at f=0.5% / $10,133 at
  f=1.0%). The champion's edge is pool-specific.
- **The EV act rule at mult 1.0 over-acts (W44 D1–D5, PR #105)**: acted n jumps 277→600–980 (n≥300
  passes everywhere) but the marginal trades are net negative at realistic per-killzone cost —
  pooled −0.108R on D1, PBO 0.63–0.74, negative breakeven, and the val tuner agrees (val net R −9.8
  on D1). Expectancy, not act density, is the binding constraint on the w45 labels.
- **The 3:1 R:R label cell is the only positive-expectancy arm so far (W44 D4)**: `tp_r=3, sl=atr 1.0`,
  fixed 3R TP (window-30 cell, 1908 events) + ev rule → pooled **+0.104R** (ci_lo −0.060), AM
  **PASS +0.235 (ci_lo +0.005, n=307)**, breakeven 2.72R, val net **+514.9R** — but PM still fails
  (−0.032, ci −0.257, n=293) and ECE 0.101 fails → 8/21. Confounded with the window-30 move and the
  ev rule; W45 runs the clean tp × sl × act-rule sweep.
- **Per-kz alpha is coverage-only under the EV rule (W44)**: D2 (`SB_PM=0.35` + ev) is bit-identical to
  D1 on every act-dependent check — the EV inequality ignores the conformal sets. PM power under ev
  must come from the inequality (mult / b_e / cost), not from alpha.
- **The PM edge is non-FOMC technical (W44, PR #104)**: PM non-FOMC days +0.132R (n=25) vs FOMC-day
  PM −0.250R (n=5); the pre-FOMC drift hypothesis is rejected for this model. The shipped news
  calendar (108 rows, 2021–23, all 08:30 NY) has no 14:00-NY events, so ±30/60-min PM news filters
  are vacuous no-ops; no row filter lifts PM ci_lo>0. Data backlog: extend the FOMC calendar beyond
  2021–23 and add 14:00 events.
- **Sizing cannot create edge — rejected again, now with per-event b_e (W44 S1–S5, PR #106)**:
  half/full Kelly, vol-scaled and DD-cushion sizing all have sized ci_lo<0 (mean size 0.02–0.48;
  half-Kelly zeroes the high-expectancy AM events, AM +0.304→+0.034, per-kz PASS→FAIL); uniform 0.5
  is exactly half of unit (+0.0062 vs +0.0124). Any rule with mean size <1 cannot beat unit on the
  CI lower bound. Gate v5 (ADR-0017) now gates sized rows: unit parquet 23/24, only n_trades fails.
- **The W44 D4 positive cell is an EV-rule × label interaction, not a robust 3:1 R:R label effect
  (W45 L1–L6, PR #108)**: at fixed window 30, the threshold rule on the tp30 labels acted on only
  **4** OOS trades (L1) and tp30_slsweep+threshold on **0** (L3) — the 3:1 edge appears only under the
  ev rule (L4 == D4 bit-identical: pooled +0.104 ci −0.060, AM PASS +0.235/+0.005). Best pooled ci_lo
  of the sweep is L5 (tp30 + ev mult 1.2): −0.030 with PBO 0.073, AM PASS +0.281/+0.066, but 9/21 —
  no cell keeps v2 ≥18/21 (max 11/21) and none reaches v4 20/20. ev mult 1.0→1.2 moved every axis
  monotonically (a 1.4/1.6 step is the W46 hook).
- **Narrower TP:SL (1.5:1) lifts density and PR-AUC, not significance (W45 L6)**: pooled +0.068
  (ci −0.157), best PR-AUC 0.483, PBO 0.084 — but n=149 <300. The user's 1:1.5 question answered:
  positive point, negative CI lower bound.
- **Frozen SSL embeddings do NOT add information over the engineered features at n=2531 events
  (W45 X1–X3, PR #109)**: X1 (news-only + `dl_`) is worse than the X2 control on every gate axis
  (pooled ci_lo −0.083 vs +0.004, PR-AUC ci_lo 0.587 vs 0.619, v2 16/21 vs 18/21) — matching the lit
  review §1.0 (GBM ≥ DL at this scale). The pretrain → embed → join pipeline itself is proven,
  zero-NaN, leakage-tested through the real encoder, and cost ~$0.45 on L40S; `dl_` stays
  registered/ablatable (`--extra-drop-cols dl_`).

**Still not proven:**
- **n_trades ≥300 with pooled CI>0 and ECE≤0.05 together** — the ONLY remaining v4/v5 gating fail;
  never co-occur in 123 pool runs (W21–W46). W44 showed n≥300 is reachable by act-rule density (EV
  rule, 600–980) but the extra trades dilute expectancy on the w45 labels; W45 showed the positive
  cell (L4/L5, tp30 + ev) also stays ci_lo<0 at n 600–692; **W46 closed the last density lever** —
  alpha-kz ABOVE the floor (P1–P5) reaches n 520–602 but pooled CIlo flips negative (−0.105…−0.121)
  and coverage undercovers (0.60–0.78). Conclusion: n≥300 is an act-QUALITY bound; the champion's
  277 high-precision acts are the best CIlo>0 configuration found. OOS data is also exhausted
  (2017-06→2026-10, 2,336 events) — no more history to add.
- **PM per-killzone CI>0 under v2** — the power wall: ~6–33 acted PM trades per wave at a
  ~0.246 base rate; no wave W21–W46 clears it (best point +1.300 at n=6, ci −0.626; W44 ev arms push
  n_PM to 170–293 but at negative expectancy, ci_lo −0.26…−0.61; **W46 P1–P5 push PM n to 57–88 (out of
  INSUFFICIENT) but PM expectancy is significantly NEGATIVE at n≥40 (−0.09…−0.21)** → the PM edge
  is concentrated in the top-confidence slice). Under v4 the cell is INSUFFICIENT until n_PM≥40.
  FOMC conditioning does not explain it (W46 news2 diagnostic: FOMC-day PM +0.052 n=8 vs non-FOMC
  +0.193); per-dow (Wed/Fri positive, Mon/Thu negative at n=30) remains a risk-rule hook, not evidence.

## 4. Next directions (W47 hooks, prioritized)

1. **Pool-OOS $10k sim for the dashboard** — run the W43 transfer-sim `/simulate` flow on the 5sym
   pool OOS parquet (2017-06→2026-10, 2,336 events) so the dashboard ledger/wave bookkeeping reflects
   the real OOS span.
2. **APS/RAPS conformal** (adaptive prediction sets / RAPS regularization) — W46 P1–P5 showed the fixed
   coverage band [0.85,0.95] undercovers (0.60–0.78) when alpha-kz narrows the sets; APS/RAPS re-target
   coverage under shift. Code wave + ADR.
3. **Free frozen-OOS diagnostics on the champion (no training)** — p_cal reliability buckets, dow/month
   splits, MFE/MAE optimal-exit curve, symbol-level expectancy, cost-sensitivity sweep (incl. the
   FOMC-day PM +0.052 n=8 vs non-FOMC +0.193 read from W46 news2).
4. Standing backlog (PR #100/#101/#102): ev mult 1.4/1.6 on the tp30 cell (W45 L5 direction) + a true
   `tp_r=4 / sl_atr1.5` cell via the one-line `VariantsConfig.extra_combos` change (`tp_rs` maxes at
   3.0); GDELT + FinBERT news; per-dow PM risk rules (Wed +0.53 / Fri +2.85 vs Mon −0.64 / Thu −1.11
   at n=30); seed-bag B=10 (audit Q6); meta-labeler v2 with `bias_conf`, fold-ensemble std,
   `dist_dol_R`, spread (PR #92 §4); VWAP-reclaim advisory exit variant.
   Ruled out by W40–W46: exit-time caps (W40/W41); 7sym pool expansion (W43 C1); EV-at-mult-1.0
   density (W44 D1–D3/D5); 3:1-labels-without-ev (W45 L1/L3); `dl_` embeddings (W45 X1/X3);
   alpha-kz above the floor as an n≥300 lever (W46 P1–P5 — act-quality bound); news2_ features on the
   pool (W46 N1/N2); hmm_/bag for traded expectancy (W46 H1–H3). No more OOS data exists to add
   (2017-06→2026-10).

*Sources: `docs/council/ROUND26_W35.md` … `docs/council/ROUND37-w46.md`,
`docs/analysis/run-metrics.csv`, `evals/*.json`, `runs/*-metrics.json` + `-oos.parquet`
(staged from volume `sbdrl-runs`), gate outputs of `scripts/eval_gate.py`
(`/tmp/gate-w40/`, `/tmp/gate-w41/`, `/tmp/gate-w42/`, `/tmp/gate-w43/`, `/tmp/gate-w44/`, `/tmp/gate-w45/`,
`/tmp/w42/gates/`, `/tmp/w43-gates/`, `/tmp/w44-gates/`, `/tmp/gate-w46/`, `/tmp/w46-gates/`), PRs #86 (`c1367c6`),
#87 (`eac5925`), #88 (`9812161`), #92 (`69953f2`), #93 (`0594a72`), #95 (`48313c6`), #96 (`cfa899e`),
#97 (`4057016`), #99 (`c5aacfa`, code `6cce537`), #100 (`8aa0a88`), #101 (`dec2c1d`), #102 (`61b70d2`),
#104 (`5d7b866`), #105 (`f96ed68`, code `ac3402f`), #106 (`29e368a`), #108 (`476c346`),
#109 (`a5ab2e3`, code `41f754e`), #111 (`08a465a`, code `dfe5c8a`), #112 (`625a1d1`, code `83f332d`),
#113 (`a3a8b2a`).
Date: 2026-12-21 (updated from 2026-12-19; W45 readout in ROUND36, W46 readout in ROUND37).*
