# SBDRL progress brief for the owner — 2026-12-19 (W35 → W43, exit-sizing + feature-ablation + ceiling-attack + per-kz-alpha waves; promoted pair unchanged)

Update to `docs/PROGRESS_BRIEF_2026-12-18.md` covering the nine research waves W35–W43
(2026-12-18 → 2026-12-19). Plain language: what each wave changed, the W40–W43 verdicts, the
promoted model (unchanged), and what remains unproven. Detailed per-wave readouts are in
`docs/council/ROUND26…ROUND34*.md`, the run ledger in `docs/analysis/run-metrics.csv`
(168 rows) and `evals/*.json` (175 files).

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

**Honest ceiling: still 18/21 v2 / 19/20 v4, now confirmed across W21–W43 (96 pool runs).** The same three
checks fail on the champion under v2 every time: n≥300 (277), PM per-kz CI>0, and the ≥2/3-kz consequence.
Gate v4 (ADR-0016, PR #95 — three-valued per-kz verdict PASS/FAIL/INSUFFICIENT at MIN_N_KZ=40, v1/v2/v3
byte-untouched) re-gates the champion at **19/20: the ONLY remaining gating fail is n_trades 277<300**;
the PM cell is honestly reported **INSUFFICIENT** (n_PM=30<40, ci −0.612) instead of a fail.
Gate v3 (PR #86, additive trading-metrics block) passes all four new checks on every W40, **W41 and W42**
arm (W42: profit factor 1.98–2.75, Calmar 10.8–30.1, annualized Sortino 9.6–16.0, Kelly f 0.37–0.49).
PR #92's critique root-caused the two standing failures: n_trades 277<300 is act-rule density on the
5sym pool, and PM ci_lo is a **statistical-power wall** (n_PM≈30; MinTRL small-n block-bootstrap
undercoverage) — W42 proved the PM blocker is event-count power, not per-symbol cost (dropping SI
makes PM ci_lo worse, −0.674→−0.980, as PM n falls 33→18).

---

## 2. The promoted pair — unchanged by W40–W43 (`evals/baseline.json` untouched by all four waves)

- **PRIMARY** `pool-w30-3sym-m12-vf8-s20-mon-auto-ma20-9bf6dd1-20261218-062000` — 3-symbol pooled
  (ES+NAS100USD+NQ), 18/21, n=318, pooled CI +0.045, PBO 0.011, DSR 0.9996, breakeven 5.36R
  (documented fails: ECE 0.0698, PM ci).
- **CALIBRATED** `pool-w37-5sym-shrink-mon-s15-375a56f-20261218-212115` — 5sym pooled, **18/21**,
  ECE 0.0487 PASS, pooled +0.278R CI +0.012, AM ci +0.014, PM +0.069 ci −0.612, n=277,
  HF `e2472658`. W40's `base` run reproduces this run byte-identically → the code is backward
  compatible across PR #86/#87/#88.

## 3. What W40–W43 proved — and what they did not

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

**Still not proven:**
- **n_trades ≥300 with pooled CI>0 and ECE≤0.05 together** — the ONLY remaining v4 gating fail;
  never co-occur in 96 pool runs (W21–W43). Needs denser acting in the right direction (per-kz
  alpha ≥0.33) or more events that don't dilute expectancy (7sym failed), not floors/subsets/vf.
- **PM per-killzone CI>0 under v2** — the power wall: ~6–33 acted PM trades per wave at a
  ~0.246 base rate; no wave W21–W43 clears it (best point +1.300 at n=6, ci −0.626). Under v4 this
  cell is INSUFFICIENT until n_PM≥40.

## 4. Next directions (W44 hooks, prioritized)

1. **PM per-kz alpha in the correct direction: `SB_PM >= 0.35`** (code shipped in PR #99;
   alpha_eff > 0.23 vs the 0.08 floor → narrower PM sets → MORE PM acts → n_PM toward 40 and n
   toward 300) — the direct attack on the last v4 gating fail.
2. **EV act rule** — expected-value act rule vs the conformal-singleton rule (density from the
   rule side).
3. **PM-FOMC conditioning** — gate/condition PM acting on the FOMC calendar (causal `news_`
   features already exist).
4. **Label `tp × sl` sweep** — re-tune the triple-barrier label variant on the pool.
5. **Gate v5 sized** (ADR-0017 — an ADR is REQUIRED before any gate/threshold contract change;
   sized P&L checks).
6. **SSL PatchTST `dl_` features + HMM regime features** (per PR #101 lit review).
7. **Seed-bag** over WFO folds to stabilize the N=95 matrix CIs.
8. **GDELT + FinBERT news** (per PR #102 specs) — extend the causal news block.
9. Standing (PR #100 pipeline-audit ranked backlog, 10 audit questions + code gaps): meta-labeler
   v2 with `bias_conf`, fold-ensemble std, `dist_dol_R`, spread (PR #92 §4); per-event payoff b
   (distance-to-TP/DoL) to un-park Kelly sizing; VWAP-reclaim advisory exit variant; free
   frozen-OOS diagnostics (acted-only ECE, PM MFE/MAE post-15:30 path). Caps remain ruled out
   (W40/W41); 7sym pool expansion ruled out (W43 C1).

*Sources: `docs/council/ROUND26_W35.md` … `docs/council/ROUND34-w43.md`,
`docs/analysis/run-metrics.csv`, `evals/*.json`, `runs/*-metrics.json` + `-oos.parquet`
(staged from volume `sbdrl-runs`), gate outputs of `scripts/eval_gate.py`
(`/tmp/gate-w40/`, `/tmp/gate-w41/`, `/tmp/gate-w42/`, `/tmp/gate-w43/`, `/tmp/w42/gates/`,
`/tmp/w43-gates/`), PRs #86 (`c1367c6`), #87 (`eac5925`), #88 (`9812161`), #92 (`69953f2`),
#93 (`0594a72`), #95 (`48313c6`), #96 (`cfa899e`), #97 (`4057016`), #99 (`c5aacfa`, code `6cce537`),
#100 (`8aa0a88`), #101 (`dec2c1d`), #102 (`61b70d2`).
Date: 2026-12-19.*
