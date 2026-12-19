# SBDRL progress brief for the owner — 2026-12-19 (W35 → W40, exit-sizing wave; promoted pair unchanged)

Update to `docs/PROGRESS_BRIEF_2026-12-18.md` covering the six research waves W35–W40
(2026-12-18 → 2026-12-19). Plain language: what each wave changed, the W40 verdicts, the
promoted model (unchanged), and what remains unproven. Detailed per-wave readouts are in
`docs/council/ROUND26…ROUND31*.md`, the run ledger in `docs/analysis/run-metrics.csv`
(152 rows) and `evals/*.json` (159 files).

---

## 1. The W35 → W40 arc (what changed, best result each wave)

| Wave | What changed | Best run | Gate v2 excl-London | Net expR (CIlo) | Key numbers |
|---|---|---|---|---|---|
| W35–W36 | shrink calibration + Mondrian, s15/s20, ma15/ma20 | `pool-w36-4sym-shrink-mon-ma20-s15` | 17/21 | +0.24R | ECE still failing on most arms |
| W37 FINAL | 5sym pool (add SI), shrink-mon-s15 | `pool-w37-5sym-shrink-mon-s15` | **18/21** | **+0.278R (CIlo +0.012)** | ECE **0.0487 PASS**, AM +0.304 (ci +0.014), PM +0.069 (ci −0.612), n=277, PBO 0.009, DSR 0.9998, HF `e2472658` — new calibrated variant |
| W38 | longer OOS span (train 300/330d), margin 0.10 | `td330` | 15/21 | +0.174R (ci −0.091) | longer span REJECTED (ECE/DSR degrade); fp08 haircut = pure 0.8× scale |
| W39 FINAL | AFML meta-label act rule, BetaCalibrator | `shrink-mon-s15-meta` | **18/21** (gate-identical to W37) | +0.278R | meta gate dropped **0/408** acts (near no-op); beta ECE 0.0563 loses to shrink — REJECTED |
| W40 | exit-time caps (timecap labels) + kelly_p/conf_kelly sizing; PR #86 gate v3 + trading_metrics_ext; PR #88 causal news_ features | `base` (= W37 champion, byte-identical) | **18/21** | +0.278R (CIlo +0.012) | caps REJECTED (default AM 12:30/PM 15:30 → 13/21, PM flips to **−0.218**); kelly sizing shrinks (+9.3R vs +77.1R unit, b≈0.557<1); PR #86/#88 code landed, news_ not yet in any wave (108 feats) |

**Honest ceiling: still 18/21, now confirmed across W21–W40 (80 pool runs).** The same three
checks fail on the champion every time: n≥300 (277), PM per-kz CI>0, and the ≥2/3-kz consequence.
Gate v3 (PR #86, additive trading-metrics block) passes all four new checks on every W40 arm
(profit factor 2.7–2.9, Calmar 27–31, annualized Sortino 15–17, Kelly f ≈ 0.51).

---

## 2. The promoted pair — unchanged by W40 (`evals/baseline.json` untouched this wave)

- **PRIMARY** `pool-w30-3sym-m12-vf8-s20-mon-auto-ma20-9bf6dd1-20261218-062000` — 3-symbol pooled
  (ES+NAS100USD+NQ), 18/21, n=318, pooled CI +0.045, PBO 0.011, DSR 0.9996, breakeven 5.36R
  (documented fails: ECE 0.0698, PM ci).
- **CALIBRATED** `pool-w37-5sym-shrink-mon-s15-375a56f-20261218-212115` — 5sym pooled, **18/21**,
  ECE 0.0487 PASS, pooled +0.278R CI +0.012, AM ci +0.014, PM +0.069 ci −0.612, n=277,
  HF `e2472658`. W40's `base` run reproduces this run byte-identically → the code is backward
  compatible across PR #86/#87/#88.

## 3. What W40 proved — and what it did not

**Proved:**
- **PM winners arrive after 15:30 NY.** A hard exit cap at 15:30 (owner-rule default) turns the PM
  point from +0.069 to **−0.218** and fails ECE/DSR (13/21). Exit-time caps are the wrong lever;
  the loosest cap tried (PM 16:00) gives the best PM point so far (+0.391) but still ci −0.721
  on only 18 PM trades and pooled ci −0.024.
- **Kelly sizing shrinks at current calibration**: pooled val payoff b = 0.557 < 1, so half-Kelly
  sizes average 0.17R and sized cum_R drops from +77.1R (unit) to +9.3R (`kelly_p`) / +4.9R
  (`conf_kelly`). Sizing is parked until per-event b (distance-to-TP/DoL) exists.
- **New infrastructure is leak-free and additive**: 19 causal `news_` features (PR #88, pinned
  ashraq 1.85M-row dataset @ `7fedd76`, embargo contract tested) and the extended trading-metrics
  + gate v3 (PR #86) — v1/v2 gates unchanged, no goalpost moves.

**Still not proven:**
- **PM per-killzone CI>0** — the hard statistical blocker: ~26–33 acted PM trades per wave at a
  ~0.246 base rate; no wave W21–W40 clears it (best point +0.391, ci −0.721).
- **n≥300 + ECE≤0.05 + pooled CI>0 together** — never co-occur in 80 pool runs.
- News features have **not yet been ablated in a wave** (all W40 runs use the 108-feat set).

## 4. Next directions (W41 hooks, prioritized)

1. **News on/off ablation** on the 5sym shrink-mon-s15 cell (`--extra-drop-cols news_`).
2. **OTE/session features** (`ote_`/`sess_` groups) — entry-quality levers, combined with the
   sized recompute rather than hard caps.
3. **Per-event payoff b** (distance-to-TP / distance-to-DoL) to un-park Kelly sizing.
4. **Gate v3 reporting** alongside v2 wherever `trading_metrics_ext` is available.
5. **PM statistical power** remains the only route to PM ci>0 (more PM density / higher PM
   expectancy) — caps are ruled out by W40.

*Sources: `docs/council/ROUND26_W35.md` … `docs/council/ROUND31-w40.md`,
`docs/analysis/run-metrics.csv`, `evals/*.json`, `runs/*-metrics.json` + `-oos.parquet`
(staged from volume `sbdrl-runs`), gate outputs of `scripts/eval_gate.py`
(`/tmp/gate-w40/`), PRs #86 (`c1367c6`), #87 (`eac5925`), #88 (`9812161`).
Date: 2026-12-19.*
