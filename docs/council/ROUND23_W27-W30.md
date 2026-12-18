# Council ROUND 23 — W27–W30 readout: `--cal-method` ECE arm, 4sym pool, Mondrian calibration (PR #60), ECE-vs-PM tradeoff map; gate blocked on ECE≤0.05 alone (2026-12-18)

Branch `fix/round23` on main @ `9bf6dd1` (PR **#60** merged this round: Mondrian
per-killzone probability calibration + `--cal-mondrian` passthrough — see §5). This round
compiles the **W27, W28, W29 and W30 pooled waves (16 runs)**; **W31 is in flight and is
noted in §7**. All gate numbers are gate v2 = `scripts/eval_gate.py <metrics.json>
--profile v2 --exclude-killzones SB_London --oos <oos.parquet>`, re-run 2026-12-18 on this
branch in this worktree after read-only copying the artifacts from the main checkout (the
row-based variants without `--oos` are in `docs/analysis/run-metrics.csv`). "Net" below =
acted expectancy in R at the realistic per-(symbol, killzone) cost, excl-London, from the
`--oos` recompute. New this round: **16 W27–W30 run rows appended to
`docs/analysis/run-metrics.csv` (95 → 111 data rows)** and **16 metrics files copied
verbatim into `evals/` as `<run_id>-metrics.json`** (`evals/*.json` **102 → 118 files**);
the matching `-oos.parquet` frames are copied into `runs/` in this worktree (gitignored) for
gate re-runs. The runs log `n_configs_effective` = **95** — the Holm matrix N. Run artifacts:
`runs/<run_id>-metrics.json` + `-oos.parquet` (main checkout / volume `sbdrl-runs`); configs
`runs/<run_id>/config.json` on the volume. Dataset for all trains:
`syncster-data/historical-market-data@eff0dac5`, `--train-days 365 --min-train-events 30`,
embargo 60 bars (ADR-0007), pooled cost model `cost_model_kind = "pooled_by_symbol"`
(ADR-0014; ES AM 0.112R / PM 0.125R / London 1.2R, NAS100USD AM 0.029R / PM 0.035R /
London 0.193R, NQ and GC priced by the same pooled map).

---

## 1. W27–W30 pooled pool runs (gate v2, excl-London `--oos`, 21 checks)

Symbol set: 3sym = ES+NAS100USD+NQ (106 feats, 2372 events), 4sym = ES+NAS100USD+NQ+GC
(107 feats, 2457 events — the 4sym pool required rebuilding GC features with `--variants`
so every symbol's frame carries identical columns before pooling; PR #56 filename token).
Config tokens: `mXX` = `alpha_margin` 0.XX (as logged in `metrics.json["tuning"]` — note
`pool-w29/30-…-platt-m05` ran with `alpha_margin=0.05`, the `m05` token wins over the `m12`
prefix in the run name); `vf8` = `val_folds=8`; `s15/s20` = `step_days`; `maXX` =
`min_act_rate` 0.XX (absent = 0.25); `auto`/`platt` = `cal_method` (PR #58); `mon` =
`cal_mondrian=True` (PR #60). All drop `htf_`, `tune_mode=pooled`, Mondrian conformal,
window w45, horizon v60, `tp_dol`/`sl_sweep`/`next_bar`/`sep10`.

| run (short) | config | gate v2 | net expR | AM expR | PM expR | n | PBO | DSR (N) | ECE | breakeven | remaining fails |
|---|---|---|---|---|---|---|---|---|---|---|---|
| w27 `3sym-m11-vf8-s15-auto` | m11 s15 auto ma20 | 17/21 | +0.312 | +0.351 | **+0.041** | 277 | 0.032 | 0.9980 (95) | 0.0665 | 6.01R | n, PM<0.05, ≥2/3, ECE |
| w27 `3sym-m12-vf8-s15-platt` | m12 s15 platt ma25 | 17/21 | +0.213 | +0.257 | **−0.175** | 284 | 0.027 | 0.9965 (95) | 0.0536 | 4.59R | n, PM, ≥2/3, ECE |
| w27 `3sym-m12-vf8-s20-auto-ma20` ★ | m12 s20 auto ma20 | **19/21** | **+0.315** | **+0.290** | **+0.660** | 285 | **0.004** | **0.9999 (95)** | 0.0635 | **6.20R** | **n, ECE only** |
| w27 `3sym-m11-vf8-s20-platt` | m11 s20 platt ma25 | 18/21 | +0.195 | +0.238 | **−0.206** | 292 | 0.039 | 0.9993 (95) | **0.0474 PASS** | 4.16R | n, PM, ≥2/3 |
| w28 `3sym-m12-vf8-s20-platt-ma20` | m12 s20 platt ma20 | 18/21 | +0.203 | +0.249 | **−0.206** | 275 | 0.022 | 0.9991 (95) | **0.0474 PASS** | 4.28R | n, PM, ≥2/3 |
| w28 `3sym-m12-vf8-s20-platt-ma15` | m12 s20 platt ma15 | 18/21 | +0.203 | +0.249 | **−0.206** | 275 | 0.022 | 0.9991 (95) | **0.0474 PASS** | 4.28R | identical to ma20 |
| w28 `3sym-m12-vf8-s20-auto-ma15` | m12 s20 auto ma15 | **19/21** | **+0.315** | **+0.290** | **+0.660** | 285 | **0.004** | **0.9999 (95)** | 0.0635 | **6.20R** | n, ECE; identical to w27 auto-ma20 |
| w28 `3sym-m11-vf8-s20-auto-ma20` | m11 s20 auto ma20 | 18/21 | +0.315 | +0.290 | +0.660 | 285 | 0.004 | 0.9999 (95) | 0.0635 | 6.20R | n, ECE, coverage PM 0.8497 |
| w29 `4sym-m12-vf8-s20-auto-ma20` | 4sym m12 s20 auto ma20 | **19/21** | **+0.282** | **+0.266** | **+0.482** | **294** | **0.010** | **0.9997 (95)** | 0.0647 | 5.66R | **n, ECE only** |
| w29 `4sym-m12-vf8-s20-platt-ma20` | 4sym m12 s20 platt ma20 | 18/21 | +0.193 | +0.238 | **−0.164** | 289 | 0.034 | 0.9994 (95) | **0.0476 PASS** | 4.14R | n, PM, ≥2/3 |
| w29 `3sym-m12-vf8-s20-platt-m05` | m05 s20 platt ma20 | 18/21 | +0.211 | +0.254 | **−0.113** | **318 PASS** | 0.027 | 0.9983 (95) | **0.0474 PASS** | 4.44R | PM, ≥2/3, coverage PM 0.8479 |
| w29 `3sym-m10-vf8-s20-auto-ma20` | m10 s20 auto ma20 | 18/21 | +0.315 | +0.290 | +0.660 | 285 | 0.004 | 0.9999 (95) | 0.0635 | 6.20R | n, ECE, coverage PM 0.8479; trading metrics identical to m12 auto |
| w30 `3sym-m12-vf8-s20-mon-auto-ma20` ★★ | m12 s20 **mon** auto ma20 | **20/21** | **+0.264** | **+0.256** | **+0.361** | **318 PASS** | 0.011 | 0.9996 (95) | **0.0698 FAIL** | 5.36R | **ECE only** |
| w30 `4sym-m12-vf8-s20-mon-auto-ma20` ★★ | 4sym m12 s20 mon auto ma20 | **20/21** | +0.236 | +0.226 | +0.365 | **330 PASS** | 0.019 | 0.9983 (95) | **0.0690 FAIL** | 4.94R | **ECE only** |
| w30 `4sym-m12-vf8-s20-mon-platt-ma20` | 4sym m12 s20 mon platt ma20 | 18/21 | +0.201 | +0.216 | **−0.00005** | 332 | 0.013 | 0.9992 (95) | 0.0530 FAIL | 4.27R | PM, ≥2/3, ECE |
| w30 `3sym-m12-vf8-s20-mon-platt-m05` | m05 s20 mon platt ma20 | 19/21 | +0.214 | +0.222 | **+0.104** | **359 PASS** | 0.010 | 0.9991 (95) | **0.0526 FAIL** | 4.49R | ECE, coverage PM 0.8479; closest ECE |

Full run ids: `runs/pool-w2[789|30]-…-<hash>-20261218-…-{metrics.json,oos.parquet}` — see
§8 files cited. All 16 runs pass: pooled pr_auc_ci_lo > base (0.619–0.632 vs base 0.466),
per-kz pr_auc_ci_lo in ≥ 2/2 kz, net expectancy ≥ 0.05R, MCC ≥ 0.05, Brier < base,
positive-year fraction ≥ 0.6, breakeven ≥ 0.2R, constant-model folds < 50%, PBO ≤ 0.10,
DSR ≥ 0.90.

## 2. Analysis — the ECE-vs-PM tradeoff is now precisely mapped

- **Platt (global or Mondrian) reaches ECE 0.047–0.053 but flips PM negative at
  margin ≥ 0.08.** Every platt run on the s20 m≥0.11/m12 cell lands at ECE 0.0474–0.0476
  (PASS) with PM −0.206…−0.113 (FAIL), or at PM −0.00005 with ECE 0.0530 (w30 4sym
  mon-platt — both fail). Platt shrinks the top-bin overconfidence (the ECE driver) but
  also compresses the mid-range probabilities, and at these margins the PM edge lives
  exactly in the mid range — so PM goes negative.
- **Auto/isotonic keeps PM strongly positive but ECE stays 0.063–0.070.** The auto arms
  (val-Brier picks isotonic 131–143 / platt 24–37 per fold) hold PM at +0.10…+0.66 with ECE
  0.0635–0.0665; the w30 Mondrian-auto arms reach 20/21 with both-kz PM PASS
  (+0.256/+0.361 3sym, +0.226/+0.365 4sym) but ECE **worsens** to 0.069–0.070 —
  per-group isotonic overfits each killzone's small val tail instead of fixing the
  pooled curve.
- **Mondrian calibration did NOT fix ECE.** `mon-platt` is the closest at **0.0526**
  (w30 3sym platt-m05, n=359, PM +0.104 PASS — the only run with n≥300 AND both-kz PM
  PASS AND ECE within 0.003 of the bar), but it still fails; `mon-auto` is worse than
  global auto. The structural diagnosis (§3) stands: the error is not group-mean shift
  alone, it is bin-shape (low-bin under-confidence + top-bin over-confidence) inside
  every group.
- **W28 margin × min-act cross is a null result on the tuned act rule**: m12/ma15 and
  m11/ma20 produce **byte-identical `--oos` trading metrics** to w27 m12-auto-ma20
  (n=285, net +0.3147R, AM +0.290 / PM +0.660, PBO 0.004, DSR 0.9999, ECE 0.0635) —
  alpha_eff 0.08 vs 0.09 and min-act 0.15 vs 0.20 both land in the same tuned
  (alpha, p_thresh) feasible cell, so the acted set does not move. The only difference
  is conformal coverage on the non-acted tail (m11 0.8497 / m10 0.8479 vs 0.8694, a hair
  under the 0.85 band → 18/21 instead of 19/21). Same for the platt pair:
  ma15 ≡ ma20 exactly.
- **m10 auto ≡ m12 auto on the trading metrics** (w29) — margin 0.10 vs 0.12 also null here;
  the act-rule lever is saturated on this cell. What actually moves n is the
  margin-vs-act-rate interaction at s20 (m05 platt lifts n to 318/359) and the symbol
  count (4sym: 289–332).
- **s15 hurt**: both s15 arms are 17/21 — s15 raises fold count (223 folds) but PM stays
  at +0.041 (auto) / −0.175 (platt); s20 remains the better step on this cell.

## 3. Reliability-curve diagnosis (w28 `3sym-m12-vf8-s20-auto-ma15`, `oos_reliability` in metrics.json)

Pooled OOS base rates differ sharply per killzone — **AM 0.56 / London 0.51 / PM 0.245** —
so one global calibrator is structurally miscalibrated at both ends of the pooled curve:

| bin | n | mean conf | actual acc | verdict |
|---|---|---|---|---|
| [0.0–0.1] | 189 | 0.047 | 0.222 | under-confident |
| [0.1–0.2] | 184 | 0.141 | 0.304 | under-confident |
| [0.2–0.3] | 174 | 0.247 | 0.241 | ~ok |
| [0.3–0.4] | 284 | 0.339 | 0.289 | slightly under |
| [0.4–0.5] | 250 | 0.461 | 0.420 | slightly under |
| [0.5–0.6] | 530 | 0.557 | 0.536 | ~ok |
| [0.6–0.7] | 155 | 0.650 | 0.587 | slightly under |
| [0.7–0.8] | 203 | 0.753 | 0.754 | ok |
| [0.8–0.9] | 82 | 0.845 | 0.756 | over-confident |
| [0.9–1.0] | 124 | **0.952** | **0.782** | **over-confident (the big ECE mass)** |

Error mass is concentrated in the low bins [0–0.2] (under-confident: acc 0.22–0.30 vs conf
0.05–0.14) and the top bin [0.9–1.0] (conf 0.952 vs acc 0.782). The w30 Mondrian-auto run
shows the same shape after per-group isotonic (low bins 0.038→0.223 / 0.140→0.263; top bin
0.955→0.774, ECE 0.0698) — per-group fitting does not remove the within-group bin-shape
error, it just re-fits each group's own curve on a small tail.

## 4. n ≥ 300 is now solved — three ways

- **4sym pool**: n = 289–294 (w29) and **330–332** (w30) — the 4sym auto/mon runs pass
  n≥300 with margin to spare (GC adds 85 events, 1 feature).
- **3sym platt-m05** (alpha_margin 0.05): n = **318** (w29) / **359** (w30 mon) — the low
  margin acts on more setups; the w30 mon-platt-m05 run is the only one so far with
  **n≥300 AND both-kz PM ≥ 0.05R AND ECE PASS-adjacent** (0.0526, fails only ECE + the
  PM-coverage hair 0.8479).
- But every n≥300 run still fails ECE and/or PM — n was necessary, not sufficient.

## 5. PR #60 — Mondrian (per-killzone) probability calibration + `--cal-mondrian` passthrough

Main @ `9bf6dd1`: +120/−10 across `modal_app/app.py` (+4: `cal_mondrian: bool = False`
param on `train()` and `--cal-mondrian` on the CLI main, passed through both batch paths),
`src/sbdrl/models/calibration.py` (+39: `GROUP_CAL_DEFAULT_KEY = "__default__"`,
`fit_group_calibrators(y, p, groups, method, min_group_n=30)` — one calibrator per group
fit on the SAME held-out expanding val tail, plus a global fallback for groups with
fewer than `min_group_n` tail events; `apply_group_calibrators` dispatches row-wise by
group, unknown groups → global), `src/sbdrl/train.py` (+46: per-fold group-calibrator
fit/dispatch when `cal_mondrian`, recorded under `calibration`; OOS + val application
row-wise by killzone), `src/sbdrl/advisor.py` (+12: advisor handles dict calibrators).
**Unit test**: `tests/test_train.py::test_group_calibrators_roundtrip` — per-group
calibrators + `__default__` key present, output in [0,1], unknown group (SB_London) falls
back to the global calibrator (`allclose` vs `apply_calibrator(cals[default], p)`), and a
tiny group (`min_group_n=10**9`) gets NO calibrator of its own. Motivation recorded in
the commit message: pooled per-kz base rates AM 0.56 / London 0.51 / PM 0.245 make one
global curve miscalibrated at the low and top bins (§3). **Verdict of the W30 runs: the
hypothesis is falsified for ECE** — mon-auto ECE 0.069–0.070 (worse than global auto
0.0635) because per-group isotonic overfits the small per-group tails; mon-platt is
closest (0.0526) but still above the bar.

## 6. Best-so-far ranking (gate v2 `--oos` excl-London), ties broken by PBO

| # | run | gate v2 | PBO | net expR | n | DSR (N) | aucCI-lo | both-kz pos? | fails |
|---|---|---|---|---|---|---|---|---|---|
| 1 | w30 `3sym-m12-vf8-s20-mon-auto-ma20` ★★ | **20/21** | 0.011 | +0.264 | 318 | 0.9996 (95) | 0.623 | yes (+0.256/+0.361) | **ECE only** |
| 2 | w30 `4sym-m12-vf8-s20-mon-auto-ma20` ★★ | **20/21** | 0.019 | +0.236 | 330 | 0.9983 (95) | 0.619 | yes (+0.226/+0.365) | **ECE only** |
| 3 | w27 `3sym-m12-vf8-s20-auto-ma20` ★ (= w28 m12-auto-ma15) | **19/21** | **0.004** | **+0.315** | 285 | **0.9999 (95)** | **0.629** | yes (+0.290/+0.660) | n, ECE |
| 4 | w29 `4sym-m12-vf8-s20-auto-ma20` | **19/21** | 0.010 | +0.282 | 294 | 0.9997 (95) | 0.626 | yes (+0.266/+0.482) | n, ECE |
| 5 | w30 `3sym-m12-vf8-s20-mon-platt-m05` | 19/21 | 0.010 | +0.214 | **359** | 0.9991 (95) | **0.632** | yes (+0.222/+0.104) | ECE 0.0526, cov PM |
| 6 | w26 `3sym-plain-m12-vf8-s20` (ROUND22) | 19/21 | 0.007 | +0.313 | 281 | 0.9998 (95) | 0.631 | yes (+0.293/+0.571) | n, ECE |

**No run passes gate v2 individually yet — best is 20/21 (w30 Mondrian-auto arms), and the
single remaining fail on both leaders is `ece<=0.05`.** The n≥300 check is now passed by
the w30 runs (318 / 330); the PM≥0.05R both-kz check is passed by all auto/mon-auto and the
mon-platt-m05 arms. After W31 the only blocker left is expected to be ECE≤0.05 together with
both-kz PM≥0.05 and n≥300 simultaneously (§7).

## 7. Next-phase plan — W31 in flight; then the single remaining blocker

**W31 is in flight** (launched after the W30 batch; results land in ROUND24):

1. **4sym + 3sym `m08` mon-platt** — margin 0.08 sits exactly on the platt ECE≈0.05
   boundary (m05 platt → 0.0526; m≥0.11 platt → 0.0474 but PM<0); m08 mon-platt probes
   whether per-group platt at the boundary margin keeps PM ≥ 0.05 while crossing
   ECE ≤ 0.05.
2. **4sym s15 mdl50 mon-auto** — a smoother model (lower `mdl`/learning rate) should shrink
   top-bin overconfidence (conf 0.952 vs acc 0.782); s15 gives more folds for the
   per-group tails.
3. **4sym m08 ma15** — the null-result cross from W28 re-probed on the 4sym pool where
   n≥300 already holds.

Remaining single blocker after W31: **`ece<=0.05` with both-kz PM ≥ 0.05R and n ≥ 300
simultaneously.** Candidate levers, in order:

1. **Blend calibrators**: per-bin or convex-blend (e.g. 0.5·isotonic + 0.5·platt, or
   isotonic in the low bins + platt in the top bin) — targets exactly the two diagnosed
   error masses (§3) without the per-group overfit of Mondrian isotonic.
2. **Model smoothing**: `mdl`/learning-rate/depth reduction on the m12 vf8 s20 cell
   (W31 arm 2) to pull the top bin down.
3. **5sym pool (add SI)** — more events → n≥300 with more headroom and larger per-group
   calibration tails (needs the `--variants` rebuild like GC in W29).
4. **Explicitly NOT allowed**: computing ECE on the acted-only subset — no goalpost
   moves; the gate's `ece<=0.05` stays on the full OOS event set.

Carried TODOs (unchanged): fix the degenerate per-kz day-block bootstrap CI on the pooled
`--oos` recompute (ROUND22 §4 — per-kz `ci_lo` prints equal to the point estimate, so the
`ci>0` arms reduce to `exp>0`); fill-probability haircut `--fill-prob 0.8` on frozen
W21–W30 runs; OTE/tick entry variants; GC 730d; promotion rule unchanged (ROUND19
§5.4 / ROUND20 §6): first run passing all 21 gate-v2 checks **and** Holm-rejected at
α=0.05 over the ledger (N=95, `eval_gate.py --matrix`) is promoted to `evals/baseline.json`
+ HF `h0d4r1/sbdrl-models` per ADR-0010 (London excluded,
`ES_RECOMMENDED_KILLZONES = ("SB_AM","SB_PM")`); `evals/baseline.json` stays PRE-FIX until
then.

## 8. Files cited

`runs/pool-w27-3sym-{m11-vf8-s15-auto,m12-vf8-s15-platt,m12-vf8-s20-auto-ma20,m11-vf8-s20-platt}-c5b49cb-20261218-*,
runs/pool-w28-3sym-{m12-vf8-s20-platt-ma20,m12-vf8-s20-platt-ma15,m12-vf8-s20-auto-ma15,m11-vf8-s20-auto-ma20}-c5b49cb-20261218-*,
runs/pool-w29-{4sym-m12-vf8-s20-auto-ma20-c5b49cb-20261218-055725, 4sym-m12-vf8-s20-platt-ma20-cbcb5eb-20261218-060246, 3sym-m12-vf8-s20-platt-m05-9bf6dd1-20261218-060833, 3sym-m10-vf8-s20-auto-ma20-9bf6dd1-20261218-061414},
runs/pool-w30-{3sym-m12-vf8-s20-mon-auto-ma20, 4sym-m12-vf8-s20-mon-auto-ma20, 4sym-m12-vf8-s20-mon-platt-ma20, 3sym-m12-vf8-s20-mon-platt-m05}-9bf6dd1-20261218-*` — each `-metrics.json` + `-oos.parquet` (copied read-only from the main checkout into this worktree's `runs/`; originals on volume `sbdrl-runs`), `evals/pool-w2[789]*-metrics.json` + `evals/pool-w30-*-metrics.json` (16 new verbatim copies, 118 total), gate outputs of `scripts/eval_gate.py --profile v2 --exclude-killzones SB_London --oos …` (16 runs re-run 2026-12-18 on this branch; v1 / v2 / row-based v2-excl-London variants also re-run for the CSV), `docs/analysis/run-metrics.csv` (111 data rows), `docs/council/ROUND22_W25-W27.md`, `modal_app/app.py` + `src/sbdrl/train.py` + `src/sbdrl/models/calibration.py` + `src/sbdrl/advisor.py` + `tests/test_train.py` (PR #60), PRs #56, #58, #60. Date: 2026-12-18.
