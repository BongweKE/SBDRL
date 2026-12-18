# Council ROUND 24 — W31–W32 readout: m08 mon-platt boundary + mdl smoothing + global-platt m00; PR #62 honest per-kz CI re-gate (best now 18/21, PM ci_lo<0 everywhere); PR #63 Mondrian per-kz act threshold; W33 in flight (2026-12-18)

Branch `fix/round24` on main @ `fb0e0af` (PR **#62** merged this round: per-kz bootstrap CI
aligned to the event-time axis in `scripts/eval_gate.py` — the per-kz `ci_lower` values are
now REAL day-block CIs, not degenerate; PR **#63**: `--mondrian-pthresh` per-killzone act
threshold — see §5). This round compiles the **W31 and W32 pooled waves (8 runs)**; **W33 is
in flight and is planned in §6**. All gate numbers below are gate v2 =
`scripts/eval_gate.py <metrics.json> --profile v2 --exclude-killzones SB_London --oos <oos.parquet>`,
re-run 2026-12-18 on this branch in this worktree after read-only copying the artifacts from
the main checkout. Because main now includes PR #62, the W31/W32 runs are shown **twice**:
"as-run" = the pre-#62 gate that produced the scores at run time (degenerate per-kz CI,
`ci_lower == point`), and "re-run" = the fixed gate with honest CIs. The row-based variants
without `--oos` are in `docs/analysis/run-metrics.csv`. "Net" = acted expectancy in R at the
realistic per-(symbol, killzone) cost, excl-London, from the `--oos` recompute; per-kz values
show `exp (ci_lo)`. New this round: **8 W31–W32 run rows appended to
`docs/analysis/run-metrics.csv` (111 → 119 data rows)** and **8 metrics files copied verbatim
into `evals/` as `<run_id>-metrics.json`** (`evals/*.json` **118 → 126 files**); the matching
`-oos.parquet` frames are copied into `runs/` in this worktree (gitignored) for gate re-runs.
The runs log `n_configs_effective` = **95** — the Holm matrix N. Run artifacts:
`runs/<run_id>-metrics.json` + `-oos.parquet` (main checkout / volume `sbdrl-runs`). Dataset
for all trains: `syncster-data/historical-market-data@eff0dac5`, `--train-days 365
--min-train-events 30`, embargo 60 bars (ADR-0007), pooled cost model `cost_model_kind =
"pooled_by_symbol"` (ADR-0014; ES AM 0.112R / PM 0.125R / London 1.2R, NAS100USD AM 0.029R /
PM 0.035R / London 0.193R, NQ and GC priced by the same pooled map).

---

## 1. W31–W32 pooled pool runs (gate v2, excl-London `--oos`, 21 checks)

Symbol set: 3sym = ES+NAS100USD+NQ (106 feats, 2372 events), 4sym = ES+NAS100USD+NQ+GC
(107 feats, 2457 events). Config tokens (as in ROUND23): `mXX` = `alpha_margin` 0.XX (`m00` =
0.0), `vf8` = `val_folds=8`, `s15/s20` = `step_days`, `maXX` = `min_act_rate` 0.XX,
`auto`/`platt` = `cal_method`, `mon` = `cal_mondrian=True` (PR #60), `mdlXX` =
`min_data_in_leaf=XX`. All drop `htf_`, `tune_mode=pooled`, Mondrian conformal, window w45,
horizon v60, `tp_dol`/`sl_sweep`/`next_bar`/`sep10`.

| run (short) | config | gate re-run (post-#62) | as-run (pre-#62) | net expR | AM expR (ci_lo) | PM expR (ci_lo) | n | PBO | DSR (N) | ECE | breakeven | remaining fails (post-#62) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| w31 `3sym-m08-vf8-s20-monplatt-ma20` | m08 s20 mon platt ma20 | 17/21 | 19/21 | +0.208 | +0.216 (**+0.019**) | +0.101 (−0.675) | 392 | 0.019 | 0.999 (95) | 0.0526 | 4.38R | PM ci>0, ≥2/3, ECE, cov PM 0.832 |
| w31 `4sym-m08-vf8-s20-monplatt-ma20` | 4sym m08 s20 mon platt ma20 | 14/21 | 17/21 | +0.177 | +0.187 (−0.007) | +0.064 (−0.632) | 408 | 0.016 | 0.998 (95) | 0.0530 | 3.86R | AM ci, PM ci, ≥2/3, ECE, cov PM 0.832, cov_oos 0.8498 hair |
| w31 `4sym-m08-vf8-s20-monplatt-ma15` | = ma20 | 14/21 | 17/21 | +0.177 | +0.187 (−0.007) | +0.064 (−0.632) | 408 | 0.016 | 0.998 (95) | 0.0530 | 3.86R | identical to ma20 (null cross again) |
| w31 `4sym-m12-vf8-s15-monauto-ma20-mdl50` ★ | 4sym m12 s15 mon auto ma20 mdl50 | 17/21 | **20/21** | +0.240 | +0.227 (−0.021) | **+1.580 (−1.039)** | 307 | 0.065 | 0.981 (95) | 0.0607 | 5.28R | AM ci, PM ci, ≥2/3, ECE |
| w32 `4sym-m12-vf8-s15-monauto-ma20` ★★ | 4sym m12 s15 mon auto ma20 | **18/21** | 20/21 | +0.249 | +0.249 (**+0.011**) | +0.257 (−0.847) | 325 | **0.013** | **0.9997 (95)** | **0.0835 FAIL** | 5.36R | PM ci>0, ≥2/3, **ECE** |
| w32 `4sym-m12-vf8-s15-monauto-ma20-mdl100` | = mdl100 | 11/21 | 11/21 | **−0.006** | +0.002 (−0.150) | **−0.461 (−1.190)** | 183 | 0.287 | 0.353 (95) | **0.0485 PASS** | 0.90R | exp<0.05, n, AM ci, PM ci, ≥2/3, PBO, DSR, const folds 80%, kz-ci PM miss |
| w32 `4sym-m12-vf8-s15-monplatt-ma20` | 4sym m12 s15 mon platt ma20 | 17/21 | 20/21 | +0.183 | +0.192 (−0.024) | +0.056 (−0.586) | 322 | 0.020 | 0.999 (95) | 0.0513 | 3.99R | AM ci, PM ci, ≥2/3, ECE |
| w32 `3sym-m00-vf8-s20-platt-ma20` (global platt) | m00 s20 platt ma20 | 15/21 | 15/21 | +0.142 | +0.221 (**+0.020**) | **−0.236 (−0.567)** | **429** | 0.043 | 0.989 (95) | **0.0474 PASS** | 3.29R | PM exp, PM ci, ≥2/3, cov_oos 0.816, cov PM 0.782 |

Full run ids: `runs/pool-w31-{3sym-m08-vf8-s20-monplatt-ma20, 4sym-m08-vf8-s20-monplatt-ma20,
4sym-m08-vf8-s20-monplatt-ma15, 4sym-m12-vf8-s15-monauto-ma20-mdl50}-9bf6dd1-20261218-*,
runs/pool-w32-{4sym-m12-vf8-s15-monauto-ma20, 4sym-m12-vf8-s15-monauto-ma20-mdl100,
4sym-m12-vf8-s15-monplatt-ma20, 3sym-m00-vf8-s20-platt-ma20}-9bf6dd1-20261218-*` — see §8.
All 8 runs pass: pooled pr_auc_ci_lo > base, per-kz pr_auc_ci_lo in ≥2/2 kz (except mdl100:
PM 0.292 miss), MCC ≥ 0.05, Brier < base, positive-year fraction 1.0, constant-model folds
< 50% (except mdl100 80%), and — except where listed — PBO ≤ 0.10, DSR ≥ 0.90, breakeven ≥ 0.2R.

## 2. Analysis — W31/W32 verdicts

- **m08 mon-platt sits exactly on the ECE boundary and still fails it.** The 3sym m08
  mon-platt arm reaches **ECE 0.0526** with n=392 PASS and pooled expectancy +0.208R, but PM
  point +0.101 with honest ci_lo −0.675, and PM coverage 0.832 < 0.85 — 17/21 post-#62. The
  4sym m08 mon-platt pair (ma15 ≡ ma20 byte-identical again, n=408) is 14/21: ECE 0.0530 plus
  AM ci_lo −0.007 (just misses) and a coverage_oos hair at 0.8498. Same conclusion as W30:
  per-group platt at the boundary margin gets ECE within 0.003 of the bar but never under it.
- **mdl smoothing is a clean lever on the PM point but not on ECE — and mdl100 collapses the
  model.** mdl50 (min_data_in_leaf 50) lifts the PM point to **+1.580R** (n=307) — by far the
  highest PM expectancy seen — at ECE 0.0607, PBO 0.065, DSR 0.981; but with honest CIs both
  killzones fail ci>0 (AM −0.021, PM −1.039): the PM point is huge but the PM day-block CI is even
  wider. mdl100 is a **collapse**: 178/223 constant folds (80%), n=183, net −0.006R, PBO 0.287,
  DSR 0.353 — ECE 0.0485 "passes" only because the model barely acts; expectancy is dead. The
  smoothing lever works between mdl default (10) and 50, not at 100.
- **s15 mon-auto is the new honest leader but ECE worsens.** w32 4sym s15 mon-auto:
  **18/21 post-#62** (20/21 as-run), net +0.249R, AM +0.249 (ci_lo **+0.011**) — one of only
  three runs with AM ci_lo > 0 — PM +0.257 (ci_lo −0.847), n=325 PASS, PBO 0.013, DSR 0.9997,
  but **ECE 0.0835**, the worst auto ECE yet (top bin conf 0.971 vs acc 0.802 — §4). s15's
  extra folds (223) do not fix the bin-shape error; they sharpen the top-bin overconfidence.
- **Global platt at m00 is the only ECE PASS with n≥300, and it flips PM negative.** w32 3sym
  m00 global platt: ECE **0.0474 PASS**, n=**429**, but PM −0.236 (ci_lo −0.567), coverage_oos
  0.816 and PM coverage 0.782 — 15/21, unchanged pre/post #62 (PM was already negative at
  the point). This re-confirms the W27–W30 tradeoff map: platt reaches ECE≤0.05 only by
  compressing the mid-range where the PM edge lives.
- **w32 4sym s15 mon-platt**: 17/21 (20/21 as-run), n=322, ECE 0.0513, PM +0.056 — same
  boundary story as m08 mon-platt, slightly worse ECE.
- **n ≥ 300 is now routine** on the 4sym/mon arms (307–429) — that blocker is fully retired;
  what remains is the PM ci>0 + ECE≤0.05 pair (§3, §7).

## 3. PR #62 — the honest-CI re-gate: per-kz `ci_lower` is real now, and PM fails it everywhere

Main @ `0a691e6`: `scripts/eval_gate.py` +16/−14 — after the pooled-run `reset_index`
(PR #53) the per-kz expectancy bootstrap passed a RangeIndex as "dates", making every trade
its own block and the CI degenerate (`ci_lower == point`), so the `ci>0` arms reduced to
`exp>0`. Aligning the strategy series to the `event_time` DatetimeIndex yields real day-block
CIs. Re-gating the best runs with the fixed script (all `--oos` excl-London, 2026-12-18):

| run | gate as-run | gate re-run (post-#62) | AM exp (ci_lo) | PM exp (ci_lo) | fails re-run |
|---|---|---|---|---|---|
| w30 `3sym-m12-vf8-s20-mon-auto-ma20` | 20/21 | **18/21** | +0.256 (**+0.042**) | +0.361 (−0.512) | PM ci, ≥2/3, ECE |
| w30 `4sym-m12-vf8-s20-mon-auto-ma20` | 20/21 | **18/21** | +0.226 (**+0.012**) | +0.365 (−0.550) | PM ci, ≥2/3, ECE |
| w32 `4sym-m12-vf8-s15-monauto-ma20` | 20/21 | **18/21** | +0.249 (**+0.011**) | +0.257 (−0.847) | PM ci, ≥2/3, ECE |
| w26 `3sym-plain-m12-vf8-s20` (ROUND22) | 19/21 | 17/21 | +0.293 (**+0.052**) | +0.571 (−0.447) | n, PM ci, ≥2/3, ECE |
| w30 `3sym-m12-vf8-s20-mon-platt-m05` | 19/21 | 17/21 | +0.222 (**+0.010**) | +0.104 (−0.669) | PM ci, ≥2/3, ECE, cov PM |

Headline: **AM ci_lo > 0 in exactly three runs** — w30-3sym-mon-auto (+0.042), w32-4sym-s15-
monauto (+0.011), w26-m12-vf8-s20 (+0.052) — **but PM ci_lo < 0 in every single run**
(−0.45 … −1.04), even at PM points of +0.36 … +1.58 (w31-mdl50 PM +1.580R has ci_lo −1.039).
The degenerate CI had been flattering every PM arm all along; the honest best is **18/21**
(three runs, §6). The commit message example (w30-3sym mon-auto PM point +0.361R, CI
[−0.512, +1.23]) matches the re-run exactly. **Remaining blockers, now honestly measured:
(1) PM per-kz ci>0 — needs more PM trades and/or higher PM expectancy so the day-block CI
clears zero; (2) ECE ≤ 0.05 — only global platt passes it, and it flips the PM point
negative.**

## 4. Reliability/ECE diagnosis recap (unchanged shape, worse top bin on s15)

- Error mass sits in the **low bins [0–0.2] (under-confident)** and the **top bin [0.9–1.0]
  (over-confident)** inside every killzone; per-kz OOS base rates **AM 0.56 / London 0.51 /
  PM 0.245**, so one global curve is miscalibrated at both ends (ROUND23 §3: bins [0–0.1]
  conf 0.047 vs acc 0.222, [0.9–1.0] conf 0.952 vs acc 0.782).
- W32 s15 mon-auto shows the same shape, sharper at the top: [0–0.1] conf 0.032 vs acc 0.270,
  [0.1–0.2] 0.145 vs 0.243, [0.9–1.0] **conf 0.971 vs acc 0.802** → ECE 0.0835. s15/mdl50 do not
  repair the bin shape (mdl50 ECE 0.0607 with PM +1.58; mdl100 ECE 0.0485 only because it
  almost stops acting).
- **Oracle-blending offline does NOT help**: a convex blend of two honest val-fit calibrators
  (isotonic + platt, both fit on the same held-out expanding val tail) lands at ECE
  ~0.053–0.056 on the filtered OOS set — no better than mon-platt 0.0526–0.0530. The error is
  not a missing global shape; it is within-bin dispersion (esp. the top bin), which blending
  cannot remove. Explicitly NOT allowed: computing ECE on the acted-only subset — no
  goalpost moves.

## 5. PR #63 — Mondrian per-killzone act threshold (`--mondrian-pthresh`)

Main @ `fb0e0af`: +4 in `modal_app/app.py` (`mondrian_pthresh: bool = False` on both batch
paths + CLI passthrough), +37 in `src/sbdrl/train.py` — after the pooled (alpha, p_thresh)
selection, each killzone's threshold is refined on the SAME pooled val tail (max group net R
over the grid, ≥ half of `min_act_rate` within the group); groups below `min_group_cal` keep
the pooled threshold. Val only — OOS application maps each event through its killzone's
threshold. Unit test covers the per-group refinement and the off-by-default. Motivation (commit
message): PM's val base rate ~0.25 differs from AM's ~0.56, so one global p_thresh under-trades
PM and its OOS day-block CI stays wide (ci_lo<0 even at point +0.36R) — exactly the PR #62
finding in §3. This is the most direct lever on blocker (1): a higher PM act rate → more PM
trades → wider-shrinking CI, and a higher PM point.

## 6. Best-so-far ranking (gate v2 `--oos` excl-London, re-run post-#62, honest CIs; ties broken by PBO) + W33 plan

| # | run | gate (post-#62) | PBO | net expR | n | DSR (N) | ECE | AM exp (ci_lo) | PM exp (ci_lo) | fails |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | w30 `3sym-m12-vf8-s20-mon-auto-ma20` ★★ | **18/21** | 0.011 | +0.264 | 318 | 0.9996 (95) | 0.0698 | +0.256 (+0.042) | +0.361 (−0.512) | PM ci, ≥2/3, ECE |
| 2 | w32 `4sym-m12-vf8-s15-monauto-ma20` ★★ | **18/21** | 0.013 | +0.249 | 325 | 0.9997 (95) | 0.0835 | +0.249 (+0.011) | +0.257 (−0.847) | PM ci, ≥2/3, ECE |
| 3 | w30 `4sym-m12-vf8-s20-mon-auto-ma20` ★★ | **18/21** | 0.019 | +0.236 | 330 | 0.9983 (95) | 0.0690 | +0.226 (+0.012) | +0.365 (−0.550) | PM ci, ≥2/3, ECE |
| 4 | w26 `3sym-plain-m12-vf8-s20` | 17/21 | 0.007 | +0.313 | 281 | 0.9998 (95) | 0.0654 | +0.293 (+0.052) | +0.571 (−0.447) | n, PM ci, ≥2/3, ECE |
| 5 | w30 `3sym-m12-vf8-s20-mon-platt-m05` | 17/21 | 0.010 | +0.214 | 359 | 0.9991 (95) | 0.0526 | +0.222 (+0.010) | +0.104 (−0.669) | PM ci, ≥2/3, ECE, cov PM |
| 6 | w31 `3sym-m08-vf8-s20-monplatt-ma20` | 17/21 | 0.019 | +0.208 | 392 | 0.9991 (95) | 0.0526 | +0.216 (+0.019) | +0.101 (−0.675) | PM ci, ≥2/3, ECE, cov PM |
| 7 | w32 `4sym-m12-vf8-s15-monplatt-ma20` | 17/21 | 0.020 | +0.183 | 322 | 0.9990 (95) | 0.0513 | +0.192 (−0.024) | +0.056 (−0.586) | AM ci, PM ci, ≥2/3, ECE |
| 8 | w31 `4sym-m12-vf8-s15-monauto-ma20-mdl50` | 17/21 | 0.065 | +0.240 | 307 | 0.981 (95) | 0.0607 | +0.227 (−0.021) | +1.580 (−1.039) | AM ci, PM ci, ≥2/3, ECE |

**No run passes gate v2 individually yet — honest best is 18/21** (w30 mon-auto 3sym/4sym,
w32 s15 mon-auto), each failing only PM ci>0, ≥2/3 and ECE. **W33 is in flight** (launched
after the W32 batch; results land in ROUND25), built on PR #63:

1. **4sym + 5sym `mon-auto` and `mon-platt` with `--mondrian-pthresh`** — per-kz thresholds
   target the PM ci_lo<0 blocker directly (more PM trades, higher PM point) while keeping the
   auto/platt calibration arms that already reach ECE 0.051–0.084 / PM +0.06…+0.26.
2. **4sym global platt + `--mondrian-pthresh`** — the only ECE≤0.05 family (0.0474 at m00,
   0.0476 at m12); probing whether a per-kz PM threshold can rescue PM's point at platt
   calibration (the ECE+PM-together cell).
3. **5sym pool (add SI)** — more events → n≥300 with more headroom and larger per-kz
   calibration/threshold tails (needs the `--variants` rebuild like GC in W29, PR #56
   filename token).

Carried TODOs (updated): per-kz day-block bootstrap CI **fixed by PR #62** (this round);
fill-probability haircut `--fill-prob 0.8` on frozen W21–W32 runs; OTE/tick entry variants;
GC 730d; promotion rule unchanged (ROUND19 §5.4 / ROUND20 §6): first run passing all 21
gate-v2 checks **and** Holm-rejected at α=0.05 over the ledger (N=95, `eval_gate.py
--matrix`) is promoted to `evals/baseline.json` + HF `h0d4r1/sbdrl-models` per ADR-0010
(London excluded, `ES_RECOMMENDED_KILLZONES = ("SB_AM","SB_PM")`); `evals/baseline.json` stays
PRE-FIX until then.

## 7. Files cited

`runs/pool-w31-{3sym-m08-vf8-s20-monplatt-ma20-9bf6dd1-20261218-065711,
4sym-m08-vf8-s20-monplatt-ma20-9bf6dd1-20261218-065124,
4sym-m08-vf8-s20-monplatt-ma15-9bf6dd1-20261218-070840,
4sym-m12-vf8-s15-monauto-ma20-mdl50-9bf6dd1-20261218-070258}-*`,
`runs/pool-w32-{4sym-m12-vf8-s15-monauto-ma20-9bf6dd1-20261218-071908,
4sym-m12-vf8-s15-monauto-ma20-mdl100-9bf6dd1-20261218-072605,
4sym-m12-vf8-s15-monplatt-ma20-9bf6dd1-20261218-073826,
3sym-m00-vf8-s20-platt-ma20-9bf6dd1-20261218-073038}-*` — each `-metrics.json` +
`-oos.parquet` (copied read-only from the main checkout into this worktree's `runs/`;
originals on volume `sbdrl-runs`), `evals/pool-w3[12]*-metrics.json` (8 new verbatim copies,
126 total), gate outputs of `scripts/eval_gate.py --profile v2 --exclude-killzones SB_London
--oos …` (8 W31/W32 runs re-run post-#62, plus the pre-#62 script `git show 0a691e6^:
scripts/eval_gate.py` for the as-run column, plus re-gates of w30-mon-auto ×2, w30-mon-platt-
m05, w26-m12-vf8-s20), v1 / v2 / row-based v2-excl-London variants for the CSV,
`docs/analysis/run-metrics.csv` (119 data rows), `docs/council/ROUND23_W27-W30.md`,
`scripts/eval_gate.py` (PR #62), `modal_app/app.py` + `src/sbdrl/train.py` (PR #63), PRs #60,
#62, #63. Date: 2026-12-18.
