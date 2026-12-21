# W45 arms — clean TP:SL label sweep x act-rule on the 5sym pool (de-confounding W44 D4) — 2026-12-21 (UTC)

Branch `feat/w45-labelsweep`, code `origin/main @ f96ed68` (merged W44, PR #105 — `--act-rule ev`
and the `--job features --variants` label matrix already exist; **no code changes in this wave**;
this PR touches only `docs/analysis/w45/`). Six train+eval arms on Modal (L40S), each gated locally
v2 AND v4, excl-London with the `--oos` recompute at N=95 (same protocol as W42/W43/W44):

```bash
bash docs/analysis/w45/scripts/run_arms.sh            # train+eval driver (6 arms)
bash docs/analysis/w45/scripts/gates.sh <run_id>...   # gates -> /tmp/w45-gates/<run_id>-{v2,v4}.txt
PYTHONPATH=src .venv/bin/python docs/analysis/w45/scripts/summarize.py <run_id>...
```

Machine-readable: `docs/analysis/w45/w45-arms.json`.

## 0. Setup — what was held constant (the de-confound)

- **Base config (W41 champion base / W44 D1–D5):** 5sym pool v2 features (239 cols) +
  `--extra-drop-cols htf_,ote_,sess_` (the W42–W44 "news-only" cell, 127 feats),
  `--dataset syncster-data/historical-market-data --symbol POOL --gpu L40S --train-days 365
  --step-days 15 --val-folds 8 --min-train-events 30 --alpha-margin 0.12 --min-act-rate 0.20
  --cal-method shrink --cal-mondrian`; eval `--job eval --matrix-size 95 --symbol POOL`.
- **Window held at w30 across ALL six arms.** The W44 D4 confound (window 45→30) is removed by
  using only barrier-cross variant tokens, which the `--job features --variants` machinery emits at
  the features-job default window 30: `""` (default labels), `tp15`, `tp30`, `tp30_slsweep`
  (`VariantsConfig.tp_rs x sl_modes x tp_modes`; `sl_atr_mult` is fixed at the 1.0 config default —
  **no variant axis exists for it**, and `tp_rs` maxes at 3.0, so the task's `tp_r=4 sl=atr1.5`
  cell is not emittable without a code change — see L5). The champion base pool
  (`w45_slsweep_tpdol_v2`, window 45, 2531 events) stays the separate reference row.
- **Label pools** on `sbdrl-data/processed` (5sym = `ES-NAS100USD-NQ-GC-SI`): `tp30` (1908 events)
  already existed from W44; NEW this wave via three `--job features-pool` runs (EXIT=0, identical
  merged 5sym cost model, so `features_label_summary_POOL.json` content unchanged):
  `""` -> `features_pool_ES-NAS100USD-NQ-GC-SI.parquet` (1908 events), `tp15` (1908),
  `tp30_slsweep` (1902). Per-symbol `labels_<s>_{,tp15,tp30,tp30_slsweep}.parquet` verified on the
  volume before training (emitted by the W43 `--job features --variants` runs).
- **Token decoding** (checked against `labels.variant_spec` / the W44 D4 run config — the task's
  guessed token `w45_tp30_slatr10` does not exist; D4's actual token is `tp30`):
  `tp30` = w30, tp_r=3.0, sl=atr(1.0), tp=2R · `tp30_slsweep` = w30, tp_r=3.0, sl=sweep_extreme,
  tp=2R · `tp15` = w30, tp_r=1.5, sl=atr(1.0), tp=2R · `""` = w30, tp_r=2.0, sl=atr(1.0), tp=2R.

## 1. Arms

| arm | labels (token) | act-rule flags | intent |
|---|---|---|---|
| L1 | `tp30` (tp_r=3, sl=atr1.0) | default `threshold` | D4 labels with the DEFAULT act rule (isolates act rule) |
| L2 | `""` (tp_r=2, sl=atr1.0) | `threshold` | 2:1 reference cell at the sweep window |
| L3 | `tp30_slsweep` (tp_r=3, sl=sweep) | `threshold` | 3:1 with sweep SL, threshold rule |
| L4 | `tp30` | `--act-rule ev --ev-mult 1.0 --ev-tp-r 3.0` | clean D4 reproduction |
| L5 | `tp30` | `--act-rule ev --ev-mult 1.2 --ev-tp-r 3.0` | substitute for non-emittable tp_r=4/sl=atr1.5+ev1.2: the ev-mult lever on the winning cell |
| L6 | `tp15` (tp_r=1.5, sl=atr1.0) | `threshold` | the user's 1:1.5 question, clean |

## 2. Results — gate v2 (21 checks) and v4 (three-valued per-kz, ADR-0016), excl-London `--oos`, N=95

| arm | run_id (suffix) | v2 | v4 | n (AM/PM) | pooled expR (ci_lo) | AM expR (ci_lo) | PM expR (ci_lo) | ECE | PBO | DSR | breakeven | val net R |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| champion ref (W37 s15) | `375a56f-20261218-212115` | 18/21 | 19/20 | 277 (247/30) | +0.278 (+0.012) | +0.304 (+0.014) | +0.069 (−0.612) | 0.0487 | 0.009 | 0.9998 | 3.48R | — |
| L1 tp30+thr | `l1-tp30-thr-f96ed68-20261221-140507` | 7/22\* | 6/20\* | **4** (2/2) | −0.119 (−1.112) | −1.112 (−1.112) | +0.875 (+0.875) | 0.1008 | n/a\* | n/a\* | 0.0R | +23.0 |
| L2 def+thr | `l2-def-thr-f96ed68-20261221-140509` | 10/21 | 10/20 | 54 (43/11) | **+0.328 (−0.112)** | +0.479 (−0.007) | −0.260 (−1.078) | 0.0702 | 0.161 | 0.205 | **6.43R** | +130.0 |
| L3 tp30slsw+thr | `l3-tp30slsw-thr-f96ed68-20261221-140510` | 2/15† | 2/15† | **0** (0/0) | 0 (n=0) | — | — | 0.0542 | None | — | — | 0.0 |
| L4 tp30+ev1.0 (=D4) | `l4-tp30-ev10-f96ed68-20261221-140512` | 8/21 | 8/21 | 600 (307/293) | +0.104 (−0.060) | **+0.235 (+0.005) PASS** | −0.032 (−0.257) FAIL | 0.1008 | 0.137 | 0.268 | 2.72R | +514.9 |
| **L5 tp30+ev1.2** | `l5-tp30-ev12-f96ed68-20261221-140513` | 9/21 | 9/21 | 692 (363/329) | **+0.131 (−0.030)** | **+0.281 (+0.066) PASS** | −0.035 (−0.239) FAIL | 0.1008 | **0.073** | **0.571** | 3.14R | +565.3 |
| L6 tp15+thr | `l6-tp15-thr-f96ed68-20261221-140515` | 11/21 | 11/21 | 149 (86/63) | +0.068 (−0.157) | +0.171 (−0.090) | −0.074 (−0.503) | 0.0510 | 0.084 | 0.381 | 1.55R | +344.5 |

\* L1: the Modal eval job crashed in CPCV PBO (`n_test_blocks=2 out of range for n_blocks=2` — the
threshold rule on tp30 labels acted in only 2 fold-blocks), so `metrics.json` is the train-written
one and the gate ran with `--costs features_label_summary_POOL.json`; PBO/DSR rows FAIL as "missing
key" (moot at n=4) and the check count is 22. Gate output `/tmp/w45-gates/*-v2.txt`.
† L3: zero acted trades — the `--oos` recompute raises `symbol and killzone series are required
with cost_R_by_symbol_killzone` on an empty acted set under the pooled cost model (gate-code
limitation, not touched), so the v2/v4 lines are the no-`--oos` excl-London re-aggregation (2/15,
n_trades=0 fails; pooled CI not recomputed, moot at n=0).

`L4` vs W44 `D4` (`pool-w44-d4-ev-tp30-ac3402f-20261221-132852`): **bit-identical on every
act-dependent v2 gate row** (diffed: expectancy, n_trades, PBO, DSR, breakeven, ECE, MCC, RESULT
8/21) — the sweep reproduces D4 exactly at the merged sha, so any L1-vs-L4 difference is the act rule
alone.

Tuning (pooled val tails): L1/L2/L6 threshold arms all landed on the loosest grid point
`alpha=0.2, p_thresh=0.5` with `constraints_met=False` (val act-rate 0.0019 / 0.0289 / 0.1052 <
min_act_rate 0.20 — the threshold rule cannot reach 20% density on w30 labels); L3 val_act_rate
= 0.0 (never fires). L4/L5 (ev) selected `alpha=0.05` with `constraints_met=True`, val act-rate
0.374/0.440. PR-AUC (pooled OOS): L2 0.417, L6 **0.483** (highest), L1/L4/L5 0.303 (tp30 labels),
L3 0.133.

## 3. Verdicts

1. **Which (tp, sl, act-rule) cell maximizes pooled ci_lo?** **L5: tp_r=3, sl=atr1.0, ev mult 1.2** —
   pooled ci_lo **−0.030** (best of the sweep; L4 −0.060, L2 −0.112, L6 −0.157, L1 −1.112 at n=4),
   AM ci_lo +0.066 (PASS), PBO 0.073 (the only arm passing the PBO bar ≤0.10 among powered arms),
   DSR 0.571, breakeven 3.14R, val net R +565.3. But **no arm keeps v2 ≥ 18/21** (max is L6 11/21;
   the champion bar 18/21 is unmet by all six), so under the "v2≥18/21" constraint there is no
   qualifying cell — L5 is the best pooled-ci_lo cell, full stop.
2. **Is 3:1 robust across act rules? NO.** The tp30 (3:1) labels under the **threshold** rule are
   nearly inert: L1 acted on 4 OOS trades (val act-rate 0.0019, `constraints_met=False`) and
   tp30_slsweep+threshold (L3) acted on **zero**. The positive expectancy of the 3:1 cell appears
   only under the **EV rule** (L4/L5), which prices b_e=min(dist_dol, 3) and ignores the conformal
   sets for acting. W44 D4's "+0.104 pooled" was therefore an **ev-rule × 3:1-labels interaction**,
   not a label-only effect — the window confound is now excluded (all arms at w30, L4 == D4
   bit-identical).
3. **Does any cell reach v4 20/20 (n≥300 AND pooled ci_lo>0)? NO.** L4/L5 clear n≥300 (600/692) but
   pooled ci_lo is −0.060/−0.030 < 0; PM fails in every powered arm (−0.032…−0.074, ci_lo<0, n
   293/329) and ECE 0.101 fails on the tp30 labels. **No promotion candidate**; the champion remains
   `pool-w37-5sym-shrink-mon-s15-375a56f-20261218-212115` (v2 18/21, v4 19/20, pooled ci_lo +0.012);
   `evals/baseline.json` untouched.
4. **The user's 1:1.5 question (L6: tp_r=1.5, sl=atr1.0 + threshold):** positive point expectancy
   (+0.068 pooled, AM +0.171) with the best PR-AUC of the sweep (0.483) and PBO 0.084, but n=149
   < 300 and pooled ci_lo −0.157 < 0 — not gate-promotable. 1.5:1 beats 2:1 (L2) on density
   (149 vs 54) and expectancy at the same act rule, so **narrower TP:SL lifts signal density/PR-AUC
   but not significance**; 3:1 only pays under ev.
5. **ev mult direction on the tp30 cell (L5 vs L4):** raising mult 1.0→1.2 monotonically improved
   pooled ci_lo (−0.060→−0.030), AM ci_lo (+0.005→+0.066), PBO (0.137→0.073), DSR (0.268→0.571),
   breakeven (2.72→3.14R), val net R (+514.9→+565.3) at n 600→692. Worth one more mult step
   (1.4/1.6) in a future wave, but pooled ci_lo stays <0 — the AM-only edge (ci_lo>0) with PM
   negative is the same shape as the champion, just weaker.
6. **L5 deviation from the task spec (recorded, not silent):** the requested `tp_r=4 sl=atr1.5 +
   ev 1.2` cell is **not emittable without a code change** — `VariantsConfig.tp_rs = (1.0,1.5,2.0,
   3.0)` and there is no `sl_atr_mult` variant axis (`BarrierConfig.sl_atr_mult=1.0` is fixed), and
   no `w45_tp30`-style combo exists. L5 therefore ran the closest clean lever on the D4 label cell:
   `tp30` labels + `--ev-mult 1.2`. A true tp_r=4/sl_atr1.5 cell needs a one-line `extra_combos`
   entry (code wave + ADR per the gate-change rule).

## 4. Files cited

- Runs (sbdrl-runs volume; pulled to `runs/<run_id>-{metrics,config,metrics_summary}.json` +
  `runs/<run_id>-oos.parquet` in this worktree): `pool-w45-l1-tp30-thr-f96ed68-20261221-140507`,
  `pool-w45-l2-def-thr-f96ed68-20261221-140509`, `pool-w45-l3-tp30slsw-thr-f96ed68-20261221-140510`,
  `pool-w45-l4-tp30-ev10-f96ed68-20261221-140512`, `pool-w45-l5-tp30-ev12-f96ed68-20261221-140513`,
  `pool-w45-l6-tp15-thr-f96ed68-20261221-140515` (all train EXIT=0; eval EXIT=0 except L1 EXIT=1,
  CPCV crash — see \*).
- Data (sbdrl-data volume, `/processed/`): NEW pools `features_pool_ES-NAS100USD-NQ-GC-SI.parquet`
  (+labels), `..._tp15.parquet`, `..._tp30_slsweep.parquet` (+labels each); pre-existing
  `..._tp30.parquet`, `..._w45_slsweep_tpdol_v2.parquet`, `..._w45_tp15_slsweep_tpdolr.parquet`;
  per-symbol `labels_<s>_{,tp15,tp30,tp30_slsweep,...}.parquet` for ES/NAS100USD/NQ/GC/SI.
  `features_label_summary_POOL.json` content unchanged (same 5 symbols, same cost model).
- Code: unchanged at `f96ed68` (PR #105 merged). Scripts: `docs/analysis/w45/scripts/{run_arms.sh,
  gates.sh,summarize.py}`.
- Prior: `docs/analysis/w44/w44-arms.md` (D1–D5, D4 = the confounded arm this wave de-confounds),
  `docs/analysis/w42/w42-arms.md`, `docs/analysis/w43/w43-arms.md`,
  `docs/research/w44-actrule-2026-12-19.md`.
- Date: 2026-12-21 (UTC; runs 14:05–14:05 train starts, evals same day).
