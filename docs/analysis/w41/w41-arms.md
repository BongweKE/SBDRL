# W41 ablation arms — do news_ (PR #88) and ote_/sess_ (PR #90) help the 5sym pool model? — 2026-12-19

Branch `feat/w41-runs` on main @ `f427791`. Docs-only deliverable: this wave changed **no pipeline
code** — all runs used the existing `--extra-drop-cols` prefix-drop mechanism and the existing
`features-pool` variant-token naming. Gate commands (run locally in this worktree on the pulled
artifacts):

```bash
python scripts/eval_gate.py runs/<run_id>-metrics.json --profile v2 --exclude-killzones SB_London --oos runs/<run_id>-oos.parquet
python scripts/eval_gate.py runs/<run_id>-metrics.json --profile v3 --exclude-killzones SB_London --oos runs/<run_id>-oos.parquet
```

Machine-readable: `docs/analysis/w41/w41-arms.json`. Gate outputs: `/home/pro-g/w41-logs/gate-<arm>-{v2,v3}.txt` (agent scratch; rerun the commands above to reproduce).

## 0. Setup (feature rebuild + pool v2)

1. **Per-symbol features rebuilt** with all new groups (5 parallel CPU jobs, all EXIT=0):
   `modal run modal_app/app.py --job features --dataset syncster-data/historical-market-data --symbol {ES,NAS100USD,NQ,GC,SI}`.
   Each `features_<s>.parquet` now has **232 cols** (170 old + 62 new); the job's built-in
   `ote_sess_verify` block reported `cols_present=true, finite_frac_sampled_row_groups=1.0,
   leakage_spot_check_passed=true` (43 ote_/sess_ cols) on all 5 symbols.
   News glue read the existing `news_events.parquet` / `news_headlines.parquet` on `sbdrl-data/processed`
   (written by PR #88's `ingest-news`) — `ingest-news` did **not** need a re-run.
2. **Labels variant staged**: `labels_<s>_w45_slsweep_tpdol_v2.parquet` = byte-copies of
   `labels_<s>_w45_slsweep_tpdol.parquet` (via `modal volume get`/`put`) — labels do not depend on
   the new feature groups.
3. **Pool rebuilt**: `modal run modal_app/app.py --job features-pool --dataset syncster-data/historical-market-data --symbols ES,NAS100USD,NQ,GC,SI --label-suffix w45_slsweep_tpdol_v2`
   → `features_pool_ES-NAS100USD-NQ-GC-SI_w45_slsweep_tpdol_v2.parquet` (8,575,692 rows × 239 cols)
   + `labels_pool_..._v2.parquet` (2531 events × 13 cols — same events as W40).
4. **Pool verification** (scratch Modal read job, full pyarrow scan of the whole file):
   `news_` = **19** cols, `ote_` = **12** cols, `sess_` = **31** cols (62 new total; note the
   per-group split is 19/12/31, not 19/10/33 as pre-registered — `FEATURE_GROUPS` actuals:
   `ote_` = 9 base + 3 fib-band flags, `sess_` = 31 from 5 session refs), and **0 NaN/null in all
   62 new columns**. The whole-file NaN total (113.5M) is the inherited legacy warmup pattern
   (`fvg_*`, `sweep_*`, `dist_eq_*` …) — unchanged vs the W40 108-feat build; `build_pool` asserts
   per-column NaN counts equal the per-symbol sums, and LightGBM consumes NaN natively.

**Base config** (W37/W40 champion cell, from `runs/pool-w40-5sym-s15-base-04c2e5f-20261219-125345/config.json`
on the volume): `--symbol POOL --dataset syncster-data/historical-market-data --gpu L40S
--features-file features_pool_ES-NAS100USD-NQ-GC-SI_w45_slsweep_tpdol_v2.parquet
--labels-file labels_pool_ES-NAS100USD-NQ-GC-SI_w45_slsweep_tpdol_v2.parquet
--train-days 365 --step-days 15 --val-folds 8 --min-train-events 30
--alpha-margin 0.12 --min-act-rate 0.2 --cal-method shrink --cal-mondrian --extra-drop-cols htf_`
(eval: `--job eval --run-id <id> --matrix-size 95 --symbol POOL`). 223 WFO folds per arm;
train wall time **6–10 min per arm** (none near the 50 min note-threshold), L40S ephemeral.

## 1. Arms

| arm | lever | extra_drop_cols | n_feats | labels |
|---|---|---|---|---|
| A1 full | all groups present | `htf_` | 170 | `_v2` |
| A2 drop news | ote_+sess_ kept | `htf_,news_` | 151 | `_v2` |
| A3 drop ote+sess | news_ kept | `htf_,ote_,sess_` | 127 | `_v2` |
| A4 drop all | = W45/W40 base control | `htf_,news_,ote_,sess_` | 108 | `_v2` |
| A5 full + timecap | best W40 cap AM 12:30 / PM 16:00 | `htf_` | 170 | `..._tcam1230pm1600.parquet` + `--exit-cap "SB_AM=12:30,SB_PM=16:00"` |
| A6 full + min-act 0.30 | density control | `htf_`, `--min-act-rate 0.3` | 170 | `_v2` |

`--extra-drop-cols` takes a comma list (one token per prefix) — no separate runs needed for A3/A4.

## 2. Results — gate v2 (21 checks, excl-London `--oos` recompute) and v3 (25 checks, additive)

| arm | run_id (suffix) | v2 | v3 | pooled expR (ci_lo) | AM expR (ci_lo) | PM expR (ci_lo) | n (AM/PM) | ECE | PBO | DSR | breakeven | PR-AUC (ci_lo) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| W40 base (control, re-gated) | `base-04c2e5f-20261219-125345` | **18/21** | 22/25 | +0.278 (**+0.012**) | +0.304 (**+0.014**) | +0.069 (−0.612) | 277 (247/30) | 0.0487 | 0.009 | 0.9998 | 3.48R | 0.663 (0.619) |
| A1 full | `a1full-f427791-20261219-144255` | **17/21** | 21/25 | +0.086 (**−0.039**) FAIL | +0.076 (−0.048) FAIL | +0.210 (−0.440) FAIL | **311** (287/24) PASS | 0.0455 | 0.032 | 0.938 | 1.92R | 0.701 (0.662) |
| A2 drop news | `a2dropnews-f427791-20261219-144258` | **16/21** | 20/25 | +0.032 (<0.05 FAIL, −0.069) FAIL | +0.031 (−0.076) FAIL | +0.042 (−0.399) FAIL | 308 (277/31) | 0.0437 | 0.032 | 0.908 | 1.34R | 0.708 (0.670) |
| A3 drop ote+sess | `a3dropotesess-f427791-20261219-144257` | **18/21** | 22/25 | +0.275 (**+0.004**) PASS | +0.316 (**+0.038**) PASS | −0.047 (−0.674) FAIL | 287 (254/33) FAIL | 0.0440 | 0.008 | 0.9997 | 3.50R | 0.660 (0.619) |
| A4 drop all | `a4dropall-f427791-20261219-144258` | **18/21** | 22/25 | +0.279 (**+0.012**) PASS | +0.304 (**+0.015**) PASS | +0.069 (−0.612) FAIL | 277 (247/30) FAIL | 0.0487 | 0.009 | 0.9998 | 3.48R | 0.663 (0.619) |
| A5 full + tc1230-1600 | `a5tc1230-1600-f427791-20261219-144259` | **17/21** | 21/25 | +0.086 (**−0.046**) FAIL | +0.072 (−0.052) FAIL | +0.237 (**−0.339**) FAIL | 313 (287/26) PASS | 0.0406 | 0.023 | 0.973 | 1.92R | 0.704 (0.666) |
| A6 full + min-act 0.30 | `a6minact30-f427791-20261219-144301` | **17/21** | 21/25 | +0.086 (−0.039) FAIL | +0.076 (−0.048) FAIL | +0.210 (−0.440) FAIL | 311 (287/24) | 0.0455 | 0.032 | 0.938 | 1.92R | 0.701 (0.662) |

v2 fail sets — A1/A5/A6: `expectancy_ci_lower>0`, `per_kz_expectancy.SB_AM`, `per_kz_expectancy.SB_PM`,
`per_kz_expectancy>=2/3` (4 fails; **n_trades>=300 PASSES** on A1/A5/A6). A2 adds
`expectancy_R>=0.05R` (5 fails). A3/A4: `n_trades>=300`, `per_kz_expectancy.SB_PM`, `>=2/3`
(the same 3 fails as the W37/W40 champion).

**v3 trading_ext block (additive, 4 checks): PASS on all 6 arms** — profit_factor 1.62–2.87
(>=1.5), calmar 7.0–27.7 (>=0.3), sortino_ann 5.6–16.7 (>0), kelly_f 0.30–0.51 (>0). v3 scores
20–22/25; every v3 fail is a carried-over v2 fail, no new trading_ext failure anywhere.

**A4 control check**: re-gated W40 base (`pool-w40-5sym-s15-base-04c2e5f-20261219-125345`) in this
worktree = 18/21, pooled +0.27816 CIlo +0.01186, AM +0.30361 CIlo +0.01365, PM +0.06862 CIlo −0.61180,
n=277, ECE 0.04867, PBO 0.009, DSR 0.99979, breakeven 3.4801R. A4 matches on every PASS/FAIL line;
PM exp/ci_lo and PR-AUC CI are byte-identical, pooled/AM differ only in the 3rd decimal (features
file rebuilt at `f427791` vs the W40 run's `04c2e5f` — the additive PRs #86/#88/#90 landed between
those shas; the dropped groups cannot affect the remaining 108 columns). The rebuild is sound.

## 3. Verdicts

1. **Neither new group pays at the gate. Full 62-col feature set (A1) scores 17/21 — WORSE than the
   108-feat base (18/21): pooled CI flips from +0.012 PASS to −0.039 FAIL.** The new columns do raise
   acted density — A1 is the **only** arm passing `n_trades>=300` (311 excl-London) — but the extra
   trades dilute expectancy (pooled exp +0.086 vs +0.278), so the CI gate fails.
2. **ote_/sess_ without news_ (A2) is the worst arm (16/21)**: pooled exp +0.032 < 0.05R and pooled
   ci_lo −0.069 both FAIL. The OTE/session dealing-range group actively hurts on this cell.
3. **news_ alone (A3) holds 18/21** — same fail set as base (n, PM ci, ≥2/3) — with a **better AM
   ci_lo (+0.038 vs +0.014)** but a lower pooled ci_lo (+0.004 vs +0.012) and a slightly negative PM
   point (−0.047). Net: neutral, mildly positive on AM, not promotable.
4. **Timecap on the new features (A5) is still rejected** — 17/21, pooled ci_lo −0.046, worse than
   W40's tc1230-1600 on old features (16/21, ci_lo −0.024). Caps + new groups compound; consistent
   with ROUND31 (PM winners arrive after 15:30 NY).
5. **min-act 0.30 (A6) is non-binding** — byte-identical gate to A1: the selected (alpha, p_thresh)
   rule's pooled-val act rate already exceeds 0.30, so the floor changes nothing.
6. **PM per-kz ci>0 blocker NOT improved by any arm.** PM ci_lo: A1 −0.440 (n=24), A2 −0.399 (31),
   A3 −0.674 (33), A4 −0.612 (30), A5 −0.339 (26 — least negative, still FAIL), A6 −0.440. Highest
   PM points are A5 +0.237 and A1 +0.210, both with ci_lo < 0. The ~24–33 PM acted trades at
   PM base ~0.13–0.33 remain the statistical-power wall; the new feature groups do not fix it.
7. **Gate v3 is healthy**: all 4 additive trading_ext checks pass on every arm (incl. the W40
   control at 22/25); v2 remains the promotion gate, v3 additive only — no goalpost move.
8. **Nothing promoted.** No W41 arm exceeds 18/21 or beats the champion's fail set; the promoted
   pair in `evals/baseline.json` is unchanged (not touched by this wave).

## 4. Files cited

- Runs (sbdrl-runs volume + pulled to `runs/<id>-{metrics.json,oos.parquet,config.json}`):
  `pool-w41-5sym-s15-{a1full-f427791-20261219-144255, a2dropnews-f427791-20261219-144258, a3dropotesess-f427791-20261219-144257, a4dropall-f427791-20261219-144258, a5tc1230-1600-f427791-20261219-144259, a6minact30-f427791-20261219-144301}`; control `pool-w40-5sym-s15-base-04c2e5f-20261219-125345`.
- Data (sbdrl-data volume): `features_pool_ES-NAS100USD-NQ-GC-SI_w45_slsweep_tpdol_v2.parquet`,
  `labels_pool_ES-NAS100USD-NQ-GC-SI_w45_slsweep_tpdol_v2.parquet`,
  `labels_<s>_w45_slsweep_tpdol_v2.parquet` (×5), rebuilt `features_<s>.parquet` (×5, 232 cols).
- Code: `modal_app/app.py` (`features`/`features-pool`/`train`/`eval` jobs), `src/sbdrl/features/__init__.py`
  (`FEATURE_GROUPS` news_=19, ote_=12, sess_=31), `src/sbdrl/train.py:select_feature_cols`
  (comma-list prefix drop), `scripts/eval_gate.py` (v2/v3 profiles).
- Prior: `docs/council/ROUND31-w40.md` (W40 base config + verdicts), `docs/research/news-features-2026-12-19.md`,
  `docs/research/ote-session-features-2026-12-19.md`.
- Date: 2026-12-19 (UTC).
