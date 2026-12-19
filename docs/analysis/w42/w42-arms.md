# W42 ablation arms — attack the two root causes of the 18/21 ceiling (n_trades 277<300; PM ci_lo<0, power wall n_PM=30) on the NEWS-ONLY feature set — 2026-12-19

Branch `feat/w42-runs` on main @ `0594a72`. Docs-only deliverable: this wave changed **no pipeline
code** — all runs used the existing `--extra-drop-cols` prefix-drop mechanism, the existing
`features-pool` job for symbol subsets, and the existing train/eval flags. Gate commands (run locally
in this worktree on the pulled artifacts, exactly as W41):

```bash
python scripts/eval_gate.py runs/<run_id>-metrics.json --profile v2 --exclude-killzones SB_London --oos runs/<run_id>-oos.parquet
python scripts/eval_gate.py runs/<run_id>-metrics.json --profile v3 --exclude-killzones SB_London --oos runs/<run_id>-oos.parquet
```

Machine-readable: `docs/analysis/w42/w42-arms.json`. Gate outputs: `/tmp/w42/gates/<run_id>-{v2,v3}.txt`
(agent scratch; rerun the commands above to reproduce).

## 0. Setup

- **Feature set (all arms): NEWS-ONLY** = drop `htf_,ote_,sess_` → `--extra-drop-cols htf_,ote_,sess_`
  → 127 of 239 pool cols on the 5sym pool (W41 A3 cell; A3 was 18/21 with the best AM ci_lo +0.038).
  Features: `features_pool_ES-NAS100USD-NQ-GC-SI_w45_slsweep_tpdol_v2.parquet` on `sbdrl-data/processed`
  (239 cols: news_=19, ote_=12, sess_=31, 0 NaN in the new groups; built in W41). Labels:
  `labels_pool_ES-NAS100USD-NQ-GC-SI_w45_slsweep_tpdol_v2.parquet` (2531 events).
- **Base config** (copied from `runs/pool-w41-5sym-s15-a4dropall-f427791-20261219-144258-config.json`;
  shrink + cal-mondrian, vf8, s15, ma 0.12, min-act 0.20, matrix 95):
  `--symbol POOL --dataset syncster-data/historical-market-data --gpu L40S --train-days 365
  --step-days 15 --val-folds 8 --min-train-events 30 --alpha-margin 0.12 --min-act-rate <arm>
  --cal-method shrink --cal-mondrian --extra-drop-cols htf_,ote_,sess_`
  (eval: `--job eval --run-id <id> --matrix-size 95 --symbol POOL`). 223 WFO folds per arm,
  train wall **~6–10 min per arm** on L40S ephemeral.
- **Symbol-subset pools** (B3/B4) built with the existing pool job (CPU, all EXIT=0):
  `modal run modal_app/app.py --job features-pool --dataset syncster-data/historical-market-data --symbols ES,NAS100USD,NQ,GC --label-suffix w45_slsweep_tpdol_v2`
  → `features_pool_ES-NAS100USD-NQ-GC_w45_slsweep_tpdol_v2.parquet` (+ labels), and
  `--symbols ES,NQ,NAS100USD` → `features_pool_ES-NQ-NAS100USD_w45_slsweep_tpdol_v2.parquet`.
  NOTE: each `features-pool` run rewrites `/runs/features_label_summary_POOL.json` on `sbdrl-runs`
  with the merged cost model of ITS symbol set; the eval job (`--symbol POOL`) reads it to price
  each OOS row. Arms were therefore run in order 5sym (B1/B2/B5) → 4sym (B3) → 3sym (B4), each
  eval immediately after its pool build, and the **5sym pool was rebuilt at the end to restore the
  canonical 5sym `features_label_summary_POOL.json`** (verified symbols = ES,NAS100USD,NQ,GC,SI).
- **sha note:** B1/B2/B3/B5 ran at `0594a72`; B4's run_id carries `2eeff2f` because a concurrent
  `feat(gate-v4)` commit (ADR-0016, profile v4) landed in the shared worktree mid-wave. That commit
  touches ONLY `scripts/eval_gate.py` + `tests/` + `docs/` — v1/v2/v3 gate logic is byte-identical and
  `src/`/`modal_app/` are unchanged — so all five runs are on identical pipeline code and fully
  comparable. All gates below were run at `0594a72`, exactly as W41.

## 1. Arms

| arm | lever | pool | extra_drop_cols | min-act | val-folds | n_feats |
|---|---|---|---|---|---|---|
| B1 | min-act 0.15 (density attempt) | 5sym v2 | `htf_,ote_,sess_` | 0.15 | 8 | 127 |
| B2 | min-act 0.10 | 5sym v2 | `htf_,ote_,sess_` | 0.10 | 8 | 127 |
| B3 | 4sym (drop SI, the 3.6–5R/kz cost symbol) | 4sym v2 | `htf_,ote_,sess_` | 0.20 | 8 | 126 |
| B4 | 3sym ES,NQ,NAS100USD (primary promoted pool) | 3sym v2 | `htf_,ote_,sess_` | 0.20 | 8 | 125 |
| B5 | vf8→vf12 (density; s15→s20 rejected a priori — fewer folds = fewer trades) | 5sym v2 | `htf_,ote_,sess_` | 0.20 | 12 | 127 |
| B6 | PM conformal alpha 0.15 (Mondrian per-kz alpha) | — | — | — | — | SKIPPED |

**B6 skipped (CLI does not support it):** the Modal entrypoint exposes only `--alpha-margin` (float),
`--cal-mondrian` / `--mondrian-pthresh` / `--per-kz-models` (bools), `--adaptive-conformal` (bool);
there is **no `--conformal-alpha` / `--alpha-grid` / per-kz alpha-dict flag** (the train function's
`alpha_margin: float` rejects a dict). A per-kz PM alpha=0.15 diagnostic would require a pipeline code
change — out of scope for a runs-only wave (no `src/`/`modal_app/` edits allowed). Recorded here as the
diagnostic gap; candidate for a future code wave.

Train commands (5sym example; B3/B4 swap `--features-file`/`--labels-file` to the subset pool):

```bash
modal run modal_app/app.py --job train --exp pool-w42-5sym-b1ma15 --gpu L40S \
  --dataset syncster-data/historical-market-data --symbol POOL \
  --features-file features_pool_ES-NAS100USD-NQ-GC-SI_w45_slsweep_tpdol_v2.parquet \
  --labels-file labels_pool_ES-NAS100USD-NQ-GC-SI_w45_slsweep_tpdol_v2.parquet \
  --train-days 365 --step-days 15 --val-folds 8 --min-train-events 30 \
  --alpha-margin 0.12 --min-act-rate 0.15 --cal-method shrink --cal-mondrian \
  --extra-drop-cols htf_,ote_,sess_
modal run modal_app/app.py --job eval --run-id <run_id> --matrix-size 95 --symbol POOL
```

## 2. Results — gate v2 (21 checks, excl-London `--oos` recompute, N=95) and v3 (25 checks, additive)

| arm | run_id (suffix) | v2 | v3 | n (AM/PM) | pooled expR (ci_lo) | AM expR (ci_lo) | PM expR (ci_lo) | ECE | PBO | DSR | breakeven | PR-AUC (ci_lo) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| champion ref (W37 s15, re-gated W41) | `375a56f-20261218-212115` | **18/21** | 22/25 | 277 (247/30) | +0.278 (**+0.012**) | +0.304 (+0.014) | +0.069 (−0.612) | 0.0487 | 0.009 | 0.9998 | 3.48R | 0.663 (0.619) |
| W41 A3 ref (news-only ma0.20) | `a3dropotesess-...-144257` | **18/21** | 22/25 | 287 (254/33) | +0.275 (+0.004) | +0.316 (**+0.038**) | −0.047 (−0.674) | 0.0440 | 0.008 | 0.9997 | 3.50R | 0.660 (0.619) |
| B1 min-act 0.15 | `b1ma15-0594a72-20261219-151708` | **18/21** | 22/25 | **287** (254/33) | +0.275 (**+0.004**) | +0.316 (**+0.038**) | −0.047 (−0.674) | 0.0440 | 0.008 | 0.9997 | 3.50R | 0.660 (0.619) |
| B2 min-act 0.10 | `b2ma10-0594a72-20261219-151712` | **18/21** | 22/25 | **287** (254/33) | +0.275 (+0.004) | +0.316 (+0.038) | −0.047 (−0.674) | 0.0440 | 0.008 | 0.9997 | 3.50R | 0.660 (0.619) |
| B3 4sym (drop SI) | `b3ma20-0594a72-20261219-154305` | **18/21** | 22/25 | 250 (232/18) | +0.304 (**+0.013**) | +0.360 (**+0.062**) | −0.416 (−0.980) | 0.0463 | 0.035 | 0.9942 | 5.89R | 0.655 (0.618) |
| B4 3sym ES,NQ,NAS100USD | `b4ma20-2eeff2f-20261219-155327` | **18/21** | 22/25 | 247 (230/17) | +0.319 (**+0.023**) | +0.370 (**+0.061**) | −0.366 (−0.976) | 0.0499 | 0.051 | 0.9903 | **6.22R** | 0.654 (0.615) |
| B5 vf12 | `b5vf12-0594a72-20261219-151711` | **15/21** | 19/25 | 294 (262/32) | +0.125 (−0.118) FAIL | +0.171 (−0.095) FAIL | −0.251 (−0.710) FAIL | 0.0510 FAIL | 0.038 | 0.9962 | 2.05R | 0.666 (0.627) |

v2 fail sets — B1/B2/B3/B4: the same 3 as the champion (`n_trades>=300`, `per_kz_expectancy.SB_PM`,
`per_kz_expectancy>=2/3`). B5 fails 6 (adds `expectancy_ci_lower>0`, `per_kz_expectancy.SB_AM`,
`ece<=0.05`). All arms: tuned rule identical `(alpha=0.2, p_thresh=0.5)`, `constraints_met=False`
(fell back to max net R over the grid), `alpha_eff_per_kz = 0.08` everywhere.

**v3 trading_ext block (additive, 4 checks): PASS on all 5 arms** — profit_factor 1.98–2.75,
calmar 10.8–30.1, sortino_ann 9.6–16.0, kelly_f 0.37–0.49. v3 scores 22/25 (B5: 19/25); every v3 fail
is a carried-over v2 fail, no new trading_ext failure anywhere.

Per-symbol acted trades (excl-London, realistic cost): 5sym arms ES 101–102, NQ 99–110,
NAS100USD 76–78, **GC 2–4, SI 4–5** — SI/GC contribute almost nothing at their cost; B3 (no SI)
still has GC=2; B4 has ES 94 / NQ 84 / NAS100USD 69.

## 3. Verdicts — the two root causes

1. **Root cause (a) n_trades 277<300: NOT solved by any arm.** No arm reached n>=300 while keeping
   pooled ci_lo>0. Best n = **B5 (vf12) at 294 — still FAIL**, and it breaks pooled ci_lo (−0.118),
   AM ci_lo (−0.095) and ECE (0.0510): 15/21, rejected. **B1/B2 are byte-identical to W41 A3**
   (n=287, same pooled/AM/PM/ECE/PBO/DSR/breakeven to the last digit): on news-only the min-act floor
   is non-binding in BOTH directions — the selected rule `(alpha=0.2, p_thresh=0.5)` already acts above
   every floor tried (0.10/0.15/0.20; W41 A6 showed 0.30 non-binding too on the full set). Acted
   density is set by the **margin-shifted coverage band [0.97, 1.0]**, not by the act floor. Symbol
   subsets go the WRONG way for n: B3=250, B4=247 (fewer symbols → fewer events → fewer trades).
2. **Root cause (b) PM ci_lo<0 (power wall): NOT solved; no arm got PM ci_lo above −0.3.** PM ci_lo:
   B1/B2 −0.674 (n_PM=33), B5 −0.710 (32), B3 −0.980 (n_PM=**18**), B4 −0.976 (n_PM=**17**). Dropping
   SI (B3) removed the 3.6–5R/kz cost symbol but PM n collapsed 33→18 and the PM point went MORE
   negative (−0.416): the PM blocker is **event-count power, not per-symbol cost** — removing symbols
   removes PM events and widens the CI. B4's PM point (−0.366) is the least negative of the wave but
   its ci_lo is −0.976 at n_PM=17. The only W41 arm ever to soften PM ci_lo was A5 timecap (−0.339,
   still FAIL). Levers that could actually move PM: more PM events (longer history, more symbols,
   denser PM acting via a lower PM coverage target — needs the B6-style per-kz alpha code change),
   not cost trimming.
3. **Symbol subsets raise per-trade quality but shrink the sample.** B3/B4 improve pooled ci_lo
   (+0.013/+0.023 vs champion +0.012), AM ci_lo (+0.062/+0.061 vs +0.014), and breakeven (5.89R/6.22R
   vs 3.48R) — dropping SI/GC removes near-zero-trade, high-cost symbols — but n falls to 250/247 and
   PM ci_lo worsens. Net: not promotable under the current v2 gate.
4. **B5 (vf12) rejected**: 15/21. More val folds made the tuned rule act slightly more (n=294, the
   closest to 300) but diluted expectancy (pooled +0.125, ci_lo −0.118) and broke ECE. The
   s15→s20 variant was rejected a priori (fewer folds → fewer OOS trades → lower n).
5. **Promotion: nothing qualifies.** The promotion bar is "keep 18/21 v2 AND improve on the failing
   checks" — no W42 arm clears any of the three fails (n>=300, PM ci, >=2/3): B1/B2 replicate A3,
   B3/B4 keep the same 3 fails with lower n, B5 drops to 15/21. `evals/baseline.json` untouched;
   champion remains `CALIBRATED pool-w37-5sym-shrink-mon-s15-375a56f-20261218-212115` (18/21).
   **Best candidate if the gate is ever relaxed on n:** B4 (3sym ES,NQ,NAS100USD — the PRIMARY
   promoted pool) is the strongest 18/21 arm of the wave on pooled ci_lo (+0.0226), AM ci_lo
   (+0.0608), breakeven (6.22R), calmar (30.1), with PBO 0.051 — but it worsens n (247 vs 277) and PM
   ci_lo, so under the current v2 policy it stays behind the champion.
6. **B6 (per-kz PM conformal alpha) is a code change, not a flag** — recorded as the top diagnostic
   gap for the next code wave: a Mondrian per-kz alpha override (e.g. PM alpha 0.15 → wider PM sets
   → more PM acts → more PM power) is not expressible through the current Modal CLI.

## 4. Files cited

- Runs (sbdrl-runs volume + pulled to `runs/<id>-{metrics.json,oos.parquet,config.json}`):
  `pool-w42-5sym-{b1ma15-0594a72-20261219-151708, b2ma10-0594a72-20261219-151712, b5vf12-0594a72-20261219-151711}`,
  `pool-w42-4sym-b3ma20-0594a72-20261219-154305`, `pool-w42-3sym-b4ma20-2eeff2f-20261219-155327`;
  references `pool-w37-5sym-shrink-mon-s15-375a56f-20261218-212115`, `pool-w41-5sym-s15-a3dropotesess-f427791-20261219-144257`.
- Data (sbdrl-data volume, `/processed/`): `features_pool_ES-NAS100USD-NQ-GC-SI_w45_slsweep_tpdol_v2.parquet`
  + labels (5sym, 239 cols), `features_pool_ES-NAS100USD-NQ-GC_w45_slsweep_tpdol_v2.parquet` (4sym),
  `features_pool_ES-NQ-NAS100USD_w45_slsweep_tpdol_v2.parquet` (3sym) + labels; 5sym
  `features_label_summary_POOL.json` on sbdrl-runs restored after the wave.
- Code: `modal_app/app.py` (`features-pool`/`train`/`eval` jobs), `src/sbdrl/train.py:select_feature_cols`
  + `tune_act_rule` (min-act floor + margin-shifted coverage band semantics),
  `scripts/eval_gate.py` (v2/v3 profiles at `0594a72`).
- Prior: `docs/analysis/w41/w41-arms.md` (+`.json`), `docs/council/ROUND31-w40.md`.
- Date: 2026-12-19 (UTC).
