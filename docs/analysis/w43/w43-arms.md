# W43 arms — per-killzone conformal alpha (`--alpha-kz`), 7sym pool expansion, pure-SB falsification control — 2026-12-19

Branch `feat/w43-perkz-alpha` on main @ `cfa899e` + code commit `6cce537` (PR **#99**). Part 1 added the
per-killzone conformal alpha knob (design: `docs/research/w43-perkz-alpha-2026-12-19.md`; no gate change,
no ADR — `scripts/eval_gate.py` untouched). Part 2 ran 5 arms on Modal at sha `6cce537` (train+eval budget
5/6 used). All gates run locally in this worktree, excl-London with the `--oos` recompute, N=95
(`--matrix-size 95` at eval):

```bash
PYTHONPATH=src .venv/bin/python scripts/eval_gate.py runs/<run_id>-metrics.json --profile v2 \
  --exclude-killzones SB_London --oos runs/<run_id>-oos.parquet
PYTHONPATH=src .venv/bin/python scripts/eval_gate.py runs/<run_id>-metrics.json --profile v4 \
  --exclude-killzones SB_London --oos runs/<run_id>-oos.parquet
```

Gate outputs: `/tmp/w43-gates/<run_id>-{v2,v4}.txt` (agent scratch; rerun the commands above to reproduce).
Machine-readable: `docs/analysis/w43/w43-arms.json`.

## 0. Setup

- **Code:** `6cce537` — `parse_alpha_kz` + `MondrianConformalAdvisor(alpha_kz=...)` in
  `src/sbdrl/models/calibration.py`; `alpha_kz` kwarg in `train_advisor`/`tune_act_rule`
  (`src/sbdrl/train.py`); `--alpha-kz` passthrough in `modal_app/app.py`. Modal images ship the
  worktree `src/`, so all runs executed the new code (verified: `metrics.json[tuning][alpha_kz]`
  and `alpha_eff_per_killzone` per arm below). Default `{}` = byte-identical pre-W43 (test-pinned).
- **Base config (C2–C5, as W42):** 5sym pool v2 parquet
  `features_pool_ES-NAS100USD-NQ-GC-SI_w45_slsweep_tpdol_v2.parquet` (239 cols) +
  `labels_pool_..._v2.parquet` (2531 events) on `sbdrl-data/processed`;
  `--symbol POOL --dataset syncster-data/historical-market-data --gpu L40S --train-days 365
  --step-days 15 --val-folds 8 --min-train-events 30 --alpha-margin 0.12 --min-act-rate 0.20
  --cal-method shrink --cal-mondrian --extra-drop-cols htf_,ote_,sess_` (news-only, 127 feats);
  eval `--job eval --matrix-size 95 --symbol POOL`. 223 WFO folds per arm.
- **C1 (7sym):** per-symbol features rebuilt for `SPX500USD` and `WTICO_USD`
  (`--job features --variants`, EXIT=0, 233 cols each incl. the full volume block — the
  syncster indices/commodities parquets carry real volume, so columns match the 5 futures);
  `labels_<SYM>_w45_slsweep_tpdol_v2.parquet` staged as byte-copies of the fresh
  `w45_slsweep_tpdol` variants (same convention as W41); pool built with
  `--job features-pool --symbols ES,NAS100USD,NQ,GC,SI,SPX500USD,WTICO_USD --label-suffix w45_slsweep_tpdol_v2`
  → `features_pool_ES-NAS100USD-NQ-GC-SI-SPX500USD-WTICO_USD_w45_slsweep_tpdol_v2.parquet`
  (9,755,406 bars × 241 cols; 3107 events; 129 feats after news-only drops incl. 7 `sym_` one-hots).
  C1's eval ran while the 7sym `features_label_summary_POOL.json` was live; the **canonical 5sym
  pool was rebuilt afterwards** (verified symbols = ES,NAS100USD,NQ,GC,SI) before the C2–C5 evals.
- **C5 (pure-SB control):** news-only + the whole volume/VWAP/flow block dropped:
  `--extra-drop-cols htf_,ote_,sess_,illiq_,vwap_,ofi,vol_pctile_,signed_vol_,poc_` → 119 feats
  (127 − 8: `illiq_amihud, vwap_dev, vwap_session_dev_atr, ofi, ofi_slope_20, vol_pctile_session,
  signed_vol_20, poc_dist_atr`). The prefixes come from the volume block in
  `features/microstructure.py` (auto-ON when a symbol carries real volume), NOT from
  `FEATURE_GROUPS` (which only lists `news_`/`ote_`/`sess_`); verified against the pool parquet's
  239 column names. There is **no `min_move` feature column** — `min_move_atr` is a label-time
  confluence filter (`labels.py`), so nothing to drop on the feature side.

## 1. Arms

| arm | lever | pool | alpha-kz | extra drops | n_feats |
|---|---|---|---|---|---|
| C1 | 7sym expansion (SPX500USD, WTICO_USD added) | 7sym v2 | — | `htf_,ote_,sess_` | 129 |
| C2 | PM base alpha 0.15 | 5sym v2 | `SB_PM=0.15` | `htf_,ote_,sess_` | 127 |
| C3 | PM base alpha 0.12 | 5sym v2 | `SB_PM=0.12` | `htf_,ote_,sess_` | 127 |
| C4 | PM 0.15 + AM 0.08 | 5sym v2 | `SB_PM=0.15,SB_AM=0.08` | `htf_,ote_,sess_` | 127 |
| C5 | pure-SB falsification control | 5sym v2 | — | + `illiq_,vwap_,ofi,vol_pctile_,signed_vol_,poc_` | 119 |

All arms tuned to the same rule `(alpha=0.2, p_thresh=0.5)`, `constraints_met=False` (fallback to max
val net R, as W42). Effective per-kz alpha after the 0.12 margin: C2 `SB_PM 0.03` (others 0.08);
C3 `SB_PM 0.02` (floored at ALPHA_EFF_MIN); C4 `SB_PM 0.03, SB_AM 0.02`; C1/C5 all 0.08.

## 2. Results — gate v2 (21 checks) and v4 (20 checks, three-valued per-kz, ADR-0016), excl-London `--oos`, N=95

| arm | run_id (suffix) | v2 | v4 | n (AM/PM) | pooled expR (ci_lo) | AM expR (ci_lo) | PM expR (ci_lo) | ECE | PBO | DSR | breakeven | PR-AUC ci_lo | v4 INSUFFICIENT line |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| champion ref (W37 s15) | `375a56f-20261218-212115` | 18/21 | 19/20 | 277 (247/30) | +0.278 (**+0.012**) | +0.304 (+0.014) | +0.069 (−0.612) | 0.0487 | 0.009 | 0.9998 | 3.48R | 0.619 | PM n=30<40 |
| C1 7sym news-only | `c1-news-6cce537-20261219-170538` | **15/21** | 15/20 | **335** (315/20) | −0.129 (−0.288) FAIL | −0.131 (−0.298) FAIL | −0.099 (−0.780) | 0.0279 | 0.054 | 0.898 FAIL | 0.56R | 0.622 | PM n=20<40 INSUFFICIENT |
| C2 PM=0.15 | `c2-pm15-6cce537-20261219-165843` | **18/21** | **19/20** | 264 (254/10) | +0.317 (**+0.033**) | +0.316 (+0.038) | +0.338 (−0.945) | 0.0440 | 0.003 | 0.9999 | 3.86R | 0.619 | PM n=10<40 INSUFFICIENT |
| C3 PM=0.12 | `c3-pm12-6cce537-20261219-165844` | 17/21 | 18/20 | 260 (254/6) | +0.339 (**+0.052**) | +0.316 (+0.038) | +1.300 (−0.626) | 0.0440 | 0.004 | 0.9999 | 4.05R | 0.619 | PM n=6<40 INSUFFICIENT |
| C4 PM=0.15,AM=0.08 | `c4-pm15am08-6cce537-20261219-165843` | 15/21 | 15/20 | 104 (94/10) | +0.079 (−0.151) FAIL | +0.052 (−0.169) FAIL | +0.338 (−0.945) | 0.0440 | 0.050 | 0.9602 | 1.62R | 0.619 | PM n=10<40 INSUFFICIENT |
| C5 pure-SB control | `c5-puresb-6cce537-20261219-165844` | 14/21 | 14/20 | 255 (240/15) | +0.009 (−0.129) FAIL | +0.043 (−0.103) FAIL | −0.530 (−0.916) | 0.0363 | 0.045 | 0.880 FAIL | 1.07R | 0.618 | PM n=15<40 INSUFFICIENT |

v2 fail sets — C2: the champion's 3 (`n_trades>=300` 264, `per_kz_expectancy.SB_PM` ci_lo −0.945,
`>=2/3` 1/2). C3 adds `coverage_per_kz.SB_PM` 0.964 > 0.95. C1 fails 6: pooled exp/ci_lo, AM, PM, `>=2/3`,
DSR 0.898<0.90 (n_trades 335 PASSES). C4 fails 6 (n=104, pooled ci_lo, AM, PM, `>=2/3`, AM coverage
0.950>0.95). C5 fails 7 (pooled exp 0.009<0.05R, pooled ci_lo, n_trades 255, AM, PM, `>=2/3`, DSR 0.880).
v4 per-arm INSUFFICIENT line (all arms): `verdict=INSUFFICIENT (n_kz=<n_PM> < MIN_N_KZ=40 …)` on
`per_kz_expectancy.SB_PM@1.0R` — reported, not gating; the `>=2/3` summary excludes it
(e.g. C2: 1 PASS / 0 FAIL / 1 INSUFFICIENT → 1/1 gating killzones pass).

## 3. Verdicts

1. **Did any arm reach n>=300 with pooled ci_lo>0 (v4 20/20)? NO.** Only C1 reached n>=300 (335 — the
   7sym expansion did add events, 2531→3107) but its pooled ci_lo is −0.288 (AM −0.298, DSR 0.898):
   15/21, rejected. SPX500USD/WTICO_USD add events but dilute expectancy at their per-symbol costs.
   No arm scored v4 20/20; best v4 = C2 at 19/20 (same as champion).
2. **Did PM leave INSUFFICIENT (n_PM>=40) or reach ci_lo>0? NO — PM moved the WRONG way.** PM n:
   C2 10, C3 6, C4 10 (champion 30). Root cause, and the key design finding: the tuner selects the
   grid max `(alpha=0.2, p_thresh=0.5)`, so with margin 0.12 the global effective alpha is 0.08; a
   per-kz override of 0.15/0.12 is BELOW the selected grid alpha → after the margin PM alpha_eff
   0.03/0.02 < 0.08 → PM sets get WIDER (coverage target 0.97/0.98) → FEWER PM singleton acts.
   (Direction pinned by test: larger alpha → smaller q_hat → narrower sets → more acts; the W42 B6
   shorthand "alpha 0.15 → wider PM sets → more PM acts" had the class-space direction backwards.)
   To actually raise PM acting, the override must exceed grid+margin (e.g. `SB_PM>=0.33` →
   alpha_eff>0.21) — NOT tested in this wave (budget), recorded as the W44 follow-up. PM ci_lo never
   cleared 0 in any arm (best −0.626 at n=6); PM stayed INSUFFICIENT (n<40) in all five arms.
3. **Best arm of the wave: C2 (`SB_PM=0.15`)** — v2 18/21, v4 19/20, pooled ci_lo **+0.033** (vs
   champion +0.012), AM ci_lo +0.038 (same as W42 A3), PBO 0.003, DSR 0.9999, breakeven 3.86R, ECE
   0.0440 — but n falls 287→264 and PM n 30→10, so the fail set is unchanged (n_trades, PM, >=2/3).
   **Not promotable** under the current gate; `evals/baseline.json` untouched; champion remains
   `pool-w37-5sym-shrink-mon-s15-375a56f-20261218-212115`.
4. **C3** has the best pooled ci_lo (+0.052) and breakeven (4.05R) but PM n=6 and a new
   coverage_per_kz.SB_PM fail (0.964) → 17/21. **C4 rejected**: AM=0.08 floors AM alpha_eff at 0.02 →
   AM sets widest → n collapses to 104, pooled ci_lo −0.151 → 15/21.
5. **C5 pure-SB falsification control behaved as a control should**: dropping the 8 volume/VWAP/flow
   columns on top of news-only degrades everything (pooled +0.009 ci_lo −0.129, AM ci_lo −0.103,
   PM −0.530, DSR 0.880, breakeven 1.07R → 14/21). The volume-confluence block carries real signal;
   ranks dropped, nothing promoted — this is a control, not a promotion candidate.
6. **Per-kz acted n at the effective alpha is now in metrics.json** (`acted_rule.per_killzone`,
   e.g. C2: AM {n_events_oos 1107, n_acted 254, alpha_eff 0.08}, PM {610, 10, 0.03}) — matches the
   gate's `--oos` recompute n per kz exactly, so the v4 INSUFFICIENT n is auditable from metrics alone.

## 4. Files cited

- Runs (sbdrl-runs volume; pulled to `runs/<id>-{metrics.json,config.json,oos.parquet}` in this
  worktree): `pool-w43-7sym-c1-news-6cce537-20261219-170538`,
  `pool-w43-5sym-{c2-pm15-6cce537-20261219-165843, c3-pm12-6cce537-20261219-165844,
  c4-pm15am08-6cce537-20261219-165843, c5-puresb-6cce537-20261219-165844}`; reference
  `pool-w37-5sym-shrink-mon-s15-375a56f-20261218-212115` (W42 table).
- Data (sbdrl-data volume, `/processed/`): 5sym pool v2 parquet + labels; NEW 7sym pool
  `features_pool_ES-NAS100USD-NQ-GC-SI-SPX500USD-WTICO_USD_w45_slsweep_tpdol_v2.parquet` +
  labels; rebuilt `features_SPX500USD.parquet`, new `features_WTICO_USD.parquet` (233 cols);
  staged `labels_{SPX500USD,WTICO_USD}_w45_slsweep_tpdol_v2.parquet`; 5sym
  `features_label_summary_POOL.json` on sbdrl-runs restored after the wave (verified).
- Code: `src/sbdrl/models/calibration.py` (`parse_alpha_kz`, `MondrianConformalAdvisor.alpha_kz`),
  `src/sbdrl/train.py` (`_norm_alpha_kz`, `tune_act_rule`/`train_advisor` `alpha_kz`, metrics
  records), `modal_app/app.py` (`--alpha-kz`), `tests/test_w43_perkz_alpha.py`,
  `docs/models.md`, `docs/research/w43-perkz-alpha-2026-12-19.md`.
- Prior: `docs/analysis/w42/w42-arms.md` (B6 diagnostic gap closed by this wave),
  `docs/analysis/w41/w41-arms.md`.
- Date: 2026-12-19 (UTC).
