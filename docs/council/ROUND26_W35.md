# Council ROUND 26 — W35 readout: val-selected shrink calibrator + Mondrian solves the ECE blocker honestly; per-killzone GBMs REJECTED; HF model.pkl now self-contained — gate ceiling stays 18/21 — 2026-12-18

Branch `fix/round26` on main @ `2424192`. Code merged this wave (all on main): PR **#75**
`feat(w35)` — `ShrinkCalibrator` (val-only 5-fold CV selecting `w in 0.6..1.0` for
`p' = w*p + (1-w)*base`, identity-leaning ties, degenerate slices keep `w=1.0`) plus
`per_kz_models` (PerKillzoneGBMs: one GBM per killzone pooled across symbols, per fold);
PR **#74** — full advisor bundle shipped in `model.pkl` (`models`, `feature_cols`,
`calibrator`, `conformal`, `p_thresh`(+per-kz), `alpha`, `flat_mass`, `cal_mondrian`,
`per_kz_models`, `run_id`, `exp`), HF `h0d4r1/sbdrl-models` re-pushed at commit `b80baff`,
verified `advise_bars` acts with 40 tier-A rows on live yfinance ES 1m **without
reconstruction**; PR **#76** — CI fixes (ruff import sort, mypy union-attr/arg-type on the
W33 per-kz threshold paths); PR **#77** — dashboard docs page. This round compiles the **W35
pooled wave (5 runs)** and its verdicts. All gate numbers below are gate v2 =
`scripts/eval_gate.py <metrics.json> --profile v2 --exclude-killzones SB_London --oos <oos.parquet>`,
**re-run in this worktree** on read-only copies of the artifacts (from the `sbdrl-runs`
volume via `/tmp/w35_wave/`) after copying `runs/pool-w35-*-metrics.json` +
`-oos.parquet` here; the re-run is byte-identical on every check value to the wave-time
gate outputs. "Net" = acted expectancy in R at the realistic per-(symbol, killzone) cost
(ADR-0014), excl-London, from the `--oos` recompute; per-kz values show `exp (ci_lo)`. The
row-based variants (no `--oos`) are in `docs/analysis/run-metrics.csv`. New this round:
**5 W35 run rows appended to `docs/analysis/run-metrics.csv` (127 → 132 data rows)** and
**5 metrics files copied verbatim into `evals/`** (`evals/*.json` **134 → 139 files**); the
matching `-oos.parquet` frames are copied into `runs/` in this worktree (gitignored) for
gate re-runs, plus v1 / v2 / row-based v2-excl-London gate outputs per run. Dashboard
`dashboard/public/data/metrics.json` extended: 5 W35 rows appended to `ledger` (59 → 64)
and a `W35` entry appended to `waves` (14 → 15), schema unchanged. Dataset for all trains:
`syncster-data/historical-market-data`, `--train-days 365 --min-train-events 30`,
`--val-folds 8 --step-days 20 --alpha-margin 0.12 --min-act-rate 0.20 --extra-drop-cols htf_`,
embargo 60 bars, 167 folds, pooled cost model `cost_model_kind = "pooled_by_symbol"`
(ADR-0014), `n_configs_effective` = 95. 3sym = ES+NAS100USD+NQ (106 feats, 2372 events),
4sym = +GC (107 feats, 2457 events).

---

## 1. W35 pooled wave — PR #75 arms (gate v2, excl-London `--oos`, re-run in this worktree, 21 checks)

Hypotheses: (a) the **ECE≤0.05 blocker** is a calibration problem, not a threshold problem —
shrink the probas toward the per-kz base rate with `w` selected by val-only CV (Mondrian =
per-killzone calibrators), expecting OOS ECE 0.0698 → ≤0.05; (b) the **PM per-kz ci>0
blocker** is a per-killzone modeling problem — PerKillzoneGBMs should fit PM better than
one pooled GBM.

| run (short) | cal | gate | net expR (CIlo) | AM expR (ci_lo) | PM expR (ci_lo) | n | PBO | DSR (N) | ECE | breakeven | remaining fails |
|---|---|---|---|---|---|---|---|---|---|---|---|
| w35 `3sym-shrink-mon` ★ | shrink + mondrian | **17/21** | +0.271 (**+0.021**) | +0.275 (**+0.034**) | +0.238 (−0.535) | 287 FAIL | **0.008** | 0.9998 (95) | 0.0513 FAIL | 5.52R | n, PM ci, ≥2/3, ECE |
| w35 `4sym-shrink-mon` | shrink + mondrian, 4sym | **17/21** | +0.233 (−0.0015) | +0.235 (−0.005) | +0.215 (−0.450) | **300 PASS** | 0.020 | 0.9989 (95) | **0.0464 PASS** | 4.89R | pooled ci, AM ci, PM ci, ≥2/3 |
| w35 `4sym-shrink` (global) | shrink, no mondrian | 17/21 | +0.227 (−0.0011) | +0.241 (+0.0004) | +0.128 (−0.444) | 302 PASS | 0.019 | 0.9988 (95) | 0.0501 FAIL | 4.66R | pooled ci, PM ci, ≥2/3, ECE |
| w35 `4sym-monauto-pkz` | auto + mondrian + **per-kz GBMs** | **10/21** | +0.182 (−0.061) | +0.231 (−0.021) | **−0.205** (−0.661) | 329 | **0.105 FAIL** | **0.8839 FAIL** (95) | 0.0839 FAIL | 4.21R | kz ci≥2/2, pooled ci, AM ci, PM ci, ≥2/3, PBO, DSR, ECE, coverage×3 |
| w35 `4sym-shrink-mon-pkz` | shrink + mondrian + **per-kz GBMs** | 12/21 | +0.215 (−0.066) | +0.257 (−0.037) | **−0.113** (−0.682) | 266 FAIL | **0.106 FAIL** | **0.8823 FAIL** (95) | 0.0560 FAIL | 4.93R | pooled ci, n, AM ci, PM ci, ≥2/3, PBO, DSR, ECE, cov London, pyf |

Full run ids: `runs/pool-w35-{3sym-shrink-mon-39ffcc4-20261218-194016,
4sym-shrink-mon-39ffcc4-20261218-194547, 4sym-shrink-39ffcc4-20261218-195138,
4sym-monauto-pkz-39ffcc4-20261218-200201, 4sym-shrink-mon-pkz-39ffcc4-20261218-202036}-*`
(each `-metrics.json` + `-oos.parquet`). Shrink weights actually selected (read back from
the shipped `model.pkl` bundles): `4sym-shrink-mon` per-kz **AM w=0.90, PM w=0.85,
London w=1.0**, pooled `__default__` **w=1.0**; `3sym-shrink-mon` AM 0.90 / PM 0.80 /
London 1.0, pooled w=1.0; the global `4sym-shrink` bundle is a single calibrator with
**w=1.0 — a no-op** (the pooled val CV never beats identity, so global shrink changes
nothing, ECE 0.0501 ≈ the 0.0476–0.0513 band of its neighbors).

## 2. Verdicts

1. **The ECE blocker is SOLVED — honestly, val-only.** Shrink+Mondrian (`4sym-shrink-mon`)
   takes OOS ECE **0.0698 → 0.0464 PASS** with n=300 PASS, PBO 0.020, DSR 0.9989 — the
   first run ever to pass `ece<=0.05` without platt and without collapsing n. The mechanism
   is exactly the diagnosed one: raw GBM probas are overconfident at the extremes and the
   per-kz base rates (AM 0.56 / London 0.51 / PM 0.245) make one global curve
   miscalibrated at both ends; per-kz shrink toward each killzone's own base rate fixes it.
   `w` is chosen by 5-fold CV **within the held-out val slice only** (never OOS), and
   `w=1.0` in the grid means a well-calibrated slice keeps the raw proba — no leak, no
   offline-tuned constant. Mondrian (per-kz) is required: the global shrink arm picks
   w=1.0 (no-op) because the pooled base rate sits between the per-kz base rates.
2. **The two remaining blockers now split across runs.** `3sym-shrink-mon` keeps the
   pooled CI>0 (**+0.021**) and AM ci>0 (**+0.034**) but misses n (287<300) and ECE
   (0.0513 vs 0.05, a hair); `4sym-shrink-mon` passes ECE and n but the **pooled CI flips
   negative (−0.0015)** and AM ci_lo −0.005. Shrink flattens the probas toward the base
   rate, which shaves the top-bin edge that carried the pooled CI — the **same failure
   mode as global Platt** (w34 `4sym-platt-ma10-mp`: ECE 0.0476 PASS, pooled CIlo +0.006,
   n=162). Calibration that passes ECE costs the pooled/AM CI in every family tried.
3. **PM per-kz ci>0 remains unsolved in every run ever** — including both pkz runs
   (PM −0.205 / −0.113). Documented hard blocker: ~150 PM trades at base rate 0.245 cannot
   clear a day-block CI; per-kz GBMs made PM **worse**, not better — **per-kz models are
   REJECTED** (10/21 and 12/21, with PBO 0.105/0.106 and DSR 0.88 FAILs on top; the pkz
   arms also break conformal coverage and positive-year fraction). Drop `per_kz_models`;
   the pooled GBM + per-kz calibrator/threshold is the right factoring.
4. **Gate ceiling stays 18/21.** Best W35 = 17/21; the promoted working baseline remains
   `pool-w30-3sym-m12-vf8-s20-mon-auto-ma20-9bf6dd1-20261218-062000` (18/21, pooled CIlo
   +0.045R, n=318, PBO 0.011, DSR 0.9996). No W35 run beats it; the wave maps the
   ECE↔CI tradeoff precisely instead of crossing it.
5. **HF `model.pkl` is now self-contained** (PR #74): calibrator + conformal + p_thresh(+per-kz)
   + flat_mass + run_id ship inside the bundle, re-pushed at `b80baff`, and `advise_bars`
   was verified acting on 40 tier-A rows of live yfinance ES 1m with no reconstruction —
   the live endpoint no longer depends on out-of-band state.

## 3. W36 plan (in flight)

Combine **ECE pass + n≥300 + CI>0 in one run** by crossing the two 17/21 arms with the
knobs that moved n and the pooled CI before: `3sym`/`4sym` × `shrink-mon` ×
`ma15`/`ma20` × `s15`/`s20` (8 runs) — ma15/s15 raise the act rate (n up, PM trades up),
shrink-mon supplies the ECE pass, and the 3sym pool supplies the pooled CI>0; watch whether
shrink's flattening still flips the pooled CI in the 3sym arm (3sym-shrink-mon kept
+0.021 at ma20/s20 — the 3sym base rate 0.466 is closer to the pooled shrink target, so
less flattening damage). If the 8-run grid still splits ECE vs CI, next lever is per-kz
**temperature** scaling instead of linear shrink (preserves ranking within bins, may keep
the top-bin edge that the CI rides on), still val-only CV.

## 4. Files cited

`runs/pool-w35-{3sym-shrink-mon-39ffcc4-20261218-194016,
4sym-shrink-mon-39ffcc4-20261218-194547, 4sym-shrink-39ffcc4-20261218-195138,
4sym-monauto-pkz-39ffcc4-20261218-200201, 4sym-shrink-mon-pkz-39ffcc4-20261218-202036}-*`
(each `-metrics.json` + `-oos.parquet`, copied read-only from the `sbdrl-runs` volume via
`/tmp/w35_wave/` into this worktree's `runs/`; gate outputs re-run here: `*-gate.txt`
(v2 excl-London `--oos`) plus `-gate-v1.txt` / `-gate-v2.txt` / `-gate-v2-excl-rowbased.txt`
for the CSV), `evals/pool-w35-*-metrics.json` (5 new verbatim copies, 139 total),
`docs/analysis/run-metrics.csv` (132 data rows), `dashboard/public/data/metrics.json`
(ledger 64 rows, waves 15 incl. W35), `src/sbdrl/models/calibration.py` (`ShrinkCalibrator`,
PR #75), `src/sbdrl/train.py` (`per_kz_models`, PR #75), `modal_app/live.py` + HF
`h0d4r1/sbdrl-models` `model.pkl` @ `b80baff` (PR #74), `docs/council/ROUND25_W33-W34_FINAL.md`,
PRs #74, #75, #76, #77. Date: 2026-12-18.
