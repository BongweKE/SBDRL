# Council ROUND 15 — W15a wave results (16 runs @ `c9d4803`) vs W14 best; W15c isolation launched (2026-12-17)

branch `fix/round15` on main @ `c9d4803` (W15a code PR #24: `dol_r` cap label, 12-cell TP:SL matrix,
eval-side sizing, 5 causal micro features). W15a runs `es-w15-*` @ `c9d4803` — 16 trains (12 sweep
cells `tp_r{1.0,1.5,2.0} × w{45,60} × {slsweep, slsweep_tpdolr}` + 2 W11 reruns `w*_slsweep_tpdol` +
2 per-killzone diagnostics `sb_am`/`sb_pm`), metrics `runs/es-w15-*-metrics.json` +
`runs/es-w15-*-oos.parquet` (volume `sbdrl-runs /<run_id>/`, pulled with `modal volume get … --force`),
copied into `evals/es-w15-*.json` per the `evals/README.md` convention (file = verbatim copy of the
run's metrics.json). All trains: `--train-days 730 --min-act-rate 0.30 --alpha-margin 0.08
--min-train-events 15` (10 for per-kz), 99 folds, 108 selected features (raw `features_ES.parquet`
now 141 feature cols + index; 95→108 selected after `DROP_COLS`), dataset pinned
`syncster-data/historical-market-data@eff0dac5…` (`runs/<run_id>/config.json` on the volume).
Gate v2 re-run read-only for all 16 + 4 reference runs:
`scripts/eval_gate.py runs/<id>-metrics.json --profile v2 --exclude-killzones SB_London --oos runs/<id>-oos.parquet`
→ `/tmp/gate3-*.txt`; **best 8/21**. Two abstained cells (`w45_tp15_slsweep`, `w60_tp15_slsweep`) never
got the derived keys written (eval job skips them at 1–2 trades); their pooled PR-AUC below is
recomputed from the oos parquet with `sbdrl.eval.metrics.classification_metrics_with_ci`, and their
gate rows show `missing key` FAILs for PBO/DSR/pooled-CI.

## 1. W15a — 16-run table (ES, excl-London gate; "net" = acted expectancy at the realistic per-kz cost, gate cost_sweep row `cost_R==1.0` = multiplier 1.0 on `ES_COST_MODEL_R` AM 0.112R / PM 0.125R / London 1.2R, `src/sbdrl/eval/costs.py:335`; breakeven λ* is the multiplier where net=0, `costs.py:182-191` — realistic = λ 1.0)

| run (cell) | PR-AUC (base) CI-lo | MCC | gross: n, cum_R, expR (hit, payoff) | net @realistic (AM/PM), n, BE λ* | PBO | DSR corr (N=16) | gate v2 |
|---|---|---|---|---|---|---|---|
| **w45_tp10_slsweep_tpdolr** | **0.664 (0.584) 0.614** | 0.131 | **267, +22.2, +0.083** (0.67, 0.65) | **−0.041** (−0.050/−0.026), 174, +0.65 | 0.192 | 0.283 | **8/21** |
| w60_tp10_slsweep_tpdolr | 0.647 (0.574) 0.598 | 0.100 | 275, +13.7, +0.050 (0.66, 0.61) | −0.049 (−0.053/−0.041), 185, +0.58 | 0.298 | 0.111 | 6/21 |
| w60_tp15_slsweep_tpdolr | 0.635 (0.530) 0.581 | 0.161 | 211, +14.5, +0.069 (0.64, 0.68) | **−0.040** (−0.009/−0.093), 134, +0.66 | 0.285 | 0.124 | 7/21 |
| w60_slsweep_tpdolr | 0.622 (0.520) 0.568 | 0.177 | 221, +7.1, +0.032 (0.63, 0.64) | −0.052 (−0.039/−0.079), 139, +0.55 | 0.413 | 0.035 | **8/21** |
| w45_tp15_slsweep_tpdolr | 0.620 (0.537) 0.566 | 0.156 | 223, +5.8, +0.026 (0.63, 0.64) | −0.083 (−0.110/−0.022), 146, +0.29 | 0.428 | 0.030 | 6/21 |
| w45_slsweep_tpdolr | 0.612 (0.525) 0.555 | 0.148 | 219, +18.7, +0.085 (0.62, 0.78) | −0.035 (−0.031/−0.043), 138, +0.70 | 0.209 | 0.190 | 6/21 |
| w45_slsweep_tpdol (W11 rerun) | 0.595 (0.477) 0.536 | 0.254 | 170, −7.4, −0.044 (0.61, 0.55) | **−0.159** (−0.082/−0.351), 109, −0.37 | **0.643** | 0.001 | 5/21 |
| w60_slsweep_tpdol (W11 rerun) | 0.587 (0.468) 0.532 | 0.264 | 213, −8.1, −0.038 (0.58, 0.65) | −0.141 (−0.134/−0.154), 138, −0.20 | 0.643 | 0.002 | 5/21 |
| w45_tp10_slsweep | 0.417 (0.362) 0.367 | 0.014 | 13, −1.0, −0.077 (0.38, 1.33) | −0.117 (−0.362/+0.375), 12, 0.00 | 0.429 | 0.018 | 7/21 |
| w60_tp10_slsweep | 0.371 (0.345) 0.326 | 0.010 | 11, −5.0, −0.455 (0.18, 1.29) | −0.616 (−0.684/−0.459), 10, **−4.30** | 0.639 | 0.001 | 6/21 |
| w45_tp15_slsweep | 0.284 (0.234) — | 0.081 | 2, +1.5, +0.750 | +0.500 (AM, n=1), 1, +1.50 | — | — | 7/21 |
| w60_tp15_slsweep | 0.287 (0.227) — | 0.063 | 1, −1.0, −1.000 | −2.000 (PM, n=1), 1, −1.00 | — | — | 7/21 |
| w45_slsweep | 0.221 (0.168) 0.171 | 0.052 | **0** (abstain) | — | — | — | 5/19 |
| w60_slsweep | 0.223 (0.166) 0.179 | 0.000 | **0** (abstain) | — | — | — | 4/19 |
| sb_am (per-kz AM only) | 0.413 (0.409) 0.348 | −0.038 | 16, −1.0, −0.063 (0.31, 2.00) | −0.175 (AM), 16, −0.56 | 0.392 | 0.024 | 2/18 |
| sb_pm (per-kz PM only) | 0.378 (0.374) 0.291 | 0.055 | 8, +4.0, +0.500 (0.50, 2.00) | +0.375 (PM), 8, +3.99 | 0.143 | 0.179 | 6/18 |

Sources: `runs/es-w15-*-metrics.json` + `-oos.parquet` (main worktree; volume `sbdrl-runs`),
`evals/es-w15-*.json` (this branch), `/tmp/gate3-es-w15-*.txt` (gate v2 excl-SB_London `--oos`
recompute: 487/726 events kept on w45 cells, 549/820 on w60, 308/308 AM-only, 179/179 PM-only).
Per-killzone PR-AUC of the best cell (all-kz): AM 0.687 (CI-lo 0.613 vs base 0.624 — miss by 0.011),
PM 0.634 (CI-lo 0.526 vs 0.497 — clear), London 0.669 (CI-lo 0.586 vs 0.598).

### Headlines

- **Capped-DoL (`tpdolr`) cells have the highest PR-AUC**: w45_tp10_slsweep_tpdolr **0.664** (base 0.584,
  CI-lo 0.614), 267 trades, cum_R **+22.2**, hit **0.67**, payoff **0.65**; w60_tp10…tpdolr 0.647 / 275
  trades / n=185 filtered; then w60_tp15 (0.635), w60_slsweep_tpdolr (0.622), w45_tp15 (0.620),
  w45_slsweep_tpdolr (0.612) — all CI-lo 0.55–0.61 > base. **But NET of the realistic per-kz cost the
  expectancy is still negative everywhere**: best w60_tp15_slsweep_tpdolr **−0.040R**, w45_tp10_slsweep_tpdolr
  **−0.041R**, w60_slsweep_tpdolr **−0.052R** (AM −0.039…−0.050, PM −0.026…−0.093); breakeven λ*
  **0.55–0.70 < 1.0** (i.e. flat breakeven ≈ 0.06–0.09R on AM/PM vs realistic 0.112/0.125R —
  `costs.py:182-191,256-266`).
- **Pure fixed-2R (`slsweep`) cells collapsed**: PR-AUC 0.221/0.223 vs base 0.167/0.166, **0 trades**
  (conformal abstain); tp15_slsweep 2/1 trades; tp10_slsweep 13/11 trades with **breakeven ≤ 0**
  (0.00 / −4.30).
- **Uncapped-DoL W11 cells rerun on the new matrix regressed hard**: w45_slsweep_tpdol net **−0.159R**
  (AM −0.082 / PM −0.351), PBO 0.643 vs **+0.169R / PBO 0.059 for es-v4-w45sltpdol** at the same label —
  the regression comes from the new features and/or train-days 365→730, **not the label** (§3.2).
- **Per-killzone isolated models fail again**: sb_am 16 trades net −0.175R (CI-lo −0.737); sb_pm 8
  trades net +0.375R but **n=8** — variance-dominated, not shippable (same as es-v5-am/pm,
  `docs/analysis/factor-attribution.md` §2.5).

## 2. W14 reference, re-gated (same gate3 command, read-only)

| run | PR-AUC (base) CI-lo | MCC | gross: n, cum_R, expR (hit, payoff) | net @realistic (AM/PM), n, BE λ* | PBO | DSR corr | gate v2 |
|---|---|---|---|---|---|---|---|
| **es-v4-w45sltpdol** | 0.589 (0.483) **0.529** | 0.177 | 275, +62.2, +0.226 (0.63, 1.01) | **+0.169 (+0.203/+0.080), n=168, BE +2.45** | **0.059** | 0.795 (N=14) | **8/21** |
| es-v5-w60sltpdol | 0.602 (0.474) 0.545 | 0.211 | 244, +47.6, +0.195 (0.65, 0.88) | +0.012 (+0.049/−0.066), n=147, BE +1.10 | 0.128 | 0.705 (N=18) | 6/21 |
| es-v4-w60sltpdol | 0.602 (0.474) 0.545 | 0.211 | 254, +47.3, +0.186 (0.65, 0.86) | +0.002 (+0.031/−0.066), n=157, BE +1.02 | 0.106 | 0.682 | 5/21 |

→ **`es-v4-w45sltpdol` is STILL the best net-of-cost run** (expR +0.169 pooled, AM +0.203, PM +0.080,
PBO 0.059, aucCI-lo 0.529 > base 0.483, n=168, gate 8/21); es-v5-w60sltpdol +0.012 (AM +0.049, PM −0.066,
PBO 0.128, n=147, 6/21). No W15a cell beats it net of cost. Sources: `/tmp/gate3-es-v4-*.txt`,
`/tmp/gate3-es-v5-*.txt`, `runs/es-v4-*-metrics.json`, `runs/es-v5-w60sltpdol-…-metrics.json`.

## 3. Analysis

### 3.1 TP/SL theory vs observation

- **Theory** (`docs/plans/W15.md:78-93`, `docs/research/lit-synthesis-2026-12-17.md:22-31`):
  `E[tp_r] = p·tp_r − (1−p) − c`, breakeven `p*(tp_r) = (1+c)/(1+tp_r)` → at c≈0.12R, p*(2.0)=0.37,
  and the plan predicted **tp_r = 2.0 wins** with p≈0.43 (inferred from es-v5-w60sltpdol's hit 0.652 at
  *variable* DoL payoff 0.883, `W15.md:83-84`).
- **Observed label base rates** (metrics `oos_classification.base_rate`): fixed-2R `slsweep` cells
  **0.167/0.166**, tp15 0.23, tp10 0.35–0.36, capped-DoL `tpdolr` 0.52–0.58. The plan's p≈0.43 at a
  fixed 2R barrier does not hold — the realized fixed-2R base is 0.17 → `E(2R) = 0.17·2 − 0.83 − 0.12 < 0`
  → conformal abstains entirely (0 trades).
- **Capped cells**: acted hit rate **0.62–0.67** with realized payoff **0.61–0.78** — payoff << tp_r
  because the DoL cap truncates winners (ret_R ≤ tp_r·R; for tp10 cells the cap is 1R) while losers pay
  the full sweep-extreme SL. Gross expectancy +0.03…+0.08R < cost 0.11–0.13R → net −0.04…−0.08R.
  **Net: the label-side edge exists in RANKING (PR-AUC 0.61–0.66, CI-lo > base) but the payoff structure
  eats it after the 0.11–0.13R cost.**
- **Monotonicity refuted**: within `tpdolr` cells, tp10 ≥ tp15 ≈ tp20 on PR-AUC at both windows
  (w45: 0.664 / 0.620 / 0.612; w60: 0.647 / 0.635 / 0.622) — p decays faster than `1/(1+tp_r)` on this
  data, exactly the alternative `W15.md:92-93` pre-registered ("if p collapses faster than 1/(1+tp_r),
  1.5 wins" — here even 1.0 wins). The sweep was the point; the prediction was wrong on the winner but
  the mechanism (payoff truncation at the cap) is now identified.

### 3.2 Confound identified: features 95→141(raw)/108(selected) + train-days 365→730 changed simultaneously

W15a changed the feature matrix (PR #24 §f: session VWAP-dev, POC/vol-percentile, overnight range/gap,
Parkinson/GK vol, OFI slope/signed-vol/skew/kurt — `src/sbdrl/features/microstructure.py:68-162`,
`temporal.py:64`), the initial train window (365→730 d) and the flags (`min-act-rate 0.30`,
`alpha-margin 0.08`) **at once**. The W11 cell rerun isolates it: `w45_slsweep_tpdol` (same label as
es-v4-w45sltpdol) on the new matrix gave net **−0.159R vs +0.169R** (−0.33R swing), PR-AUC 0.595 ≈ 0.589
(ranking intact), but payoff 0.55 vs 1.01 and PBO 0.643 vs 0.059 → **the regression is from the new
features and/or train-days, NOT the label**.
**W15c isolation runs launched** (6 trains, exp `es-w15c-*`): 3 already on the volume (train-side
metrics only; eval job / gate pending, so no cost_model/PBO yet):
`es-w15c-w45tpdol-f365` (v4 flags + new features, 365 d): PR-AUC 0.591, 163 trades, gross +0.317R,
cum_R +51.7 — **looks v4-level recovered**; `es-w15c-w45tpdol-d730` (same + 730 d): gross −0.044R,
cum_R −7.4, 170 trades; `es-w15c-w60tp15tpdolr-v5flags`: PR-AUC 0.611, **310 acted trades** (the only
run at n≥300), gross +0.056R. Preliminary read: **train-days 365→730 is the likely driver**, the new
features at 365 d look neutral-to-positive — to be confirmed by the W15c eval + gate.

### 3.3 n ≥ 300 gate still unmet everywhere

Max acted = **267 gross** (w45_tp10_slsweep_tpdolr) / **185 at the realistic-cost excl-London row**
(w60_tp10_slsweep_tpdolr); W14 best 168. Gate #4 fails on all 20 gated runs. Options on the table:
**MarketParquet continuous ES 1-min 2008–2016 ($79 one-time, training-only license**,
`docs/research/inbox/data-options-es.md:53`, ROUND13 item-1 `docs/council/ROUND13_W13.md:29-30`) ≈ 2.5×
events → n_acted ~400–500 — **owner decision still pending**; lower `min-act-rate` and denser w60
cells (the w15c v5-flags cell already reached 310 acted); denser windows generally.

### 3.4 Gate v2 status

Nobody passes fully; **best 8/21** (w45_tp10_slsweep_tpdolr, w60_slsweep_tpdolr, and W14's
es-v4-w45sltpdol). W15a cells pass #1 (pooled CI-lo > base), #7 (MCC), #11 (pos-years), #12 (breakeven),
#13 (constant folds 11%), cost-model coverage; they fail #3/#4/#14/#15 (net expectancy < 0.05R, CI-lo < 0,
n < 300), #2 (per-kz CI-lo: best cell AM 0.613 vs >0.624 miss, PM 0.526 vs >0.497 clear → 1/2),
#5 PBO (0.19–0.64 on new-matrix cells vs 0.059 on v4), #6 DSR (0.00–0.28 with N=16 logged — selection over
the 16-cell matrix is real), #8 ECE / #9 Brier / #10 coverage (PM 0.80). The `--matrix` Holm pass
(N = M = 16) has not been run yet (needs the eval-job matrix file).

## 4. Verdict + next steps (2026-12-17)

1. **W15a verdict:** the ranking edge is real and strongest on capped-DoL cells (PR-AUC up to 0.664,
   CI-lo 0.614 > base), but **net-of-realistic-cost expectancy is negative in all 16 cells** (best
   −0.040R) — at current n the payoff structure (DoL-cap truncation, full-SL losers) plus the
   0.11–0.13R cost eat the label edge. **W14's es-v4-w45sltpdol (+0.169R net, 8/21) remains the
   reference**; the W15a feature+train-days change regressed its own W11 cell to −0.159R.
2. **Await W15c** (6 `es-w15c-*` isolation trains launched; 3 on the volume): if v4-flags-on-new-features
   at 365 d recovers ≈ +0.17R net, keep the 95-feature matrix or ablate the new features (SHAP) and
   revert `--train-days` to 365; if 730 d is confirmed as the driver, that alone explains W15a.
3. **Prioritize n ≥ 300**: the MarketParquet ES 2008–2016 extension ($79, owner decision pending) is the
   only lever that plausibly reaches n≥300 acted with CI-lo > 0; fallback = lower min-act-rate + denser
   w60 cells (w15c v5-flags cell hit 310 acted).
4. **Keep London excluded** (no-trade at 1.2R; `--exclude-killzones SB_London --oos …` unchanged).
5. **Do not promote any W15a run to `evals/baseline.json`** — the pre-registered W15 decision point
   (`docs/plans/W15.md:449`: ≥1 full gate-v2 pass + matrix Holm reject) is not met; record "edge positive
   in ranking, not significant net of cost at available n".
6. **Complete the accounting**: run the eval job with `--matrix-size 16` + `--matrix --profile v2` (Holm,
   N=M=16) over the 16 w15 runs so DSR/PBO get the honest trial ledger.
7. **W15b** (TS filters at confluence, RL meta-labeler on frozen GBM) stays gated on the W15a+W15c readout.
8. **Open owner decisions unchanged**: HF write token for `h0d4r1/sbdrl-models` (HIGH-5,
   `docs/council/REVIEW_2026-03-30_infra-ci.md`); MarketParquet $79; `evals/baseline.json` promotion
   pending a gate-passing run.

**Files cited:** `runs/es-w15-*-metrics.json` + `-oos.parquet` (16, main worktree; volume
`sbdrl-runs /<run_id>/` — re-pulled with `--force` where the loose files predated the derived keys),
`evals/es-w15-*.json` (16 copies, this branch, `evals/README.md` convention), `/tmp/gate3-es-w15-*.txt`
+ `/tmp/gate3-es-v4-*.txt` + `/tmp/gate3-es-v5-*.txt` (gate v2 `--profile v2 --exclude-killzones
SB_London --oos …`), `runs/es-v4-w45sltpdol-3d8bee8-20261217-005411-metrics.json`,
`runs/es-v5-w60sltpdol-191a57c-20261217-013851-metrics.json`, `runs/es-w15c-*-metrics.json` + `config.json`
(volume), `processed/features_ES.parquet` on `sbdrl-data` (141 feature cols + index),
`docs/plans/W15.md:78-93,426-452`, `docs/research/lit-synthesis-2026-12-17.md:22-31`,
`docs/analysis/factor-attribution.md:157-165` (§2.7), `docs/council/ROUND13_W13.md:29-30`,
`docs/council/ROUND14_W14_RESEARCH.md`, `docs/research/inbox/data-options-es.md:53`,
`scripts/eval_gate.py:557` (`_recompute_from_oos`), `:868` (`_evaluate_v2`), `src/sbdrl/eval/costs.py:182-191,239-266,335`,
`src/sbdrl/features/microstructure.py:68-162`, `src/sbdrl/features/temporal.py:64`, `src/sbdrl/train.py:173-230`
(`DROP_COLS`/`select_feature_cols`), `git c9d4803` (PR #24).
