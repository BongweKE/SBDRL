# Changelog

Newest first. Code releases = SemVer tags; model versions tracked in `docs/models.md`.

## ROUND37 council readout — W46: alpha-kz ABOVE the floor (P1–P6, PR #113) + news2_ FF-calendar features (N1–N3, PR #112, ADR-0018) + hmm_ regime + seed-bag (H1–H4, PR #111) — n≥300 is an act-QUALITY bound, not quantity: P1–P5 add acts (n 520–602, PM 33→57–88) but pooled ci_lo flips negative (−0.105…−0.121) and coverage undercovers (0.60–0.78), v2 13–14/21; PM expectancy NEGATIVE at n≥40 (−0.09…−0.21) → PM edge is top-confidence-slice only; P5==P3 (min-act non-binding); P6 control reproduces the champion cell (18/21, n=287); news2_ REJECTED on pool (N1 16/21, ci_lo +0.004→−0.095; N2 170-feat 16/21 n=297 closest to 300; N3 control 18/21; FOMC-day PM diagnostic +0.052 n=8 vs non-FOMC +0.193); hmm_/bag NOT promoted (H1 15/21 ECE 0.0553 FAIL, H2/H3 16/21 n=294; PR-AUC ci_lo improves every arm 0.6195→0.6359 but pooled ci_lo all negative; control 18/21); nothing promoted, `evals/baseline.json` untouched; OOS already spans 2017-06→2026-10 (2,336 events, 277 acted excl-London; syncster data to 2026-10 — no more data to add; the "2010–2023" note was the old h0d4r1/SPX dataset); ceiling 18/21 v2 / 19/20 v4 / 23/24 v5-unit confirmed over W21–W46 (123 pool runs), ONLY gating fail n_trades 277<300 — 2026-12-21 — branch `docs/round37-w46`
Docs-only round: `docs/council/ROUND37-w46.md` (W46 three-part wave, 13 pool runs on the champion base cell — 5sym pool v2, news-only 127-feat cell, vf8 s15 ma0.12 shrink-mon, 223 WFO folds, matrix 95, dataset @eff0dac, L40S). Part A (PR #113 `a3a8b2a`, docs-only on `feat/w46-alpha` @ `a5ab2e3`, `docs/analysis/w46/w46-arms.{md,json}`): 6 alpha arms P1–P6; gates v2/v4 excl-London `--oos` as run by the wave agent (`/tmp/w46-gates/pool-w46-p*-{v2,v4}.txt`; P4–P6 evals local via `docs/analysis/w46/scripts/eval_local.py` after the Modal spend limit). Arms (row-based v1/v2/v2excl in parens): P1 AM=0.30 **13/21** n=520 (435/85), pooled +0.063 ci −0.121, cov 0.780 (11/14, 12/22, 12/20); P2 PM=0.40 **13/21** n=602 (514/88), pooled +0.051 ci −0.105, cov 0.719 (9/14, 11/22, 11/20); P3 AM=0.30+PM=0.40 **14/21** n=523, pooled +0.081 ci −0.106, cov 0.778 (11/14, 13/22, 12/20); P4 AM=0.35+PM=0.45 **14/21** n=571 (514/57), pooled +0.052 ci −0.106, cov 0.737 (10/14, 12/22, 11/20); P5=P3+min-act 0.10 **14/21** bit-for-bit == P3 (11/14, 13/22, 12/20); P6 control **18/21** v2 / 19/20 v4 + PM INS, n=287 (254/33), pooled +0.275 ci +0.004, AM +0.316/+0.038, PM −0.047/−0.674, PBO 0.008, DSR 0.9997, breakeven 3.50R, cov 0.882 (13/14, 16/22, 14/20) = W45 X2 cell reproduced. Part B (PR #112 `625a1d1` @ `83f332d`, ADR-0018, `docs/analysis/w46-news/`): `news2_events.parquet` 13,003 USD high/med events 2007-01-03→2028-02-16 (FF `Ehsanrs2/Forex_Factory_Calendar@5cf3d34` MIT 2007→2025-04 intraday tz-aware + XOOMAR `7e4ae20` tail to 2028; 9,213 with surprise, 385 FOMC-stmt 14:00-NY) + 22 causal `news2_` features joined (`..._v2_news2.parquet` 8.58M×260, zero-NaN); N1 news-only+news2_ 149 feats **16/21** n=265 pooled +0.057 ci −0.095, PM n 19 INSUFF (12/14, 16/22, 14/20); N2 170 feats **16/21** n=297 pooled +0.207 ci −0.034 (13/14, 16/22, 14/20); N3 control **18/21** / 19/20 n=287 pooled +0.275 ci +0.004 (13/14, 16/22, 14/20); diagnostic on champion frozen OOS: FOMC-day PM +0.052 (n=8) vs non-FOMC +0.193 (n=26). Part C (PR #111 `08a465a` @ code `dfe5c8a`, `docs/analysis/w46-hmm/`): HMM 3-state Gaussian on 1h returns (causal rolling refit) + seed-bag B=5; H1 `--hmm-regimes 3` **15/21** n=284 pooled ci −0.1095, ECE 0.0553 FAIL, PR-AUC ci_lo 0.6240 (12/14, 15/22, 13/20); H2 `--seed-bag 5` **16/21** n=294 ci −0.0620, PR-AUC ci_lo 0.6299 (13/14, 16/22, 14/20); H3 both **16/21** n=294 ci −0.0718, PR-AUC ci_lo **0.6359** (13/14, 16/22, 14/20); H4 control **18/21** / 19/20 n=287 ci +0.0039 (13/14, 16/22, 14/20); raw gates `docs/analysis/w46-hmm/pool-w46-*/gate-v{2,4}.txt`. Gates v2/v4 excl-London `--oos` re-run for N/H arms in the round worktree (`/tmp/w46-gates/pool-w46-{n,h}*`); row-based v1/v2/v2excl re-run for all 13 (`/tmp/gate-w46/<run>-{v1,v2,v2excl}.txt`, runs staged read-only into `runs/`: P arms from `/home/pro-g/w46-alpha-wt/runs/`, N/H from volume `sbdrl-runs` via `/tmp/w46-vol/<run>/`). Verdicts: (1) n≥300 is an act-QUALITY bound — 18/21 v2 / 19/20 v4 is the quality ceiling; (2) news2_ REJECTED on the pool (data kept on volume for future frozen-OOS filters); (3) hmm_/bag ranking-skill-up but traded-expectancy-not — code stays, ablatable; (4) nothing promoted, `evals/baseline.json` NOT touched (promoted pair unchanged); (5) ceiling 18/21 v2 / 19/20 v4 / 23/24 v5-unit W21–W46 (123 pool runs), only gating fail n_trades 277<300; OOS span maximal 2017-06→2026-10. W47 hooks: pool-OOS $10k sim for the dashboard, APS/RAPS conformal, free frozen-OOS diagnostics (p_cal buckets, dow/month, MFE/MAE optimal exit, symbol-level, cost sensitivity). 13 W46 run rows appended to `docs/analysis/run-metrics.csv` (182 → 195 data rows, CRLF preserved, generator `/tmp/gen_w46_rows.py` validated byte-for-byte against the W45 X2 row first — FIELD DIFFS NONE, RAW BYTE MATCH True, 0 bare LF; W46 extensions = `news2_pool=True` + `hmm_regimes=`/`seed_bag=` tokens), 13 metrics files copied to `evals/` (189 → 202). Dashboard `metrics.json` ledger intentionally not updated on this docs-only branch (would be ledger 114 → 127, waves 25 → 26).

## ROUND36 council readout — W45: clean TP:SL label sweep × act-rule (PR #108, arms L1–L6, de-confounds W44 D4) + SSL `dl_` embeddings into the GBM (PR #109, arms X1–X3) — 3:1 R:R is an EV-rule × label interaction, NOT robust (threshold rule: tp30 acts on 4 trades L1, tp30_slsweep 0 trades L3); best pooled ci_lo L5 (tp30 + ev mult 1.2) −0.030, PBO 0.073, but 9/21; no cell keeps v2 ≥18/21 (max 11/21 L6 tp1.5); L4 bit-identical to W44 D4; `dl_` REJECTED (X1 worse than X2 control 18/21 on every axis: pooled ci_lo −0.083 vs +0.004, PR-AUC ci_lo 0.587 vs 0.619; redundant/harmful with engineered features at n=2531, matches lit §1.0 GBM≥DL at this scale); user's 1:1.5 question: L6 positive point but n=149, ci<0; tp_r=4/sl=atr1.5 not emittable (tp_rs max 3.0) → one-line `extra_combos` code change in W46+; nothing promoted, `evals/baseline.json` untouched; ceiling 18/21 v2 / 19/20 v4 / 23/24 v5-unit spans W21–W45 (110 pool runs) — 2026-12-21 — branch `docs/round36-w45` (#110)
Docs-only round: `docs/council/ROUND36-w45.md` (W45 two-part wave: 6 L-arm runs PR #108 `476c346` on `feat/w45-labelsweep` @ code `f96ed68` — ALL at fixed window 30 (D4 window confound removed), news-only cell (127 feats) on the 5sym pool, label tokens `""`/`tp15`/`tp30`/`tp30_slsweep` (new pools via 3 `--job features-pool` runs; `tp30` 1908 events from W44), vf8 s15 shrink-mon ma0.12 matrix 95 dataset @eff0dac, 223 WFO folds/arm, L40S; L4 == W44 D4 bit-identical on every act-dependent gate row; L1 eval crashed in CPCV (n=4 acted, train-written metrics, gate with `--costs`); L3 n=0 (`--oos` recompute raises on empty acted set, gate no-`--oos` 2/15). Gate v2/v4 excl-London `--oos` as run by the wave agent (`/tmp/w45-gates/<run>-{v2,v4}.txt`; `docs/analysis/w45/w45-arms.json`); v1/v2/v2excl row-based re-run in this worktree on read-only copies staged from `/home/pro-g/w45-wt/runs` (`/tmp/gate-w45/<run>-{v1,v2,v2excl}.txt`) for the CSV. Arms (row-based v1/v2/v2excl in parens): L1 tp30+thr **7/22\\|6/20\\|** n=4 (2/2), pooled −0.119 ci −1.112 (2/12, 6/20, 5/18); L2 default+thr **10/21** n=54, pooled +0.328 ci −0.112, breakeven 6.43R, val +130.0 (6/14, 10/22, 9/20); L3 tp30slsw+thr **2/15†** n=0 (1/12, 2/16, 2/15); L4 tp30+ev1.0 **8/21** n=600 (307/293), pooled +0.104 ci −0.060, AM PASS +0.235/+0.005, breakeven 2.72R, val +514.9 — bit-identical to D4 (3/14, 6/22, 6/20); **L5 tp30+ev1.2** **9/21** n=692, pooled +0.131 ci **−0.030** (best), AM PASS +0.281/+0.066, PBO 0.073, DSR 0.571, breakeven 3.14R, val +565.3 (5/14, 7/22, 7/20); L6 tp15+thr **11/21** (max of sweep) n=149, pooled +0.068 ci −0.157, PR-AUC 0.483 best, PBO 0.084, val +344.5 (7/14, 8/22, 8/20). SSL part (PR #109 `a5ab2e3` on `feat/w45-ssl` @ code `41f754e`, `docs/analysis/w45-ssl/`): masked-patch encoder pretrained on all 8,575,692 pool bars (30 epochs L40S, loss 0.9289→0.8609, ckpt `/models/ssl-w45/encoder.pt`), embed 338 s zero-NaN sidecar, v3 pool join 302 cols (one-to-one, pre-existing cols bit-identical), leakage-tested through the real encoder; X2 control (news-only, dl_ dropped) **18/21** v2 / 19/20 v4, n=287, pooled +0.275 ci +0.004, PR-AUC ci_lo 0.619 (13/14, 16/22, 14/20); X1 news-only+dl_ **16/21**, n=266, pooled +0.206 ci **−0.083**, PR-AUC ci_lo **0.587**, PBO 0.083, breakeven 2.63R — worse than X2 on every axis (10/14, 16/22, 14/20); X3 full+dl_ **16/21**, n=295, pooled +0.190 ci −0.045, PR-AUC 0.698 [0.659] (unattributable without a full-no-dl_ control) (12/14, 16/22, 14/20); Modal cost ~$0.45. Verdicts: (1) 3:1 R:R is an ev-rule × label interaction, not robust — threshold rule on w30 labels acts on 4 (L1) / 0 (L3) trades; (2) best pooled ci_lo L5 −0.030 but 9/21, no cell ≥18/21 v2 (max 11/21) nor v4 20/20 — nothing promoted; (3) dl_ REJECTED, stays registered/ablatable via `--extra-drop-cols dl_`; (4) `evals/baseline.json` NOT touched (PRIMARY `pool-w30-3sym-...-mon-auto-ma20` + CALIBRATED `pool-w37-5sym-shrink-mon-s15` HF `e2472658`, 18/21 v2 / 19/20 v4 / 23/24 v5-unit); (5) ceiling 18/21 v2 / 19/20 v4 / 23/24 v5-unit W21–W45 (110 pool runs), ONLY remaining gating fail = n_trades 277<300. W46 hooks: alpha-kz ABOVE floor (SB_PM ≥0.30/0.40, arms P1–P6) to ADD acts — the untested W43 direction (0.12–0.15 landed below the alpha_eff floor 0.08 and PM n dropped 30→6–10); ev mult 1.4/1.6 + tp4/atr1.5 one-liner; HMM regime + seed-bag; news2_ FF-calendar surprise/FOMC; GDELT/FinBERT; per-dow PM rules; data backlog FOMC calendar + 14:00 events. 9 W45 run rows appended to `docs/analysis/run-metrics.csv` (173 → 182 data rows, CRLF preserved, generator `/tmp/gen_w45_rows.py` validated byte-for-byte against the W41 A3 AND W44 D4 rows first — FIELD DIFFS NONE, RAW BYTE MATCH True ×2, 0 bare LF; W45 extensions = `act_rule_mode=threshold` without ev_* sub-tokens, `sl_atr` default for no-sl-token label files, `ssl_pool=dlv3` token, empty fallbacks for L1/L3 train-written metrics), 9 metrics files copied to `evals/` (180 → 189). Dashboard `metrics.json` ledger intentionally not updated on this docs-only branch (would be ledger 105 → 114, waves 24 → 25).

## ROUND35 council readout — W44: EV act rule (`--act-rule ev`, PR #105, arms D1–D5) + FOMC/PM conditioning (PR #104) + gate v5 sized (ADR-0017, PR #106) — EV at mult 1.0 over-acts (n 600–980, 8–9/21, PBO 0.63–0.74) EXCEPT D4 labels tp_r=3 sl=atr1.0 + ev: pooled +0.104 ci_lo −0.060, AM PASS +0.235/+0.005 (n=307), breakeven 2.72R, val +514.9R (3:1 R:R direction, confounded with window-30 + ev rule → W45 de-confounds); alpha-kz inert under ev (D2==D1); PM edge is non-FOMC technical (+0.132R n=25 vs −0.250R n=5; ±30/60-min arms vacuous — shipped calendar has no 14:00-NY events); sizing REJECTED again with per-event b_e (S1–S4 sized ci_lo<0, S5 uniform 0.5 = exactly half); v5 on unit parquet 23/24 (only n_trades 277<300); nothing promoted, `evals/baseline.json` untouched; ceiling 18/21 v2 / 19/20 v4 / 23/24 v5-unit spans W21–W44 (101 pool runs) — 2026-12-21 — branch `docs/round35-w44` (#107)
Docs-only round: `docs/council/ROUND35-w44.md` (W44 three-part wave: 5 D-arm runs PR #105 `f96ed68` on `feat/w44-actrule` @ code `ac3402f` — act iff `p_cal*b_e*ev_mult > (1-p_cal)+cost_R`, `b_e=min(dist_dol_R,tp_r)` direction-specific, `cost_R` pooled per-(symbol,kz), default threshold byte-identical, `act_rule=` vs `act_rule_mode=` config-key bug fixed, W43 `--alpha-kz` verified end-to-end; base = W42/W43 news-only cell on the 5sym pool v2 parquet (239 cols, 2531 events; D4 label pool `tp30` 1908 events), vf8 s15 shrink-mon ma0.12 matrix 95 dataset @eff0dac, 223 WFO folds/arm, L40S; D3/D4 label variants via `--job features-pool --label-suffix w45_tp15_slsweep_tpdolr|tp30`). Gate v2/v4 excl-London `--oos` as run by the wave agent (`/tmp/w44-gates/<run>-{v2,v4}.txt`; `docs/analysis/w44/w44-arms.json`); v1/v2/v2excl row-based re-run in this worktree on read-only copies staged from `/home/pro-g/w44-wt/runs` (`/tmp/gate-w44/<run>-{v1,v2,v2excl}.txt`) for the CSV. Arms (row-based v1/v2/v2excl in parens): D1 ev mult 1.0 **8/21** v2 / 8/21 v4 (7/14, 8/22, 7/20) — n=925 (697/228), pooled −0.108 ci −0.221, AM −0.006 ci −0.143, PM −0.421 ci −0.595, PBO 0.738, DSR 0.0001, breakeven −0.87R; D2 ev + `SB_PM=0.35` **9/21** (8/14, 9/22, 8/20) — bit-identical to D1 on every act-dependent check (alpha_kz inert under ev; PM coverage 0.726 out of band); D3 `w45_tp15_slsweep_tpdolr` + ev `--ev-tp-r 1.5` **8/21** (7/14, 8/22, 8/20) — n=980, pooled −0.084 ci −0.147, PM −0.233 ci −0.360, PBO 0.675; D4 `tp30` (tp_r=3, sl=atr1.0, fixed 3R TP, window-30, 1908 events) + ev `--ev-tp-r 3.0` **8/21** (3/14, 6/22, 6/20) — n=600 (307/293), pooled **+0.104 ci −0.060**, AM **+0.235 ci +0.005 PASS**, PM −0.032 ci −0.257, ECE 0.101 FAIL, PBO 0.137, breakeven 2.72R, val +514.9R — ONLY positive arm, confounded (window-30 + ev, no clean tp30+threshold arm); D5 ev mult 0.8 + `SB_PM=0.35` **9/21** (8/14, 9/22, 8/20) — n=726, pooled −0.062 ci −0.201, PBO 0.632. FOMC/PM (PR #104 `5d7b866`, `docs/analysis/w44-fomc/`): gate re-runs on champion OOS + news_ join 2336/2336; shipped calendar 108 rows 2021–23 all 08:30 NY → ±30/60-min arms E1/E4 vacuous no-ops; only `news_fomc_day` matters: PM non-FOMC +0.132R (n=25) vs FOMC-day −0.250R (n=5) — E2 (drop FOMC PM) pooled ci_lo +0.008 (slightly worse), no filter lifts PM ci_lo>0; per-dow PM Wed +0.533/Fri +2.853/Mon −0.636/Thu −1.113/Tue −0.252; 2021 & 2024 zero acted PM; data backlog: FOMC calendar beyond 2021–23 + 14:00 events. Gate v5 sized (PR #106 `29e368a`, ADR-0017 `docs/adrs/0017-gate-v5-sized-profile.md`, `docs/analysis/w44-sizing/`): v5 = v4 + sized trading-ext on `ret_R*size` (size absent → unit; v1–v4 golden byte-identical; sized cost_sweep day-block CI bug fixed); unit parquet **23/24** only `n_trades 277<300` gating, PM INSUFFICIENT, pooled +0.2787 ci_lo +0.0124, cum_R +77.19R CI [+3.33,+192.6]; S1 half-Kelly b_e sized ci_lo −0.0215 (19/24, zeroes high-exp AM events: AM +0.304→+0.034 PASS→FAIL), S2 full Kelly −0.0430 (20/24), S3 vol −0.0077 (19/24), S4 DD-cushion −0.0487 mean size 0.021 n_sized 29 (17/23), S5 uniform 0.5 +0.0062 = exactly half (23/24). Verdicts: (1) all D arms FAIL 8–9/21 — n≥300 passes everywhere (600–980) but pooled ci_lo>0 only on D4; (2) EV mult 1.0 over-acts (acts from p≈0.37; extra ~650 trades net negative at realistic per-kz cost; val net R −9.8 on D1) — not promotable; (3) D4 3:1 R:R cell the only positive arm, confounded → W45 clean tp×sl×act-rule sweep; (4) alpha-kz coverage-only under ev; (5) PM edge non-FOMC technical, no news filter lifts PM; (6) sizing cannot create edge — REJECTED again with per-event b_e, v5 shipped for future use; (7) nothing promoted, `evals/baseline.json` NOT touched (PRIMARY `pool-w30-3sym-...-mon-auto-ma20` + CALIBRATED `pool-w37-5sym-shrink-mon-s15` HF `e2472658`, 18/21 v2 / 19/20 v4 / 23/24 v5-unit); (8) ceiling 18/21 v2 / 19/20 v4 / 23/24 v5-unit W21–W44 (101 pool runs), ONLY remaining gating fail = n_trades 277<300. W45 hooks: clean tp×sl×act-rule sweep (D4 direction, add `w45_tp30` combo), SSL dl_ embeddings, backlog HMM regime, seed-bag, GDELT+FinBERT news, per-dow risk rules; data backlog FOMC calendar + 14:00 events. 5 W44 run rows appended to `docs/analysis/run-metrics.csv` (168 → 173 data rows, CRLF preserved, generator `/tmp/gen_w44_rows.py` validated byte-for-byte against the W41 A3 row first — FIELD DIFFS NONE, RAW BYTE MATCH True, 0 bare LF; W44 extension = ev flag tokens + `tp15_dol`/`tp_3r` label encodings), 5 metrics files copied to `evals/` (175 → 180). Dashboard `metrics.json` ledger intentionally not updated on this docs-only branch (would be ledger 100 → 105, waves 23 → 24).

## ROUND34 council readout — W43: per-kz conformal alpha code (`--alpha-kz`, PR #99) + 7sym pool + pure-SB control + transfer-sim `/simulate` (PR #97) — alpha direction pinned (LARGER alpha → narrower sets → MORE acts; PM override must be ≥~0.33 since grid 0.2 + margin 0.12 floors alpha_eff at 0.08); C2 PM=0.15 best pooled ci_lo +0.033 (18/21 v2 / 19/20 v4) but n 287→264 and PM n 30→10 → NOT promoted; C3 PM=0.12 best pooled ci_lo +0.052, PM point +1.300 on n_PM=6 → 17/21; C4 PM0.15+AM0.08 wrecks n=104 → 15/21; C1 7sym (SPX500USD, WTICO_USD; 9.76M bars × 241 cols, 3107 events) n=335 the only n≥300 pass but pooled ci_lo −0.288, DSR 0.898 → 15/21, pool expansion hurts; C5 pure-SB control (drop illiq_/vwap_/ofi/vol_pctile_/signed_vol_/poc_) 14/21 pooled ci_lo −0.129 → volume-confluence block carries real signal; nothing promoted, `evals/baseline.json` untouched; ceiling 18/21 v2 / 19/20 v4 spans W21–W43 (96 pool runs); transfer-sim: SPX500USD untrained, 124 AM+PM events 2021-23, zero-shot +0.029R CI[−0.072,+0.093] at 4 acted — no usable out-of-pool edge, $10k sim f=0.5%/1.0% → $10,066.61/$10,133.44 (9 trades), `/simulate` live on Railway; research docs merged #100 pipeline audit, #101 DL/DRL lit, #102 sizing/risk/news — 2026-12-19 — branch `docs/round34-w43` (#103)
Docs-only round: `docs/council/ROUND34-w43.md` (W43 arms wave, 5 runs, PR #99 `c5aacfa` on `feat/w43-perkz-alpha` @ code `6cce537` — `parse_alpha_kz` + `MondrianConformalAdvisor(alpha_kz=...)`, `alpha_kz` in `train_advisor`/`tune_act_rule`, `--alpha-kz` in modal_app; NO gate change, no ADR, default `{}` byte-identical pre-W43, test-pinned; C2–C5 base = W42 news-only cell on the 5sym pool v2 parquet (239 cols, 2531 events), vf8 s15 shrink-mon ma0.12 matrix 95 dataset @eff0dac, 223 WFO folds/arm; C1 7sym pool `features_pool_ES-NAS100USD-NQ-GC-SI-SPX500USD-WTICO_USD_w45_slsweep_tpdol_v2.parquet` (9,755,406×241, 3107 events, 129 feats), canonical 5sym POOL summary restored after C1's eval). Gate v2/v4 excl-London `--oos` as run by the wave agent (`/tmp/w43-gates/<run>-{v2,v4}.txt`; `docs/analysis/w43/w43-arms.json`); v1/v2/v2excl row-based re-run in this worktree on read-only copies staged from `/home/pro-g/w43-perkz-wt/runs` (`/tmp/gate-w43/<run>-{v1,v2,v2excl}.txt`) for the CSV. Arms: C1 7sym **15/21** (n=335 315/20, pooled −0.129 ci **−0.288** FAIL, AM −0.131 ci −0.298, PM −0.099 ci −0.780, DSR 0.898 FAIL, breakeven 0.56R); C2 **18/21** v4 **19/20** (n=264 254/10, pooled +0.317 ci **+0.033** best-so-far, AM +0.316 ci +0.038, PM +0.338 ci −0.945, PBO 0.003, DSR 0.9999, breakeven 3.86R) — fail set = champion's 3, NOT promoted; C3 **17/21** (n=260 254/6, pooled +0.339 ci **+0.052**, PM point **+1.300** ci −0.626 on n=6, adds coverage_per_kz.SB_PM 0.964 fail, breakeven 4.05R); C4 **15/21** (n=**104** 94/10 — AM=0.08 floors alpha_eff 0.02 → widest AM sets → n collapse; pooled +0.079 ci −0.151, AM coverage 0.950 fail); C5 **14/21** (n=255 240/15, pooled +0.009 ci −0.129, AM +0.043 ci −0.103, PM −0.530 ci −0.916, DSR 0.880, breakeven 1.07R). Row-based gates: C1 10/14, 14/22, 12/20; C2 13/14, 16/22, 14/20; C3 13/14, 15/22, 13/20; C4 11/14, 14/22, 13/20; C5 10/14, 14/22, 11/20. v4: all arms PM = INSUFFICIENT (n_kz 6–20 < 40, ADR-0016); C2 = 19/20 with ONLY n_trades 264<300 gating — same as champion. Verdicts: (1) n≥300 reached ONLY by C1 (335) but pooled ci_lo −0.288 → 15/21, pool expansion hurts; (2) PM power NOT solved and moved the wrong way — override 0.15/0.12 < grid 0.2 → alpha_eff 0.03/0.02 < 0.08 → wider sets → PM n 30→10/6; LARGER alpha = MORE acts (test-pinned), so **PM acting needs SB_PM ≥ ~0.33** (W44 hook ≥0.35); (3) C2 best arm (pooled ci_lo +0.033) but n/PM worse → nothing promoted, `evals/baseline.json` NOT touched (PRIMARY `pool-w30-3sym-...-mon-auto-ma20` + CALIBRATED `pool-w37-5sym-shrink-mon-s15` HF `e2472658`, 18/21 v2 / 19/20 v4); (4) C5 control confirms the volume-confluence block carries real signal; (5) transfer-sim PR #97 `4057016`: zero-shot SPX500USD +0.029R CI[−0.072,+0.093] at 4 acted (124 AM+PM events 2021-23), $10k sim $10,066.61 (f=0.5%) / $10,133.44 (f=1.0%), 9 trades — no out-of-pool edge, `/simulate` live on Railway (`dashboard/public/data/sim.json`); (6) ceiling 18/21 v2 / 19/20 v4 W21–W43 (96 pool runs), ONLY remaining v4 gating fail = n_trades 277<300. W44 hooks: PM alpha ≥0.35, EV act rule, PM-FOMC conditioning, label tp×sl sweep, gate v5 sized (ADR-0017 — ADR required before any gate change), SSL PatchTST dl_ features, HMM regime features, seed-bag, GDELT+FinBERT news; research backlogs #100/#101/#102. 5 W43 run rows appended to `docs/analysis/run-metrics.csv` (163 → 168 data rows, CRLF preserved, generator `/tmp/gen_w43_rows.py` validated byte-for-byte against the W41 A3 row first — FIELD DIFFS NONE, RAW BYTE MATCH True), 5 metrics files copied to `evals/` (170 → 175). Dashboard `metrics.json` ledger intentionally not updated on this docs-only branch (would be ledger 95 → 100, waves 22 → 23; `/simulate` live).

## ROUND33 council readout — W42: min-act sweep + symbol subsets (4sym/3sym) + vf12 vs the 18/21 ceiling on the news-only cell — B1/B2 min-act 0.15/0.10 BYTE-IDENTICAL to W41 A3 (n=287; floor non-binding in BOTH directions; density set by the margin-shifted coverage band [0.97,1.0]); B3 4sym drop-SI 18/21 but PM n 33→18, PM point −0.416 ci −0.980 → PM blocker = event-count power, NOT per-symbol cost (SI 3.6–5R/kz confirmed not the issue); B4 3sym ES,NQ,NAS100USD strongest 18/21 arm (pooled +0.319 ci +0.023 best, AM +0.370/+0.061, breakeven 6.22R, calmar 30.1) but n=247, PM ci −0.976 → NOT promoted; B5 vf12 15/21 REJECTED (n=294 closest to 300 but pooled ci −0.118, ECE 0.0510 FAIL); B6 per-kz PM alpha skipped (needs code change → W43 code wave); v3 trading_ext 4/4 PASS on all 5 trained arms; gate v4 (ADR-0016, PR #95 `48313c6`): champion 19/20 with ONLY n_trades 277<300 gating, PM = INSUFFICIENT (n=30<40) honestly reported; nothing promoted, `evals/baseline.json` untouched; ceiling 18/21 v2 / 19/20 v4 spans W21–W42 (91 pool runs) — 2026-12-19 — branch `docs/round33-w42` (#98)
Docs-only round: `docs/council/ROUND33-w42.md` (W42 arms wave, 5 runs, PR #96 `cfa899e` on `feat/w42-runs` @ `6cc6b2c`; news-only cell `--extra-drop-cols htf_,ote_,sess_` = 127 of 239 pool cols; base cell = W41 A4/W37 champion config vf8 s15 shrink-mon ma0.12 matrix 95 dataset @eff0dac; subset pools 4sym/3sym built with the existing `features-pool` job, canonical 5sym POOL summary restored after the wave; B4 run_id carries `2eeff2f` from the concurrent gate-v4 commit — pipeline code identical). Gate v2 excl-London `--oos` as run by the wave agent (`/tmp/w42/gates/<run>-{v2,v3}.txt`, summary `/tmp/w42/gate-summary.txt`); v1/v2/v2excl row-based re-run in this worktree on read-only copies staged from `/home/pro-g/w42-wt/runs` (`/tmp/gate-w42/<run>-{v1,v2,v2excl}.txt`) for the CSV. Arms: B1 ma0.15 **18/21** byte-identical to W41 A3 (n=287, pooled +0.275 ci +0.004, AM +0.316 ci +0.038, PM −0.047 ci −0.674); B2 ma0.10 **18/21** byte-identical same; B3 4sym **18/21** (n=250 232/18, pooled +0.304 ci +0.013, AM +0.360 ci +0.062, PM −0.416 ci −0.980, ECE 0.0463, PBO 0.035, DSR 0.9942, breakeven 5.89R); B4 3sym **18/21** (n=247 230/17, pooled +0.319 ci **+0.023** best-in-wave, AM +0.370 ci **+0.061**, PM −0.366 ci −0.976, ECE 0.0499, PBO 0.051, DSR 0.9903, breakeven **6.22R**, calmar 30.1, PR-AUC 0.654) — strongest 18/21 but n/PM worse, NOT promoted; B5 vf12 **15/21** (n=294, pooled +0.125 ci **−0.118** FAIL, AM +0.171 ci −0.095 FAIL, ECE **0.0510** FAIL, breakeven 2.05R) REJECTED; B6 SKIPPED (Modal CLI has no per-kz alpha flag — code change → W43). Row-based gates: B1/B2 13/14, 16/22, 14/20; B3 12/14, 17/22, 14/20; B4 11/14, 16/22, 14/20; B5 11/14, 15/22, 13/20. v2 fail sets: B1–B4 = the champion's 3 (`n_trades>=300`, `per_kz_expectancy.SB_PM`, `>=2/3`); B5 fails 6. v3 trading_ext 4/4 PASS on all 5 arms (PF 1.98–2.75, calmar 10.8–30.1, sortino 9.6–16.0, kelly_f 0.37–0.49; v3 22/25, B5 19/25). Gate v4 record (ADR-0016 `docs/adrs/0016-gate-v4-perkz-insufficient.md`, PR #95, `V4_MIN_N_KZ=40`, v1/v2/v3 byte-untouched): champion re-gate (`/tmp/gate_v4_champion.txt`) = **19/20, ONLY `n_trades>=300` (277) FAIL**, `per_kz_expectancy.SB_PM` = **INSUFFICIENT** (n_kz=30<40, exp +0.069 ci −0.612 reported, not gating), `>=2/3` = PASS 1/1 gating. Verdicts: (1) n≥300 NOT solved — min-act floor non-binding both directions (density set by coverage band [0.97,1.0]), subsets shrink n, vf12 breaks CI+ECE; (2) PM ci NOT solved — event-count power (n_PM 33→18 on drop-SI), cost trimming is the wrong lever; (3) subsets raise per-trade quality but shrink n — not promotable; (4) **nothing promoted, `evals/baseline.json` NOT touched** (PRIMARY `pool-w30-3sym-...-mon-auto-ma20` + CALIBRATED `pool-w37-5sym-shrink-mon-s15` HF `e2472658`, now 18/21 v2 / 19/20 v4); (5) ceiling 18/21 v2 / 19/20 v4 W21–W42 (91 pool runs), ONLY remaining v4 gating fail = n_trades 277<300. W43 hooks: per-kz alpha code wave (PM alpha 0.12–0.15 → more PM acts), 6–7sym pool expansion (SPX500USD/WTICO_USD), pure-SB falsification control (drop `illiq_`/`vwap_`), transfer-sim $10k page (US30USD/WTICO). 5 W42 run rows appended to `docs/analysis/run-metrics.csv` (158 → 163 data rows, CRLF preserved, generator `/tmp/gen_w42_rows.py` validated byte-for-byte against the W41 A3 row first — FIELD DIFFS NONE, RAW BYTE MATCH True), 5 metrics files copied to `evals/` (165 → 170). Dashboard `metrics.json` ledger intentionally not updated on this docs-only branch (would be ledger 90 → 95, waves 21 → 22).

## ROUND32 council readout — W41: news_/ote_/sess_ ablation on the 5sym pool v2 parquet (239 cols, 0 NaN in new groups) — full 62-col set 17/21 (WORSE than 108-feat base 18/21; pooled ci flips +0.012→−0.039 while n 277→311 PASSES), ote_+sess_ alone worst 16/21, news-only 18/21 with best AM ci_lo +0.038 but pooled ci +0.004; A4 control reproduces W40 base; A5 cap / A6 min-act-0.30 non-binding; nothing promoted, `evals/baseline.json` untouched; ceiling 18/21 spans W21–W41 (86 pool runs); PM ci_lo blocker unchanged in all arms (−0.339…−0.674) — 2026-12-19 — branch `docs/round32-w41` (#94)
Docs-only round: `docs/council/ROUND32-w41.md` (W41 feature-ablation pooled wave, 6 arms, PR #93 `0594a72` on the rebuilt pool
`features_pool_ES-NAS100USD-NQ-GC-SI_w45_slsweep_tpdol_v2.parquet`, 8,575,692×239, news_=19/ote_=12/sess_=31, 0 NaN; base cell = W37/W40
champion config, vf8 s15 shrink-mon ma0.12 min-act 0.20, matrix 95, dataset @eff0dac). Gate v2 excl-London `--oos` as run by the wave
agent (`/home/pro-g/w41-logs/gate-<arm>-{v2,v3}.txt`); v1/v2/v2excl row-based re-run in this worktree on read-only copies staged from
`/home/pro-g/w41-wt/runs` (`/tmp/gate-w41/<run>-{v1,v2,v2excl}.txt`) for the CSV. Arms: A1 full 170 feats **17/21** (pooled +0.086 ci −0.039,
AM +0.076 ci −0.048, PM +0.210 ci −0.440, n=311 PASS, ECE 0.0455, PBO 0.032, DSR 0.938, breakeven 1.92R, PR-AUC 0.701); A2 drop news_
151 feats **16/21** (pooled +0.032 ci −0.069, also exp<0.05R fail, n=308); A3 news-only 127 feats **18/21** (pooled +0.275 ci **+0.004**,
AM +0.316 ci **+0.038** best-in-wave, PM −0.047 ci −0.674, n=287, ECE 0.0440, DSR 0.9997, breakeven 3.50R — same 3 fails as champion);
A4 drop-all control **18/21** = W40 base (PM/PR-AUC CI byte-identical; pooled/AM differ 3rd decimal from the f427791 features rebuild);
A5 full+tc1230-1600 **17/21** (pooled ci −0.046; best PM point +0.237 ci **−0.339**, n=313); A6 full+min-act-0.30 **byte-identical to A1**
(floor non-binding). v3 trading_ext 4/4 PASS on all 6 arms (v3 20–22/25, fails only carried over). Verdicts: (1) neither new group pays —
adding 62 cols buys n (311) but dilutes expectancy; ote_/sess_ actively hurts; news_ AM-positive but not pooled-promotable;
(2) caps still rejected, min-act floor non-binding; (3) **nothing promoted, `evals/baseline.json` NOT touched** (PRIMARY
`pool-w30-3sym-...-mon-auto-ma20` + CALIBRATED `pool-w37-5sym-shrink-mon-s15` HF `e2472658`); (4) ceiling 18/21 W21–W41 (86 pool runs),
root causes per PR #92 critique (`69953f2`): n_trades 277<300 and the PM power wall (n_PM=30, ci_lo −0.612; MinTRL — Bailey & López
de Prado — small-n block-bootstrap undercoverage; PM ci read as "insufficient evidence", not fail; gate v4 three-valued
PASS/FAIL/INSUFFICIENT per-kz verdict at pre-registered n_min=50 on the W42 ADR agenda, v1/v2/v3 untouched); also documented: acted-vs-all-events
ECE (selection on p preserves calibration — gate stays all-events, acted-only ECE = diagnostic), pure-SB audit (volume enters via features
not the event; strict-SB-only arm = falsification control), HTF ARIMA/GARCH bias filter falsified W16–W18 (meta-labeler v2 with
`bias_conf`+ensemble-std+`dist_dol_R` recommended), exits: hard caps falsified W40, VWAP-reclaim advisory variant, Kelly rejected until
per-event b. W42 hooks: gate v4 ADR, min-act sweep on the news-only cell, symbol subsets (4sym drop SI — SI realistic cost 3.6–27.8R —
and 3sym), strict-SB control + free frozen-OOS diagnostics. 6 W41 run rows appended to `docs/analysis/run-metrics.csv`
(152 → 158 data rows, CRLF preserved, generator validated byte-for-byte against the W37 row first; `exit_cap=tcam1230pm1600` flag token
on A5), 6 metrics files copied to `evals/` (159 → 165). Dashboard `metrics.json` ledger intentionally not updated on this docs-only
branch (would be ledger 84 → 90, waves 20 → 21).
## W42 gate v4 code PR — three-valued per-kz expectancy verdict — 2026-12-19 — branch `feat/w42-gate-v4` (ADR-0016)
New gate profile **v4** in `scripts/eval_gate.py` (eval-threshold change → ADR-0016, MADR, accepted;
`docs/adrs/0016-gate-v4-perkz-insufficient.md`): v4 = the v2 check set with the W13 per-killzone expectancy
block emitting **PASS / FAIL / INSUFFICIENT** — INSUFFICIENT when the killzone's acted `n_kz` on the filtered
OOS set (`cost_sweep[1.0].per_killzone.<kz>.n_trades`) is < `MIN_N_KZ = 40` (pre-registered; just above the
repo's n>30 per-kz classification-CI floor) and exp/CI are present; INSUFFICIENT is printed but **not gating**.
Summary `per_kz_expectancy>=2/3` in v4 = `#PASS/(#PASS+#FAIL) ≥ 2/3` with `#PASS ≥ 1` (INSUFFICIENT excluded
from both terms — a low-n killzone is "not gating", not "passing"); RESULT counts only PASS/FAIL checks and
reports INSUFFICIENT separately. Motivation: champion v2-excl-London 18/21 with PM `+0.069R, ci_lo −0.612,
n=30` — MinTRL power wall, not evidence of no edge (`docs/research/council-critique-2026-12-19.md` §1).
**v1/v2/v3 byte-identical** (golden-output tests in `tests/test_eval_gate.py`); v4 accepted in `evaluate()`,
`run_p_value` (1.0R row like v3), `--matrix` (N=M check) and `--profile` choices. **Promotion policy
unchanged**: CI `model-eval-gate` still runs default v1 on `evals/baseline.json`; promotion still requires v2 —
v4 is reported alongside v2 in future waves (`docs/evaluation.md` §Profile v4). Tests: PM n=30 → INSUFFICIENT and
full-pass reachable; PM n=100 ci_lo<0 → real FAIL; MIN_N_KZ boundary (40 binary / 39 INSUFFICIENT); missing
values → FAIL not INSUFFICIENT; all-INSUFFICIENT → summary FAIL; v1/v2/v3 golden outputs unchanged.

## ROUND31 council readout — W40: exit-time caps REJECTED (default AM 12:30/PM 15:30 caps flip PM negative — PM winners materialize after 15:30 NY), kelly_p/conf_kelly sizing shrinks (b≈0.557<1 → sized +9.3R/+4.9R vs unit +77.1R), base reproduces W37 champion byte-identically (18/21), promoted pair unchanged, `evals/baseline.json` untouched — 2026-12-19 — branch `docs/round31-w40` (#91)
Docs-only round: `docs/council/ROUND31-w40.md` (W40 exit-sizing pooled wave, 6 runs, PR #87 levers). Gate v2
excl-London `--oos` re-run in this worktree on read-only copies from the exit-sizing agent worktree
`/tmp/council-exit/runs` (staged from the `sbdrl-runs` volume); v1/v2/v2excl row-based re-run for the CSV and
profile v3 (additive) for the record (`/tmp/gate-w40/<run>-{regate,v1,v2,v2excl,v3}.txt`). Code on main @
`eac5925`: PR #86 (`c1367c6`) `trading_metrics_ext` + gate v3 = v2 + ADDITIVE {profit_factor>=1.5, calmar>=0.3,
sortino_annualized>0, kelly_f>0}, v1/v2 unchanged, v2 reports the block non-gating — all 4 ext checks PASS on
every W40 arm (base 22/25); PR #88 (`9812161`) 19 causal `news_` features (leakage contract: event visible iff
event_time+5min embargo <= bar close; ashraq day-granular headlines → effective_time = date+24h; only the two
schedule features look forward, public schedule only), `FEATURE_GROUPS['news_']` for `--extra-drop-cols news_`,
`--job ingest-news` modal job, ashraq/financial-news 1.85M rows pinned `7fedd76`, lexicon 68.98% vs FinBERT;
PR #87 (`eac5925`) `exit_cap` label variants (default AM 12:30/PM 15:30 NY; unhit trade exits AT the cap; causal)
+ `kelly_p`/`conf_kelly` sizing modes writing the causal OOS `size` column (gate `--oos` sized recompute under
`cost_sweep_sized`, gated rows stay unit-size). W40 arms (5sym pool ES+GC+NAS100USD+NQ+SI, 2531 events, 223 folds,
108 feats — news_ not yet enabled, vf8 s15 shrink-mon, dataset @eff0dac, N=95): `base` **18/21** — byte-identical
to the W37 champion on every gate check (pooled +0.278R CI +0.012, AM +0.304 CI +0.014, PM +0.069 CI −0.612,
n=277, ECE 0.0487, PBO 0.009, DSR 0.9998, breakeven 3.48R) → backward compat across #86/#87/#88 confirmed;
`tc1230-1530` **13/21** (pooled −0.001 CI −0.139, PM **−0.218** — caps kill the post-15:30 PM winners, ECE 0.0588
FAIL, DSR 0.699 FAIL, PBO 0.062, n=268); `tc1100-1500` **13/21** (pooled +0.029 CI −0.142, PBO 0.140 FAIL, DSR
0.809 FAIL, n=291); `tc1230-1600` **16/21** (best capped: pooled +0.254 CI **−0.024 FAIL**, PM point **+0.391**
CI −0.721, n=244, ECE 0.0400, breakeven 3.45R); `kelly-p`/`conf-kelly` 18/21 unit-unchanged, sized excl-London
cum_R **+9.3R / +4.9R vs +77.1R unit** (pooled val payoff b=0.557<1 → mean size 0.166R/0.109R). Verdicts: (1) no-cap
base remains the promoted model — timecap REJECTED, sizing REJECTED for now (code paths kept: `exit_cap`, sizing
modes, `size` column, sized recompute; follow-up = per-event b from distance-to-TP/DoL); (2) ceiling 18/21 spans
W21–W40 (80 pool runs); (3) PM per-kz ci>0 still the hard blocker (~26–33 PM trades, base ~0.246); (4) **promoted
pair unchanged and `evals/baseline.json` NOT touched by W40** (PRIMARY `pool-w30-3sym-...-mon-auto-ma20` +
CALIBRATED `pool-w37-5sym-shrink-mon-s15` HF `e2472658`); (5) W41 hooks: ote_/sess_ groups, news on/off ablation
(`--extra-drop-cols news_`), gate v3 reporting, per-event b. 6 W40 run rows appended to
`docs/analysis/run-metrics.csv` (146 → 152 data rows, generator validated byte-for-byte against the W37 row
first; `exit_cap=…`/`sizing=…` flag tokens added), 6 metrics files copied to `evals/` (153 → 159). Dashboard
`metrics.json` ledger intentionally not updated on this docs-only branch (would be ledger 78 → 84, waves 19 → 20).

## ROUND30 council readout — W39 FINAL: meta-label near no-op (0/408 dropped), beta loses to shrink (ECE 0.0563 vs 0.0487), ceiling 18/21 over W21–W39 (74 pool runs), final promoted pair unchanged — 2026-12-19 — branch `fix/round30` (#85)
Docs-only round: `docs/council/ROUND30_W39_FINAL.md` (W39 final pooled wave, 4 runs, PR #83 levers). Gate v2
excl-London `--oos` re-run in this worktree on read-only copies from the w39 agent worktree
`/home/pro-g/w39wt/runs` — byte-identical `[PASS]/[FAIL]` + `value=` lines to the wave-time gates
(`/home/pro-g/w39wt/logs/gate-w39-*.txt`, diff 0 lines on all 4 runs). PR #83 code on main @ `2dc57ef`: AFML
meta-label act rule v2 (meta GBM on pooled val tails, features [p_cal, set_size, cost_R, kz one-hots],
label net>0, tau grid {0.5,0.6,0.7} val-tuned; bundle ships meta_model; advisor roundtrip plain/per-kz/meta;
7 tests green) + BetaCalibrator (3-param sigmoid(a*L+b+c*|L|), scipy L-BFGS-B on val log-loss) in CAL_METHODS.
W39 arms (5sym pool, vf8, s15, shrink/beta + mondrian): `shrink-mon-s15-meta` **18/21** — gate-identical to the
W37 parent (meta gate dropped **0/408** OOS acts; tau=0.7, val precision 0.789 — near no-op);
`shrink-mon-s15-meta-m10` **17/21** (n=**311 PASS**, PBO 0.005, but pooled ci **−0.023 FAIL**);
`beta-mon-s15` **16/21** (n=315, **ECE 0.0563 FAIL** — beta LOSES to shrink 0.0487, pooled +0.179 ci −0.060);
`beta-mon-s15-meta` **16/21** (PM point **+0.347** ci −0.827 — meta lifted the PM point +0.12R on the beta arm
but ci still deeply negative at ~11 acted PM trades; pushed to HF `0f683e25`). Verdicts: (1) meta-labeling safe
but not gate-moving with current meta features (follow-up: richer meta features — fold-ensemble std, spread,
dist_dol_R); (2) beta calibration dominated by shrink-Mondrian — REJECTED; (3) **ceiling 18/21 confirmed across
W21–W39 (74 pool runs)**; (4) PM per-kz ci>0 is a statistical-power wall (~26–33 acted PM trades at base
~0.246) — unsolved by 18 waves of levers; (5) **final promoted pair unchanged**: PRIMARY
`pool-w30-3sym-m12-vf8-s20-mon-auto-ma20` + CALIBRATED `pool-w37-5sym-shrink-mon-s15` (ECE pass, HF `e2472658`),
both in `evals/baseline.json` `variants`. Standing references: PR #84 RAM/disk hygiene gotcha, PR #81 lit-review.
4 W39 run rows appended to `docs/analysis/run-metrics.csv` (142 → 146 data rows, generator validated byte-for-byte
against the W37 row first; `meta_label=True` flag token added for the two meta runs), 4 metrics files copied to
`evals/` (149 → 153), dashboard `metrics.json` ledger 74 → 78 + W39 wave (18 → 19, schema unchanged vs
`dashboard/lib/metrics.ts`, native indent=1 preserved, diff 53 insertions / 1 deletion = generated_at).

## ROUND29 council readout — W38: longer-OOS-span REJECTED; fp08 haircut is scale-only; margin buys n at PM's cost; ceiling 18/21 holds (W21–W38, 70 pool runs) — 2026-12-19 — branch `fix/round29` (#82)
Docs-only round: `docs/council/ROUND29_W38.md` (W38 pooled wave, 3 runs + 1 gate-side fp08 variant). Gate v2
excl-London `--oos` re-run in this worktree on read-only copies from the `sbdrl-runs` volume staging
`/tmp/w38/runs` — byte-identical check values to the wave-time gates on all 3 runs + fp08
(`/tmp/w38/logs/gate-td300{,-fp08-fp0.8}.txt`, `gate-td330.txt`, `gate-td300-m10.txt`): parents W37
`pool-w37-5sym-shrink-mon-s15` 18/21 (n=277, PM +0.069 ci −0.612, ECE 0.0487). W38 arms (5sym shrink-mon s15):
`td300` (train 365→300d, 227 folds, OOS 1734/2358) **13/21** (n=289, pooled +0.004 ci **−0.144 FAIL**, AM
−0.0002, PM +0.046 ci −0.431, ECE **0.0505 FAIL**, DSR **0.742 FAIL**, PBO 0.076, breakeven 1.03R);
`td330` (train 330d) **15/21** (n=294, pooled +0.174 ci −0.091, ECE 0.0658 FAIL, DSR 0.987, breakeven 2.47R);
`td300-m10` (alpha_margin 0.12→0.10) **15/21** (**n=327 PASS**, DSR 0.950, but PM **−0.159** negative, PM
coverage **0.842 FAIL**, pooled ci −0.112, ECE 0.0505). Gate-side `td300 --fill-prob 0.8` (fp08, no
retrain): 13/21, every value exactly 0.8× td300 (PM +0.037 ci −0.345; pooled ci −0.115) — a pure linear
scale, structurally incapable of ci_lo>0; no CSV row (gate-side variant, csv schema has no note column).
Verdicts: (1) **longer-OOS-span hypothesis REJECTED** — older OOS events degrade CI/ECE/DSR and PM acted
count does not rise (27/26 vs 30 at W37, base ~0.245); (2) fill-prob haircut cannot fix ci>0; (3) looser
margin buys n at the cost of PM expectancy + coverage; (4) **ceiling 18/21 holds across W21–W38 (70 pool
runs)**, W37 5sym-s15 remains champion + calibrated variant (HF `e2472658`); (5) PM per-kz ci>0 unsolved in
every wave (~26–33 acted PM trades) — hard statistical blocker; (6) **W39 plan**: AFML meta-labeling act
rule v2 + beta/GETS per-kz calibration (lit-review PR #81 top recs). 3 W38 run rows appended to
`docs/analysis/run-metrics.csv` (139 → 142, generator validated byte-for-byte against the W37 row first),
3 metrics files copied to `evals/` (146 → 149), dashboard `metrics.json` ledger 71 → 74 + W38 wave
(17 → 18, schema unchanged vs `dashboard/lib/metrics.ts`, native indent=1 preserved).

## ROUND28 council readout — W37 FINAL: ceiling 18/21 confirmed (W21–W37, 67 pool runs); 6sym US30USD anti-predictive; dual-variant promotion — 2026-12-18 — branch `fix/round28` (#80)
Docs-only round: `docs/council/ROUND28_W37_FINAL.md` (W37 final pooled wave, 3 runs). Gate v2
excl-London `--oos` re-run in this worktree on read-only copies from the `sbdrl-runs` volume staging
`/tmp/w37/runs` — byte-identical check values to the wave-time gates on all 3 runs:
`pool-w37-5sym-shrink-mon-s15` **18/21** (ECE **0.0487 PASS**, pooled **+0.278R CI +0.012 PASS**, AM
+0.304R **ci +0.014 PASS**, PM +0.069 ci −0.612, n=277 FAIL, PBO 0.009, DSR 0.9998, breakeven 3.48R;
HF model commit `e2472658`); `pool-w37-6sym-shrink-mon-s15` **15/21** (n=**302 PASS**, ECE **0.0392
PASS**, but pooled +0.004 **ci −0.147 FAIL**, AM −0.002 FAIL, PM +0.080 ci −0.690, PBO 0.063, DSR
**0.809 FAIL**, breakeven 1.03R — **US30USD acted trades anti-predictive out-of-pool: net −0.204R
each excl-London (AM n=49: −0.216R each)** despite a cheap cost model, consistent with the PR #73
transfer negative; 6sym REJECTED); `pool-w37-5sym-shrink-mon-s20` control **16/21** (n=297, pooled ci
−0.052 FAIL, ECE 0.0454 PASS). Verdicts: (1) **gate ceiling 18/21 confirmed across W21–W37 (67 pool
runs)**; (2) the trio n≥300 + ECE≤0.05 + pooled CI>0 never co-occurs — density lever moves n
265→277→302 with pool size at s15, but 6sym poisons pooled CI via US30USD; s15 is the right fold
density (ECE pass); (3) PM per-kz ci>0 unsolved in every run ever (30 acted PM trades, base 0.246) —
hard blocker; (4) next levers if continued: symbol-filtered act rule (train 6sym, act only
ES/NAS/NQ), label variants, or accept 18/21; (5) **dual-variant promotion record**: PRIMARY
`pool-w30-3sym-m12-vf8-s20-mon-auto-ma20` stands (n=318, CI +0.045, PBO 0.011, DSR 0.9996, breakeven
5.36R; ECE 0.0698 + PM ci documented fails) + NEW calibrated variant
`pool-w37-5sym-shrink-mon-s15-375a56f-20261218-212115` (ECE pass + CI>0, n=277, HF `e2472658`) for
live use when calibrated probabilities matter more than trade count — both recorded under the
`variants` key in `evals/baseline.json` (existing fields intact). 3 W37 run rows appended to
`docs/analysis/run-metrics.csv` (136 → 139), 3 metrics files copied to `evals/` (143 → 146),
dashboard `metrics.json` ledger 68 → 71 + W37 wave (16 → 17, schema unchanged vs
`dashboard/lib/metrics.ts`).

## ROUND27 council readout — W36: s15 is the only effective lever (ECE 0.0499 PASS + pooled CI +0.0267 co-occur, n 287→265); min-act no-op; calibrated-variant candidate; ceiling 18/21 — 2026-12-18 — branch `fix/round27` (#79)
Docs-only round: `docs/council/ROUND27_W36.md` (W36 pooled wave, 4 runs). Gate v2 excl-London
`--oos` re-run in this worktree on read-only copies from the `sbdrl-runs` volume staging
`/tmp/w36/runs` — byte-identical check values to the wave-time gates on all 4 runs:
`pool-w36-3sym-shrink-mon-ma15-s20` **17/21** (bit-identical to W35 3sym-shrink-mon: ECE 0.0513,
n=287, pooled CI +0.0213, PBO 0.008); `pool-w36-3sym-shrink-mon-ma20-s15` **18/21** (ECE
**0.0499 PASS**, pooled CI **+0.0267**, AM +0.298 ci +0.039, PM +0.104 ci −0.682, n=265 FAIL,
PBO 0.034, DSR 0.9971, breakeven 5.60R); `pool-w36-3sym-shrink-mon-ma15-s15` **18/21**
bit-identical to ma20-s15 (min-act 0.15 floor non-binding — no-op lever); `pool-w36-4sym-shrink-mon-ma20-s15`
**17/21** (pooled CI +0.0438, AM +0.360 ci +0.0695, PM **−0.151**, ECE 0.0584 FAIL, n=265 —
worse than 3sym at s15). Verdicts: (1) step-days 20→15 is the only effective lever — ECE-pass +
CI>0 co-occur for the first time, but n≥300 is still not simultaneous (s20: n=287/ECE miss;
s15: n=265); (2) min-act 0.15 is a no-op in both directions; (3) PM per-kz ci>0 fails in every
run ever (26 acted PM trades at base 0.245 in 3sym) — hard blocker; (4) gate ceiling stays
18/21; (5) re-gate nuance documented honestly: promoted baseline `pool-w30-3sym-m12-vf8-s20-mon-auto-ma20`
re-gates at **16/21** on the current `--oos` path vs ROUND25's 18/21 (same run id, recompute-path
differences) — promotion stands; (6) calibrated-variant candidate
`pool-w36-3sym-shrink-mon-ma20-s15` (ECE pass + CI>0, n=265) framed as an **owner decision**
vs the promoted baseline (n=318, CIlo +0.045R, ECE 0.0698). 4 W36 run rows appended to
`docs/analysis/run-metrics.csv` (132 → 136), 4 metrics files copied to `evals/` (139 → 143),
dashboard `metrics.json` ledger 64 → 68 + W36 wave (15 → 16, schema unchanged vs
`dashboard/lib/metrics.ts`). W37 plan: 5sym/6sym pools at s15/s20 shrink-mon for n≥300.

## ROUND26 council readout — W35: shrink-Mondrian verdict + pkz rejection + HF full bundle — 2026-12-18 — branch `fix/round26`
Docs-only round: `docs/council/ROUND26_W35.md` (W35 pooled wave, 5 runs, PR #75
`ShrinkCalibrator` val-only 5-fold CV w in 0.6..1.0 + `PerKillzoneGBMs`; PR #74 full advisor
bundle in HF `model.pkl` re-pushed @ `b80baff`, `advise_bars` verified acting on 40 tier-A
live yfinance ES 1m rows without reconstruction; PR #76 CI fixes; PR #77 dashboard docs).
Gate v2 excl-London `--oos` re-run in this worktree (byte-identical to wave-time outputs):
`pool-w35-3sym-shrink-mon` **17/21** (ECE 0.0513 miss, n=287, pooled CI **+0.021 PASS**, AM
+0.275 ci +0.034, PM +0.238 ci −0.535, PBO 0.008, DSR 0.9998); `pool-w35-4sym-shrink-mon`
**17/21** (ECE **0.0464 PASS**, n=300 PASS, pooled CI −0.0015 FAIL, AM ci −0.005);
`pool-w35-4sym-shrink` (global) 17/21 (pooled picks w=1.0, no-op, ECE 0.0501);
`pool-w35-4sym-monauto-pkz` **10/21** (PM −0.205, PBO 0.105, DSR 0.884 — per-kz GBMs
REJECTED); `pool-w35-4sym-shrink-mon-pkz` 12/21 (PM −0.113, rejected too). Verdicts: (1)
ECE blocker SOLVED honestly by val-selected shrink+Mondrian (per-kz w AM 0.90 / PM 0.85 /
London 1.0, pooled w=1.0 — OOS ECE 0.0698 → 0.0464); (2) the two remaining blockers now split
across runs (3sym keeps CI>0 but ECE/n miss; 4sym passes ECE/n but CI flips negative — shrink
flattens probas, same failure mode as global Platt); (3) PM per-kz ci>0 unsolved in every run
ever (~150 PM trades, base 0.245) — documented hard blocker; (4) gate ceiling stays 18/21
(promoted `pool-w30-3sym-m12-vf8-s20-mon-auto-ma20`); (5) HF model.pkl self-contained.
5 W35 run rows appended to `docs/analysis/run-metrics.csv` (127 → 132), 5 metrics files
copied to `evals/` (134 → 139), dashboard `metrics.json` ledger 59 → 64 + W35 wave
(14 → 15, schema unchanged). W36 plan in flight: 3sym/4sym shrink-mon × ma15/ma20 ×
s15/s20 to combine ECE pass + n≥300 + CI>0 in one run.

## ROUND25 council readout — FINAL wave + promotion — 2026-12-18 — branch `fix/round25`
Docs-only round: `docs/council/ROUND25_W33-W34_FINAL.md` (W33+W34 pooled waves, 8 runs, all with
PR #63 `--mondrian-pthresh`; W33 best `pool-w33-4sym-monauto-ma20-mp` 18/21, n=305, net
+0.269R CIlo +0.044, AM +0.261 (ci +0.027), PM +0.365 (ci −0.550), PBO 0.006, DSR 0.9994, ECE
0.0690; W34 min-act 0.10: `pool-w34-4sym-platt-ma10-mp` 18/21 ECE 0.0476 PASS n=162,
`pool-w34-4sym-monauto-ma10-mp` 17/21 PM point +1.65R ci −0.21 n=207, s15+ma10 collapsed 12/21,
5sym SI cost trap 15/21) + final honest re-gate of the top-5 with PR #62+#65 (all **18/21**,
AM ci>0 in all five, PM ci<0 in all) + Holm matrix over the 44-run W21–W32 ledger in `evals/`
(no `--oos` → London included → conservative): **0/44 rejected at α=0.05**, best p=0.228
(`pool-w32-4sym-s15-monauto`), matrix PBO note OK, N=M=95 consistent for the 31 runs that log
it — matrix-mode caveat documented. **PROMOTION DECISION (owner-delegated):**
`pool-w30-3sym-m12-vf8-s20-mon-auto-ma20-9bf6dd1-20261218-062000` promoted as the working
baseline (AM/PM-only ES advisor per ADR-0010) — highest pooled CIlo +0.045R, n=318, PBO 0.011,
DSR 0.9996, breakeven 5.36R; honest caveats recorded: gate 18/21 (PM per-kz ci<0 at point
+0.361R, ECE 0.0698 vs 0.05 bar), Holm not rejected — `evals/baseline.json` stays PRE-FIX.
Owner-facing brief `docs/PROGRESS_BRIEF_2026-12-18.md` (W21→W34 arc tables, model card, does/
doesn't, remaining directions). 8 W33–W34 run rows appended to `docs/analysis/run-metrics.csv`
(119 → 127), 8 metrics files copied to `evals/pool-w3[34]*-metrics.json` (126 → 134). PR #65
(pooled cost-sweep CI aligned to event_time) is the code change in main this round.

## ROUND24 council readout — 2026-12-18 — branch `fix/round24`
Docs-only round: `docs/council/ROUND24_W31-W33.md` (W31+W32 pooled waves, 8 runs; W31 m08
mon-platt boundary ECE 0.0526–0.0530 still fail, mdl50 PM point +1.58R but ci_lo −1.04,
mdl100 collapsed 11/21, w32 s15 mon-auto 18/21 honest best with ECE 0.0835, w32 m00 global
platt the only ECE PASS 0.0474 with PM −0.236). PR #62 (per-kz bootstrap CI aligned to the
event-time axis in `scripts/eval_gate.py`) re-gates the best runs honestly: best is now
**18/21** (`pool-w30-3sym-m12-vf8-s20-mon-auto-ma20` PBO 0.011 net +0.264R n=318 DSR 0.9996,
`pool-w30-4sym-…-mon-auto-ma20` 18/21, `pool-w32-4sym-m12-vf8-s15-monauto-ma20` 18/21 PBO 0.013
net +0.249 n=325 DSR 0.9997) — AM ci_lo>0 in w30-3sym-mon-auto (+0.042), w32-s15-monauto
(+0.011), w26-m12-vf8-s20 (+0.052), but **PM ci_lo<0 in every run** (−0.45…−1.04); remaining
blockers = PM per-kz ci>0 + ECE≤0.05. PR #63 (`--mondrian-pthresh`, per-kz act threshold on the
pooled val tail, off by default, unit-tested) is the W33 lever on the PM blocker. 8 W31–W32
run rows appended to `docs/analysis/run-metrics.csv` (111 → 119), 8 metrics files copied to
`evals/pool-w3[12]*-metrics.json` (118 → 126). PRs #62 + #63 are the code changes in main this
round.

## ROUND23 council readout — 2026-12-18 — branch `fix/round23`
Docs-only round: `docs/council/ROUND23_W27-W30.md` (W27–W30 pooled waves, 16 runs; best
`pool-w30-3sym-m12-vf8-s20-mon-auto-ma20` 20/21, n=318 PASS, net +0.264R, AM +0.256 / PM
+0.361 both PASS, PBO 0.011, DSR 0.9996 — gate v2 now blocked on ece<=0.05 alone;
ECE-vs-PM tradeoff precisely mapped [platt ECE 0.047–0.053 but PM<0 at margin≥0.08, auto
ECE 0.063–0.070 with PM>0, Mondrian did not fix ECE, mon-platt-m05 closest 0.0526];
reliability-curve diagnosis [low bins under-confident, top bin conf 0.952 vs acc 0.782,
per-kz base rates AM 0.56 / London 0.51 / PM 0.245]; n≥300 solved via 4sym pool 330–332 and
3sym platt-m05 318/359; W31 in flight), 16 W27–W30 run rows appended to
`docs/analysis/run-metrics.csv` (95 → 111), 16 metrics files copied to
`evals/pool-w2[789|30]*-metrics.json` (102 → 118). PR #60 (Mondrian per-killzone
calibration + `--cal-mondrian`, `fit_group_calibrators` + unit test
`test_group_calibrators_roundtrip`) is the only code change in main this round.

## ROUND22 council readout — 2026-12-18 — branch `fix/round22`
Docs-only round: `docs/council/ROUND22_W25-W27.md` (W25+W26 pooled waves; best
`pool-w26-3sym-plain-m12-vf8-s20` 19/21 net +0.313R PBO 0.007 DSR 0.9998 — gate v2 now
blocked only on n_trades>=300 and ece<=0.05; W27 in flight), 7 W25–W26 run rows appended
to `docs/analysis/run-metrics.csv` (88 → 95), 7 metrics files copied to
`evals/pool-w2[56]*-metrics.json` (94 → 101). PR #58 (`--cal-method {isotonic,platt,auto}`
passthrough on the Modal entrypoint, ECE gate arm) is the only code change in main this
round.

## ROUND21 council readout — 2026-12-17 — branch `fix/round21`
Docs-only round: `docs/council/ROUND21_W22-W25.md` (W21–W24 pooled waves; W25 in flight),
13 W21–W24 run rows appended to `docs/analysis/run-metrics.csv` (75 → 88), 13 metrics files
copied to `evals/pool-w2[1-4]*-metrics.json` (81 → 94). PR #56 (pool filenames carry the
symbol-set token) is the only code change in main this round.

## W20 spec-driven levers code PR — 2026-12-17 — branch `fix/w20-impl` (ADR-0015)
Implements the owner-supplied ICT SB validation spec
(`docs/research/inbox/ict-sb-validation-spec-2026-12-17.md`). **All new axes are off by
default — default `labels_<symbol>.parquet`, cost sweeps and gate output are byte-identical**
(regression-tested).
- **Killzone control (spec Part C-2)**: new `kzall` label variant (all-day, `killzone=None`)
  + new eval module `src/sbdrl/eval/kz_control.py` + Modal CPU job `--job kz-control
  --run-id X --symbol Y`: joins the all-day `labels_<SYM>_kzall.parquet` to the run's OOS
  parquet by `event_time`, splits acts into INSIDE vs OUTSIDE SB-window arms (NY time of day
  03-04/10-11/14-15, IANA tz), gate-style metrics per arm (cost sweep at the run's realistic
  per-kz cost + day-block CIs). Writes `artifacts/oos_predictions_kz_{inside,outside}.parquet`
  (gate via `--oos`), `artifacts/kz_control_summary.json`, and a `kz_control` section in
  `metrics.json` (existing keys untouched).
- **9:30-gap claim (spec Part A/B-3/C-1)**: new `src/sbdrl/eval/gap930.py` + Modal CPU job
  `--job gap930 --symbol ES`: per NY session `gap = open(09:30) − prev NY session last bar
  close` (documented settlement choice), CE = 50% of gap, "touched by 10:00 NY" hit-rate per
  "large" threshold (top-quartile |gap|; |gap| ≥ k·ATR(14), k ∈ {0.25, 0.5, 1.0}) with Wilson
  95% CI + the ~70% claim verdict → `runs/gap930_<SYM>.json`. Pure claim validation — no
  trading, no labels, no model.
- **`dolrange` label axis (spec 2.2)**: `ConfluenceConfig.min_dol_range_pts` +
  `dol_range_pool` ("day"/"week") + new causal features `dol_range_day_pts` /
  `dol_range_week_pts` (`features/ict_ext.add_dol_map`, completed periods only) — the DOL
  **pool range** ≥ k points (10 pts ES = 40 ticks), NOT the entry-to-DoL distance (the W16
  `mindol` axis tested the wrong quantity and failed). Suffixes `dr10`/`drw10` + extra_combos
  `w45_slsweep_tpdol_dr10` / `w60_slsweep_tpdol_dr10` under the filter lever
  (`--job features --variants`).
- **FVG invalidation + entry mechanics (spec 2.3 / Part A)**: `ConfluenceConfig.fvg_invalidate`
  (`none` default | `wick` | `bodyclose` — bodies must respect the FVG boundary, wicks may
  pierce; suffixes `fvgwick`/`fvgbody`, entry lever); entry modes `tick<n>` (limit at FVG edge
  + n·`tick_size_pts` toward price, suffix `etick<n>`) and `ote62`/`ote705`/`ote79` (fib
  retracement of the displacement swing, OTE window 08:30-11:00 NY masks events outside;
  suffixes `ote62`/`ote705`/`ote79`).
- **Fill-probability haircut (spec Part B-7)**: `p_fill` in `sbdrl.eval.costs`
  (`apply_cost_R` / `cost_sweep` / `cost_sweep_with_ci`) — EV haircut `strat = p_fill·(net)` on
  retrace/limit fills; scalar or per-event Series; default None/1.0 = byte-identical. Gate
  flag `--fill-prob P` applies it on the `--oos` recompute path (sweep rows, per-kz CIs, sized
  advisory, per_year/oos_trading gross) and stamps `fill_prob`.
- **ADR-0015** (`docs/adrs/0015-w20-spec-driven-levers.md`) + docs: strategy.md spec
  cross-ref, evaluation.md W20 jobs contract (`kz_control` section, `gap930_<SYM>.json`,
  `--fill-prob`), features.md `dol_range_*` columns + W20 variant axes, plans/W18.md W20
  checkbox.
- Tests: new `tests/test_w20.py` (20 tests: suffix round-trips, tick/OTE/body-close/dolrange/
  kzall known answers, filter-lever gating, future-mutation no-lookahead over all W20 axes,
  `p_fill` byte-identical default + haircuts, gate `--fill-prob` (1.0 identical / 0.5 halved /
  invalid rejected), kz_control arms + parquets + metrics merge, gap930 table/thresholds/
  Wilson CI/JSON, `dol_range_*` causality, Modal wiring); `tests/test_labels.py` constants
  updated for the new matrix cells (59 keys with window/entry levers on; dr cells need the
  filter lever). No Modal jobs run by this PR.

## W19 pooled multi-symbol code PR — 2026-12-17 — branch `fix/w19-impl` (ADR-0014)
- **Pooled multi-symbol training (W18 §4.1, pre-registered; ROUND19 §5.1)** — one pooled GBM on
  ES + NAS100USD with a `symbol` one-hot, aimed at the gate v2 `n_trades ≥ 300` excl-London gap
  (best today: NAS n=50 / ES n=154):
  - new `src/sbdrl/pool.py::build_pool` + Modal CPU job `--job features-pool --symbols
    ES,NAS100USD[,NQ] [--label-suffix w45_slsweep_tpdol]` (`modal_app/app.py`): reads
    `processed/features_<SYM>.parquet` + `labels_<SYM>[_<suffix>].parquet` per symbol, writes
    `processed/features_pool[_<suffix>].parquet` + `labels_pool[_<suffix>].parquet` (symbol
    column + `sym_<SYM>` one-hots on features, `symbol` on labels) and
    `runs/features_label_summary_POOL.json` with the per-symbol cost models merged under each
    symbol. Asserts: UTC-only indexes (no tz mixing), identical per-symbol columns, no NaN
    mixing, one-hot sums to 1.
  - `src/sbdrl/train.py`: pooled frames align on `(event_time, symbol)` (index has duplicates
    across symbols) — `load_event_dataset` pooled branch + positional meta access
    (`killzone_array_pos`); `DROP_COLS` gains raw `symbol` (the `sym_*` one-hots are kept as the
    symbol signal); oos parquet gains a `symbol` column iff pooled (single-symbol artifacts
    byte-identical); `config.json` records the `symbols` list. Train: `--symbol POOL
    --features-file features_pool_….parquet --labels-file labels_pool_….parquet`.
  - pooled cost model at the gate: `sbdrl.eval.costs` gains `is_pooled_cost_model` /
    `pooled_cost_R_map` / `symbol_killzone_cost_series` and `cost_sweep[_with_ci]` accept
    `symbol=` + `cost_R_by_symbol_killzone=` (per-row cost `pool[symbol][killzone]`; grid values
    stay multipliers; `cost_R_map` returns `{}` for pooled models so single-symbol is unchanged);
    `scripts/eval_gate.py` v2 `--oos` on a pooled run recomputes sweep + per-kz CI + sized advisory
    with per-row (symbol, killzone) costs, and the eval job with `--symbol POOL` copies the merged
    model into `metrics.json["cost_model"]`.
  - **ADR-0014** (`docs/adrs/0014-pooled-multisymbol.md`): decision, alternatives (per-symbol
    models — failed W14/W15 fold starvation; buying data — declined), risks (regime differences
    across symbols; no one-hot leakage — symbol is static), tests.
  - Tests: new `tests/test_pool.py` (19 tests — pool build alignment/one-hots/no-NaN/tz asserts,
    duplicate event times across symbols, cost pooling known answers, gate on a synthetic pooled
    oos parquet, train smoke on a tiny pool, single-symbol byte-identical check, future-mutation
    leak on the pooled frame). Docs: `docs/data.md` §pooled, `docs/evaluation.md` pool cost
    contract, `docs/plans/W18.md` §4 item 1 checked. No Modal jobs run by this PR.

## Research paper — 2026-12-17 — branch `fix/paper`
- **New `docs/council/RESEARCH_PAPER_2026-12-17.md`** (linked from `docs/index.md`): full research-paper
  writeup of the 18 waves (W1–W18) on the ICT Silver Bullet ML advisor — GBM + isotonic/Mondrian
  conformal + anchored WFO/purged-embargoed CV + gate v2 (21 checks) on free HF data
  (`h0d4r1/SPX@283f84c`, `syncster-data/historical-market-data@eff0dac5`). Champions: ES
  w45tpdol htfoff (+0.146R net excl-London, AM+PM positive, PBO 0.075, gate 8/21) and NAS100USD
  w60tpdol-loose (+0.818R net, AM +1.027, PBO 0.392, gate 8/21); no run passes gate v2 yet
  (n<300, NAS PBO, DSR). Every number cited to `evals/*.json`, `runs/*-metrics.json`,
  `docs/analysis/run-metrics.csv`, `docs/council/ROUND*.md`. Docs-only change.

## W16 code PR — 2026-12-17 — branch `fix/w16-impl` (ADR-0013)
- **HTF/session reference features (W16 idea 2)**: new `src/sbdrl/features/htf.py`
  (`add_htf_ref_features`) — last-3-sessions OHLC distances (`htf_dist_sess_{open,high,low}_{1,2,3}_atr`),
  `htf_range_3sess_atr`, weekly open + prev-3-weeks H/L (`htf_dist_week_open_atr`,
  `htf_dist_w3_{high,low}_atr`), monthly open (`htf_dist_month_open_atr`); all `htf_`-prefixed,
  ATR-scaled, completed periods only (session frame = `session_segments`, week/month in
  America/New_York per ADR-0003), wired in `pipeline.build_features` behind
  `FeatureConfig.enable_htf_ref_features` (default ON). Raw levels go to `train.DROP_COLS`;
  the features on/off arm is the new train-side `--extra-drop-cols` prefix drop
  (`select_feature_cols(df, extra_drop_cols=("htf_",))`, recorded in `config.json`), so no
  second features run is needed. Nothing volume-based -> SPX `Volume=0` unaffected. Tests:
  session/week/month known answers incl. DST week flips, future-mutation through
  `build_features` (volume on/off), DROP_COLS/prefix-drop tests.
- **1h TS-bias filter layer (W16 idea 1)**: new `src/sbdrl/eval/ts_bias.py` —
  `resample_1h_ny` (NY-hour-aligned 1h bars resampled from the 1m frame on the tz-aware NY
  index, empty bins dropped, stored UTC; DST handled by the IANA tz), `adf_kpss_d`,
  `fit_arima_grid` (ARIMA(p,d,q), p,q in {0,1,2}, min AIC / BIC tie-break, pinned
  statsmodels), `garch11_mle` (reuses `ts_filters.garch11_fit_predict` + its NLL for the
  AIC) vs `egarch11_mle` (hand-rolled, pinned scipy) by AIC, `har_rv_fc` (HAR(1,5,22)),
  `expanding_bias_table` (refit every 5 sessions, <= 500-block expanding windows, fits on blocks
  strictly before the refit block), `merge_bias_causal` (shift(1) + merge_asof — the
  `add_htf_context` contract) producing `h1_bias` / `h1_bias_conf` / `h1_vol_regime` on the
  1m frame, and `apply_arms` (none/same/opp + mindol arms on the frozen OOS act rule,
  ADR-0002 filter-only). New Modal CPU jobs `--job ts-bias --symbol ES` (writes
  `features_<sym>_h1.parquet`, `ts_bias_1h_<sym>.parquet`, summary; TRAIN_IMAGE because
  statsmodels is pinned in image-train) and `--job ts-arms --run-id <id>` (writes
  `oos_predictions_bias_<arm>.parquet` / `oos_predictions_mindol<k>_bias_<arm>.parquet` +
  `ts_arms_summary.json`, merges a `ts_arms` section into metrics.json). Train branch gains
  `--extra-drop-cols`. `ts_filters.py` / `meta.py` untouched. Tests: `tests/test_ts_bias.py`
  (DST known answers, AR/ARCH known answers, 1h-granularity future-mutation, shift(1) merge
  known answer, arm row counts, run drivers).
- **`mindol` label axis (W16 idea 3)**: `ConfluenceConfig.min_dol_r` (default 0 = off) drops
  events whose opposing-DoL distance at entry (`dist_dol_*_R`, entry-time only) < k;
  `VariantSpec`/`VariantCombo.min_dol_r` + suffix token `mdol<r*10>` (e.g. `mdol20`) +
  `VariantsConfig.enable_filter_variants` (default off; `--variants` /
  `SBDRL_VARIANTS=all|filter` turns it on) + 3 new `extra_combos`
  (`w45_slsweep_tpdol_mdol20`, `w60_slsweep_tpdolr_mdol20`, `w60_tp15_slsweep_tpdolr_mdol20`).
  Default runs stay byte-compatible (`labels_<sym>.parquet` only). W16 evaluates mindol
  eval-side via the ts-arms `mindol<k>` arms (zero GPU); the label variant exists for
  reproducible W17 retrains. Tests: suffix round-trip + matrix cells, mindol drop known
  answers, future-mutation over the mdol suffixes.

## W15b code PR — 2026-12-17 — branch `fix/w15b-impl` (ADR-0012)
- **ts-eval (W15-b2)**: new `src/sbdrl/eval/ts_filters.py` — expanding pre-event GARCH(1,1)
  (`scipy.optimize` MLE), ARIMA(1,0,1) (CSS) and 2-state Gaussian HMM (numpy Baum-Welch) filters
  at confluence events only, all fits on bars strictly before the event (future-mutation tested);
  new Modal CPU job `--job ts-eval --run-id <id> --symbol ES` (BASE_IMAGE, 1800 s) writes
  `artifacts/ts_filters.parquet` + `artifacts/ts_eval_summary.json` and merges a `ts_eval`
  section into the run's `metrics.json` (per-killzone precision/expectancy of "TS filter AND GBM
  act" vs "GBM act only", no existing keys touched). No new image deps (`scipy>=1.11` now declared
  in `requirements.txt`; scipy already pinned in `requirements-modal.txt` image-base).
- **meta-train (W15-b1)**: new `src/sbdrl/meta.py` — ADR-0002-compliant PPO (Discrete
  {abstain, 0.5R, 1R, 2R}) / discrete-SAC meta-labeler implemented from scratch in numpy (no
  sb3/torch pin added; TRAIN_IMAGE reused) on the frozen per-fold GBM signals of an existing run
  (`--run-id`): train blocks replayed through `/models/<exp>/model.pkl`, expanding calibrator +
  pooled Mondrian conformal refit, state `[p_cal, set size, cost_R, kz one-hot, dist_dol_R]`,
  reward = net R after cost (abstain 0), sizes clipped to `[0, cap_R]`; trained on train folds
  only, evaluated on the OOS acted set (meta never originates a trade). New Modal GPU job
  `--job meta-train --run-id <id> --algo {ppo,sac} --gpu L40S` (4 h cap) writes
  `runs/<run_id>-meta-<algo>/` (gate-compatible oos parquet with `act`/`pos`/`size`/
  `meta_action`) + `meta_metrics` section in the base run's `metrics.json`.
- Tests: `tests/test_ts_filters.py` (known answers, future-mutation causality, comparison math,
  run merge), `tests/test_meta.py` (reward/cost accounting, sizing bounds [0, cap], PPO/SAC
  smoke, replay + e2e meta-train on a synthetic run).

## W15a code PR — 2026-12-17 — branch `fix/w15a-impl` (ADR-0011)
- **Labels/variants (W15-a1)**: new capped-DoL TP mode `tp_mode="dol_r"` (`"dol_cap"` alias;
  TP = min(DoL, `tp_r`·R), `tp_source="dol_r"` + `ret_R == tp_r` exactly when capped; suffix
  token `tpdolr`); `VariantsConfig.tp_rs` gains 1.0, `tp_modes` gains `"dol_r"`, and 11 new
  `extra_combos` = the 12-cell TP:SL sweep matrix (`tp_r {1.0,1.5,2.0} × window {45,60} × exit
  {slsweep, slsweep+dol_r}`) — emitted by `features --variants` with no Modal change
  (54-cell matrix now; default runs unchanged).
- **Sizing (W15-a3, eval-side only)**: new `src/sbdrl/eval/sizing.py`
  (`fixed_fractional`, `half_kelly_from_val_tails` — fit on pooled purged val tails only, cap
  5R, min 0 — `sized_pnl_R`); optional `size=` kwarg on `eval.backtest.run_backtest` and
  `train.strategy_pnl_R` (`size=None` byte-identical to before, regression-tested);
  `train_advisor(sizing="none"|"fixed"|"half_kelly")` writes a causal `size` column into
  `oos_predictions.parquet` + `metrics.json["sizing"]/["oos_trading_sized"]`;
  `scripts/eval_gate.py --oos` recomputes the sized advisory (`pos*size`) under
  `cost_sweep_sized`/`oos_trading_sized` — gated rows and thresholds unchanged.
- **Features (W15-a4/f)**: 5 new causal microstructure groups — session-anchored VWAP dev in
  ATR (`vwap_session_dev_atr`, typical-price fallback when Volume=0), volume-profile POC +
  session volume percentile (`poc_dist_atr`, `vol_pctile_session`, volume-gated), overnight
  range/gap in ATR vs the previous completed session (`add_overnight_features`), Parkinson +
  Garman-Klass range vol (`parkinson_vol_20`, `gk_vol_20`), OFI slope + signed volume +
  ret skew/kurt (`ofi_slope_20`, `signed_vol_20`, `ret_skew_60`, `ret_kurt_60`). Volume-based
  ones auto-skip when Volume=0 (SPX). All covered by future-mutation leak tests.
- Tests: `tests/test_labels.py` (54-cell matrix round-trip + dol_r known answers + leak),
  `tests/test_sizing.py` (new), `tests/test_features.py` (known answers + leak on/off volume).

## [0.1.0] — 2026-03-30 — Groundwork
- Repo restructured: legacy scripts/notebooks/app removed from the tree (kept in **git history** only —
  recover via `git checkout <pre-groundwork-sha> -- archive/legacy/`; learnings captured in
  `docs/research/inbox/` + `docs/council/`, so removing them simplified CI/gitleaks with no context loss);
  new `src/sbdrl/` package
  (config, data, features, labels, models, eval, CLI), `modal_app/`, `tests/`, `docs/`.
- **Pushed to GitHub:** `main` + `feat/groundwork-v2`, PR #1 opened (CI running). Local history had a
  stray committed `venv/` (1 GB TF `.so`) that blocked any push to the empty remote; stripped with
  git-filter-repo (largest blob now 8 MB; current tree has no binaries).
- **Source tz validated:** CSV `Time` is America/New_York (vol-by-NY-hour peaks 8–17, peak 17:00) —
  killzones aligned (see `docs/data.md`).
- **Week-1 EDA on Modal OK** (`docs/council/ROUND2_EDA.md`): 3,497,069 bars 2010–2023 ingested to the
  `sbdrl-data` volume; killzone counts SB_London 176k / SB_AM 182k / SB_PM 170k; ephemeral Modal
  ingest+eda verified (artifacts on `sbdrl-runs`, pulled to `runs/eda/`).
- **Week-2 labels on full data** (`docs/council/ROUND3_LABELS.md`): fixed liquidity pools to prior-day H/L
  (all-time running extreme starved one direction); windowed confluence (60) → **3,912 events**, balanced
  (−2113/+1799), SB_AM 2077; triple-barrier labels 32.5% win, mean_ret_R −0.024 (raw confluence ≈ breakeven).
- **Week-3 GBM baseline** (`docs/council/ROUND4_BASELINE.md`): LightGBM P(win) under 131-fold anchored WFO +
  purged/embargoed folds + isotonic + conformal; OOS PR-AUC 0.318 (< base 0.325, no ranking edge yet),
  acted 918/3912 trades, expectancy +0.033R/trade, cum_R +29.9R, DSR≈1.0; R-multiple metrics + checkpoint/resume.
- HF `h0d4r1/SPX` is the primary data source; UTC-internal, IANA-tz NY killzones (ADR-0001, 0003).
- Decision: supervised GBM signals, not DRL (ADR-0002); confidence via calibration + conformal
  (ADR-0005); walk-forward eval + PBO/DSR (ADR-0007).
- Ephemeral Modal compute + Volumes (ADR-0004); run/model versioning on HF Hub (ADR-0006).
- **Checkpoint/resume for long runs** (`models/checkpoint.py`, `modal run ... --resume`): checkpoint to
  `/models/<exp>/checkpoint_latest.pkl` + `metrics.jsonl` append, so overruns can be stopped and resumed
  (owner rule 2026-03-30). Modal images now ship the `sbdrl` package (`add_local_dir ./src`).
- CI skeleton `pr.yml`, pre-commit, pre-push guard, ADRs 0001–0008, docs set, council ROUND1.
- Tests: data schema/DST, killzone alignment, FVG/MSS known-answer, triple-barrier no-lookahead,
  backtest shift, eval splits. Owner decisions recorded in `docs/council/ROUND1_GROUNDWORK.md`.

## 2026-12-18 — showcase dashboard live
- Railway `sbdrl-dashboard-production.up.railway.app` (Next.js, PRs #69-#72, #74, #76); Modal live endpoint `ciforicraf-ai--live-signals.us-east.modal.run` (PR #68); zero-shot transfer page US30USD/GC $10k sim (PR #73, no transfer edge — honest negative); full advisor bundle in model.pkl (PR #74); docs/dashboard.md.
