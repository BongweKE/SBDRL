# Council Review — Model & Evaluation (2026-03-30)

**Reviewer role:** Model & evaluation reviewer
**Scope:** `runs/metrics_gbm_v2.json` (gbm-baseline, 131 anchored WFO folds, 3,912 confluence events, 45 features), `src/sbdrl/train.py`, `src/sbdrl/eval/{metrics,walkforward,backtest}.py`, `src/sbdrl/models/{baseline,calibration,registry,checkpoint}.py`, `src/sbdrl/labels.py`, `docs/models.md`, `docs/evaluation.md`, `docs/council/ROUND4_BASELINE.md`, `docs/adrs/0007`, `evals/baseline.json`
**Branch:** feat/groundwork-v2 (PR #1, CI green)

## Verdict

**NOT yet a trustworthy claim. No ranking edge is demonstrated, and the headline trading numbers (+0.033R expectancy, +29.9R, 918 trades) are not produced by the advisor's own act rule and are corrupted by a sign error on short trades.** The evaluation machinery (anchored walk-forward, purged/embargoed folds, run artifacts, checkpoint/resume) is genuinely good and matches ADR-0007 — the problem is that the required overfitting diagnostics (PBO via CPCV, honest DSR) were never computed, the cost model is a toy, and three concrete bugs invalidate the reported P&L. Details and file:line pointers below; week-4/5 plan at the end.

---

## 1. What the run actually shows (evidence)

From `runs/metrics_gbm_v2.json` plus my own fold-level recomputation of the same file:

| Quantity | Value | Read |
|---|---|---|
| Pooled OOS PR-AUC | 0.318 vs base rate 0.3254 | **below base → no ranking edge** |
| Pooled OOS Brier | 0.3186 | **worse than a constant base-rate predictor** (0.3254·0.6746 = 0.2195) |
| ECE / MCC | 0.273 / −0.010 | badly calibrated; MCC is also computed with a label bug (F4) |
| Per-fold PR-AUC | mean 0.354, median 0.343, range 0.183–0.615; 80/131 folds > 0.325 | high variance = noise; pooled < base because fold size / per-fold base-rate weighting (F5) |
| Aggregate trading (act = p≥0.5 **only**) | 918 trades, cum_R +29.9, hit 0.521, payoff 0.967, expectancy +0.0326, maxDD −28R | see F1/F2 — this is not the advisor's act rule and shorts are sign-flipped |
| Per-fold trading (act = conformal singleton **and** p≥0.5) | only **2 of 131 folds** acted (folds 28, 29), **20 trades, cum_R −8.0R**, mean act_rate 0.008 | the rule the docs describe actually fires almost never and loses |
| DSR | ~1.0 | artifact of misapplied formula (F6) |
| PBO | **absent** | `pbo_from_returns` exists (`eval/metrics.py:137-155`) but is never called from `train.py`, and the implementation is a placeholder half-split, not CPCV |
| cal_brier per fold | 0.0 in 129/131 folds | proves isotonic calibration is scored on its own fit data (in-sample), i.e. leakage (F3) |
| per-killzone | PR-AUC London 0.329 / AM 0.315 / PM 0.322 — classification only | no per-killzone **trading** metrics exist (F9) |

Breakeven cost check: gross cum_R ≈ 29.908 + 918·1e-4 ≈ 30.0R over 918 trades → **the result flips negative at ≈0.033R cost per trade**. Any realistic spread+slippage on 1-min SPX (SL = 1 ATR) is well above that.

## 2. Critical findings (file:line)

**F1 — Sign error on short trades in the reported P&L.** `train.py:168` and `train.py:196` compute `strat = pos * ret_R − cost·|pos|` with `pos = direction ∈ {−1,+1}`. But `ret_R` in `labels.py:106-112` is *trade-outcome-signed* (+2.0 on TP, −1.0 on SL, **regardless of direction**), confirmed by `runs/label_summary.json` (`mean_ret_R = −0.02377 = (1273·2 − 2639·1)/3912` exactly, and `label_distribution` has no zeros). So every acted **short** has its P&L inverted. Corroboration from the artifact itself: with ret_R ∈ {+2, −1} and correct signs, `payoff_ratio` would be exactly 2.0; the reported 0.967 is only possible because short wins/losses are flipped. The headline +29.9R is therefore not a real number.

**F2 — The aggregate act rule ≠ the per-fold act rule.** Per fold, `train.py:162-164` acts only when `sets.sum(axis=1)==1 & proba>=0.5` (conformal singleton + threshold) → 20 trades, −8R over 131 folds. The aggregate headline (`train.py:195-196`) uses only `p >= 0.5` → 918 trades, +29.9R. ROUND4's "acted 918 trades, expectancy +0.033R … abstention works (conformal singleton + p≥0.5)" conflates the two; under the documented act rule the strategy barely trades and is negative. Also note the conformal set is degenerate: `train.py:152,156` give the flat class 1e-6 mass, so the "3-class" set is effectively binary (see `models/calibration.py:68-72`), and the threshold `proba>=0.5` plus singleton reduces to a max-prob cutoff that fires in ~0.8% of events.

**F3 — Calibration/conformal are fit on in-sample predictions.** `train.py:141-148`: the model is fit on the **full** training block (`_fit_lgbm(Xtr, ytr)`, L142) and then "calibrated" on `Xtr.iloc[cal_idx]` (L146) — a subset of its own training data. `cal_brier = 0.0` in 129/131 folds is the fingerprint of isotonic scored on its own fit points. Additionally `proba3_cal` uses the *calibrated* proba (L152) while `proba3_te` uses the *raw* proba (L156), so the conformal quantile is applied to a different distribution than it was computed on. The purged `_cal_train_idx` is computed and then discarded (L141).

**F4 — MCC is computed against mismatched label sets.** `eval/metrics.py:31-33`: for 1-D proba, `y_pred = (p>0.5)*2−1 ∈ {−1,1}` while `y_true ∈ {0,1}`; sklearn builds the confusion matrix over the union {−1,0,1}, so a true loss (0) predicted as "short" (−1) counts as a wrong *class*. MCC −0.010 is meaningless; should be `(p>0.5).astype(int)` vs `y_bin`.

**F5 — Overlapping test windows; folds are not independent.** `eval/walkforward.py:24-38` uses step 30d < test 90d, so each event appears in up to 3 test windows; `train.py:159` `oos_proba[te_mask] = proba` lets the last writer win instead of averaging. Fold rows therefore double-count events in any sum, and 131 folds must not be used as 131 independent "trials" (see F6). Embargo is applied in *event-index* units (`purged_embargoed_folds(len(Xtr), embargo=60)`, `train.py:140`) — conservative in time (events are sparse), so no leakage, but the unit semantics (60 events ≠ 60 bars) should be documented.

**F6 — DSR is misapplied; PBO missing.** `train.py:213-219` calls `deflated_sharpe(sharpe_per_trade=0.711, n_trials=131, n_obs=918)`. Two errors: (a) the input "Sharpe" is `mean/std·√n_trades` (`metrics.py:74`), a per-trade statistic, not a time-annualized Sharpe of the equity curve — DSR's `n_obs` must be return observations (bars), and with ~70 trades/yr the annualized SR is ≈0.2, not 0.71; (b) `n_trials` should be the number of *strategy configurations searched* (thresholds/alphas/models tried), not overlapping WFO folds. The result Φ(0.711/√((1+0.5·0.711²)/918)) = Φ(19.2) ≈ 1.0 is pure artifact. `pbo_from_returns` (`metrics.py:137-155`) is never called and is a placeholder (splits each curve in half), not CPCV.

**F7 — Cost model is a toy and inconsistent with the documented backtest.** `train.py:99,168,196` uses flat `cost=1e-4` per `|pos|` per event; the documented protocol (`docs/evaluation.md`, `eval/backtest.py:22-24`) is execution at t+1 on 1-min bars with cost per `|Δposition|` — and `run_backtest` is **never called** by `train.py`. Breakeven is ≈0.033R/trade (above); at a realistic 0.05–0.1R spread+slippage, cum_R goes to −16R to −62R.

**F8 — Target is degenerate as implemented.** `train.py:64` binarizes `label==1`; since `label==0` (vertical barrier) **never occurs** in the data (`runs/label_summary.json`: only ±1), the triple barrier has collapsed to a pure TP/SL flip and `ret_R ∈ {−1,+2}` exactly — binary win/loss carries all of ret_R's information *in this configuration*. The informative targets are path-based and already available in `labels.py` (`mfe_R`, `mae_R`, `bars_held`): e.g. P(DoL reached within N bars) ≈ `mfe_R ≥ 1R` within N bars, or P(clean trade) = `mae_R > −0.5`. Also, sample-weighting by label uniqueness promised in `docs/models.md` is not implemented in `_fit_lgbm` (`train.py:72-81`).

**F9 — Auditability gaps.** `train.py:222-227` saves only aggregate `metrics.json` + `model.pkl` — no per-event OOS prediction frame, so F1/F2 are invisible from artifacts (I had to infer the sign bug from `payoff_ratio ≠ 2.0`). `evals/baseline.json` still has `"model": null, "metrics": {}` → the CI model-eval gate (`docs/ci-cd.md`, ADR-0007) is currently vacuous. The run id `gbm-baseline-nogit-…` shows `git_sha_short()` fell back to "nogit" on Modal (`models/registry.py:20-24`), and `metrics_gbm_v2.json` carries no `dataset_revision` (only `evals/baseline.json` pins `h0d4r1/SPX@283f84c…`).

**F10 — Docs/code drift.** `docs/models.md` + `models/baseline.py` describe a 3-class {short,flat,long} GBM; `train.py` trains a binary P(win) LGBM (a deliberate, defensible choice per ROUND4 point 6 — direction is known at the event — but the docs/ADR-0002 were not updated, and `GBMAdvisor` is dead code for this run).

## 3. Answers to the three review questions

**Q1 — Is the target right?** Keep **binary P(win | confluence event)** as the primary target: direction is known at the event, so predicting direction would leak (correctly avoided, `train.py:63-64`), and with the current 2R:1R barrier binary ≡ ret_R regression (F8). But add two auxiliary heads in week 4–5, because win/loss at a fixed barrier discards path information the labels already contain (`labels.py` `mfe_R`/`mae_R`/`bars_held`): (a) **"DoL reached within N bars"** — binarize `mfe_R ≥ 1R` within N bars (the strategy's actual thesis is that price reaches the draw on liquidity); (b) **ret_R regression** (LightGBM regressor) as a magnitude/sizing signal, robust if barriers later vary. Report all three OOS; act on the primary.

**Q2 — Is the act rule tuned?** No — it is hardcoded: `conformal_alpha=0.10` (`train.py:98`), `sets.sum(axis=1)==1 & proba>=0.5` (`train.py:164`), and the aggregate drops the singleton condition entirely (`train.py:195`). Leakage-free tuning protocol: inside each training block, split the purged train into **fit / cal / val** with embargo ≥ label horizon (e.g. from `purged_embargoed_folds(k=5)` use the union of the first 3 folds' train parts as fit, fold 4 test as cal, fold 5 test as val — today `_cal_train_idx` is discarded, `train.py:141`). Fit the GBM on **fit only**, isotonic + conformal quantile on **cal**, then grid-search `(alpha ∈ {0.05,0.10,0.15,0.20}, p_thresh ∈ {0.5,…,0.8})` on **val** with objective = **cost-aware expectancy_R on val** (not PR-AUC), using calibrated proba for the threshold. Apply the chosen (alpha, p_thresh) to the test window; log them per fold. Then refit on fit+cal+val for the next window's test. Also fix F3's calibrated-vs-raw mismatch by applying the same calibrated proba everywhere.

**Q3 — What is missing for a trustworthy claim?** (1) **PBO via real CPCV** over the per-event OOS prediction matrix across the tuned-config grid (replace `metrics.py:137-155`; 2025–26 consensus is that any positive backtest without PBO/DSR + trial count + costed OOS is weak evidence by default — López de Prado et al., CSCV/PBO/DSR line of work). (2) **Real cost/slippage**: run the documented `eval/backtest.py` path (t+1 execution, cost per |Δpos|) with spread+slippage in R, plus a cost-sensitivity sweep {0, 0.01, 0.033, 0.05, 0.1, 0.2}R and the breakeven cost. (3) **Honest DSR**: annualized Sharpe of the equity curve, `n_obs` = bars, `n_trials` = number of tuned configs (not the 131 overlapping folds). (4) **Per-killzone and per-year trading breakdowns**, not just classification. (5) Fix F1 (sign), F2 (act-rule consistency), F3 (calibration leakage), F4 (MCC). (6) Persist a per-event OOS artifact (`oos_predictions.parquet`: fold, y, proba_raw, proba_cal, conformal set, act, direction, ret_R, killzone) and pin `dataset_revision` + git sha in every `metrics.json`; wire `evals/baseline.json` so the CI gate actually bites.

## 4. Concrete week-4/5 eval changes (code-level)

**Week 4 (correctness first):**
1. Fix sign: in `train.py:168,196` use `strat = ret_R.where(acted) − cost·|pos|` (ret_R is already trade-signed, `labels.py:106-112`); add a unit test: short event with `label==1` must contribute +2R.
2. Unify act rule: `train.py:195` must apply the same `act` mask as `train.py:164`; report headline under the advisor rule, and a secondary "p≥thresh only" curve for comparison.
3. Fix calibration leakage: `train.py:141-148` — fit on the purged fit part, calibrate/conformal on the held-out cal slice; use calibrated proba for both the conformal set (L156) and the act threshold; compute `cal_brier` on held-out data only.
4. Fix MCC: `metrics.py:31-33` → `matthews_corrcoef(y_bin, (p>0.5).astype(int))`.
5. Save per-event OOS frame + config (threshold grid, chosen params per fold) to `runs/<run_id>/artifacts/` (`train.py:222` area, `models/registry.py:36-52`); add `dataset_revision` + git sha to `metrics.json` (`models/registry.py:20-24`, pass sha via env on Modal).
6. Implement the fit/cal/val purged split and threshold grid (Q2) in `train.py` around L136-164; make `step = test_size` an option in `anchored_walk_forward` (`walkforward.py:24`) for a non-overlapping primary protocol, or average predictions across covering windows instead of last-writer (L159).
7. Wire `evals/baseline.json` with the corrected numbers and make `pr.yml` compare on PR-AUC + cost-aware expectancy + PBO.

**Week 5 (overfitting & cost evidence):**
8. Implement real **CPCV → PBO**: build the T×N matrix of per-event OOS strategy returns for each config in the threshold/alpha grid, run combinatorial purged splits (embargo ≥ 60 bars in *time*), PBO = fraction of splits where best IS config has negative OOS Sharpe; replace `pbo_from_returns` (`metrics.py:137-155`). Report alongside DSR computed correctly (annualized SR, `n_trials` = #configs).
9. **Cost model**: route the event-level accounting through `eval/backtest.py` semantics (execute t+1, cost per |Δpos|) with a per-killzone spread/slippage table in R; emit `expectancy_R(cost)` sweep and breakeven cost in `metrics.json`.
10. **Label alternatives**: add DoL-within-N (`mfe_R≥1R`, N∈{15,30,60}) and ret_R regression heads in `train.py` (`load_event_dataset` already returns `mfe_R`/`ret_R`, L66); keep binary P(win) primary; add `sample_weight` by label uniqueness in `_fit_lgbm` (L72) per `docs/models.md`.
11. **Per-killzone/per-year trading metrics** in `metrics.json` (extend `train.py:201-210` to group `strat` by killzone and by year), plus reliability diagram data (ECE per bin) per killzone.
12. Feature ablation: drop any feature that only helps in-sample (per `docs/evaluation.md`); rerun WFO after week-4 ICT features (DoL distance, premium/discount, FVG mitigation) land.

## 5. Bottom line

The week-3 run honestly shows **no edge yet** (PR-AUC 0.318 < base 0.325; Brier worse than constant), which is fine for a 45-feature baseline — but the reported +0.033R/+29.9R cannot be believed until F1/F2 are fixed, the act rule is actually tuned on purged validation slices, PBO/DSR are computed correctly, and costs are modeled realistically (breakeven ≈0.033R/trade). The WFO/purged-folds/artifact machinery is solid; fix the four bugs, then run weeks 4–5 as above before any claim of edge.

*Evidence base: repo files as cited; 2026 external context: López de Prado et al. PBO/CSCV/DSR framework and 2025–26 literature on cost-sensitive conformal prediction / selective trading with abstention thresholds set by cost-implied breakeven (e.g., MDPI Applied Sciences 19(8):704, 2026, adaptive quantile thresholds for abstention under transaction costs).*
