# Council Review — Anti-overfitting / statistics (ROUND4 evidence audit)

- **Reviewer role:** anti-overfitting / statistics reviewer
- **Date:** 2026-03-30 · **Branch:** feat/groundwork-v2 (PR #1, CI green) · **Scope:** `docs/evaluation.md`, `docs/adrs/0007-walkforward-eval-protocol.md`, `docs/research/inbox/ml-research.md` §4–5, `runs/metrics_gbm_v2.json`, `docs/council/ROUND4_BASELINE.md`, `src/sbdrl/eval/metrics.py`, `src/sbdrl/train.py`, `src/sbdrl/eval/{walkforward,backtest}.py`, `src/sbdrl/features/*`, `src/sbdrl/labels.py`, `src/sbdrl/models/calibration.py`, `tests/`, `evals/baseline.json`

## Verdict

**NO EDGE as of 2026-03-30.** The ROUND4 read "PR-AUC 0.318 < base 0.325 ⇒ no ranking edge" is correct, and the headline `DSR ≈ 1.0` is an artifact, not evidence. Worse, the audit found **two genuine lookahead bugs in the feature detectors, a zero-embargo walk-forward boundary, an in-sample calibration/conformal leak, and a mismatch between the per-fold abstention rule and the aggregate trading rule** — so even the small +0.033R acted expectancy is not attributable to the advisor as specified. The WFO/purged-CV/backtest machinery is real and mostly well tested, but week 4 must fix the leaks below and run a real CPCV→PBO + corrected DSR + cost sweep before any "edge" claim.

---

## 1. Hard lookahead audit of the current pipeline

| Check (per `docs/evaluation.md` checklist) | Status | Evidence |
|---|---|---|
| Features use closed bars only | **PARTIAL — 2 leaks** | `detect_swings` (`src/sbdrl/features/ict.py:56-62`) places a pivot at bar `i` using the window `[i-swing_n, i+swing_n]`, i.e. **future bars up to `i+swing_n`**; `detect_mss` (`ict.py:70-79`) then `ffill()`s those pivots and fires at bar `t` — a pivot at `t-1` confirmed only at `t-1+swing_n` is usable at `t` ⇒ **lookahead up to `swing_n` bars into every MSS/confluence event**. `detect_order_blocks` (`ict.py:104-112`) uses `strong_up.shift(-1)` — **explicit next-bar leak**; `OB_bull/OB_bear` survive `select_feature_cols` (`train.py:26-47`) and enter the 45 features. Microstructure features (`features/microstructure.py:29-52`) are unshifted but legal only because the event fires at the close of bar `t`; that contract is nowhere documented or tested. |
| HTF `closed/label='left'` + `shift(1)` | **PASS** | `features/temporal.py:20-22` resamples `closed="left", label="left"` then `shift(1)`; known-answer test `tests/test_features.py:67-72` asserts bar 15 carries the HTF close of bar 14. Fracdiff FFD (`temporal.py:75-82`) is causal (convolve into the past only). |
| Labels use only post-event bars | **PASS** | `labels.py:90` entry = `close[i]`; barrier loop `for j in range(i+1, end)` (`labels.py:100`) — strictly future bars; same-bar TP+SL resolved conservatively to SL (`labels.py:110-112`). Known-answer tests `tests/test_labels.py:38-60`. |
| Backtest executes at t+1 | **PASS in `eval/backtest.py`, NOT in the trainer** | `eval/backtest.py:22` does `pos.shift(1)` (tested `tests/test_eval.py:31-40`). But the event-level backtest in `train.py:164-168` and `:195-196` uses `pos * ret_R` directly — entry at the event bar's close, contradicting the documented t+1 execution; and cost is `cost*pos.abs()` (per-event) instead of `cost*|Δpos|` (`backtest.py:23`). |
| Scaling/normalisation fit on train fold only | **PASS (vacuous)** | No global scaler is used (LightGBM, `train.py:72-84`); absolute price levels are dropped via `DROP_SUBSTR` (`train.py:26-34`) — good. Side effect: the substring `"atr"` (`train.py:32`) also drops `range_atr_ratio` — unintended. |
| Dataset revision pinned | **FAIL in run artifacts** | `evals/baseline.json` pins `h0d4r1/SPX@283f84cf…`, but `runs/metrics_gbm_v2.json` and the run `config.json` written by `train.py:103-115` record **no dataset/data hash** — the eval is not reproducibly pinned. Also note the dataset is **SPX cash (MT4, `Volume=0` — see `tests/test_data.py`, `loaders.py:96-98`)**, so volume features (`illiq_amihud`, `ofi`, `vwap_dev`, `microstructure.py:44-52`) are NaN-dead, and per research §7 the 03:00 "London" killzone needs ES futures, not the cash index. |
| WFO train/test disjoint **plus embargo** | **FAIL** | `walkforward.py:37` builds `WFWindow(start, tr_end, tr_end, te_end)` — **test starts exactly at train end, zero embargo**, while labels have a 60-bar vertical horizon (`labels.py:24`, `BarrierConfig.vertical_bars=60`): train events within 60 bars of `train_end` have barrier outcomes computed from bars inside the test window. `tests/test_eval.py:23` even asserts only `train_end <= test_start`, so the gap is untested. Separately, step 30d < test 90d means test windows overlap; pooled OOS at `train.py:159` is last-window-wins (not leakage, but undocumented). |
| Purged/embargoed folds inside train | **PASS mechanically, but misused** | `purged_embargoed_folds` (`walkforward.py:47-59`) correctly excludes ±embargo around each test fold (tested `tests/test_eval.py:17-22`). But in `train.py:141-146` the model is fit on the **full** `Xtr` (`_fit_lgbm(Xtr, ytr)`) and the calibration slice `Xtr.iloc[cal_idx]` is a **subset of that same training data** → isotonic calibration and the conformal quantile are computed on in-sample predictions. Consequence visible in the artifact: `cal_brier=0.0` in 129/131 folds and conformal `act_rate=0` in 129/131 folds (`runs/metrics_gbm_v2.json` `folds`). |
| Conformal set / abstention | **FAIL (honesty)** | The "flat" class is given mass `1e-6` (`train.py:152,156`), so sets are effectively {short,long} only; empirical OOS **coverage is never reported**. With exchangeability already broken (temporal data + in-sample calibration), the 90% coverage guarantee is void — exactly what ECE 0.273 signals (see §3). |

**Required fixes (week 4, hard gate):** (a) shift swing pivots by `swing_n` (or place them at confirmation time `i+swing_n`) in `detect_swings`, and make `detect_order_blocks` causal (mark the OB at the displacement bar using `shift(1)`-ed displacement, never `shift(-1)`); (b) add a generic **future-mutation test** — mutate all bars after `t` and assert every feature column at `t` is unchanged — for all feature functions; (c) add embargo gap `test_start = train_end + embargo` in `anchored_walk_forward` and tighten `tests/test_eval.py:23` to `train_end + embargo <= test_start`; (d) fit the model on `folds[-1]` train part and calibrate/conform on its held-out test part (use it also for early stopping); (e) record `dataset_revision` in every run artifact; (f) make the aggregate trading rule identical to the per-fold act rule (see §2).

## 2. Is PR-AUC 0.318 < base 0.325 correctly read as "no edge"?

**Yes — for ranking.** Under imbalance, a random ranker's expected PR-AUC equals the positive rate (base = 0.3254, `metrics_gbm_v2.json: base_rate_win`), so pooled OOS PR-AUC 0.318 < 0.325 means the 45 features do not rank winners better than chance; MCC = −0.010 corroborates. Two caveats: (i) the per-fold PR-AUC mean of 0.354 (range 0.18–0.62) is small-fold noise (median `n_test` ≈ 65, min 10 — fold 13 has n_test=10) and must not be quoted as evidence; (ii) Brier 0.319 is **worse than the base-rate constant predictor** (base×(1−base) = 0.2195), so the probability output is actively harmful, not just uninformative.

**The acted-trades expectancy is NOT the advisor's rule.** Per-fold, the act rule is conformal-singleton ∧ p≥0.5 (`train.py:162-164`) and it fired in only **2 of 131 folds (20 trades)**. The aggregate `oos_trading` (n_trades = 918 = 23.5% of events, cum_R +29.9, expectancy +0.033R, maxDD −28R) is computed with a **different, looser rule** `p≥0.5` only (`train.py:195-196`). So the headline +0.033R does not describe the abstention advisor. Even taken at face value it is not significant: implied per-trade σ_R ≈ 1.31, SE = 1.31/√918 ≈ 0.043 ⇒ t ≈ 0.75 (p ≈ 0.45); and cum_R +29.9R over 13 years against a −28R drawdown is ~2.3R/year — noise. Breakeven cost is 0.033R/trade while the model uses cost = 1e-4R — realistic ES spread+slippage+fees are ~0.1–0.5R ⇒ the edge dies at any realistic cost. **Cost sensitivity is currently uninformative.**

## 3. Is DSR ≈ 1.0 trustworthy? No — and PBO was never computed

`runs/metrics_gbm_v2.json: dsr = 1.0` is a computational artifact of `deflated_sharpe` (`src/sbdrl/eval/metrics.py:122-135`) called from `train.py:213-219`:

1. `sharpe_per_trade` (0.711) is already √n-scaled (`metrics.py:82`: `mean/std*sqrt(n)`), and then `n_obs=918` is divided out **again** in `sr_var` (`metrics.py:130`) ⇒ z ≈ 19.2 ⇒ Φ ≈ 1.0. Double-counting n.
2. The **N-trials deflation term is missing entirely** — `n_trials` appears only in the `n_trials <= 1` guard (`metrics.py:128`); the Bailey–López de Prado benchmark SR* = √var_SR·[(1−γ)Φ⁻¹(1−1/N) + γΦ⁻¹(1−1/(N·e))] is not implemented.
3. `skew=0.0, kurt=3.0` are hardcoded (`train.py:216-217`) instead of empirical moments of the per-trade R series.
4. `n_trials=131` counts WFO folds, not strategy configurations actually searched — N must come from a run registry of tried configs.

Recomputed correctly (per-observation SR = 0.0249, n = 918, normality approx; 2026 consensus thresholds: DSR>0.95 strong, <0.50 chance): **DSR ≈ 0.78 at N=1 trial, ≈ 0.21 at N=10, ≈ 0.03 at N=131** — i.e. no significant edge once selection is accounted for.

**PBO:** `pbo_from_returns` (`metrics.py:137-155`) is a stub (splits each equity curve in half into "IS"/"OOS" — not CPCV) and is **never called**; `metrics_gbm_v2.json` has no `pbo` key. Required: real CPCV over the 131 WFO blocks (or k=8 purged/embargoed folds on the full sample) using `eslazarev/purged-cross-validation` or `mlfinlab` (both cited in `ml-research.md` §4): for each combinatorial train/test partition compute IS and OOS Sharpe; **PBO = fraction of partitions where the IS-best strategy has OOS Sharpe < 0** (report also the OOS-median variant); log every N (configs tried) in the run artifact so DSR is computable honestly.

**ECE 0.273 and the abstain rule:** with 10 equal-width bins, ECE 0.27 means average |predicted − observed| ≈ 0.27 per bin — the calibrated p̂ is nowhere near the diagonal, and the calibration was fit in-sample (leak, §1). For the abstain rule this means: the "singleton conformal set + p̂≥0.5" tier is **not trustworthy** — conformal coverage will be below the nominal 90% OOS. Required: purged/temporal (online) conformal (`ml-research.md` §5, arXiv 2507.05470v1), report **empirical OOS coverage** (accept [0.85, 0.95] at α=0.10), reliability-diagram data, ECE ≤ 0.05, Brier ≤ 0.2195, before the abstain rule is allowed to gate trades. Until then the headline trading metrics must use the same act rule as the folds (or both rules reported separately).

## 4. Concrete week-4/5 overfitting audit plan

1. **Fix the leaks first (hard gate):** swing-pivot shift, causal order blocks, future-mutation tests, WFO embargo gap + stricter test, purged (not in-sample) calibration/conformal slice, dataset_revision in run artifacts, fix `DROP_SUBSTR` "atr" collateral drop of `range_atr_ratio`.
2. **CPCV + PBO:** implement as in §3; report PBO, distribution of OOS Sharpe across combinatorial splits, and the rank of the chosen config. Target PBO ≤ 0.10.
3. **Corrected DSR** on the per-trade R series (or the t+1 bar-level equity curve from `eval/backtest.py`): per-observation SR, empirical skew/kurtosis, N = logged configs tried. Target DSR ≥ 0.95.
4. **Cost sensitivity:** sweep cost ∈ {0, 0.01, 0.03, 0.05, 0.1, 0.2, 0.5} R per trade (ES spread + slippage + fees in R units given 1-min ATR); report expectancy/DSR vs cost and the breakeven cost. Current 1e-4R is ~0.
5. **Block-bootstrap CIs:** 10k resamples over the 131 folds for pooled OOS PR-AUC, expectancy, DSR; decisions only on CI lower bounds. Min-sample rules: fold-level metrics only if n_test ≥ 30; expectancy claims need n_trades ≥ 300 and lower CI > 0; pooled (not per-fold) metrics for the headline.
6. **Feature ablation + uniqueness weighting:** drop-one-feature OOS ΔPR-AUC/Δexpectancy; SHAP computed on OOS predictions; drop features that only help in-sample; weight overlapping triple-barrier labels by average uniqueness (min_separation 10 < vertical 60 ⇒ labels overlap; `labels.py:22`).
7. **Label upgrade:** regression target `ret_R`/MFE (`train.py:60` already loads them) as a second objective; CUSUM event sampling.
8. **CI gate:** populate `evals/baseline.json` `metrics` (currently `{}` — the gate in `docs/evaluation.md` is vacuous) with the pinned dataset revision and the corrected metric schema (R-based, matching `trading_metrics_R`, not the stale returns-based schema in `runs/metrics_gbm_baseline.json`).
9. **Data:** move to ES/MES 1-min futures (Databento GLBX.MDP3) per `ml-research.md` §7, or drop the dead volume features; the 03:00 NY killzone on SPX cash is not a real session.

## 5. What counts as "edge" (exact gate for week 5 sign-off)

All of the following, on the pooled OOS set of the pinned dataset, after fixes in §4.1:

- **Ranking:** pooled OOS PR-AUC ≥ 0.36 with block-bootstrap 95% CI lower bound > 0.325 (base rate); PR-AUC > base in **each** of SB_London / SB_AM / SB_PM; MCC ≥ 0.05.
- **Trading (act rule = conformal singleton ∧ calibrated p̂ ≥ tuned threshold):** expectancy ≥ 0.05R/trade **after** cost = 0.1R/trade, n_trades ≥ 300, block-bootstrap 95% CI lower bound > 0; positive expectancy in ≥ 70% of calendar years; maxDD_R ≤ 2× cum_R.
- **Overfitting:** corrected DSR ≥ 0.95 (N = logged trials); PBO ≤ 0.10 via CPCV.
- **Calibration:** ECE ≤ 0.05; Brier ≤ 0.2195 (beat the base-rate constant); conformal empirical OOS coverage ∈ [0.85, 0.95] at α = 0.10.

Anything short of this = "no edge demonstrated", and the advisor should abstain by default.

## 6. Evidence citations (2026)

- Bailey & López de Prado, *The Deflated Sharpe Ratio* (SSRN 2460551) and *Probability of Backtest Overfitting* — DSR>0.95 strong evidence, <0.50 chance; PBO via CPCV; expected max Sharpe of N null trials ≈ √var·[(1−γ)Φ⁻¹(1−1/N)+γΦ⁻¹(1−1/(Ne))].
- `eslazarev/purged-cross-validation` / `mlfinlab` — purged+embargoed CPCV, PBO, DSR implementations (also listed in `docs/research/inbox/ml-research.md` §4 and library shortlist).
- Conformal for time series: temporal/online conformal (arXiv 2507.05470v1); coverage validated empirically (arXiv/v266 kaya25a) — cited in `ml-research.md` §5.
- FVG/confluence edges die after costs on fine data (MPM Research; backtestingmax 2020–2025) — consistent with our base-rate 32.5% < 33.3% breakeven at 2R:1R (`docs/council/ROUND3_LABELS.md`).
