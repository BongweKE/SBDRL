# ML Research Brief — High-Confidence ML Advisor for the ICT Silver Bullet on SPX 1-Min Data

**Date:** 2026-03-30 · **Author:** research subagent · **Scope:** web research (19 queries, primary/strong sources preferred) + local repo context.
**Project context:** prior DRL attempts in this repo (`SBDRL_Colab.py` → `SilverBulletEnvV4`, RPPO/LSTM, DSR reward + potential-based shaping + 3-phase curriculum, lines 1064–1534; `SBDRRL_Implementation.md` documents 20+ reward "FIX" iterations fighting penalty cliffs and reward hacking, e.g. lines 50–353; `FuzzyDRL.py`, `ict_project/backend/models/{a2c,rppo}_ict.zip`) were unstable. The goal now is **not** autonomous DRL trading but a **supervised/hybrid advisor** that, during the three NY killzones (03:00–04:00 London, 10:00–11:00 AM, 14:00–15:00 PM), predicts direction/entry quality with **calibrated confidence** on engineered microstructure features.

---

## 1. Algorithmic detection & labeling of FVG / MSS / sweeps / order blocks on OHLC

**Detection logic (LuxAlgo-style, reproducible in pandas):**
- **FVG (3-candle imbalance):** bullish FVG = `low[i] > high[i-2]` (gap between candle i-2 high and candle i low); bearish = `high[i] < low[i-2]`. Track zone bounds, age (bars since creation), mitigation state (price re-enters zone), and consequent encroachment (50% of zone). Inversion FVG (iFVG) when a mitigated gap is reclaimed in the opposite direction. Use **confirmed (closed) bars only** for signals; plot on close.
- **MSS vs CHoCH vs BOS:** maintain a swing-point registry (fractal swing high/low over lookback `n`, default 5–10 bars on 1-min). A **close** beyond the last swing high in an uptrend = BOS (continuation); the first close beyond a swing **against** the trend = CHoCH; ICT's stricter **MSS** additionally requires an impulsive displacement candle (often leaving an FVG) plus a liquidity sweep. State machine: track `trend ∈ {bull, bear, neutral}`, update on confirmed breaks only.
- **Liquidity sweep:** price wicks beyond a liquidity pool (equal highs/lows within tolerance, prev day/week high-low, session high/low, ICT " inducement" levels) and **closes back inside** — the wick is the sweep, the close is the rejection. Equal highs/lows: cluster swing highs within `tol` (e.g. 0.1×ATR) as one pool.
- **Order block:** last opposing candle before a displacement move; refined OB = its FVG portion. Breaker block = OB whose level is violated then reclaimed.
- **Draw on Liquidity (DoL):** opposing resting liquidity — equal highs/lows, prior session/day high-low, PDH/PDL, opening ranges — that price is drawn toward after the sweep+MSS.
- **Killzone gating:** signals only valid inside 03:00–04:00 / 10:00–11:00 / 14:00–15:00 America/New_York.

**Reputable open-source implementations (Python, backtest-ready, lookahead-aware):**
- `Emil-02/smc-engine` — swings, BOS/CHoCH, OB, FVG, breakers, sweeps, OTE, confluence scoring; pandas+NumPy; https://github.com/Emil-02/smc-engine
- `cryptolova123/liquidity-structure-bot` — sweeps/BOS/CHoCH/FVG/OB + walk-forward backtester; https://github.com/cryptolova123/liquidity-structure-bot
- `arnavpalawat/liquidity-inducement-theorem` — liquidity pools, inducements, full backtest engine; https://github.com/arnavpalawat/liquidity-inducement-theorem
- `joshyattridge/smart-money-concepts` — Python package of ICT indicators; https://github.com/joshyattridge/smart-money-concepts
- `nbaburov/fvg-zone-detection` — ML detection of FVG zones with confidence scores, leakage-safe temporal eval, multi-seed bootstrap CIs (good template for *our* advisor); https://github.com/nbaburov/fvg-zone-detection
- `rapoyrazoglu/fvg-analysis` — Python FVG backtest engine; https://github.com/rapoyrazoglu/fvg-analysis
- Pine/TradingView reference logic: LuxAlgo "ICT Silver Bullet", "ICT Sweep + CHoCH + FVG Alerts" (https://www.luxalgo.com/library/indicator/HgGWdxtB-ict-sweep-choch-fvg-alerts/), `jordanmartinek/fairvaluegapindicator-`, `jericoquek/IFVG` (processes on confirmed bars only).

**Empirical caution (important for labeling):** standalone FVG edges largely vanish on fine data once intrabar lookahead is removed — MPM Research found FVG win rate drops from ~73% to ~50% when resolved on 1-min data (https://mpmmarkets.com/research/does-the-fair-value-gap-strategy-work); a 2020–2025 8-market backtest found only S&P 500 & USD/JPY 15m profitable after costs (https://www.backtestingmax.com/backtests/fair-value-gap-fvg-retest); 26y S&P daily: 69% of bullish FVGs filled within 20 days (https://tradermarkus.com/fair-value-gap/); 2025 SSRN "Degree of FVG" metric: shallow gaps react 3.2× stronger (https://papers.ssrn.com/sol3/papers.cfm?abstract_id=6032676). **Conclusion:** FVG alone is not the label — the *confluence* (sweep+MSS+FVG inside killzone toward a DoL) is the hypothesis to label.

**Labeling recommendation for this project:** at each 1-min bar inside a killzone where sweep+MSS+FVG confluence fires, label with a **triple-barrier / path-aware label** (López de Prado, AFML ch.3): upper barrier = DoL (or fixed R:R, e.g. 2R), lower = swing low/high beyond the sweep (or 1×ATR stop), vertical = end of killzone (or N bars, e.g. 30–60 min). Label = which barrier hit first (+1/−1/0), plus **binary "reached DoL within N bars"** and **max favorable excursion (MFE)/max adverse excursion (MAE)** in R units — MFE/MAE are ideal regression targets for an entry-quality score. Use volatility-scaled barriers (σ = rolling ATR) so labels are comparable across regimes. Overlapping labels → sample via **CUSUM or symmetric barriers** and weight by average uniqueness; never use fixed-horizon returns as the only label.

---

## 2. Why supervised / gradient boosting usually beats pure DRL for entry signals (2024–2026), and when DRL still helps

**Evidence & consensus:**
- Gradient boosting (XGBoost/LightGBM/CatBoost) consistently matches or beats deep nets on tabular OHLCV features for directional prediction; LightGBM often edges XGBoost (leaf-wise growth, histogram splits) with better Sharpe and lower bias (MDPI Electronics 2026 regime-aware LightGBM walk-forward study: https://www.mdpi.com/2079-9292/15/6/1334; Springer Discover AI 2025 comparative crypto study: https://link.springer.com/article/10.1007/s44163-025-00519-y).
- DRL (PPO/SAC/DDPG) fails live mainly due to **policy instability, sample inefficiency, non-stationarity, and backtest overfitting** — near-perfect backtests, poor live results (ACM ICAIF FinRL 2023/24 ensemble revisit: https://arxiv.org/html/2501.10709v1; 2025 systematic review: https://arxiv.org/html/2512.10913v1; 2025 comparative DRL trading study: https://nhsjs.com/2025/comparative-analysis-of-the-effectiveness-of-deep-reinforcement-learning-models-for-trading-in-the-stock-market/).
- **When DRL still helps:** continuous action spaces — **position sizing / bet sizing and execution** (SAC often beats PPO for sizing in liquid markets), and **meta-labeling** (a secondary model that decides whether to take a primary signal and how big — exactly our "advisor" use case). PPO is the robust default for diagnosing env design; realistic market-impact modeling in the env is essential (https://arxiv.org/html/2603.29086v1).
- **Hybrid pattern that works (2025–2026):** interpretable hypothesis-driven signal (our ICT confluence rules) + supervised model for direction/quality + optional small RL/calibrated layer only for sizing/gating, all under strict walk-forward validation (https://arxiv.org/html/2512.12924v1).

**Repo-specific diagnosis:** `SBDRL_Colab.py` `SilverBulletEnvV4` (lines 1064–1534) puts *everything* (direction, timing, sizing, window discipline) into one RL policy with a hand-tuned DSR+potential+curriculum reward; `SBDRRL_Implementation.md` shows 20+ reward-shaping fixes (lines 50–353) — the textbook signature of reward hacking / instability. Splitting the problem (rules detect setups → GBM scores them → optional small policy sizes/gates them) removes the instability source.

---

## 3. Feature engineering for microstructure on 1-min OHLCV

**Session/time features:** sin/cos encodings of minute-of-day and day-of-week; one-hot killzone flags (03/10/14 NY) + minutes-since-killzone-start + minutes-to-end; RTH(09:30–16:00) vs ETH mask; day-of-week; month-end; DST-safe timestamps in America/New_York (see §7). Academic: U-shaped intraday volume/volatility, first hour 20–29% of daily volume, lunch lull 11:30–13:30 ≈ 9–13% (https://arxiv.org/html/2406.17198v1; https://arxiv.org/html/2505.08180v1). News flags: economic calendar (FOMC/CPI/NFP/OPEC) as high/med/low impact + minutes-since-release; FOMC days flatten the U-shape pre-14:00 then spike.

**ICT structure features (from §1 detectors):** per active FVG — direction, size (ATR-normalized), age, mitigation depth, distance of close to zone edge, CE position; MSS state + bars since MSS + displacement strength (range of displacement candle / ATR); sweep flag + wick size beyond pool + close-back distance; equal-high/low pool count and distance; OB age/size; distance to nearest DoL (PDH/PDL, session H/L, weekly H/L, equal pools); premium/discount vs daily range (already prototyped in `SB Theory.md` MTF section).

**Microstructure proxies from OHLCV alone:** Amihud ILLIQ `|ret|/dollar_vol`, Kyle's λ, order-flow imbalance (signed volume: `(close-open)/(high-low) × volume` or buy/sell volume proxies from body position), VPIN (volume buckets), Roll spread, Corwin–Schultz σ, bar range/ATR ratio, body/wick ratios, volume z-score vs rolling median, return autocorrelations, parkinson volatility. Libraries: `mlfinlab`/`mlfinpy` microstructure kernels (Numba-accelerated), MQL5 article series (https://www.mql5.com/en/articles/22733). Regime-dependence matters: these are most informative in high-vol/high-information periods — include an ATR/vol-regime feature (quantile of ATR_14 vs 20d) and let the model interact features with it.

**Price-series features:** fractionally differentiated price/returns (**FFD fixed-width window**, minimal d via ADF test — stationarity with memory preserved; `fracdiff` package / `mlfinpy`, https://github.com/fracdiff/fracdiff; already in `SBDRL_Colab.py` `apply_fractional_diff`, lines 500–594); rolling returns over 1/5/15/60 min; rolling min/max distance (position in 20-bar range); gap vs prior close; HTF context resampled with `resample(..., closed='left', label='left')` (15m/1H/4H/1D as in `SBDRL_Colab.py` `engineer_ict_features`, lines 682+).

**Pitfalls:** never resample with default `closed='right'` for signal bars; shift HTF features by one bar after broadcast; all rolling windows must be `.shift(1)` when used as predictors at bar t.

---

## 4. Evaluation protocol for trading ML (anti-overfitting)

- **Walk-forward (WFO):** anchored (expanding) train window for stable properties vs rolling window for adaptive short-term signals; step = e.g. 1 month, min train 1–2 years of 1-min data. Define window specs and grids **before** seeing results (https://referentiallabs.com/blog/walk-forward-optimization/; https://www.buildalpha.com/walk-forward-optimization/).
- **Purged + embargoed CV (López de Prado):** purge any training sample whose label horizon overlaps the test fold; embargo gap ≥ max label horizon (your vertical barrier) between train and test. sklearn-compatible: `eslazarev/purged-cross-validation` (purged k-fold, CPCV, deflated Sharpe) — https://github.com/eslazarev/purged-cross-validation; `mlfinlab`/`mlfinpy` implementations.
- **Combinatorial Purged CV (CPCV):** many train/test paths → distribution of OOS performance → **PBO** (probability of backtest overfitting) = fraction of paths where IS-best fails OOS; report PBO alongside every strategy. **Deflated Sharpe Ratio (DSR)** corrects Sharpe for multiple testing and non-normality (skew/kurtosis). (AFML ch. 11/14; notes: https://reasonabledeviations.com/notes/adv_fin_ml/; empirical comparison: https://www.sciencedirect.com/science/article/abs/pii/S0950705124011110).
- **Trading metrics on the signal level:** hit rate, payoff ratio (avg win/avg loss), **expectancy = win_rate×avg_win − loss_rate×avg_loss**, per-killzone breakdown, max drawdown of the signal equity curve, MAR/Calmar, profit factor, avg time-in-trade, and **cost sensitivity** (add realistic spread/commission/slippage per trade — FVG edges die after costs, see §1).
- **Classification metrics:** PR-AUC (not ROC-AUC) under imbalance, F1/MCC, Brier score; threshold tuned on validation PR curve.
- **Lookahead audit checklist:** resample `closed/label='left'`, shift(1) on all rolling features, label computed only from *future* bars relative to signal bar, no global scalers fit on full data (fit per fold), no hyperparameter selection on test.

---

## 5. Confidence / uncertainty: calibrated probabilities for the advisor

- **Calibration methods:** Platt/sigmoid (small data, binary), **isotonic regression** (≥ ~1–2k calibration samples; sklearn `CalibratedClassifierCV`), **temperature scaling** (neural nets/ensembles; single parameter, preserves ranking). Validate with **Brier score**, **reliability diagrams**, **ECE/MCE** (sklearn docs: https://scikit-learn.org/stable/modules/calibration.html; 2025 review: https://arxiv.org/html/2509.23665v1). For gradient boosting, tree-ensembles are typically overconfident → calibrate on a held-out **purged** calibration set inside each WFO fold.
- **Conformal prediction:** distribution-free finite-sample coverage guarantees; for classification use APS/RAPS scores on a held-out calibration stream; for time series use **temporal/online conformal** (rolling-window conformal, e.g. TCP — https://arxiv.org/html/2507.05470v1) which adapts to regime shifts; applied to stock selection with empirical coverage matching nominal levels (https://proceedings.mlr.press/v266/kaya25a.html). MAPIE library for implementation. Practical design: output prediction set {long, short, flat} with 1−α coverage — "flat" membership *is* the abstention signal, ideal for a supervised advisor.
- **Ensembles:** bagged/boosted ensembles across seeds + feature subsets (or LightGBM+XGBoost+CatBoost stack) reduce variance; use ensemble std as an epistemic-uncertainty signal; combine with calibration.
- **Recommended confidence stack for SBDRL:** (1) LightGBM probability of "setup reaches DoL / achieves ≥1.5R before stop", (2) isotonic/temperature calibration per WFO fold, (3) conformal set for abstention, (4) ensemble disagreement as a second uncertainty channel, (5) report Brier + reliability + ECE per killzone per year. Decision rule for the human: trade only when p̂ ≥ threshold **and** conformal set = singleton in the signal direction **and** ensemble std low → "high-confidence" tier; otherwise abstain or size down.

---

## 6. Experiment tracking & model registry on a budget

- **MLflow (self-hosted, Apache-2.0):** free; best open-source model registry (versions, Staging/Production stages, lineage); autologging for sklearn/XGBoost/LightGBM; serve via `mlflow models serve`. **Recommended default** for a solo/small budget setup (comparison: https://awesomeagents.ai/tools/best-mlops-platforms-2026/; https://pyrastra.com/posts/python-ml-experiment-tracking-wandb-2026/).
- **W&B:** best UI/visualization, SaaS from ~$60/mo (team plans scale); use if collaboration/polish matters more than cost.
- **Hugging Face Hub:** model/dataset versioning + cards; not a real experiment tracker — use only if you want public/private model hosting, not as the tracking system.
- **Storage:** **Modal Volumes** for run artifacts, datasets, and registered model binaries when running on Modal: ~**$0.09/GiB-month**, ~1 TiB free tier, mount like a filesystem in any function (https://modal.com/docs/guide/volumes; https://modal.com/pricing). For <10–100 GB artifacts this is ideal; above that use S3/GCS with lazy loading. Alternative: plain GCS/S3 bucket + MLflow artifact URI (the repo already has a `USE_GCS` path in `SBDRL_Colab.py` line ~253 `load_and_clean_data`).
- **Suggested minimal stack:** MLflow tracking server (local or tiny VM) with Postgres backend + S3/GCS/Modal Volume artifact store; log per run: config hash, data hash (bars + date range), feature code version, purged-CV fold metrics, calibration curves, PBO/DSR, per-killzone expectancy; register the final LightGBM + calibrator + conformal quantiles as one model version with a model card (label definition, killzones, abstention rule).

---

## 7. Data handling: SPX/ES 1-min bars, sessions, timezones, DST

- **Instrument choice:** SPX cash index prints only 09:30–16:00 ET with **no volume**; ES futures (CME Globex) trade Sun 18:00 → Fri 17:00 ET with a 17:00–18:00 daily break, and the CME "trading day" for daily H/L runs 18:00→16:59 ET. For Silver Bullet killzones (incl. the 03:00 London window) you **need ES (or MES) futures data**, not the cash index (https://spxtospy.com/articles/es-futures-trading-hours.html; https://databento.com/detail?type=instrument&dataSetId=GLBX.MDP3&assetClass=Futures&symbol=ES).
- **Providers (2026):** Databento (CME MDP3.0 GLBX.MDP3, 1-min bars, UTC ns timestamps, ~9.5y archive from 2017, metered ~$0.50/GB uncompressed; https://databento.com/futures), IQFeed (`@ES`, exchange/Chicago time), Polygon.io futures, CME direct. Free/cheap samples exist (e.g. marketparquet.com ES/MES guides) but full history is paid.
- **Timezone discipline:** store everything in **UTC** internally (epoch ns), convert to America/New_York with a tz database (zoneinfo/pytz) only for session/killzone logic — DST transitions (Mar/Nov) are handled by the tz database; never hardcode UTC−5/−4 offsets. Killzone masks: 03:00–04:00, 10:00–11:00, 14:00–15:00 in `America/New_York` local time. Beware provider-specific stamps: Databento stamps UTC ns (some archives NY time); IQFeed uses Chicago time; normalize on ingest and assert with tests (e.g. 2026-03-08 02:00 spring-forward bar counts).
- **Sessions/gaps:** ES nearly-24/5 → weekend gap Sun 18:00 open vs Fri 17:00 close; daily maintenance break 17:00–18:00 (drop or mark); RTH 09:30–16:00 vs ETH; contract rolls (ES quarterly: Mar/Jun/Sep/Dec, roll ~1–2 weeks before expiry, back-adjust or splice with volume/open-interest rule and record the roll dates as features/events). Daily settlement 15:59:30–16:00 ET.
- **Bar construction:** 1-min OHLCV from trades (Databento trades schema) or exchange bars; always use **right-closed, right-labeled** bars for storage (`[t, t+1m)`), then in features use `closed='left', label='left'` resampling so a signal at bar t uses only bars < t. Keep raw + adjusted continuous series separately; corporate actions don't apply to futures but rolls do.
- **News flags:** economic calendar (ForexFactory/Investing/DailyFX CSV or API) with impact level; flag bars within ±(30–60) min of high-impact releases; the repo already has `news.csv` — standardize to UTC + impact + actual/consensus/prev.

---

## Key recommendations for THIS project (SBDRL)

1. **Model family:** drop end-to-end DRL for signal generation. Primary model = **LightGBM (fallback XGBoost/CatBoost)** classifier on engineered 1-min features, trained only on killzone bars with sweep+MSS+FVG confluence (detectors per §1, vectorized in pandas; borrow from `smc-engine`). Optional second stage: tiny PPO/SAC **only** for bet-sizing/gating given the GBM probability (meta-labeling), or skip it initially. Keep the existing DRL env (`SilverBulletEnvV4`) only as a research sandbox.
2. **Labeling:** triple-barrier label per confluence event — TP at DoL / 2R, SL at sweep extreme / 1×ATR (vol-scaled), vertical barrier = killzone end or 60 bars; record MFE/MAE in R. Secondary labels: "DoL reached within N=30 bars" (binary) and MFE regression. Weight overlapping labels by uniqueness; sample events with CUSUM.
3. **Features:** §3 list — killzone/time + news flags, ICT geometry (FVG size/age/mitigation, MSS displacement, sweep wick, DoL distance), premium/discount, session/prev-day/week H-L, equal highs/lows, ATR regime, microstructure proxies (ILLIQ, OFI, VPIN, Roll, range/body/wick), fracdiff returns, HTF (15m/1H/4H/1D) context with `closed='left', label='left'` + `shift(1)`.
4. **CV/eval protocol:** anchored walk-forward (train ≥ 1–2y, test 1–3 months, step 1 month) + purged/embargoed folds inside each train block (embargo ≥ label horizon); report per-fold expectancy, hit rate, payoff ratio, max DD, PR-AUC, Brier; compute **PBO via CPCV** and **DSR** on the equity curve; always include cost/slippage; per-killzone and per-year breakdowns; hard lookahead audit (§4 checklist).
5. **Confidence:** calibrate LightGBM per fold (isotonic on purged calibration slice; temperature if stacking nets), add **conformal prediction (APS/RAPS or temporal CP)** for a {long, short, flat} set with 90–95% coverage → abstention; ensemble std across seeds as second uncertainty channel; report reliability diagram + ECE + Brier per killzone. Advisor UI rule: act only on calibrated p̂ ≥ tuned threshold AND singleton conformal set AND low ensemble std.
6. **Tracking/registry:** self-hosted **MLflow** (Postgres + artifact store) logging config/data/code hashes, fold metrics, calibration artifacts; store artifacts on a **Modal Volume** (~$0.09/GiB-mo, 1 TiB free) or the existing GCS bucket; register final model = GBM + calibrator + conformal quantiles + label spec as one versioned model with a model card. W&B only if team grows.
7. **Data:** use **ES 1-min futures** (Databento GLBX.MDP3 or IQFeed `@ES`), store UTC, convert with zoneinfo to America/New_York for killzone masks (03/10/14), handle DST via tz database (never fixed offsets), mark 17:00–18:00 break and weekend gaps, splice contract rolls, RTH/ETH masks, news.csv standardized to UTC+impact.

## Library shortlist

| Purpose | Library |
|---|---|
| SMC/ICT detectors | `smc-engine`, `liquidity-structure-bot`, `smart-money-concepts` (GitHub, §1) |
| Features (microstructure, fracdiff, barriers, purged CV) | `mlfinlab`/`mlfinpy`, `fracdiff` (github.com/fracdiff/fracdiff), `mlfinpy` labelling |
| Models | `lightgbm`, `xgboost`, `catboost`, `sklearn` (CalibratedClassifierCV, calibration_curve, brier_score_loss) |
| Calibration/conformal | sklearn calibration, **MAPIE** (conformal), temporal CP (arxiv 2507.05470) |
| Backtesting | `vectorbt` (fast sweeps), `backtesting.py` (prototyping) — pre-resample `closed/label='left'` |
| Purged CV / PBO / DSR | `eslazarev/purged-cross-validation` (sklearn-compatible CPCV) |
| Imbalance | `imblearn` (SMOTE — train folds only), PR-AUC/MCC metrics |
| Explainability | `shap` (advisor trust) |
| Tracking/registry | **MLflow** (self-hosted) ± W&B; artifacts on Modal Volumes / GCS |
| Data | Databento (`databento` py lib), IQFeed, Polygon; `zoneinfo` for tz |
| Time features | tsfresh (optional), pandas resample |

## Prioritized research / build plan

1. **Week 1 — Data pipeline:** acquire 3–5y ES 1-min (Databento/IQFeed), UTC storage, tz-safe killzone masks, session/roll handling, news flags; write ingest tests (DST, gaps, bar alignment).
2. **Week 2 — Detectors + labels:** implement FVG/MSS/sweep/OB/DoL detectors (adapt `smc-engine`), confluence events in killzones, triple-barrier labels + MFE/MAE; sanity-check counts/fill rates vs §1 literature (expect ~50% raw win rate after costs — set realistic targets).
3. **Week 3 — Baseline model:** LightGBM on §3 features; purged/embargoed WFO; PR-AUC/Brier + trading metrics (expectancy per killzone); SHAP to verify features behave as ICT theory says.
4. **Week 4 — Confidence layer:** per-fold calibration + conformal sets + ensemble std; reliability/ECE report; define abstention rule.
5. **Week 5 — Overfitting audit:** CPCV → PBO, DSR, cost sensitivity; drop features that only help in-sample.
6. **Week 6 — Packaging:** MLflow tracking + Modal Volume artifacts + model registry version + model card; advisor emits (direction, p̂, conformal set, tier) per killzone bar.
7. **Optional Week 7+ — hybrid:** small RL meta-labeler for sizing only, trained on the frozen GBM signals, with realistic impact model; compare vs fixed-fraction sizing under the same WFO.

## Key URLs (sources)

- LuxAlgo Silver Bullet / sweep+CHoCH+FVG: https://www.luxalgo.com/blog/ict-silver-bullet-setup-trading-methods/ · https://www.luxalgo.com/library/indicator/HgGWdxtB-ict-sweep-choch-fvg-alerts/
- SMC engines: https://github.com/Emil-02/smc-engine · https://github.com/cryptolova123/liquidity-structure-bot · https://github.com/arnavpalawat/liquidity-inducement-theorem · https://github.com/joshyattridge/smart-money-concepts · https://github.com/nbaburov/fvg-zone-detection
- FVG empirical: https://mpmmarkets.com/research/does-the-fair-value-gap-strategy-work · https://www.backtestingmax.com/backtests/fair-value-gap-fvg-retest · https://tradermarkus.com/fair-value-gap/ · https://papers.ssrn.com/sol3/papers.cfm?abstract_id=6032676
- Supervised vs DRL: https://www.mdpi.com/2079-9292/15/6/1334 · https://link.springer.com/article/10.1007/s44163-025-00519-y · https://arxiv.org/html/2501.10709v1 · https://arxiv.org/html/2512.10913v1 · https://arxiv.org/html/2512.12924v1 · https://arxiv.org/html/2603.29086v1
- López de Prado / evaluation: https://reasonabledeviations.com/notes/adv_fin_ml/ · https://github.com/eslazarev/purged-cross-validation · https://www.sciencedirect.com/science/article/abs/pii/S0950705124011110 · https://referentiallabs.com/blog/walk-forward-optimization/ · https://mlfinpy.readthedocs.io/en/latest/Labelling.html
- Calibration/conformal: https://scikit-learn.org/stable/modules/calibration.html · https://arxiv.org/html/2509.23665v1 · https://proceedings.mlr.press/v266/kaya25a.html · https://arxiv.org/html/2507.05470v1 · https://arxiv.org/html/2503.11709
- Microstructure features: https://www.mql5.com/en/articles/22733 · https://arxiv.org/html/2512.12924v1 · fracdiff: https://github.com/fracdiff/fracdiff · https://mlfinpy.readthedocs.io/en/latest/FractionalDifferentiated.html
- Imbalance/metrics/SHAP: https://www.preprints.org/manuscript/202510.0958/v1 · https://www.mdpi.com/2227-7080/13/3/88
- Intraday seasonality/news: https://arxiv.org/html/2406.17198v1 · https://arxiv.org/html/2505.08180v1
- Data: https://databento.com/futures · https://databento.com/detail?type=instrument&dataSetId=GLBX.MDP3&assetClass=Futures&symbol=ES · https://spxtospy.com/articles/es-futures-trading-hours.html · https://marketparquet.com/guides/free-es-mes-futures-historical-data
- Tracking/storage: https://awesomeagents.ai/tools/best-mlops-platforms-2026/ · https://pyrastra.com/posts/python-ml-experiment-tracking-wandb-2026/ · https://modal.com/docs/guide/volumes · https://modal.com/pricing
- Backtest libs: https://quanttradingtools.com/python-backtesting-frameworks/ · https://www.manifoldbt.com/guide/best-python-backtesting-libraries

*Local repo references:* `/home/pro-g/ProG/SBDRL/SBDRL_Colab.py` (env lines 1064–1534, features lines 500–1050, data load ~229–488), `/home/pro-g/ProG/SBDRL/SBDRRL_Implementation.md` (reward-fix history lines 50–353), `/home/pro-g/ProG/SBDRL/SB Theory.md` (MTF/premium-discount prototypes), `/home/pro-g/ProG/SBDRL/news.csv`, `/home/pro-g/ProG/SBDRL/ict_project/backend/models/`.
