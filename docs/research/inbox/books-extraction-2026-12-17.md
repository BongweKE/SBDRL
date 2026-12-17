# Local books extraction notes — 2026-12-17 (feeds `docs/research/lit-synthesis-2026-12-17.md`)

Method: `pdftotext -layout` on the PDFs in `/home/pro-g/Documents/BOOKS/{Thesis - Trading, MSc DSA/ML, Trading}`;
keyword scan per PDF page (page = PDF page; printed page in parentheses where visible).
All page cites below are **PDF page numbers** of the extracted text unless noted.

## A. Advances in Financial Machine Learning (López de Prado, 1st ed., z-lib copy) — `Trading/`

- **Meta-labeling, ch.3 §3.6** — PDF p.77–82 (printed 51–56):
  - p.77: "we want to build a secondary ML model that learns how to use a primary exogenous
    model… we often know whether we want to buy or sell… the only remaining question is how much
    money we should risk" — meta-label = learn **size incl. zero**, not the side.
  - p.78 (Snippet 3.7): with `side` given by the primary model, label becomes **bin ∈ {0,1} by PnL**
    (trade or pass), not sign of return.
  - p.79–80: "Meta-labeling is particularly helpful when you want to achieve higher F1… build a
    model that achieves high **recall**, even if precision is not high; second, correct for the low
    precision by applying meta-labeling to the positives predicted by the primary model." "The role
    of the secondary ML algorithm is to determine whether a positive from the primary model is true
    or false… whether we should act or pass." Overfitting effects are limited because ML does not
    decide the side.
- **Triple-barrier labeling, ch.3** — PDF p.72–75 (printed 46–49): pt/sl as multiples of a volatility
  estimate (`ptSl=[1,2]` × `trgt`), vertical barrier `t1`; earliest touch wins; Snippet 3.5.
- **Bet sizing, ch.10** — PDF p.168–175 (printed 142–149):
  - p.168: "Your ML algorithm can achieve high accuracy, but if you do not size your bets properly,
    your investment strategy will inevitably lose money."
  - p.169 §10.2: CDF-mapping bet size `m_t = (F[c_t]−F[0])/(1−F[0])` for c≥0 (mirrored for c<0).
  - p.169–170 §10.3: from predicted probability — test `H0: p=1/2`, statistic
    `z = (p−1/2)/sqrt(p(1−p)/2) = (2p−1)/sqrt(2p(1−p))`; bet size `m =` sigmoid-style mapping of z
    (Fig. 10.1); for multiclass use `p̃ = max{p_i}`, test vs `1/‖X‖`.
  - p.171: with meta-labeling, `signal0 *= events['side']` then average active bets
    (`avgActiveSignals`) and `discreteSignal` — sizing applied **on top of** side decisions.
  - p.173 §10.5: dynamic sizing as price moves toward forecast (limit-price / breakeven logic).
- **Purged k-fold + embargo, ch.7 §7.4** — PDF p.132–138 (printed 105–111): purge train obs whose
  labels overlap test labels (informational overlap Φi ∩ Φj ≠ ∅, e.g. concurrent triple-barrier
  labels); **embargo** train obs immediately after the test set because features are serially
  correlated; Snippet 7.1 `getTrainTimes`; Fig. 7.2/7.3.
- **PBO / CPCV, ch.11–12** — PDF p.182–195 (printed ~156–169): CSCV/CPCV from Bailey et al.
  [2014,2016,2017]; PBO = P(IS-best strategy's OOS Sharpe < 0); Fig. 11.1 example PBO=0.74;
  CPCV algorithm p.192 (partition T into N contiguous groups, all C(N,k) splits, purge+embargo,
  φ[N,k] backtest paths); p.193: E[max of IID sample] ≈ √… ≤ 2·log(I) — the multiple-testing
  inflation term that DSR deflates; CPCV lowers variance of the mean Sharpe estimate
  (`σ²[μ_i] = φ⁻²φσ²_i + φ(φ−1)σ²_i ρ̄`).
- **DSR, ch.11** — PDF p.184–186 + refs p.186: Bailey & López de Prado (2014) JPM 40(5) 94–107,
  SSRN 2460551 — deflated Sharpe corrects for selection bias, non-normality (skew/kurtosis terms).
- **Microstructural features, ch.19** — PDF p.308–327 (printed ~282–301): ch.19 opens p.308 "main
  source is FIX messages…"; p.313: bid-ask spread estimated recursively over rolling window,
  **smoothed with a Kalman filter**; p.314–315: Kyle's λ — regress `Δp_t = λ·b_t·√V_t + ε_t`,
  λ = price impact per unit signed volume (Fig. 19.1 computed on **E-mini S&P 500 futures**);
  p.317 PIN; p.320–323: empirically-motivated LOB features (order-size distribution, cancellations,
  VPIN, OBI); p.323: decide on volume clocks (10k contracts) or significant price changes.
- **Backtest overfitting warnings, ch.11** — PDF p.179–180: "Never backtest until your model has
  been fully specified"; backtest overfitting = selection bias on multiple backtests.

## B. Building Winning Algorithmic Trading Systems (Kevin J. Davey, z-lib copy) — `Trading/`

- **Expectancy** — PDF p.70 (printed 56): expectancy = avg win·win% + avg loser·lose% = **average
  trade net profit**; "calculating expectancy this way does not provide any additional information
  beyond average trade net profit" — i.e. expectancy ≡ mean R per trade; the useful form is in R
  **net of cost**: `E = p·R_win − (1−p)·R_loss − cost`.
- **System quality thresholds** — PDF p.83: initial review filters: avg trade > $50/contract,
  Tharp expectancy > 0.10, slippage+commission $5 commission + 1–2 ticks slippage per round turn,
  max DD "much smaller than" net profit.
- **Walk-forward analysis** — PDF p.64–67 (printed 50–53): WFA = "aggregate of many out-of-sample
  periods stitched together"; performance reports must be based on live or walk-forward results —
  "optimized backtests… are bogus and misleading" (p.67); rule of thumb **5–10 years of data, 30–100
  trades per rule** (p.67).
- **Development pipeline** — PDF p.86: idea → testing/optimization → **Monte Carlo simulation** →
  walk-forward → position sizing → incubation → full-size; ~100–200 (hours) per stage.
- **Profit targets vs let-winners-run** — PDF p.100 (printed 86): "'let your profits run' is a
  tried-and-true malapropism… not always the optimum… Sometimes it is better to hit a target,
  profit based or chart based, then set up for the next entry. **I tend to test with profit targets,
  but also allow for a huge profit on the upper end**" — i.e. fixed target + open tail is the
  robust hybrid; p.188: in a let-winners-run system, 13.6% chance of ≤2 big winners in a year →
  "you have to take every single trade" (missing one kills the year) — argues for fixed targets
  when the signal has a filter (our meta-label/act rule).
- **MAE** — PDF p.121 (printed ~107): maximum adverse excursion used as a diagnostic, not a label.
- **Position sizing** — PDF p.153–157 (printed 139–143): ch.16 defers to Ralph Vince (optimal f);
  Davey's own scheme: **fixed fractional** `N = int(x·Equity/LargestLoss)`, always round down
  (p.157) — anti-ruin (p.79: probability of ruin on a $5k account with positive expectancy can
  still be material; drawdown-of-equity curves).

## C. Thesis - Trading/ (papers/theses)

- **Deng et al., "Deep Direct Reinforcement Learning for Financial Signal Representation and
  Trading", IEEE TNNLS** (`Deep Direct Reinforcement Learning for Financial.pdf`, 49 pp.):
  RDNN = CNN/LSTM feature extractor + **direct RL** policy on top, trained end-to-end; notes
  value-function methods (actor-critic) for continuous actions. Useful only as the negative
  example behind ADR-0002 (end-to-end DRL instability; see `prior-experiments.md`).
- **`Reinforcement Learning in Financial Markets.pdf`** (thesis, 49 pp.): PPO/actor-critic/DQN
  survey (pp.3–21), reward-function design & **reward shaping** pp.6–22, transaction costs
  pp.3,4,9,19,20,23,26,31,37 — costs must be in the reward or the agent learns to churn.
- **`Mastering Financial Pattern Recognition…with Python.pdf`**: candlestick pattern back-testing;
  profit factor everywhere (pp.7,48–125); data-mining bias note p.78. Candlestick patterns ≈ our
  FVG/sweep detectors — supports "raw pattern win rate ~50% after costs; confluence is the
  hypothesis" (research-plan W2).
- **`Data Quality Engineering in Financial Services….pdf`**: manufacturing SPC/control-chart
  techniques for financial data quality — relevant to ingest validation (gaps/dupes/tz) only.
- **`Technical_Analysis_of_the_Financial_Mark.pdf`**: Edwards & Magee — chart-pattern lore
  (triangles, flags); discretionary, no stats — skimmed only.

## D. MSc DSA/ML/

- **`ML Evaluation Metrics.pdf`** (28 pp.): imbalance pp.2,6,11,27; calibration/ECE pp.16,25.
  No PR-AUC/ROC content extracted (scanned images in parts) — note as partially readable.
- **`Designing Machine Learning Systems.pdf`** (Chip Huyen, 390 pp.): class imbalance pp.122–138;
  calibration pp.169,201–204,287; **data leakage / lookahead pp.9,139,146–166,378–381** — the
  standard taxonomy we already enforce (closed-bar features, shift(1), embargo).
- `ML Aurélien Géron v3`, `Deep Learning from Scratch`, `AI Engineering`, `Text Analytics`,
  `Python for Finance` (Hilpisch): skimmed for trading-relevant content — Hilpisch is pandas/
  data-handling for finance (no alpha), Géron = sklearn workflows (metrics chapter overlaps
  `ML Evaluation Metrics`); nothing that changes our pipeline beyond what `ml-research.md`
  already captured. **Note:** several MSc DSA PDFs have image-heavy pages; extraction partial.

## E. Web 2024–2026 (full citations in the synthesis doc)

Key items captured: arXiv:2604.27150 (TP/SL grid, expectancy, costs), arXiv:2502.02619 +
arXiv:2408.10932 (PPO/SAC quant-fin surveys, reward shaping w/ costs), arXiv:2503.17927,
arXiv:2511.08571, arXiv:2608.01494 (fractional Kelly / conformal Kelly), arXiv:2507.05470 (TCP),
arXiv:2502.00818 (ECI), arXiv:2511.13608 (conformal TS survey), arXiv:2409.14792 (ACI multi-step),
"Conformal Prediction for Financial Returns: Where Coverage Survives and Where It Breaks"
(conformal.marketmaker.cc), arXiv:2511.15123 + Event-MoE (AIMS ERA 2026.392) + CAMEF
(arXiv:2502.04592) (event-conditional forecasting), arXiv:2503.14814 + arXiv:2507.22712 +
arXiv:2510.08085 (Hawkes LOB), arXiv:2510.03236 + arXiv:2601.05716 + arXiv:2505.08180 +
Örebro WP 14-2025 (HMM/Kalman regime switching, intraday U-shape in index futures),
arXiv:2505.19617 + arXiv:2505.23084 + arXiv:2501.07580 (GBM+ARIMA/GARCH/LSTM hybrids),
Technologies 14(1):54 / preprints 202510.0958 (ROC-AUC misleading under imbalance; MCC/F2/H),
arXiv:2608.23808 MinervaScore, arXiv:2608.27734 (leakage-safe eval of strategy discovery),
Cont–Kukanov–Stoikov OFI (R² 50–65% at 10s–1min) + deep-ofi GitHub refutation (raw book state
beats OFI alone at capacity), Han–Zhou–Zhu 2014 (ATR trailing stops +28% Sharpe vs fixed exits,
15 futures mkts), MES 45-combination cost study (33/45 survive 0.848 pt friction).
