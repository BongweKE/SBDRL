# Literature + books synthesis — what to do next on SBDRL (2026-12-17)

Scope: local books (`/home/pro-g/Documents/BOOKS/…`, extraction notes in
`docs/research/inbox/books-extraction-2026-12-17.md`) + 2024–2026 web literature. Companion to
`docs/research/inbox/ml-research.md` (2026-03-30) and `lit-metrics-edge.md`.

**Our setup (recap):** 1-min ES futures → ICT Silver Bullet killzone confluence events
(sweep→MSS→FVG) → ~95–125 features → LightGBM 3-class under anchored WFO + purged/embargoed CV
(embargo = 60 bars) → isotonic + Mondrian/APS conformal → act rule (singleton {win} ∧ p̂_cal ≥
p_thresh) → gate v2. Labels: triple-barrier variants; best so far **w45 × SL=sweep-extreme ×
TP=DoL** (es-v4-w45sltpdol: pooled PR-AUC 0.589 vs base 0.483, PBO 0.056, DSR ~0.8–1.0; net of
per-killzone cost AM +0.20–0.34R, PM +0.08–0.25R, London −0.7..−1.0R; cost model AM 0.112R /
PM 0.125R / London 1.2R). W14: es-v5-w60sltpdol pooled PR-AUC 0.602, MCC 0.211, 244 trades,
cum_R +47.6, expectancy +0.195R, DSR 1.0. Open gaps: PM PR-AUC CI miss, expectancy CI-lo
−0.065 at n=168–275 (need n≥300), ECE 0.108, conformal coverage 0.80–0.82 < 0.85 band.

Each topic below: **key finding → source → applicability to our setup → effort → metric it moves →
concrete experiment**.

---

## 1. TP/SL ratio optimization under transaction costs (expectancy = p·R − (1−p))

- **Key finding:** Exit policy (TP/SL) shapes realized expectancy as much as the entry signal; the
  only robust criterion is **net expectancy E = p·(R−c) − (1−p)·(1+c) > 0**, i.e. breakeven win rate
  **p* = (1+c)/(1+R+c)** — at our AM cost c=0.112R, R=1 needs p*>0.527, R=2 needs p*>0.357, R=3
  needs p*>0.265. Neither "high win rate + tight TP" nor "low win rate + wide TP" is universally
  better; TP and SL are inversely coupled (wider SL ⇒ lower optimal TP). On costs: a 45-combination
  MES study found 33/45 profitable frictionless combos stayed profitable at 0.848 pt friction, but
  7 flipped negative; one unmodeled tick of ES slippage ($12.50) can flip a strategy. ATR-trailing
  exits ("let winners run") beat fixed targets on 15 futures markets over 20y (Han, Zhou & Zhu
  2014: +28% Sharpe, −19% maxDD) but are parameter-sensitive; Davey's robust compromise is
  **fixed chart/target TP + open upper tail** (Davey PDF p.100), which is exactly our TP=DoL
  (chart-based) + SL=sweep-extreme geometry.
- **Sources:** arXiv:2604.27150 (2026 TP/SL grid on autonomous agents, +56% Sharpe from exit
  optimization, expectancy framing); Davey, *Building Winning…* PDF p.70, 83, 100, 188 (printed
  56, 69, 86, 174); MES friction study & Han–Zhou–Zhu via web (2025); arXiv:1411.5062 (mean-
  reversion with costs + stop-loss).
- **Applicability:** Directly actionable — our label matrix already varies tp_r {1.5, 3.0} ×
  {slsweep, tpdol}; the W14 winner uses TP=DoL (a *variable* R = dist_dol/ATR, not fixed R). We
  should compute the **realized (p, R, c) frontier per killzone** and pick the tp_r that maximizes
  E net of the per-killzone cost, not PR-AUC alone. With hit_rate 0.63 and payoff ≈1.0 at w45, the
  AM edge is consistent with R≈1, p≈0.63 > p*=0.527 — but PM (PR-AUC CI miss) may need a *wider*
  TP (lower p* threshold) or tighter act rule.
- **Effort:** Low — relabel + retrain only (label variants already exist behind `VariantsConfig`).
- **Metric moved:** expectancy net of cost (primary), cum_R, breakeven_cost_R; secondarily
  PR-AUC/MCC per killzone.
- **Concrete experiment:** sweep `tp_r ∈ {1.0, 1.5, 2.0, 3.0} × w ∈ {45, 60} × {slsweep, tpdol}`
  under gate v2 with `--exclude-killzones SB_London`, and for each run log the realized
  `(p, payoff, cost_R, E_net, p*)` per killzone; select by **E_net CI-lo**, tie-break PR-AUC
  CI-lo. Add a `tp_mode="dol_cap"` variant: TP = min(DoL, tp_r·R) to cap open-tail risk (Davey's
  "fixed target + huge upper end" hybrid).

## 2. Meta-labeling (secondary model on frozen primary signals)

- **Key finding:** Meta-labeling = a secondary model that takes the primary model's **side** as
  given and learns **whether to act (bin ∈ {0,1} by PnL) and how much to size**; build the primary
  for **high recall**, then use the meta-labeler to fix precision. Overfitting is reduced because
  the secondary model never decides the side. 2025–26 empirical reports: secondary reliability
  estimator lifted SPY "Up" precision 55%→70% at lower recall — the right trade when each trade
  costs ~0.11R.
- **Sources:** AFML ch.3 §3.6, PDF p.77–82 (printed 51–56), esp. Snippet 3.7 (p.78) and p.79–80;
  arXiv:2510.26353 + 2026 practitioner reports (alphaXiv/MQL5/Nydar) cited in web search.
- **Applicability:** This is precisely our **act/abstain rule made learnable**. Today the rule is
  (conformal singleton ∧ p̂_cal ≥ p_thresh) tuned on pooled val tails; a meta-labeler replaces/augments
  it with a binary GBM on {p̂_cal, conformal set size, ensemble std, killzone, spread/cost_R,
  dist_dol_R, pd_pos, atr_pctile} → P(act). ADR-0002-compliant: side still comes only from the
  frozen GBM; the meta-model only filters/sizes. Directly attacks our two open gate fails:
  expectancy CI-lo −0.065 at n=168–275 (filter losers → E_net up) and PM PR-AUC CI miss (per-kz
  thresholds).
- **Effort:** Medium (new label `y=1{net R>0}` per event, one extra model per fold, pooled-val
  tuning like the act rule).
- **Metric moved:** expectancy net of cost & its CI-lo (primary), n_trades ≥ 300 feasibility,
  precision@acted, MCC; PR-AUC on acted subset.
- **Concrete experiment:** add `label_mode="meta"` (binary, label = sign of net R after cost_R)
  and train a small LightGBM (num_leaves 7, min_data_in_leaf 10) on the frozen primary's OOS
  predictions per fold; act = meta-p̂ ≥ τ tuned on pooled purged val tails with min_act_rate 0.30;
  compare vs current conformal-singleton rule on es-v5-w60sltpdol under gate v2.

## 3. Purged cross-validation / embargo / walk-forward hygiene

- **Key finding:** Overlapping triple-barrier labels leak across folds unless **purged**; serially
  correlated features leak across the boundary unless **embargoed**. 2025–26 rule of thumb:
  `embargo = max(1% of timeline, 1.5× longest label horizon)`. WFO = the only honest performance
  report ("optimized backtests are bogus", Davey p.67); 5–10y data, 30–100 trades/rule minimum.
- **Sources:** AFML ch.7 §7.4 PDF p.132–138 (printed 105–111, Snippet 7.1, Fig. 7.2/7.3); AFML
  ch.12 CPCV PDF p.190–195; Davey PDF p.64–67, 86–87 (printed 50–53, 72–73); 2025–26 guides
  (mathieuajaka.com, python.financial, halleytech).
- **Applicability:** We already purge + embargo=60 bars = 1× the default vertical horizon. Two
  upgrades: (a) **embargo = max(60, 1.5×vertical)** → 90 bars for v60 labels — cheap and directly
  deflates PBO; (b) log the **complete trial ledger** (n_trials = every variant × param combo
  actually run, not just 14) so DSR's N=M is honest — currently `n_trials=14` looks like the whole
  matrix but W9–W14 searched far more.
- **Effort:** Low.
- **Metric moved:** PBO, DSR, PR-AUC CI width (all tighten/honest-ify).
- **Concrete experiment:** re-run es-v4/v5 label-best configs with `embargo_bars=90` and
  `n_trials` = full variant-matrix count; report PBO/DSR delta.

## 4. Microstructure feature engineering on 1-min bars

- **Key finding:** Order-flow imbalance (OFI, Cont–Kukanov–Stoikov 2014) has R² 50–65% vs
  contemporaneous 10s–1min price moves; multi-level OFI > top-of-book; **but** a controlled
  refutation (deep-ofi, 2025) shows raw book *state* (queue imbalance) beats OFI alone once model
  capacity is controlled — combine flow + state. On bars only, the proxies are: signed volume
  (close>open), body/wick decomposition, Kyle's λ regression `Δp ~ λ·signed√V` (AFML estimates λ
  **on E-mini S&P futures**, Fig. 19.1), Roll spread, Amihud ILLIQ, VPIN-style toxicity,
  volume-burst z-scores (Hawkes-style clustering proxy).
- **Sources:** AFML ch.19 PDF p.308–327 (printed ~282–301), esp. p.313 Kalman-smoothed spread,
  p.314–315 Kyle λ on ES; Cont et al. 2014 via tradingstrategy.ai/emergentmind; arXiv:2507.22712
  (order-book filtration & directional signal extraction); deep-ofi GitHub (jaefit, 2025);
  arXiv:2503.14814 (Hawkes LOB intro).
- **Applicability:** We already ship Amihud ILLIQ, Roll spread, OFI, VWAP dev on ES 1-min (volume
  block live since ROUND12). Add: Kyle-λ rolling regression, signed-volume OFI proxy, wick/body
  ratios, cancellation-proxy (range vs body), volume-burst z. These are exactly the features that
  should explain sweep→MSS displacement quality.
- **Effort:** Low–medium (features module only, causal by construction).
- **Metric moved:** pooled + per-killzone PR-AUC (esp. London, which is spread-dominated),
  MCC.
- **Concrete experiment:** add 6 bar-level microstructure features, re-run es-v5-w60sltpdol WFO;
  SHAP-check that sweep-quality × λ features rank top; gate on PR-AUC CI-lo per killzone.

## 5. AFML-style financial ML core (bet sizing, triple barrier, PBO/DSR) — book backbone

- **Key finding:** (a) Triple-barrier labels with pt/sl as multiples of a vol estimate are the
  standard; (b) bet size from predicted probability via the z-statistic
  `z=(2p−1)/√(2p(1−p))`, `m =` monotone map of z (AFML §10.3) — with meta-labeling, multiply by
  side then average active bets (§10.4); (c) PBO via CPCV and DSR (Bailey–López de Prado 2014,
  SSRN 2460551) are the selection-bias yardsticks; "never backtest until the model is fully
  specified" (AFML p.180).
- **Sources:** AFML ch.3 PDF p.72–75; ch.10 PDF p.168–175; ch.11–12 PDF p.179–195; ch.14 DSR refs
  p.186.
- **Applicability:** Our gate already implements PBO/DSR/CPCV (ADR-0007). The missing AFML piece is
  **probability→size mapping**: today sizing is binary act/abstain; add continuous size
  `m = clip(κ·z(p̂), 0, 1)` (fractional-Kelly-style, κ≈½) so expectancy compounds with
  confidence — but note our evaluation is in R per trade, so sizing shows up as **weighted
  cum_R/Sharpe**, keep expectancy per unit risk as the gate metric.
- **Effort:** Low.
- **Metric moved:** cum_R, Sharpe/Sortino, maxDD (sizing), expectancy per unit risk unchanged by
  construction.
- **Concrete experiment:** post-hoc sizing sweep on the frozen es-v5 OOS acted set:
  `size ∈ {0/1 binary, 0.5·m, m, 2·m clipped}` with `m` from AFML z-map on p̂_cal, evaluated with
  cost_R per event; pick max DSR under the same N.

## 6. Event-conditional time series at known event times (news/killzones)

- **Key finding:** For scheduled events (FOMC/CPI/NFP), event-conditional models (Event-MoE,
  CAMEF) beat unconditional ones by conditioning on the event calendar; high-frequency event
  studies use GARCH/HAR for the vol response; regime-switching HMMs on intraday returns capture
  the U-shaped intraday vol/volume in index futures (Örebro WP 14-2025 on ES/NQ), and
  Kalman+Markov-switching hybrids adapt signal extraction to regimes (arXiv:2601.05716); S&P 500
  5-min regime-switching vol forecasting (arXiv:2510.03236); ML intraday volume models confirm the
  killzone U/J-shape (arXiv:2505.08180). Hawkes processes model order-arrival clustering and
  transient impact (arXiv:2503.14814, 2504.10282, 2510.08085) — on 1-min bars the practical proxy
  is volume-burst/excitation z-scores, not full LOB Hawkes.
- **Sources:** arXiv:2511.15123 (causal event studies); Event-MoE AIMS ERA doi:10.3934/era.2026392;
  CAMEF arXiv:2502.04592; arXiv:2411.16244 (event→FX vol); arXiv:2510.03236; arXiv:2601.05716;
  arXiv:2505.08180; Örebro WP 14-2025; Hawkes: arXiv:2503.14814, 2507.22712, 2510.08085, 2504.10282.
- **Applicability:** We already have news flags [t−15, t+30] and high-impact masks. Cheap wins:
  (a) **event-conditional features**: minutes-to-next high-impact event, inside-event flag, and
  interaction with killzone; (b) **GARCH(1,1) σ̂_t as a scale feature** (and as R-size denominator —
  we currently use median ATR per kz) — matches AFML's vol-target convention; (c) a **2-state
  HMM regime feature** (trend/vol regimes on 1-min returns) either as feature or to switch
  act-thresholds per regime — directly targets intraday seasonality/killzones; (d) Hawkes proxy =
  rolling volume-burst z. Note ROUND12 already found the European-open effect on ES London
  (CI-lo 0.582 on slsweeptpdol) — consistent with the U-shape literature.
- **Effort:** Low–medium (features + optional HMM fit per fold).
- **Metric moved:** per-killzone PR-AUC (esp. London & PM), coverage, ECE under news regimes.
- **Concrete experiment:** add `mins_to_news, in_news_window, garch_sigma, hmm_regime (2-state,
  rolling 20d fit)` to the feature set; re-run WFO on es-v5-w60sltpdol; also try per-regime
  p_thresh ∈ {tuned, tuned±0.05}.

## 7. RL for position sizing / meta-labeling on frozen GBM signals (PPO/SAC, reward shaping with costs)

- **Key finding:** 2024–25 surveys (arXiv:2408.10932) confirm PPO/SAC are the workhorses for
  quant-fin RL; reward **must include transaction costs** or the agent learns to churn (RL-in-
  finance thesis pp.3,19,20; arXiv:2502.02619 shows cost-aware PPO with future-looking rewards);
  delayed-reward handling matters for multi-bar holds (PMLR 2411.17861). Fractional/impact-
  adjusted Kelly sizing is the strong non-RL baseline (arXiv:2503.17927, 2511.08571: gold futures
  2015–2025 Sharpe 2.88 net of 0.7bps + square-root impact, fractional Kelly controlled DD).
- **Sources:** arXiv:2408.10932; arXiv:2502.02619; PMLR arXiv:2411.17861; `Reinforcement Learning
  in Financial Markets.pdf` pp.3–22 (reward shaping pp.6–22, costs pp.9,19,20,23,26,31,37);
  `Deep Direct RL…` (Deng et al., IEEE TNNLS) as the end-to-end negative example;
  arXiv:2503.17927, arXiv:2511.08571, arXiv:2608.01494 (Conformal Kelly), SSRN 5284131.
- **Applicability + ADR-0002 flag:** ADR-0002 allows DRL **only as sizing/meta-layer on frozen
  GBM signals — no conflict** as long as the policy never emits the side. Recommended: PPO with
  action = size ∈ [0,1] (or {0, ½, 1}), state = event features + p̂_cal + conformal info,
  reward = **net R after cost_R, minus λ·|Δsize|** (cost-aware shaping), trained on the frozen
  OOS event stream per WFO fold (or on train folds only, evaluated OOS). Compare against the
  cheap AFML-z / fractional-Kelly sizing from §5 — RL must beat that, not just beat binary.
- **Effort:** High (env, reward, stability; the 21 legacy DRL runs failed exactly here —
  `prior-experiments.md`).
- **Metric moved:** expectancy net of cost, cum_R, Sharpe, maxDD; n_trades unchanged (act rule
  stays the GBM+conformal one).
- **Concrete experiment (research sandbox only):** `requirements-drl.txt` PPO, 3-action sizing
  {0, 0.5, 1}, reward = ret_R·size − cost_R·|Δsize|, episodes = contiguous killzone days from
  **train folds only**, evaluated on the es-v5 OOS acted events; gate = beats binary sizing on
  DSR-adjusted cum_R with PBO ≤ 0.10 over seeds.

## 8. Hybrid models (GBM + time-series residuals; GBM + RL sizing layer)

- **Key finding:** 2024–25 hybrid studies find ARIMA/ARFIMA + XGBoost/LightGBM residual-stacking
  and GBM+LSTM ensembles outperform either alone for price/return forecasting
  (arXiv:2505.19617; ARIMA→GARCH→XGBoost residual chain, 2024; arXiv:2505.23084 CatBoost+LightGBM+
  LSTM; LightGBM feature engineering with GARCH vol regimes arXiv:2501.07580). For *direction at
  events*, the useful hybrid is GBM-probability blended with a **HAR-RV/GARCH residual-sign model**
  (econometric baseline) — ensemble average of probabilities, both under the same WFO.
- **Sources:** arXiv:2505.19617, arXiv:2505.23084, arXiv:2501.07580, AJCIS 2024 (francis-press).
- **Applicability + ADR flag:** ADR-0002 says signals = supervised GBM. A HAR-residual *signal*
  blended into the side decision would **conflict with ADR-0002** — keep HAR/GARCH as **features and
  as a sizing/vol-scale layer** (allowed), or file an ADR amendment if we want it as a co-signal.
  GBM + RL sizing layer = §7, compliant.
- **Effort:** Medium.
- **Metric moved:** pooled PR-AUC (if feature-only), expectancy/cum_R (if sizing layer).
- **Concrete experiment:** add HAR(1,5,22)-residual-sign and GARCH σ̂ as features (not a co-signal)
  to the §4/§6 feature run; optionally blend GBM p̂ with HAR-residual logistic p̂ at 50/50 on val
  tails and only promote to a co-signal via ADR amendment if val PR-AUC gain is significant.

## 9. Conformal prediction for finance (coverage under non-exchangeability)

- **Key finding:** Split/Mondrian conformal holds ~90% marginal coverage under stationary
  dependence (AR/GARCH) but **breaks under abrupt regime shifts**; ACI (arXiv:2409.14792),
  EnbPI, block CP, TCP (arXiv:2507.05470) and ECI (arXiv:2502.00818) restore target coverage
  online under non-exchangeability; survey arXiv:2511.13608. "Conformal Kelly" (arXiv:2608.01494)
  uses interval width as the scale for fractional-Kelly sizing — coverage transfers but the
  economics don't automatically.
- **Sources:** conformal.marketmaker.cc paper ("Where Coverage Survives and Where It Breaks");
  arXiv:2507.05470, 2502.00818, 2511.13608, 2409.14792, SSRN 5946791 (ACI + change-point),
  arXiv:2608.01494.
- **Applicability:** Our OOS coverage is 0.80–0.82 vs the [0.85, 0.95] band — exactly the
  regime-break failure mode (killzones/news are abrupt shifts). We already have the
  `--adaptive-conformal` passthrough (W14) and per-killzone α-margin (w11) — enable **ACI online
  on the OOS stream per killzone** (Mondrian ACI), keep calibration fit on purged train tails
  only.
- **Effort:** Low (flag + per-kz ACI, already plumbed).
- **Metric moved:** conformal coverage (primary, target [0.85,0.95]), ECE, and act-rate at fixed
  α; secondarily expectancy (better act set).
- **Concrete experiment:** run es-v5-w60sltpdol with `adaptive_conformal=true`,
  `alpha_margin={SB_AM:0.05, SB_PM:0.08, SB_London:0.10}` (PM under-covers most), γ (ACI step)
  grid {0.005, 0.01, 0.02} on val; gate on OOS coverage ∈ band **per killzone**.

## 10. Criticisms of PR-AUC / selection bias (PBO, DSR) and practical fixes

- **Key finding:** ROC-AUC is misleadingly optimistic under imbalance; PR-AUC is base-rate
  dependent and hard to compare across killzones/datasets — report **MCC (or F2/H-measure) +
  Brier + PR-AUC with base rate**, and threshold metrics (precision@k, expectancy at the act
  threshold) alongside (Technologies 14(1):54, 2026; preprints 202510.0958; arXiv:2604.13882,
  2505.07033). Selection bias: DSR/PBO only work with a **complete trial ledger** (every
  backtest run counted in N); MinervaScore (arXiv:2608.23808) bundles DSR+PBO+SPA+MinTRL into one
  robustness grade; leakage-safe search-aware eval of strategy discovery (arXiv:2608.27734);
  implementation risk is a separate, unquantified error source (arXiv:2603.20319).
- **Sources:** as above + AFML ch.11–12 (PDF p.179–195) + Bailey–López de Prado 2014 (SSRN
  2460551); our own `eval/overfit.py` implements CPCV-PBO + corrected DSR (evaluation.md).
- **Applicability:** Our gate already uses PBO ≤ 0.10 and corrected DSR with N logged — keep, but
  (a) set `n_trials` = **full matrix size** across W9–W14 runs (honest N), (b) add per-killzone
  **MCC + precision@acted + Brier-vs-base** to gate v2 alongside PR-AUC CI-lo (PR-AUC base varies
  0.37–0.52 across killzones), (c) report expectancy CI-lo (block bootstrap by day — already
  implemented) as the primary economic gate.
- **Effort:** Low (gate/metrics only).
- **Metric moved:** gate honesty — PBO/DSR under true N; MCC/precision@acted as co-primaries.
- **Concrete experiment:** extend `scripts/eval_gate.py --profile v2` with `mcc ≥ 0.05` per
  killzone, `precision@acted ≥ base+0.05`, `expectancy_ci_lo > 0` at n≥300, and DSR recomputed
  with N = total configs logged in `evals/` manifest.

---

## Top-10 ranked recommendations (by expected gate impact / effort)

| # | Recommendation | Effort | Metric moved | ADR check |
|---|----------------|--------|--------------|-----------|
| 1 | **TP/SL frontier sweep**: `tp_r {1.0,1.5,2.0,3.0} × w {45,60} × {slsweep,tpdol}` + new `tp_mode="dol_cap"` (TP=min(DoL, tp_r·R)); select by **E_net CI-lo at per-kz cost**, tie-break PR-AUC CI-lo (§1) | Low | expectancy net, cum_R, breakeven_cost_R | OK (labels only) |
| 2 | **Meta-labeling act-rule v2**: binary GBM on frozen primary (p̂_cal, conformal size, cost_R, kz, dist_dol_R…) with label = 1{net R>0}; tune τ on pooled purged val (§2) | Medium | expectancy CI-lo, precision@acted, n≥300 feasibility | OK — filters/sizes only, side stays GBM (ADR-0002) |
| 3 | **Adaptive conformal (ACI) per killzone** + per-kz α margin {AM 0.05, PM 0.08, London 0.10} to fix coverage 0.80→[0.85,0.95] (§9) | Low | coverage, ECE, act-rate | OK (ADR-0005) |
| 4 | **Embargo hardening**: embargo = max(60, 1.5×vertical)=90 bars; honest `n_trials` = full W9–W14 matrix in DSR N (§3, §10) | Low | PBO, DSR | OK (ADR-0007) |
| 5 | **Bar-level microstructure features**: Kyle-λ rolling regression, signed-volume OFI, body/wick, volume-burst z (Hawkes proxy) (§4) | Low–med | per-kz PR-AUC (London/PM), MCC | OK (features) |
| 6 | **Event-conditional features**: mins-to-news, news-window flag, GARCH(1,1) σ̂ as R-scale, 2-state HMM regime feature; per-regime p_thresh (§6) | Low–med | per-kz PR-AUC, coverage under news | OK (features) |
| 7 | **Probability→size mapping** (AFML §10.3 z-map, fractional κ≈½) on the frozen OOS acted set; evaluate weighted cum_R/Sharpe at same DSR N (§5) | Low | cum_R, Sharpe, maxDD | OK (sizing) |
| 8 | **Gate v2 metric hygiene**: add per-kz MCC, precision@acted, expectancy CI-lo>0 @n≥300; PR-AUC stays but reported with base rate (§10) | Low | gate honesty | OK |
| 9 | **HAR/GARCH residual features** (not co-signal) blended into GBM feature set; co-signal only via ADR amendment (§8) | Medium | pooled PR-AUC | Flag: co-signal would conflict ADR-0002 |
| 10 | **RL sizing sandbox** (PPO, action=size {0,½,1}, cost-aware reward, train folds only) vs fractional-Kelly sizing from #7 (§7) | High | expectancy net, DSR-adjusted cum_R | OK if sizing/meta only (ADR-0002) |

**Conflicts with ADRs:** none of #1–#8, #10 conflict. #9 conflicts **only if** HAR/GARCH becomes
a side-signal; as features/sizing it is fine. RL must never emit raw side signals (ADR-0002) — #10
is compliant. All confidence layers stay under ADR-0005.

**Suggested W15 order:** 4+8 (free hygiene) → 3 (coverage) → 1 (label frontier) → 2 (meta-label)
→ 5+6 (features) → 7 (sizing) → 9 → 10. Expected combined effect: expectancy CI-lo > 0 at
n≥300 (via #1+#2), coverage in band (#3), PBO ≤ 0.10 with honest N (#4), per-kz PR-AUC CI-lo >
base in AM+PM (#5/#6).

## References

Books (local, page = PDF page of pdftotext extraction):
- López de Prado, *Advances in Financial Machine Learning* — meta-labeling ch.3 §3.6 p.77–82;
  triple-barrier p.72–75; purged/embargo ch.7 p.132–138; bet sizing ch.10 p.168–175; PBO/CPCV
  ch.11–12 p.179–195; microstructure ch.19 p.308–327; DSR refs p.186.
- Davey, *Building Winning Algorithmic Trading Systems* — expectancy p.70; thresholds p.83;
  walk-forward p.64–67, 86–87; targets vs trailing p.100, 188; MAE p.121; sizing ch.16 p.153–157.
- Deng et al., IEEE TNNLS, *Deep Direct RL for Financial…* (in `Thesis - Trading/`) — end-to-end
  DRL negative example. *Reinforcement Learning in Financial Markets* (thesis) — reward shaping
  pp.6–22, costs pp.9,19–26,31,37. Géron / Huyen / Hilpisch / ML-Evaluation-Metrics — leakage,
  imbalance, calibration taxonomy (see inbox notes).

Web 2024–2026 (accessed 2026-12-17):
- arXiv:2604.27150 (TP/SL parameterization, expectancy, costs) · arXiv:1411.5062 ·
  Han–Zhou–Zhu 2014 & MES 45-combo friction study (via TradingView/EdgeTools/algorithmic.io, 2025)
- arXiv:2408.10932 (RL in quant finance survey) · arXiv:2502.02619 (cost-aware PPO) ·
  PMLR arXiv:2411.17861 (delayed rewards) · arXiv:2510.26353 (meta-labeling reliability)
- arXiv:2503.17927 (fractional Kelly, CLT corrections) · arXiv:2511.08571 (gold futures,
  impact-adjusted fractional Kelly) · arXiv:2608.01494 (Conformal Kelly) · SSRN 5284131
- arXiv:2507.05470 (TCP) · arXiv:2502.00818 (ECI) · arXiv:2511.13608 (conformal TS survey) ·
  arXiv:2409.14792 (ACI multi-step) · SSRN 5946791 (ACI + change-point) ·
  conformal.marketmaker.cc ("Conformal Prediction for Financial Returns…")
- arXiv:2511.15123 (causal event studies) · AIMS ERA doi:10.3934/era.2026392 (Event-MoE) ·
  arXiv:2502.04592 (CAMEF) · arXiv:2411.16244 (events→FX vol) · arXiv:2510.12911 (candlestick
  spot covariance at events)
- arXiv:2503.14814, 2510.08085, 2507.22712, 2504.10282, 2511.18117, 2510.26438 (Hawkes LOB /
  order-flow filtration)
- arXiv:2510.03236 (S&P 500 regime-switching vol) · arXiv:2601.05716 (Kalman + Markov-switching
  signal extraction) · arXiv:2505.08180 (intraday volume ML) · Örebro Univ. WP 14-2025 (U-shaped
  intraday vol in index futures) · AIMS DSFE doi:10.3934/DSFE.2025019 (ensemble-HMM regime voting)
- arXiv:2505.19617, 2505.23084, 2501.07580, AJCIS 2024 (GBM+ARIMA/GARCH/LSTM hybrids)
- Technologies 14(1):54 (2026) & preprints 202510.0958 (ROC-AUC misleading under imbalance; MCC/F2/H)
  · arXiv:2604.13882, arXiv:2505.07033 (metric selection) · arXiv:2608.23808 (MinervaScore) ·
  arXiv:2608.27734 (leakage-safe eval of LLM strategy discovery) · arXiv:2603.20319
  (implementation risk) · Cont–Kukanov–Stoikov 2014 OFI (R² 50–65% @10s–1min) · jaefit/deep-ofi
  (raw book state beats OFI at capacity)
