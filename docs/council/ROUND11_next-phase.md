# Council ROUND 11 — next-phase experiment design (2026-12-16)

**Status:** design doc, no code. **Inputs read:** `docs/council/ROUND5_COUNCIL.md` …
`ROUND10_PACKAGING.md` (all rounds), `docs/research-plan.md`, `docs/evaluation.md`,
`docs/strategy.md`, `docs/models.md`, `evals/*.json` (real run metrics), `docs/research/inbox/ml-research.md`,
`/home/pro-g/NOTES/Trading/Models/Silver Bullet.md` + `SB according to NotebookLM.md`.
`docs/council/ROUND11_diagnosis.md` does **not** exist yet on `origin/main` @ `910eb2b`; per the
brief this plan was designed independently from ROUND5–10 + `docs/research-plan.md` + `evals/*.json`.
If a diagnosis round lands later and contradicts anything here, that round wins and this doc is amended.

**Question answered:** given the ROUND5–10 evidence (no ranking edge on SPX CFD; best
w45×v60 +0.113R @ 0.1R on n=100 with CI including 0; PBO 0.28–0.50; corrected DSR 0.04–0.24;
conformal coverage 0.68–0.95; ECE 0.05–0.16), what is the NEXT phase experiment matrix?

---

## 0. Evidence base — what our actual numbers say

All numbers below are from committed `evals/*.json` (leak-free, embargoed, gate-checked runs on
`h0d4r1/SPX` @ pinned revision `283f84c…`, 3,497,069 1-min bars, 2010–2023 ex-2013, NY-tz):

| run | labels | events | folds | pooled PR-AUC (base) | per-kz PR-AUC CI lower | acted | exp @0.1R (CI) | PBO | DSR | ECE | cov. | MCC | Brier (base) | gate |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline (pre-fix v2) | w30×v60 | 3,912 | 131 | 0.318 (0.325) | — | 918 | +0.033R (sign-corrupted) | — | 0.03 | 0.273 | — | — | — | FAIL |
| gbm-v3-leakfree | w30×v60 | 858 | 33 | 0.403 (0.402) | AM 0.291, Lon 0.261, PM 0.336 | 0 | — | — | — | 0.142 | 0.945 | −0.026 | 0.264 (0.240) | FAIL 3/12 |
| gbm-v5-leakfree-tuned | w30×v60 | 858 | 33 | 0.396 (0.402) | — | 16 | +0.125R | 0.50 | 0.238 | 0.171 | 0.699 | — | — | FAIL |
| **gbm-v5-w45** | **w45×v60** | **1,155** | **96** | **0.384 (0.381), CI [0.342, 0.438]** | Lon 0.323, **AM 0.330**, PM 0.314 | **101** | **+0.113R [−0.170, +0.403]** | **0.28** | **0.245** | 0.159 | 0.682 | −0.008 | 0.265 (0.236) | FAIL 3/14 |
| gbm-v6 (w45×v30) | w45×v30 | 1,155 | 96 | 0.368 (0.379) | all ≤ 0.315 | 17 | −0.171R | 0.50 | 0.037 | **0.046** | 0.742 | −0.023 | 0.244 (0.235) | FAIL 2/14 |
| gbm-v6-am | w45 AM only | 544 | 134 | 0.377 (0.365) | — | 0 | — | — | — | 0.028 | 0.923 | **+0.062** | 0.233 (0.232) | FAIL |
| gbm-v6-london / -pm | w45 per-kz | 298 / 313 | 81 / 78 | 0.364 (0.376) / 0.363 (0.384) | — | 3 / 3 | −1.0R / −1.0R | — | — | 0.071 / 0.059 | 0.771 / 0.939 | — | — | FAIL |

Facts that constrain the next phase (from the run artifacts):

- **Event scarcity is the binding constraint.** w30→w45 raised events 858→1,155 and folds 33→96;
  w60 labels exist (1,274 events) but were never trained on. Per-killzone at w45: London 298 / AM 544 /
  PM 313. Train folds carry ~35–56 events at w30 (ROUND7: this made the GBM a constant 0.5 predictor;
  w45 still has **57/96 constant folds**, AM-only run **134/134 constant**).
- **Best trading number is real but not significant.** w45×v60: 101 acted trades, hit 0.39,
  payoff 1.84 @0.1R, cum +11.3R, Sharpe/trade 0.77, maxDD −16R, **breakeven cost 0.298R/trade**,
  positive years 4/9 (0.44). CI on expectancy at 0.1R is [−0.170, +0.403] — includes 0 at n=100.
- **Ranking is at base rate everywhere.** Pooled PR-AUC ≈ base in every run (0.364–0.403 vs base
  0.365–0.402); the only per-killzone CI lower clearing 0.325 was AM at w45 (0.330). PM was
  "clearing" on v3 only because the model was constant there (noise).
- **Confidence layer is now honest but under-powered.** Mondrian conformal fixed ECE on v6
  (0.159→0.046) but OOS coverage is 0.68–0.74 on the pooled runs (band [0.85, 0.95]) — the act
  rule (singleton {win} ∧ p_cal ≥ 0.5, α=0.2 tuned on pooled val with `constraints_met=false`)
  acts on ~12% of events, which is why n=100.
- **Data limits:** SPX CFD has `Volume=0` (volume block dead, gated off), a CFD-reset bar, no real
  overnight session (the 03:00–04:00 "London" killzone is the most affected), and news flags never
  overlap killzones. NSX second dataset is empty (ROUND9 addendum).
- **v30 horizon is worse than v60** (0.368 vs 0.384 pooled PR-AUC; −0.171R vs +0.113R): shorter
  horizons on 1-min SPX are *less* predictable here, consistent with literature (§1).

### 1. What the literature says is achievable at 1-min (calibration for expectations)

- 1-min/5-min OHLCV-only direction prediction is at ~coin-flip after costs: a large 1-min study
  found regularized models converge to a conditional mean ≈ 0, test error within 1% of naive
  baseline (arXiv:2605.17724, MNQ 1-min LSTM vs GBM, OOS accuracy 50.00%; accessed 2026-12-16).
- Where 5-min predictability exists, it is small and mostly eaten by costs: Aleti–Bollerslev–
  Siggaard, "Intraday Market Predictability Culled from the Factor Zoo" (Mgmt Science
  MS-FIN-2023-01657; JFE 21(2):485 version "Intraday Market Predictability: A Machine Learning
  Approach", https://academic.oup.com/jfec/article-abstract/21/2/485/6400345 and
  https://public.econ.duke.edu/~boller/Papers/HFML.pdf, accessed 2026-12-16): 5-min SPY 2001–2016
  OOS R² ≈ 0.24%, random-forest timing Sharpe 1.86 gross → **0.73 net of costs** (58% → 8%
  annualized). Ultrahigh-frequency predictability vanishes within ~3–5 min / ~2,000 transactions
  (NBER w30366, https://www.nber.org/system/files/working_papers/w30366/w30366.pdf, accessed
  2026-12-16).
- FVG alone on 1-min resolves to ~50% win after costs/intrabar-lookahead corrections (MPM Research,
  https://mpmmarkets.com/research/does-the-fair-value-gap-strategy-work; SSRN abstract 6032676,
  accessed 2026-12-16) — matches our ROUND5 caution: the confluence, not the FVG, is the hypothesis.
- Independent (practitioner, not peer-reviewed) 16-year backtests of the ICT Silver Bullet on ES/NQ
  report net **−0.08 to −0.28 R/trade after costs**, profit factors 0.66–0.94 across 79 setups
  (https://tradingedgejournal.com/blog/ict-silver-bullet-backtest/,
  https://moonthetrain.com/lab/ict-trading-strategy-backtest, accessed 2026-12-16). There is **no
  academic evidence** for the strategy. Our w45×v60 +0.113R gross @0.1R is *better* than those
  practitioner numbers but still inside noise.
- Intraday seasonality is real and exploitable for *volume/volatility* (U-shape, open/close peaks;
  arXiv:1009.4785), and half-hour return continuation exists at ~2× the S&P half-spread (arXiv:1005.3535,
  JFE 2010) — but these are cross-sectional/daily-granularity effects, not 1-min CFD direction.
- **Implication for this phase:** at 1-min on SPX CFD with no volume, a *ranking* PR-AUC materially
  above base (~0.43+ to clear CI at our n, §4) would already be surprising vs the literature; a
  *net-of-cost* expectancy with CI > 0 is the economically meaningful target and is what the gate
  should weight most. ES futures 1-min (real volume + overnight) is where the literature says the
  information actually is (LOB/volume studies; Databento GLBX.MDP3, https://databento.com/futures,
  Standard plan ≈ $199/mo, accessed 2026-12-16).

---

## 2. Hypotheses ranked by expected value

EV = (probability the lever matters × size of effect) / (Modal + engineering cost). Label-side levers
are cheap (one features run, relabel-only) and change the *target*; they rank above model-side
levers, which at n≈50 events/fold are variance-dominated.

| # | Hypothesis | Dimension | Why / evidence anchor | Cost |
|---|---|---|---|---|
| **H1** | The **label target** is wrong, not the model: sweep TP/SL multiples (2R/1R is arbitrary — ROUND9 opt 2), SL at sweep extreme / TP at opposing DoL, and label = hit (TP-before-SL) vs sign(ret_R) vs **MFE-based** (y = clip(mfe_R,−1,3) or "MFE ≥ 2R within horizon") | label definition | v30 < v60 already shows horizon matters; MFE labels align with ICT "draw on liquidity" theory and use more of each trade's information than a ±1/±2R binary | 1 features run (relabel only) ≈ $0.3 CPU |
| **H2** | **Confluence strictness** is mis-set: w45 > w30, w60 (1,274 events) never trained; `min_separation` 10→5 and `require_killzone_members=False` add events → more folds, tighter CIs (power, §4) | confluence strictness | events 858→1,155→1,274 as window widens; every +300 events ≈ −18% CI width on expectancy | same features run |
| **H3** | **Entry timing** matters: retrace-fill (`entry_mode="fvg_retrace"`, `retrace_bars` 10) vs next-bar/FVG-bar close (`"fvg_bar"`) vs retrace_bars 5/20 | entry timing | ICT source says entry is the retrace into the FVG; fill price rule (`min(Close, fvg_top)`) is our invention — untested variant | same features run |
| **H4** | **Per-killzone models at denser windows** (w60): AM is the only killzone with positive MCC (+0.062); London on SPX CFD is structurally broken (no overnight) — either fix windows or drop London | per-killzone models, killzone windows | gbm-v6-am PR-AUC 0.377 > base 0.365 but 134/134 constant folds (fold starvation) → needs `train_days` 365→180; SB_London 03:00–04:00 has no real session on this CFD | 3 train runs ≈ $12–24 |
| **H5** | **Feature ablation**: 92 features at ~12 events/fold/train-window is over-parameterized; SHAP on w45 runs → pin top-30 (expect DoL distance, pd_pos, FVG size/age, MSS displacement, sweep wick to carry it) | feature ablations | ROUND7 root cause was small-n variance; fewer features = less selection = lower PBO (§4) | 2–3 train runs |
| **H6** | **Cost realism** flips or confirms the edge: breakeven is 0.298R; realistic CFD cost at 03:00 is higher than at 10:00; add per-killzone spread + min-move filter (ICT: min 10 pts ES) and gate at 0.15–0.2R, not 0.1R | cost realism | ES all-in ≈ $17.5–30/round-turn/contract (1 tick = 0.25 pt = $12.50 + ~$2.5–5 commission; tradealgo/futuresbasics guides, accessed 2026-12-16) ≈ 0.1–0.35R depending on ATR regime — same ballpark as our CFD 0.1R assumption, so the w45 edge likely does **not** survive realistic costs | eval-only, $0 |
| **H7** | **Act-rule selectivity vs power trade-off**: acting on ~12% of events gives n=100 and CI ±0.29R (§4); extending `p_thresh_grid` down to 0.40–0.45 and `flat_mass` > 0 moves along the act-rate↔expectancy frontier | confidence/act rule | +0.113R @ n=100 cannot reach CI>0 even acting on 74% of events (CI lower ≈ −0.001, §4) — the frontier itself must shift (needs H1–H5) | train runs reuse W10 artifacts |
| **H8** | **WFO protocol**: `train_days` 365→180/270, `step_days` 30→15, `min_train_events` 30→20 → more folds, less constant-model starvation | eval protocol | 33→96 folds already helped; more folds = tighter pooled CI and better CPCV resolution | train runs |
| **H9** | **Second dataset (ES futures 1-min, Databento GLBX.MDP3)**: real volume (revives `enable_volume_features`), real overnight (fixes SB_London), no CFD reset; multi-symbol plumbing already exists (`HF_DATASETS`, symbol-suffixed artifacts) | data | ROUND9: highest-EV next input; NSX was empty; literature says volume/LOB is where 1-min signal lives | $199/mo data + ingest + GPU runs — **owner decision** |
| **H10** | **Model family sanity**: logistic/RF-small on the same labels as a low-variance reference; seed-ensemble std as second uncertainty channel; (DRL meta-labeler stays out of scope per ADR-0002; meta-labeling à la López de Prado AFML ch.3 is the *act rule*, already our conformal+p gate) | model | if GBM ≈ logistic at these n, the GBM grid is pure selection noise (feeds PBO) | 2 runs |

Explicitly **not** in the matrix: news-flag features (constant-0 on events — fix scheduling or
drop, ROUND5 P0-6), volume features on SPX (dead), DRL sizing (ADR-0002), NSX (dead end).

---

## 3. Experiment matrix

Run-id convention for the phase: `r11-<variant>-<sha>-<ts>` (e.g. `r11-w60v20-abc1234-20261217-093000`),
`RUN_ID_FORMAT = "{exp}-{sha}-{ts}"` in `src/sbdrl/config.py`. Label files produced by the W9
features run (extensions to `VariantsConfig` / `label_variant_sets` in `labels.py`, all in one pass):

- existing: `labels.parquet` (w30×v60), `labels_w45/w60.parquet`, `labels_v30/v20.parquet`,
  `labels_w45_v30.parquet`, `labels_SB_{London,AM,PM}.parquet` (killzone_window, now 60)
- new: `labels_w{45,60,90}.parquet` × `labels_*_v{20,30,60}.parquet` via
  `VariantsConfig.windows/verticals/combos`
- new: `labels_w45_tp{1.5,2,3}_sl{0.75,1,1.5}.parquet` and `..._slsweep.parquet`,
  `..._tpdol.parquet` via `BarrierConfig.tp_r / sl_atr_mult / sl_mode / tp_mode`
- new: `labels_w45_hit.parquet` (label = TP-before-SL binary), `labels_w45_mfe.parquet`
  (regression target `mfe_R`), `labels_w45_entry{fvg_bar,retrace5,retrace20}.parquet` via
  `ConfluenceConfig.entry_mode / retrace_bars`
- new: `labels_w{60,90}_sep5.parquet`, `labels_w45_nokz.parquet` via
  `ConfluenceConfig.min_separation / require_killzone_members`

Config knobs touched (all in `src/sbdrl/config.py` + `train_advisor(...)` kwargs in `train.py` +
`modal_app/app.py::main` flags): `ConfluenceConfig.{window,min_separation,entry_mode,retrace_bars,require_killzone_members}`,
`VariantsConfig.{windows,verticals,combos,killzone_window,enable_window_variants,enable_vertical_variants}`,
`BarrierConfig.{tp_r,sl_atr_mult,vertical_bars,sl_mode,tp_mode}`,
`WalkForwardConfig.{train_size_days,test_size_days,step_days,embargo_bars}`,
`train_advisor` kwargs `{train_days→train_size_days, min_train_events, val_folds, alpha_grid, p_thresh_grid, flat_mass, cal_method, mondrian, tune_mode, min_act_rate, lgbm_params, lgbm_param_grid, seed}`,
`FeatureConfig.enable_volume_features` (+ `ict_ext` knobs), Modal flags `--job/--exp/--labels-file/--train-days/--min-train-events/--val-folds/--window/--variants/--gpu/--timeout-s`.

| ID | Experiment (what changes) | Label file / knobs | Metric to watch | Gate threshold (this phase) | Modal cost | Stop / scale |
|---|---|---|---|---|---|---|
| E1 | Label-horizon × window grid (H1/H2) | `labels_w{w}_v{v}` w∈{45,60,90}, v∈{20,30,60} | events/folds per variant; pooled PR-AUC CI lower vs pooled base | ≥1 variant with pooled CI lower > base | 1 features job, CPU ~1–2h ≈ **$0.15–0.30** | stop if no variant beats w45×v60 pooled CI lower 0.342 |
| E2 | TP/SL sweep (H1) | `labels_w45_tp{1.5,2,3}_sl{0.75,1,1.5}`, `_slsweep`, `_tpdol` | base_rate, hit rate, expectancy@0.1R CI, breakeven | breakeven_cost_R ≥ 0.20R on the best cell | relabel only (E1 run); 6 train runs ≈ **$12–24** | stop after 6 cells; keep top-2 by breakeven |
| E3 | Label target: hit vs sign(ret_R) vs MFE regression (H1) | `labels_w45_hit`, `labels_w45_mfe` | PR-AUC/MCC (hit), IC + MSE (MFE), acted expectancy | hit-variant MCC ≥ 0.05 pooled | 3 train runs ≈ **$6–12** | scale if MFE-regression IC > 0.05 with CI > 0 |
| E4 | Entry timing (H3) | `labels_w45_entry{fvg_bar,retrace5,retrace20}` | event count (retrace filter drops events), expectancy@0.1R | expectancy CI lower > 0 OR events ≥ 1,400 | 3 train runs ≈ **$6–12** | keep the entry mode with best expectancy×n product |
| E5 | Confluence strictness (H2) | `labels_w{60,90}_sep5`, `labels_w45_nokz` | events, folds, constant-fold fraction | events ≥ 1,400 and constant_folds < 50% | 3 train runs ≈ **$6–12** | scale to w90 only if w60 trains non-constant |
| E6 | Per-killzone models at w60, short train (H4) | `labels_SB_{AM,PM,London}` @ killzone_window=60, `--train-days 180 --min-train-events 20` | per-kz PR-AUC CI lower vs kz base; MCC; coverage per kz | AM CI lower > base **and** MCC ≥ 0.05 **and** constant_folds < 50% | 3 runs ≈ **$12–24** (each ~2–4h) | kill London on SPX CFD unless ES lands |
| E7 | Feature ablation via SHAP (H5) | drop bottom-50% SHAP cols from w45 run → filtered `features` parquet, `lgbm_params` PIN | pooled PR-AUC, ECE, PBO | PR-AUC within 0.01 of full-92 **and** PBO lower | 2 runs ≈ **$4–8** + SHAP eval CPU | scale top-30 feature set to all E1–E5 winners |
| E8 | Killzone window redefinition (H4) | `KILLZONES` dict in config.py: test {09:30–10:30 open, 10–11, 14–15, 15–16 close}; drop 03:00 on SPX | per-kz base rate, PR-AUC, events | pre-registered windows only; no post-hoc | 1 features run **$0.30** + 3 trains **$12** | adopt only if a redefined window clears E6 thresholds |
| E9 | Act-rule frontier (H7) | `p_thresh_grid` + (0.40, 0.45), `alpha_grid` + (0.25, 0.30, 0.35), `flat_mass` ∈ {0, 0.05, 0.1}, `cal_method` platt/auto, `mondrian` on/off | val act_rate ↔ net_R frontier; OOS coverage ∈ [0.85, 0.95]; expectancy CI at n | coverage in band **and** n_trades ≥ 300 at 0.15R | reuse W10 artifacts; 4 runs ≈ **$8–16** | pick the knee of the frontier; never tune on OOS |
| E10 | Cost realism (H6) | `eval/costs.py` per-kz spread, `cost` grid 0.05–0.30R in `cost_sweep`, min-move filter `min_move_R` | expectancy@0.15R CI lower; breakeven_cost_R | breakeven ≥ 0.20R **and** exp@0.15R ≥ 0.05R | eval-only **$0** | kill any config with breakeven < 0.15R |
| E11 | ES futures second dataset (H9) — owner decision | `HF_DATASETS` registry + `--dataset GLBX.MDP3 --symbol ES`, `enable_volume_features=True` | same gate; volume-feature SHAP; SB_London event count | full gate v2 on ES | $199/mo data + 1 ingest **$0.50** + 4 trains **$16–32** | proceed only with owner budget approval |
| E12 | Model-family sanity (H10) | logistic / RF(num_leaves≤7, n=200) via `lgbm_params`-style PIN or sklearn path; seed ensemble ×5 | pooled PR-AUC CI vs GBM; proba nunique | within 0.02 of GBM or GBM was selection noise | 2 runs ≈ **$4–8** | if logistic ≥ GBM, shrink grid (PBO ↓) |
| E13 | WFO protocol variants (H8) | `--train-days 180/270`, `step_days 15`, `--min-train-events 20`, `val_folds 3` | n_folds, CI widths, PBO, DSR(N) | folds ≥ 120 on w45 labels; PBO not worse | 3 runs ≈ **$6–12** | adopt protocol with most folds that keeps embargo ≥ horizon |
| E14 | **Pre-registered primary**: best-of E1–E5 × E6(AM) × E7 × E9 knee, one config | single `--labels-file` + pinned `lgbm_params` | **gate v2 (§5)** on pooled OOS | Tier-1 all pass | 1 train run **$4–12** + CPCV-over-matrix eval **$1** | pass → scale (E11, more symbols); fail → ROUND12 no-edge doc |

Matrix size M for statistics: E1–E5/E8/E13 label+train variants ≈ 16 configs, E6 3, E7 2, E9 4, E12 2 → **M ≈ 24–27 configs** (E14 is the pre-registered primary; E10/E11 are eval-only/conditional). CPCV PBO must be computed over **all** trained configs in one `overfit.pbo_from_returns({name: series})` call, with `n_trials = M` logged into `metrics.json["overfit"]` for DSR.

---

## 4. Statistical hygiene

### 4.1 Power analysis (bootstrap, from our own numbers)

From `evals/gbm-v5-w45.json` cost sweep @0.1R: expectancy μ = 0.113R, bootstrap CI [−0.170, +0.403]
at n = 100 trades → half-width 0.287R → SE(n=100) ≈ 0.146R → **implied per-trade std ≈ 1.46R**
(outcomes are ~±1R/±2R, so this is just the binary-outcome variance: with hit 0.39/payoff 2.0,
std = √(E[X²]−μ²) ≈ 1.46 ✓). CI width scales as 1/√n, so the acted trades needed for CI-lower > 0:

| test | z | n* required (at μ = 0.113R, std 1.46R) | attainable? |
|---|---|---|---|
| one-sided 95% (z=1.645) | 1.645 | **454 trades** | only if act_rate ≈ 53% on 855 OOS events |
| two-sided 95% (z=1.96) | 1.96 | **645 trades** | only at act_rate ≈ 76% — but then expectancy → base rate |
| Holm/Bonferroni across M=24, two-sided α=0.05 (z≈3.08) | 3.08 | **1,450 trades** | **not attainable on SPX CFD** (855 OOS events total at w45) |

Act-rate frontier at 855 OOS events (w45): act 12% → 103 trades, CI lower −0.170; 30% → 256, −0.066;
50% → 428, −0.026; 74% → 633, **−0.001**. So at the current per-trade effect, CI>0 needs acting on
~everything — i.e. the current +0.113R is **not separable from noise at any feasible act rate on this
dataset**. Either the label/entry changes (H1–H5) shift the acted-subset expectancy up (e.g. μ ≥ 0.29R
makes n* ≈ 100 — attainable), or events must grow ~2× (w60+sep5+no-kz-gating ≈ 1,400–2,000 total,
~1,000–1,500 OOS) **and** act rate ≈ 50%+. Both levers are in the matrix (E1–E5, E9).

PR-AUC power (no closed form for PR-AUC variance — Davis & Goadrich ICML 2006,
https://ftp.cs.wisc.edu/machine-learning/shavlik-group/davis.icml06.pdf; bootstrap CIs per Boyd et
al. 2013, https://pages.cs.wisc.edu/~boyd/aucpr_final.pdf; Hanley–McNeil 1982 is ROC only — hence our
by-day block bootstrap): AM killzone w45: PR-AUC 0.387, CI [0.330, 0.461] at n≈402 OOS events →
SE ≈ 0.033 → **CI-lower > base (0.369) requires PR-AUC ≥ 0.434 at current n; ≥ 0.415 at 2× n;
≥ 0.402 at 4× n**. Achieved: 0.387. Literature says ≥0.43 at 1-min OHLCV-only would be surprising
(§1) — so the ROUND5 per-killzone gate ("CI lower > 0.325 in **every** killzone") is
**statistically near-unattainable at n≈300–400/killzone** unless the effect is large; the gate must
be re-set (§5).

### 4.2 Multiple-testing control across the matrix

- With M=24 configs, P(≥1 spurious 95% pass) = 1−0.95^24 ≈ **71%** — a matrix this size without
  control *will* produce a false "edge". Controls, per Arnott–Harvey–Markowitz "A Backtesting Protocol
  in the Era of Machine Learning" (JFDS 2019, https://people.duke.edu/~charvey/Research/Published_Papers/SSRN-id3275654.pdf,
  accessed 2026-12-16) and Harvey–Liu–Zhu 2016 (RFS 29(1):5, t>3 hurdle,
  https://academic.oup.com/rfs/article/29/1/5/1843824, accessed 2026-12-16):
  1. **Pre-registration**: E14 is the single primary config, registered in this doc before any W10+
     run; it is tested alone at α=0.05 two-sided (n* ≈ 645 acted trades, or μ larger at smaller n).
     All other runs are labeled `"pre_registered": false` in `metrics.json` (new field, proposal) and
     are exploratory.
  2. **Holm step-down** across the M exploratory configs: smallest p must clear α/M = 0.05/24 ≈
     0.0021 (z ≈ 3.08) — practically this means an exploratory config needs the E14-tier effect anyway;
     report Holm-adjusted verdicts in the ROUND12 evidence table.
  3. **PBO over the whole matrix**: one CPCV call over all M configs' block-return series
     (`pbo_from_returns({name: …})` already supports a mapping); under pure noise PBO ≈ 0.5
     (Bailey–Borwein–López de Prado–Zhu, "The Probability of Backtest Overfitting",
     https://www.davidhbailey.com/dhbpapers/backtest-prob.pdf, accessed 2026-12-16), so
     **PBO ≤ 0.10 on the primary + PBO_matrix ≤ 0.35** is the phase target; PBO > 0.5 = worse than
     noise = kill.
  4. **DSR with N = trials logged**: corrected DSR (Bailey–López de Prado 2014 JPM 40(5):94–107,
     https://www.davidhbailey.com/dhbpapers/deflated-sharpe.pdf, accessed 2026-12-16) must be
     computed with `n_trials = M` (our current runs logged N≈1–16 implicitly; SR* hurdle ≈ 1.53 at
     N=16, ≈ 1.73 at N=24, ≈ 1.83 at N=30 on the per-observation Sharpe scale). Our pooled OOS SR is
     0.115 (w45) → DSR 0.245 at current N. **DSR ≥ 0.95 is unreachable at these effect sizes unless
     N is small and SR is high** — recalibrate (§5).
  5. **Conformal validity under non-exchangeability**: our Mondrian sets assume local exchangeability
     within killzone; temporal CP (arXiv:2507.05470, https://arxiv.org/html/2507.05470v1) and
     beyond-exchangeability CP (Barber et al. 2023; intro arXiv:2511.13608, accessed 2026-12-16) show
     rolling/weighted quantiles are the right tool for financial time series — keep the expanding-val
     tail (ROUND8) and add a decay-weight variant as E9; report coverage per fold, not just pooled.
  6. **MinTRL reality check** (Bailey–López de Prado 2013 PSR/MinTRL): to claim Sharpe > 0 at 95%
     with our skew/kurtosis you need T in the hundreds-to-thousands of *return observations* — our
     n=100 trades is far below; this is why the gate weights expectancy-CI and PBO, not raw Sharpe.

---

## 5. What would constitute "edge found" — proposed gate v2

Keep the ROUND5 gate for the **single pre-registered primary (E14)**, but make the per-killzone,
n_trades and DSR checks attainable at our n (§4), and add cost-realism checks. Gate v2
(to be encoded in `scripts/eval_gate.py` as `gate_v2` behind a flag; ROUND5 gate stays for CI):

**Tier 1 — "edge found" (all must pass on the E14 pre-registered run, pooled OOS, pinned dataset):**

| # | check | threshold v2 | rationale |
|---|---|---|---|
| 1 | pooled PR-AUC CI lower (by-day block bootstrap) | > pooled base rate | pooled n≈850 is where we have power |
| 2 | per-killzone PR-AUC CI lower > max(0.325, kz base) | in ≥ 2 of 3 killzones | per-kz n≈300–400 cannot clear "every killzone" unless PR-AUC ≥ 0.43 (§4.1) |
| 3 | acted expectancy @ **0.15R** CI lower | > 0 | realistic cost (H6); n_trades ≥ 300 |
| 4 | n_trades | ≥ 300 | power floor |
| 5 | PBO (CPCV over the full M-config matrix) | ≤ 0.10 primary / ≤ 0.35 matrix | noise gives 0.5 |
| 6 | DSR corrected, N = M logged | ≥ 0.90 (was 0.95) | attainable only with N logged; SR* ≈ 1.7 at N=24 |
| 7 | MCC | ≥ 0.05 | AM-only achieved +0.062 — the bar is "repeatable small positive" |
| 8 | ECE / Brier | ≤ 0.05 / < base | v6 achieved 0.046 |
| 9 | conformal coverage pooled + per-kz | ∈ [0.85, 0.95] | Mondrian fixed ECE; coverage still 0.68–0.74 on pooled runs — must fix via E9 |
| 10 | positive_year_fraction | ≥ 0.60 (was 0.70) | 4/9 = 0.44 today |
| 11 | breakeven_cost_R | ≥ 0.20R | w45 has 0.298R gross; realistic cost 0.15–0.25R |
| 12 | constant_model_folds | < 50% of folds | anti-starvation (H8) |

**Tier 2 — "scale" (after a Tier-1 pass):** expectancy@0.1R ≥ 0.10R sustained on ≥ 2 disjoint
2-year OOS sub-blocks; n_trades ≥ 500 on the densest label variant; SHAP top-10 stable across ≥ 80%
of folds; gate v2 also passes on ES (E11) before any multi-symbol claim.

**"No edge" declaration (kill):** after W13, if E14 fails Tier-1 **and** matrix PBO ≥ 0.5 **and** the
densest variant (w90/sep5/nokz) still has pooled PR-AUC CI lower ≤ base with ≥ 1,400 events →
declare "no statistically solid edge for the Silver Bullet confluence on SPX CFD 1-min" (the
ROUND10 honest advisor stands as the deliverable), and the only remaining lever is data (ES, E11).

---

## 6. Sequencing — 6-week next phase (weeks 9–14), owners, Modal budget

Modal pricing from `modal_app/app.py::GPU_PRICE_USD_HR`: **L40S $1.99/h**, CPU ≈ $0.13/h;
`TRAIN_TIMEOUT_S = 6h` → hard cap **$11.94 per train run** (max-cost printed at start, ROUND5).
Past train runs (96–134 folds, 92 features) took ~1.5–4h → budget **$4–8 per train run**.

| week | work (experiment IDs) | owner (file areas) | runs | est. cost | decision point |
|---|---|---|---|---|---|
| **W9** | One features run emitting ALL label variants (E1–E5 label files, E8 windows); event-count table; SHAP on existing w45 artifacts (E7 input) | agent A: `labels.py`, `config.py` (`VariantsConfig`, `BarrierConfig`, `ConfluenceConfig`, `KILLZONES`), `pipeline.py`, `cli.py`, `modal_app/app.py::features --variants` | 1 features (CPU ~1–2h) + 1 eval (CPU) | **$0.5** | pick top-3 label variants by events + base-rate sanity; if w90/sep5 < 1,400 events, scarcity is structural → flag for ROUND12 |
| **W10** | Train grid on E1 variants (w45/w60/w90 × v60/v30/v20) + E2 TP/SL cells + E4 entry modes — ≤ 8 runs | agent B: `train.py`, `models/gbm.py`, Modal `--job train --labels-file …` | ≤ 8 train L40S | **≤ $48** | keep configs with pooled PR-AUC CI lower > base and constant_folds < 50%; kill the rest |
| **W11** | Per-killzone w60 models (E6, `--train-days 180`), feature ablation top-30 (E7), act-rule frontier (E9) | agent B + agent C: `models/calibration.py`, `eval/metrics.py` | ≤ 6 train | **≤ $40** | AM model must hit MCC ≥ 0.05 + coverage in band; else per-kz workstream stops |
| **W12** | Cost realism (E10, eval-only) + WFO protocol variants (E13: train-days 180/270, step 15) | agent C: `eval/costs.py`, `eval/backtest.py`, `eval/walkforward.py`, `eval/overfit.py` | ≤ 4 train + evals | **≤ $32** | adopt protocol with most folds keeping embargo ≥ horizon; kill configs with breakeven < 0.15R |
| **W13** | Pre-registered primary E14 (best-of W10–W12) + CPCV PBO over all M configs + DSR(N=M) + gate v2 | coordinator: `scripts/eval_gate.py`, run assembly | 1 train + 1 eval | **≤ $16** | Tier-1 pass/fail → scale or no-edge |
| **W14** | Decision round: ROUND12 doc; if pass → E11 ES ingest plan (owner budget $199/mo + GPU); if fail → close phase with honest advisor (already shipped ROUND10) | owner + coordinator | optional 1 ingest | **≤ $8** (+$199 if ES approved) | go/no-go on ES |

**Budget:** W9–W14 ≈ **$0.5 + 48 + 40 + 32 + 16 + 8 = ≤ $145** (worst case with 6h timeouts:
≤ 20 runs × $11.94 ≈ $239 hard ceiling; weekly cap **$60**). Add Databento GLBX.MDP3 Standard
≈ **$199/mo** only on owner approval (E11). All runs checkpoint to `sbdrl-runs` volume every N
folds with idempotent resume (ROUND5 infra fixes), so a timeout kill costs ≤ 1 checkpoint interval.

Artifacts: `runs/<run_id>/{config.json, metrics.json, artifacts/}` on volume `sbdrl-runs`; committed
snapshots in `evals/r11-*.json`; every `config.json` records `dataset_revision`, data hashes,
`pre_registered` flag, and the full knob set (already the case since ROUND7).

---

## 7. Risks and kill-criteria

| risk | likelihood | mitigation | kill criterion |
|---|---|---|---|
| R1 Selection bias across M≈24 configs produces a false edge | high (71% at α=0.05 uncorrected) | pre-registered E14 + Holm + PBO-over-matrix + `pre_registered` flag | matrix PBO ≥ 0.5, or E14 fails Tier-1 → no-edge |
| R2 Event scarcity is structural (even w90/sep5 < ~1,500 events) → CIs stay wide | medium | E1/E5 densest variants; ES data (E11) | W9 event table < 1,400 → skip to E11 decision |
| R3 Constant-model starvation persists per-killzone (134/134 on AM) | medium | `train-days 180`, `min_train_events 20`, w60 labels (E6/E13) | constant_folds > 50% after W11 → kill per-kz workstream |
| R4 Realistic costs flip the sign (breakeven 0.298R vs 0.15–0.25R real) | medium-high | E10 per-kz spread, gate at 0.15R, breakeven ≥ 0.20R | any surviving config with breakeven < 0.15R is killed |
| R5 SPX CFD data limits (Volume=0, no overnight, CFD reset) make London/03:00 uninterpretable | certain | treat SB_London as exploratory only; E8 window redefinition; E11 | no London claims on SPX in any ROUND12 table |
| R6 GPU cost overrun | low | 6h timeout = $11.94 hard cap/run, checkpoint+resume, weekly cap $60 | phase spend > $400 → stop and review |
| R7 Gate-hacking (thresholds edited after seeing results) | low | gate v2 pre-registered in this doc; changes require a new ROUND doc | any post-hoc threshold change voids the run |
| R8 Conformal coverage stays < 0.85 OOS (0.68–0.74 now) | medium | E9 decay-weight/temporal-CP variant (arXiv:2507.05470), per-kz coverage reporting | coverage outside [0.85, 0.95] on E14 → Tier-1 fail |
| R9 ES data licensing/cost not approved | medium | E11 is optional; phase works without it | owner says no by W14 → close phase |

**Phase kill-criteria (any one):** (a) W13: E14 fails Tier-1 **and** matrix PBO ≥ 0.5 → declare
no-edge on SPX CFD; (b) W9: densest variant < 1,400 events → label search is futile, go straight to
E11/no-edge; (c) phase Modal spend > $400; (d) any lookahead regression detected by the
future-mutation tests → stop, fix, re-baseline (ROUND5 protocol).

---

## 8. Conventions for the phase

- **run_id**: `r11-<variant>-<sha8>-<yyyymmdd-hhmmss>`; exp names: `r11-w60v20`, `r11-tp15sl15`,
  `r11-am-w60`, `r11-ablation30`, `r11-primary`, `r11-es-*`.
- **Label files** (one W9 features run): `labels.parquet`, `labels_w{45,60,90}.parquet`,
  `labels_v{30,20}.parquet`, `labels_w{w}_v{v}.parquet`,
  `labels_w45_tp{tp}_sl{sl}[_slsweep|_tpdol].parquet`, `labels_w45_{hit,mfe}.parquet`,
  `labels_w45_entry{fvg_bar,retrace5,retrace20}.parquet`, `labels_w{60,90}_sep5.parquet`,
  `labels_w45_nokz.parquet`, `labels_SB_{London,AM,PM}.parquet` (killzone_window=60).
- **Commands**: `modal run modal_app/app.py --job features --variants` (W9);
  `modal run modal_app/app.py --job train --exp r11-<v> --labels-file labels_w60_v20.parquet --train-days 180 --min-train-events 20 --gpu L40S [--resume --run-id …]`;
  `modal run modal_app/app.py --job eval --run-id <id>`; gate:
  `PYTHONPATH=src python scripts/eval_gate.py runs/<run_id>/metrics.json`.
- **Metrics contract**: unchanged (`docs/evaluation.md`); add `pre_registered: bool` and
  `overfit.n_trials = M` fields in W13.

## References (all accessed 2026-12-16)

- Aleti, Bollerslev, Siggaard — "Intraday Market Predictability Culled from the Factor Zoo", Mgmt Science MS-FIN-2023-01657: https://public.econ.duke.edu/~boller/Papers/HFML.pdf · JFE version https://academic.oup.com/jfec/article-abstract/21/2/485/6400345 (5-min SPY OOS R²≈0.24%, Sharpe 1.86→0.73 net)
- NBER w30366 "How and When Are High-Frequency Stock Returns Predictable": https://www.nber.org/system/files/working_papers/w30366/w30366.pdf (predictability gone within ~5 min)
- arXiv:2605.17724 — LSTM vs GBM on MNQ 1-min OHLCV, OOS direction accuracy 50.00%: https://arxiv.org/pdf/2605.17724
- MPM Research "Does the Fair Value Gap Strategy Work?": https://mpmmarkets.com/research/does-the-fair-value-gap-strategy-work (FVG ~50% after costs on 1-min); SSRN 6032676
- TradingEdgeJournal, 16y ES/NQ ICT Silver Bullet backtest, net −0.08…−0.28 R/trade after costs: https://tradingedgejournal.com/blog/ict-silver-bullet-backtest/ · MoonTheTrain 79 setups, PF 0.66–0.94: https://moonthetrain.com/lab/ict-trading-strategy-backtest (practitioner sources, not peer-reviewed)
- arXiv:1005.3535 (JFE 2010) intraday half-hour continuation ≈ 2× half-spread: https://arxiv.org/html/1005.3535 · arXiv:1009.4785 U-shaped intraday volume/vol: https://arxiv.org/html/1009.4785
- Bailey & López de Prado 2014 JPM 40(5):94–107, Deflated Sharpe: https://www.davidhbailey.com/dhbpapers/deflated-sharpe.pdf (SSRN 2460551) · Bailey, Borwein, López de Prado, Zhu, PBO: https://www.davidhbailey.com/dhbpapers/backtest-prob.pdf (noise ⇒ PBO≈0.5)
- Harvey, Liu, Zhu 2016 RFS 29(1):5, t>3 multiple-testing hurdle: https://academic.oup.com/rfs/article/29/1/5/1843824 · Arnott, Harvey, Markowitz 2019 JFDS backtesting protocol (pre-registration, hold-out once): https://people.duke.edu/~charvey/Research/Published_Papers/SSRN-id3275654.pdf
- Davis & Goadrich 2006 ICML (PR vs ROC): https://ftp.cs.wisc.edu/machine-learning/shavlik-group/davis.icml06.pdf · Boyd et al. 2013 PR-AUC bootstrap CIs: https://pages.cs.wisc.edu/~boyd/aucpr_final.pdf · Hanley & McNeil 1982 (ROC-AUC SE)
- Temporal Conformal Prediction arXiv:2507.05470: https://arxiv.org/html/2507.05470v1 · intro to conformal time series arXiv:2511.13608: https://arxiv.org/html/2511.13608 · Mondrian CP Kaya et al. 2025 PMLR v266: https://proceedings.mlr.press/v266/kaya25a.html
- López de Prado, AFML ch.3 meta-labeling: https://hudsonthames.org/meta-labeling-a-toy-example/ · triple-barrier mlfinpy: https://mlfinpy.readthedocs.io/en/latest/Labelling.html
- Databento GLBX.MDP3 ES futures 1-min (Standard ≈ $199/mo): https://databento.com/futures · ES tick 0.25pt=$12.50, round-turn ≈ $17.5–30 w/ commission: https://www.tradealgo.com/trading-guides/futures/e-mini-sp500-futures
- Modal pricing (L40S $1.99/h): https://modal.com/pricing (mirrored in `modal_app/app.py::GPU_PRICE_USD_HR`)
