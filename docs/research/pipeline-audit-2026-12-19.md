# Pipeline audit 2026-12-19 — end-to-end review of missed improvement opportunities (W44 agenda)

Branch `feat/w44-pipeline-audit`, base `origin/main` @ `ab9ad96`. **Docs-only**: this is the single
new file `docs/research/pipeline-audit-2026-12-19.md`. Method: full read of `src/sbdrl/`
(`config.py`, `labels.py`, `pipeline.py`, `pool.py`, `train.py`, `advisor.py`,
`features/*`, `data/*`, `models/*`, `eval/*`), `scripts/eval_gate.py`, `modal_app/app.py`,
`docs/evaluation.md`, `docs/models.md`, `docs/council/ROUND21`-`ROUND33` (rejected levers),
`docs/research/lit-review-2026-12-18.md`, `docs/research/council-critique-2026-12-19.md`, plus a
fresh literature pass (sources §12). Verdict legend: **DO** = recommend running now;
**NEEDS-DATA** = promising but needs a measurement/new data first; **REJECTED** = already falsified
in our own rounds (do not re-propose); **CODE-GAP** = machinery missing in code, cheap to add.

## 0. Where the pipeline stands (context for every verdict)

Champion (gate v2 excl-London 18/21, v4 19/20 — `evals/baseline.json`, ROUND33):
`pool-w37-5sym-shrink-mon-s15` — pooled 5-symbol (ES + NQ/NAS100USD/GC/SI) LightGBM binary
P(win) on the `w45_slsweep_tpdol` label set, shrink calibrator + Mondrian per-killzone conformal,
pooled-val-tuned single act rule (conformal singleton {win} ∧ `p_cal ≥ p_thresh`), anchored WFO
(train 365d / test 90d / step 30d, embargo = 60 min = label horizon; 223 folds on the pool),
gate-v2 blockers = **n_trades 277 < 300** and **PM expectancy ci_lo = −0.612 at n=30**
(point +0.069R). The 18/21 v2 ceiling has held across W21–W42 (91 pool runs). PM is a
statistical-power wall, not evidence of no edge (Bailey–López de Prado MinTRL, Notices AMS 2014,
SSRN 2308659: at n≈30 autocorrelated trades a 95% CI cannot clear 0 unless Sharpe is implausible).

Pipeline stages audited: ingest (`data/loaders.py`, `data/news.py`) → features
(`pipeline.build_features`, `features/*`) → events+labels (`labels.py`) → pooling (`pool.py`)
→ training/WFO/tuning (`train.py`, `models/gbm.py`, `models/calibration.py`) → OOS act + metrics
(`train.py` pass 2, `eval/metrics.py`, `eval/costs.py`, `eval/overfit.py`) → gate
(`scripts/eval_gate.py` v1/v2/v3/v4 + Holm matrix) → advisor packaging (`advisor.py`) → Modal
jobs (`modal_app/app.py`).

---

## Q1. Labels — triple-barrier params, TP:SL ratios, asymmetric labels, sample weights

**Code read.** `BarrierConfig` (`src/sbdrl/config.py:153-169`): `tp_r=2.0`, `sl_atr_mult=1.0`,
`vertical_bars=60`, `sl_mode="atr"`, `tp_mode="2R"`, `label_mode="hit"`. `triple_barrier_label`
(`labels.py:702-940`): risk = `sl_atr_mult·ATR` (atr mode) or `|entry − sweep extreme|`
(sweep_extreme mode); TP = `tp_r·risk` (2R), opposing DoL (`dol`), or DoL capped at
`tp_r·risk` (`dol_r`, W15-a1); vertical barrier scans bars `(i+1, i+1+60]`; same-bar TP+SL →
conservative SL; W40 `exit_cap` truncates the vertical at a NY time-of-day. Events:
`find_confluence_events` (`labels.py:443+`) — window 30 (champion label w45), min_separation 10,
entry `fvg_retrace` within `retrace_bars=10` (events with no retrace are dropped — the label set
is fill-conditioned, which is realistic for a limit entry but worth remembering for Q8).
Variant matrix (`VariantsConfig`, `config.py:272-362`): `tp_rs=(1.0,1.5,2.0,3.0)`,
`sl_modes=("atr","sweep_extreme")`, `tp_modes=("2R","dol","dol_r")`, `verticals=(60,30,20)`,
`windows=(30,45,60,90)`, entry modes incl. `tick1`/`ote*`, separations, filters, W40 time-caps —
all emitted as decodable suffixes by one features run.

**What was actually swept through the gate.** With `sl_mode="sweep_extreme"`, risk IS the sweep
distance, so `tp_r` is exactly the TP:SL ratio — and `tp_r ∈ {1.0, 1.5, 2.0, 3.0}` × slsweep was
emitted (barrier cross) and the W15-a1 cells `tp_r {1.0,1.5,2.0} × w{45,60} × {slsweep,
slsweep_tpdolr}` were gated on ES (ROUND15: best PR-AUC at `w45_tp10_slsweep_tpdolr` 0.664 but
expectancy negative on single-symbol ES). On the pool the champion stayed `w45_slsweep_tpdol`
(uncapped DoL TP). **Never swept: `sl_atr_mult`** — hardcoded 1.0 (`config.py:157-159`); in atr
mode the TP:SL ratio is `tp_r / sl_atr_mult`, so ratios 4:1 (tp 2.0 / sl 0.5), 1:1 (tp 1.0 /
sl 1.0), 1:1.5 etc. are unexplored. `tp_r=3.0` with slsweep+tpdol also not gated. Asymmetric
long/short: the model is a single binary P(win | event); direction is implicit via the detector
flags (`sweep_SSL` vs `sweep_BSL` are numeric features, `direction` is meta-only,
`train.py:420-447`) — separate long/short models would be a per-direction split, the same sparsity
problem as per-kz GBMs (REJECTED W35, ROUND26). Sample weights: **no `sample_weight` anywhere
in `fit_gbm`/`train.py`** (grep-verified) — AFML ch.4 uniqueness weights (lit-review #4) are
unimplemented → CODE-GAP.

**Literature.** AFML 2nd ed. ch.3: triple-barrier explicitly allows asymmetric τ_profit/τ_stop
(volatility-scaled horizontal barriers) and a vertical max-holding barrier — our parametrization
matches; the untested axis is the ratio itself. AFML ch.4 (PDF p.86-92): overlapping
triple-barrier labels make samples non-IID; average-uniqueness weights `mpSampleTW` are the
standard fix. López de Prado AFML ch.3 §3.7 for meta-labeling (already run, W39, dropped 0/408).

**Verdict: DO** the W44 label sweep on the 5sym pool at w45: `tp_mult ∈ {1, 1.5, 2, 3} × sl ∈
{sweep_extreme, atr×{0.5, 1.0, 1.5, 2.0}} × tp_mode {dol_r}` (the un-swept sl_atr_mult axis),
each gated v2+v4 excl-London — expectancy (not PR-AUC) is the objective that flips gate rows.
**DO** one `sample_weight=uniqueness` arm (CODE-GAP: add `sample_weight` to `fit_gbm`).
**NEEDS-DATA** separate long/short models (sparse per direction×kz; only if pool events ≥
several hundred per cell). **REJECTED** (do not re-run): W40 exit-time caps, `mindol` distance
axis (W16), longer-OOS-via-shorter-train (W38), tp15_slsweep-style cells that abstained (ROUND15).

## Q2. Feature selection — do we select at all?

**Code read.** No importance-based selection exists: `select_feature_cols` (`train.py:234-254`)
feeds **all** numeric columns minus `DROP_COLS` (raw price levels, `train.py:187-217`) minus
`--extra-drop-cols` prefixes. Ablations so far are hand-picked group drops: `htf_` (W16),
`news_`/`ote_`/`sess_` (W41: full 62-col extra set 17/21 < 108-feat base 18/21; news-only 18/21
with best AM ci_lo +0.038; ote_+sess_ alone worst 16/21). Feature count: 108 base → 163 with all
groups (ROUND33 csv). So the only "selection" is prefix ablation, not importance.

**Literature.** AFML ch.8: MDI/MDA/PFI all suffer **substitution effects** under correlated
features — correlated features split importance and look individually weak while the group is
predictive; the recommended fixes are **clustered feature importance** (ONC clustering, then MDA
per cluster) or MDA/SFI computed on **purged out-of-sample** data, never in-sample. For grouped
ablations on a frozen OOS parquet, group-level permutation (permute whole group columns, measure
PR-AUC/expectancy drop, no retrain, zero leakage) is the cleanest measurement.

**Verdict: DO** (free, no retrain) a group-level permutation-importance pass on the frozen
W37 champion OOS parquet over the `FEATURE_GROUPS` prefixes + the ict/vol/temporal blocks —
this directly ranks which of the 163 columns earn their keep on OOS, complementing the W41 prefix
ablations (which tested groups only as all-in/all-out). Then **DO** one pruned run
(`--extra-drop-cols` = bottom-quartile groups by OOS permutation Δ) plus a clustered-MDA
selection on pooled val tails (CODE-GAP: small mlfinlab-style implementation). **NEEDS-DATA**
which pruned set wins — the gate decides. Do NOT re-run the W41 all-in/all-out arms.

## Q3. WFO design — purging/embargo gaps

**Code read.** Outer: `anchored_walk_forward` (`eval/walkforward.py:26-53`) with
`embargo = pd.Timedelta(minutes=cfg.walkforward.embargo_bars)` and `embargo_bars =
BarrierConfig.vertical_bars = 60` (`config.py:468-475`, `train.py:970-974`) — the test window
starts 60 minutes after train_end, and labels scan only bars `(entry, entry+60]`, so a train
event at train_end−1 bar scans at most up to train_end+59 < test_start. **The outer WFO embargo
exactly covers the 60-bar label horizon — no leakage.** Inner: `purged_embargoed_folds`
(`walkforward.py:56-70`) purges ±`embargo` **event indices** around each test fold, with
`emb = min(embargo_bars, max(1, len(Xtr)//(val_folds+1)))` (`train.py:985-996`, ROUND8 comment:
a 60-event embargo on an 11-event train set empties every fold). Two subtleties: (i) the inner
embargo is in **event count**, not time — events are ≥ `min_separation=10` bars apart but labels
span 60 bars, so with the cap active an event just before the fold boundary can still have a
label window overlapping the val/test fold (residual purging gap for sparse per-kz folds; the
val tail is only used for early stopping/calibration, never for the gate, so impact is on
model selection only); (ii) `purged_embargoed_folds` purges by index distance, not by
label-window overlap — the textbook purged k-fold (AFML ch.7) removes train samples whose
*label window* overlaps the test set.

**Literature.** López de Prado, AFML 2nd ed. ch.7 (purged k-fold + embargo; embargo ≈ label
horizon); Bailey, Borwein, López de Prado & Zhu, "Pseudo-Mathematics and Financial
Charlatanism", Notices AMS 61(5) 2014 (SSRN 2308659) and Bailey et al. "The Probability of
Backtest Overfitting" (CPCV), J. Comput. Finance 2015 — both implemented in `eval/overfit.py`
(PBO via CPCV, DSR with N=M logged) and gated (PBO ≤ 0.10, DSR ≥ 0.90, Holm matrix in
`scripts/eval_gate.py:1037`).

**Verdict: DO** (small, safe) switch the inner-fold embargo to **time-based** purging: drop
train events with `entry_time + vertical_bars·1min > fold_start` (and symmetric after
fold_end), keeping the event-count cap as a floor for tiny folds. Outer WFO is sound — no
change. Everything downstream (PBO/DSR/Holm) already guards selection over the W-matrix.

## Q4. Hyperparameter search — random/grid now; Bayesian + multi-fidelity?

**Code read.** `LGBM_PARAM_GRID` (`models/gbm.py:67-72`) = 16 cartesian combos
(`num_leaves {7,15} × min_data_in_leaf {10,20} × feature_fraction {0.7,1.0} × lambda_l2 {0,1}`),
selected ONCE per run on the **pooled purged/embargoed val tails** by val PR-AUC (tie-break val
net R), never OOS (`train.py:1033-1130`); early stopping (50 rounds) on each fold's purged val
tail; `n_estimators=400` is a hard cap. Grid is small and axis-aligned; no Bayesian, no
multi-fidelity; `learning_rate`, `lambda_l1`, `bagging_*` not in the grid at all.

**Literature.** Bergstra, Bardenet, Bengio & Kégl, NeurIPS 2011: TPE beats random search — on
deep belief nets 14.1% vs 17% error at ~200 trials; hundreds of trials needed to approach
model-based performance. Li, Jamieson, DeSalvo, Rostamizadeh & Talwalkar, "Hyperband"/ASHA, JMLR
18 (2018) / arXiv:1603.06560: multi-fidelity successive halving gives order-of-magnitude speedups
by pruning — our existing early stopping on the val tail is exactly the fidelity signal ASHA
needs. Akiba et al., Optuna, KDD 2019 (arXiv:1907.10902): TPE + ASHA pruning in one framework.
Risk of overfitting the gate: already guarded — PBO via CPCV and DSR with N=M logged are gated
(`eval_gate.py` v2 #5/#6), Holm matrix over the full ledger.

**Verdict: DO** an Optuna-TPE arm over a wider grid (`learning_rate {0.01,0.03,0.05,0.1}`,
`num_leaves {7,15,31}`, `min_data_in_leaf {5,10,20}`, `lambda_l1 {0,0.1,1}`, `lambda_l2`,
`feature_fraction {0.6,0.8,1.0}`, `bagging_fraction {0.6,0.8,1.0}`) with ASHA pruning on the
val-tail early-stopping iteration, ~100-200 trials, objective = val net R at the act rule (or
val PR-AUC), all inside the pooled purged val tails. Cost: each fold fit is ms at ~40-60 events
× ≤163 features; 200 trials × 223 folds ≈ minutes on Modal CPU — cheap. Keep the 16-combo grid
as the baseline arm (PBO must log N including the new trials). **DO**, low risk, gate-guarded.

## Q5. Calibration / conformal — shrink won; what is genuinely untested?

**Code read.** `CAL_METHODS = ("isotonic","platt","shrink","beta")` (`models/calibration.py:95`);
champion uses **shrink** (`ShrinkCalibrator`, `:162-234`, CV-selected w over
`SHRINK_W_GRID` within the held-out val tail) + **Mondrian** per-killzone conformal
(`MondrianConformalAdvisor`, `:525-681`) with `alpha_margin` (dict supported, `:560-575`;
`ALPHA_EFF_MIN=0.02`) and optional per-group **ACI** (`adapt_aci`, `:598-660`, default OFF,
val-tail only). Beta was tried and REJECTED (W39: ECE 0.0563 vs shrink 0.0487, ROUND30). The
`ConformalAdvisor.fit` (`:436-446`) uses score `s = 1 − p_true_class` with threshold set
`{c : p_c ≥ 1−q̂}`, `q̂ = ⌈(n+1)(1−α)⌉/n`-th quantile — this is split conformal with the
"least-ambiguous" threshold set (the docstring says "APS-style", but **true APS — cumulative
probability-mass scores — is NOT implemented**, and neither is RAPS; grep-verified: no `raps`
in `src/`). No `--conformal-method` flag exists; per-kz alpha as a dict is supported in code but
NOT expressible through the Modal CLI (ROUND33 B6 gap: `alpha_margin` rejects a dict at the CLI
layer). Temperature scaling untested (for a GBM it is ≈ Platt on logits, but **ensemble
temperature scaling** over the fold-bag is untested).

**Literature.** Romano, Patterson & Candès, NeurIPS 2020 (arXiv:2006.02544): APS gives the same
marginal 1−α guarantee but smaller expected set size and **higher singleton probability** on
easy/high-confidence points — exactly our `singleton_rate`/n≥300 lever. Angelopoulos et al. 2021
(arXiv:2009.14715): RAPS adds a λ·(classes beyond k) penalty, producing smaller, stabler sets
than APS when the proba tail is noisy (our case at n≈30/fold). Gibbs & Candès, NeurIPS 2021
(arXiv:2106.00170): ACI gives a long-run coverage guarantee under arbitrary distribution drift
with step γ — the honest protocol for the PM window's FOMC-day regime shifts (Barber et al., AoS
2023, arXiv:2202.13415: marginal-only under exchangeability). Guo et al., ICML 2017
(arXiv:1706.04599): temperature scaling (single T) is the strongest simple calibrator; GETS,
ICLR 2025 (arXiv:2410.09570): ensemble temperature scaling. Vovk et al. 2005 (ALRW): the
⌈(1−α)(n+1)⌉/n quantile we use.

**Verdict: DO** arms (all inside the existing conformal layer, val-only fitting):
(a) implement true **APS** (cumulative-score sets) and **RAPS** (λ ∈ {0, 0.01, 0.05}, k ∈
{1,2}) behind a `--conformal-method {threshold,aps,raps}` flag — CODE-GAP, ~50 lines in
`calibration.py`; gate on per-kz coverage ∈ [0.85,0.95] AND singleton_rate (n lever);
(b) expose per-kz `alpha_margin` dict + `--conformal-alpha` through the Modal CLI (CODE-GAP,
ROUND33 B6) and run per-kz ACI γ ∈ {0.005, 0.01, 0.02} (plumbed, off by default);
(c) ensemble temperature scaling over the fold-bag (ties to Q6). **REJECTED**: beta calibrator
(W39), asymmetric α as a PM-expectancy fix (critique §1c — wider PM sets → fewer acts → worse),
acted-only ECE as the gate (critique §2).

## Q6. Ensembling — seed-bag / fold-bag / stacking vs the CI-lower-bound blocker

**Code read.** One model per WFO fold, single `seed=42` (`train.py:542,836`; `fit_gbm`
`random_state=seed`, `models/gbm.py:93+`) — **no seed-bag is implemented** (the champion run tag
`s15` is just seed 15; grep finds no `seed_bag`/ensemble loop in `train.py`). Fold-bag is
implicit: each OOS event is scored by its own window's model, and calibration/conformal/act-rule
aggregate over the pooled val tails. No stacking (logistic meta over fold probas) either — the
W39 meta-labeler is a separate small GBM on meta-features, not a stacker, and it dropped 0/408
acts (ROUND30).

**Literature.** Variance math: for B models with pairwise error correlation ρ,
Var(mean) = ρσ² + (1−ρ)σ²/B — independent errors (ρ=0) give the classic σ/√B std reduction,
but correlated errors floor at ρσ² (Breiman, "Bagging Predictors", 1996; Random Forests reduce
ρ via feature subsampling — our `feature_fraction=0.8`/`bagging` already do this per tree).
Wolpert, "Stacked Generalization", 1992 + Breiman, "Stacked Regressions", 1996: a logistic
meta-learner on out-of-fold probas with non-negative weights is the stable stacker (Netflix
Prize/BellKor). Caveat for our blocker: the gated `expectancy_ci_lower` is a **day-block
bootstrap over trade outcomes**, not over p̂ — ensembling shrinks p̂ variance but cannot by
itself turn n=277 into n≥300 or widen the PM outcome CI; it can still lift PR-AUC CI-lo and ECE
via a smoother p̂, and the stacker can learn per-kz corrections the pooled model misses.

**Verdict: DO** a seed-bag B ∈ {5, 10} per fold (mean proba; keep per-fold model for fold
provenance) + a logistic stacker on pooled val OOF probas (features: per-fold p̂ + kz one-hots +
cost_R) — both cheap (CODE-GAP in `train.py`). **NEEDS-DATA** whether it moves
`expectancy_ci_lower`/`n_trades` — measure on the frozen W37 OOS first (average the 5 seed-bag
probas requires a retrain, but the stacker can be fit on the existing per-fold OOS parquet as a
zero-cost diagnostic). Do not expect the CI blocker to flip from ensembling alone.

## Q7. Threshold / act rule — p_thresh + margin band vs EV threshold

**Code read.** `act_rule` (`train.py:326-335`): act iff conformal set is singleton {win} AND
`p_cal ≥ p_thresh`. `tune_act_rule` (`train.py:593-790`): pooled val tails, `alpha_grid
(0.05,0.10,0.15,0.20)` (auto-extended to 0.35 if coverage below band), `p_thresh_grid
(0.5,0.6,0.7,0.8)`, feasibility = act_rate ≥ `min_act_rate` (0.10) AND val coverage ∈
[0.85,0.95] (margin-shifted), objective = cost-aware net R, tie-break fewer acts;
`mondrian_pthresh` (W33) refines p_thresh per killzone on the same val tail. W38/W39: looser
margin buys n but kills pooled/PM CI; W42 min-act sweep (0.10/0.15/0.20) non-binding — the n≥300
fix "must come from the act rule's coverage band or the symbol pool" (ROUND33 §3).

**Untried: a per-event expected-value threshold.** With `tp_mode="dol"/"dol_r"` labels the payoff
in R is known at entry (`dist_dol_buy_R` / `dist_dol_sell_R` features survive in X —
`DROP_COLS` only drops the raw `dol_buy/dol_sell` levels). The EV-optimal rule is
**act iff `p_cal·b_R > (1−p_cal) + cost_R`**, i.e. `p_thresh_eff(event) = (1+cost_R)/(1+b_R)` —
a per-event threshold replacing the flat grid (Elkan, "Foundations of Cost-Sensitive Learning",
IJCAI 2001: optimal threshold `p > C/(C+V)`; Kelly 1956: bet iff `p(b+1) > 1`). Also untried:
top-k acts per day (caps exposure, changes n and the day-block bootstrap), and ACI-adaptive
thresholds (Q5b).

**Verdict: DO** the EV-threshold arm — it uses only existing features + the per-kz cost model,
is tuned on the pooled val tail exactly like the current rule (grid over a global multiplier on
`p_thresh_eff`), and directly optimizes the gated quantity (cost-aware expectancy), so it is the
most principled candidate to flip **n_trades ≥ 300** and **pooled/PM expectancy CI-lo**.
**NEEDS-DATA** top-k-per-day. **REJECTED**: flat looser margins to buy n (W38/W39).

## Q8. Cost model — fill-probability adjusted?

**Code read.** `eval/costs.py`: per-kz realized cost `cost_R[kz] = spread_pts(kz)/R_size_pt[kz]`
(`cost_model_per_killzone`, `:107-128`), R size = median ATR at event per kz; pooled runs price
each row at `pool[symbol][killzone]` (ADR-0014); `cost_sweep` multiplies a grid
(`DEFAULT_COST_GRID_R`); W20 `p_fill` linear haircut exists (`costs.py:35-45`) and was
**REJECTED** (W38/ROUND29: "fill-prob haircut is scale-only" — a flat p scales net linearly and
moves no CI). The gate's per-kz expectancy is at cost multiplier 1.0 (realistic). What is NOT
modeled: per-event slippage beyond the fill price — `fvg_retrace` fills at
`min(Close[j], trigger)` (`labels.py:620-640`), so a bar that gaps through the FVG edge fills
at close, worse than the trigger; and the fill itself is conditioned on a touch within
`retrace_bars=10` (events without a retrace are dropped — realistic for a resting limit order,
but the *distribution* of retrace times/depths is unused).

**Literature.** Almgren & Chriss 2000/2001: execution cost = temporary impact (linear in rate,
η·v) + permanent impact + timing-risk variance; empirical square-root law impact ≈ σ√(Q/V).
Cont, Kukanov & Stoikov 2010/2014 (arXiv:1011.6402): order-book events' price impact is linear
in OFI with slope ∝ 1/depth — in thin PM sessions the same order moves price more (consistent
with our PM cost 0.125R and the U-shaped intraday liquidity, Örebro WP 14/2025). Cont & Kukanov
2017 (arXiv:1210.1625): optimal limit placement trades off queue position vs fill probability —
a queue-position model needs L2 book data we do not have on 1-min bars.

**Verdict: NEEDS-DATA / DO the cheap bar-level version.** Fit a per-event fill/slippage model
from data we already have: p_fill(k) = fraction of setups with a retrace within k bars (function
of k, sweep depth, ATR — all present), and realized slippage = fill − trigger given the trigger
bar's OHLC (gap-through). Replace the flat `p_fill` with this measured per-event vector — the
machinery (`p_fill` as a per-event Series) already exists (`costs.py:_p_fill_series`). **DO**
report it in the gate's `--oos` recompute. **REJECTED**: flat linear haircut (W38); a true
queue-position model needs L2 data — only if we ingest book data (see Q9).

## Q9. Data — more years, better news joins, FOMC event study

**Code read.** Data: `h0d4r1/SPX` MT4 CSVs, `HF_YEARS = 2010-2023 minus 2013` (`config.py:18-26`);
the Modal registry also maps `syncster-data/historical-market-data` parquet
(`data/futures/1m/<SYM>.parquet`, **~3.6M rows, 2016-05-29 → 2026-10**, `modal_app/app.py:115,
124-160`) — i.e. **2024-01 → 2026-10 are unseen years we can add as new OOS windows** without
touching train windows (different from W38's rejected shorter-train longer-OOS). News:
`news.csv` = NFP/CPI/PPI only (`data/news.py`); FOMC day flag uses a static 2021-2023 NY
statement calendar (`features/news.py:81-85`); headline flow is ashraq **day-granular**
(24h embargo, `features/news.py:34`) — no intraday headline timestamps. `news_` features
(19 cols: `news_minutes_to_next_event`, `news_event_in_killzone`, `news_fomc_day`, ...,
`features/news.py:334-346`) were ablated W41 (news-only 18/21, best AM ci_lo +0.038) but never
conditioned on.

**Literature.** Lucca & Moench, "The Pre-FOMC Announcement Drift", J. Finance 70(1) 2015: since
1994 the S&P 500 has earned on average **~49 bps in the 24h before FOMC announcements** (14:00
day-before → 14:00 announcement), orders of magnitude above non-FOMC windows; vol/volume are
suppressed before and jump at the release — unique to FOMC among macro releases. Our PM window
14:00-15:00 NY opens **exactly at the 14:00 statement**, so on FOMC days the drift lands at the
window's first bars. GDELT 2.1 event DB: free, 15-minute timestamps (EventTimeDate), far finer
than ashraq's day granularity. FinBERT (Araci 2019, arXiv:1908.10063): pretrained financial
sentiment transformer, SOTA on FiQA/Financial PhraseBank (the lexicon we use is its weak
predecessor).

**Verdict: DO (zero-cost)** measure PM (and AM) expectancy **conditioned on `news_fomc_day` /
minutes-to-FOMC** on the frozen W37 OOS parquet: if PM expectancy concentrates on FOMC days'
first bars, the "PM power wall" is partly the pre-FOMC drift (Lucca-Moench), and the fix is a
FOMC-day act rule, not more PM trades. **DO** an OOS-extension arm ingesting syncster ES/NQ
2024-2026 as additional test windows (gate positive-years/n recompute; watch 2024-26 regime
shift). **NEEDS-DATA** (new ingest job): GDELT 2.1 15-min events + FinBERT headline sentiment as
replacements for the day-granular ashraq flow. **REJECTED**: news_/ote_/sess_ as added feature
groups on the base (W41: neutral-negative on the pool).

## Q10. Compute / pipeline — downsampling, DuckDB/Polars?

**Code read.** The Modal `features` job builds the full bar matrix (~3.6M rows × up to 239 cols
per symbol) in pandas (`pipeline.build_features`, `pipeline.py:88-152`; `modal_app/app.py:542`,
3600s CPU cap). But **training never sees the bar matrix**: `load_event_dataset`
(`train.py:420-500`) intersects with event times → X is n_events × n_features (ES ≈ 3.9k events;
5sym pool ≈ tens of thousands) — tiny. So downsampling bars would not speed up training at all;
the cost is the bar-level feature build itself.

**Verdict: DO (perf only, low priority)** materialize features lazily on event bars + lookback
window (or DuckDB/Polars for the bar-level transforms) if feature-build time ever blocks
iteration; it flips **no gate check**. Not in the top-5.

---

## 11. Code gaps found by this audit (cheap to close, W44 code wave)

1. No `sample_weight` in `fit_gbm`/`train.py` → uniqueness weights (AFML ch.4) unimplemented (Q1).
2. No seed-bag/stacking in `train.py` (single seed per fold) (Q6).
3. True APS/RAPS not implemented — `ConformalAdvisor` is threshold-set split conformal despite
   the "APS-style" docstring; no `--conformal-method` flag (`calibration.py:417`, Q5).
4. Per-kz `alpha_margin` dict + `--conformal-alpha` supported in code but not exposed via the
   Modal CLI (ROUND33 B6, `modal_app/app.py:1490-1520`) (Q5).
5. Inner purged-fold embargo is event-count-based and capped, not time/label-window-based
   (`train.py:985-996`, `walkforward.py:56-70`) (Q3).
6. No per-event EV threshold — flat `p_thresh_grid` only (`train.py:593-790`) (Q7).
7. `p_fill` accepts a per-event Series but only a flat scalar is ever passed (W38 rejected the
   flat version; measured per-event fill/slippage not computed) (`eval/costs.py:161`) (Q8).

## 12. Ranked backlog

| # | Idea | Stage / module | Evidence (ours + literature) | Est. cost | Gate check it could flip | Verdict |
|---|------|----------------|------------------------------|-----------|--------------------------|---------|
| 1 | **EV act rule**: act iff `p_cal·b_R > (1−p_cal)+cost_R`, `b_R = dist_dol_R` at entry, tuned on pooled val | `train.py` act rule / `tune_act_rule` | Elkan IJCAI 2001 `p>C/(C+V)`; Kelly 1956 `p(b+1)>1`; W38/39 flat-threshold sweeps failed, W42 says n-fix must come from act rule | 1 train wave (hours on Modal CPU) | **n_trades≥300, pooled & PM expectancy CI-lo** | **DO-NEXT** |
| 2 | **APS/RAPS conformal** + per-kz ACI γ grid + per-kz alpha dict via CLI | `models/calibration.py` + `modal_app/app.py` flags | Romano 2020 arXiv:2006.02544 (↑singleton prob), Angelopoulos 2021 arXiv:2009.14715, Gibbs-Candès 2021 arXiv:2106.00170; ROUND33 B6 code gap | code wave (~50 lines) + 3-5 runs | **n_trades (singleton rate), per-kz coverage band** | **DO-NEXT** |
| 3 | **W44 label sweep**: `tp_mult {1,1.5,2,3} × sl {sweep, atr×{0.5,1,1.5,2}} × tpdolr` on 5sym w45 + uniqueness sample-weight arm | `config.py` VariantsConfig + `labels.py` + `fit_gbm` sample_weight | AFML ch.3 asymmetric barriers; ch.4 uniqueness; `sl_atr_mult` never swept (config.py:157); ROUND15 tp sweep was ES-only | features run + ~12 gated runs | **PM expectancy, n, pooled CI** | **DO-NEXT** |
| 4 | **Group permutation importance on frozen OOS** + clustered MDA prune run | diagnostic on `runs/.../oos_predictions.parquet`, then `train.py --extra-drop-cols` | AFML ch.8 substitution effects; W41 prefix ablations all-in/all-out only (news-only best AM ci_lo +0.038) | zero-cost diagnostic + 1 run | **ECE, pooled PR-AUC CI-lo** | **DO-NEXT** |
| 5 | **FOMC-conditional PM expectancy** on frozen OOS (`news_fomc_day` × minutes-to-FOMC) | `eval/` diagnostic on existing OOS parquet | Lucca-Moench JF 2015 (+49 bps/24h pre-FOMC); PM window opens at the 14:00 release; critique §1b | zero-cost | interpretation of **PM ci blocker**; may flip per-kz verdict via FOMC-day rule | **DO-NEXT** |
| 6 | Optuna TPE (~100-200 trials) + ASHA pruning on val-tail early stopping | `models/gbm.py` grid → `train.py` | Bergstra NeurIPS 2011 (TPE>rnd at ~200 trials); Li et al. JMLR 2018 ASHA; Akiba 2019; PBO/DSR already gate | 1 code change + runs | PR-AUC CI-lo, ECE (indirect) | DO |
| 7 | Seed-bag B∈{5,10} + logistic stacker on pooled val OOF | `train.py` | Var(mean)=ρσ²+(1−ρ)σ²/B (Breiman 1996); Wolpert 1992/Breiman 1996 stacking | code + 2-3 runs | PR-AUC CI-lo, ECE; NOT n/CI by itself | DO (measure first on frozen OOS) |
| 8 | Time-based inner-fold embargo (purge by label window, keep count cap) | `train.py:985-996`, `walkforward.py` | AFML ch.7 purged k-fold; Bailey et al. 2014/2015 | tiny fix + tests | leakage hygiene (not a gate row) | DO |
| 9 | Measured per-event fill/slippage (p_fill(k), gap-through slippage) replacing flat haircut | `eval/costs.py` p_fill Series + gate `--oos` | Almgren-Chriss 2001; Cont-Kukanov-Stoikov arXiv:1011.6402 (impact ∝ OFI/depth); W38 flat haircut REJECTED | 1 eval job | breakeven, expectancy rows | NEEDS-DATA (then DO) |
| 10 | OOS extension 2024-2026 via syncster parquet (new test windows, train unchanged) | `modal_app/app.py` dataset registry + ingest | syncster ES 1m covers 2016-05→2026-10 (app.py:115); W38 rejected shorter-train (different lever) | ingest + eval | n_trades, positive-years (new OOS years) | DO |
| 11 | GDELT 2.1 15-min events + FinBERT sentiment replacing day-granular ashraq flow | `data/news.py` ingest + `features/news.py` | GDELT 2.1 codebook (15-min EventTimeDate); Araci 2019 arXiv:1908.10063 | new ingest job + feature wave | news_ group effect (W41 neutral on pool — needs better join to pay) | NEEDS-DATA |
| 12 | Lazy/Polars feature build on event bars + lookback | `pipeline.py`, `modal_app/app.py` | training already on ~4-20k event rows; 3.6M-bar build is the only cost | 1 job refactor | none (perf) | DO (low priority) |

**REJECTED (do not re-recommend — evidence in ROUND21-33)**: end-to-end DRL (21 unstable runs);
per-kz GBMs (W35 10/21,12/21); meta-labeling v1 (W39 dropped 0/408); beta calibration (W39
ECE 0.0563); exit-time caps (W40 13/21, PM −0.218); Kelly/conf-Kelly sizing at pooled b≈0.557<1
(W40); 6sym density incl. US30 (W37) and drop-SI/3sym subsets for n (W42: n went the wrong way);
news_/ote_/sess_ feature groups on the base (W41 17/21, 16/21); longer OOS via shorter train
(W38); flat fill-prob haircut (W38 scale-only); looser global margin to buy n (W38/39); asymmetric
α as a PM fix (critique §1c); hard 1h-bias filter (W16-18); `mindol` distance axis (W16);
9:30-gap standalone (W20 gap930 falsified); vf12 (W42 15/21); min-act floor changes (W42
non-binding).

## 13. Sources

Repo (read 2026-12-19, main @ ab9ad96): `AGENTS.md`; `src/sbdrl/config.py` (BarrierConfig:153,
ConfluenceConfig:173, VariantsConfig:272, WalkForwardConfig:468, HF_YEARS:26);
`src/sbdrl/labels.py` (find_confluence_events:443, triple_barrier_label:702, variant_spec);
`src/sbdrl/train.py` (DROP_COLS:187, select_feature_cols:234, load_event_dataset:420,
act_rule:326, tune_act_rule:593, WFO+embargo:970-996, mini-grid selection:1033-1130, W39 meta:1284,
pass-2 OOS act:1382-1440); `src/sbdrl/models/gbm.py` (DEFAULT_LGBM_PARAMS:52, LGBM_PARAM_GRID:67,
fit_gbm:93); `src/sbdrl/models/calibration.py` (CAL_METHODS:95, ShrinkCalibrator:162,
BetaCalibrator:236, ConformalAdvisor:417, MondrianConformalAdvisor:525, adapt_aci);
`src/sbdrl/eval/walkforward.py` (anchored_walk_forward:26, purged_embargoed_folds:56);
`src/sbdrl/eval/costs.py` (cost_model_per_killzone:107, p_fill:161); `src/sbdrl/eval/metrics.py`
(block bootstrap by day:286-360); `src/sbdrl/eval/overfit.py` (CPCV PBO, DSR);
`scripts/eval_gate.py` (v2 checks:1112-1660, v4 V4_MIN_N_KZ=40:155-167, Holm:1037);
`src/sbdrl/pipeline.py` (build_features:88), `src/sbdrl/pool.py`, `src/sbdrl/advisor.py`,
`src/sbdrl/features/news.py` (leakage contract, FOMC_ANNOUNCE_DATES_NY:81, NEWS_FEATURE_COLUMNS:334),
`src/sbdrl/data/news.py`, `modal_app/app.py` (syncster ~3.6M rows 2016-05→2026-10:115, CLI flags
1490-1520); `evals/baseline.json`; `docs/evaluation.md`, `docs/models.md`;
`docs/council/ROUND15_W15A.md` (tp_r sweep cells), `ROUND26_W35` (per-kz GBMs rejected),
`ROUND28_W37_FINAL` (6sym rejected), `ROUND29_W38` (caps/shorter-train/fill-haircut rejected),
`ROUND30_W39_FINAL` (beta rejected, meta 0/408), `ROUND31-w40`, `ROUND32-w41`, `ROUND33-w42`
(ceiling attack, gate v4 19/20, B6 CLI gap); `docs/research/lit-review-2026-12-18.md`,
`docs/research/council-critique-2026-12-19.md`.

Literature (web, 2026-12-19):
- López de Prado, *AFML* 2nd ed. 2020 — ch.3 triple barrier (asymmetric τ_profit/τ_stop,
  vertical barrier), ch.4 sample uniqueness (`mpSampleTW`), ch.7 purged k-fold + embargo,
  ch.8 feature importance (MDI/MDA/PFI substitution effects, clustered importance, orthonormalization).
- Bailey & López de Prado, "Pseudo-Mathematics and Financial Charlatanism", Notices AMS 61(5)
  2014, SSRN 2308659 (MinTRL: small-n Sharpe CI cannot clear 0); Bailey et al., "The Probability
  of Backtest Overfitting" (CPCV), J. Comput. Finance 2015.
- Romano, Patterson, Candès, "Classification with Valid and Adaptive Coverage", NeurIPS 2020,
  arXiv:2006.02544 (APS — higher singleton probability, same marginal guarantee); Angelopoulos et
  al. 2021, arXiv:2009.14715 (RAPS λ/k regularization); Gibbs & Candès, NeurIPS 2021,
  arXiv:2106.00170 (ACI long-run coverage under drift); Barber, Candès, Ramdas, Tibshirani, AoS
  51(2) 2023, arXiv:2202.13415 (beyond exchangeability); Vovk, Gammerman, Shafer, *ALRW* 2005
  (⌈(1−α)(n+1)⌉/n quantile).
- Guo et al., "On Calibration of Modern Neural Networks", ICML 2017, arXiv:1706.04599
  (temperature scaling); GETS, ICLR 2025, arXiv:2410.09570 (ensemble temperature scaling);
  Kull & Nielsen 2019 (beta calibration — tried, rejected W39).
- Bergstra et al., "Algorithms for Hyper-Parameter Optimization", NeurIPS 2011 (TPE; 14.1% vs 17%
  error at ~200 trials on DBNs); Li et al., Hyperband/ASHA, JMLR 18 (2018), arXiv:1603.06560;
  Akiba et al., Optuna, KDD 2019, arXiv:1907.10902.
- Breiman, "Bagging Predictors", 1996 (Var of average = ρσ²+(1−ρ)σ²/B); Wolpert, "Stacked
  Generalization", 1992; Breiman, "Stacked Regressions", 1996 (non-negative meta-weights).
- Elkan, "The Foundations of Cost-Sensitive Learning", IJCAI 2001 (optimal threshold p > C/(C+V));
  Kelly, "A New Interpretation of Information Rate", 1956 (bet iff p(b+1) > 1).
- Almgren & Chriss, "Optimal Execution of Portfolio Transactions", J. Risk 3 (2000/2001)
  (temporary/permanent impact, square-root law ≈ σ√(Q/V)); Cont, Kukanov & Stoikov,
  "The Price Impact of Order Book Events", arXiv:1011.6402 (impact linear in OFI, slope ∝ 1/depth);
  Cont & Kukanov, "Optimal Order Placement in Limit Order Markets", arXiv:1210.1625 (queue position).
- Lucca & Moench, "The Pre-FOMC Announcement Drift", J. Finance 70(1) 2015 — S&P 500 +~49 bps in
  the 24h before FOMC announcements (14:00→14:00), vol/volume suppressed then jumping at the release.
- Örebro Univ. School of Business WP 14/2025 (U-shaped intraday ES/NQ vol/volume; afternoon
  liquidity decay).
- GDELT 2.1 Event Database codebook (15-minute EventTimeDate, free); Araci, "FinBERT", 2019,
  arXiv:1908.10063.
- syncster-data/historical-market-data (HF): data/futures/1m/{ES,NQ,GC,SI}.parquet,
  ~3.6M rows each, 2016-05-29 → 2026-10.

*Date: 2026-12-19 (UTC). Author: pipeline-audit agent, branch `feat/w44-pipeline-audit`.
Docs-only change: this file only.*
