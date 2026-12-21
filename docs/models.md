# Models

## Decision (ADR-0002): supervised GBM for signals; DRL only as optional sizing meta-layer
Primary model = **LightGBM** 3-class classifier `{short=-1, flat=0, long=+1}` on engineered features,
trained only on killzone confluence-event bars. Fallback: XGBoost/CatBoost. Rationale: on tabular
OHLCV, gradient boosting consistently beats deep nets and pure DRL (PPO/SAC) for entry signals —
stability, sample efficiency, no reward hacking. The 21 legacy DRL runs (git history (pre-groundwork commits; recover via `git checkout <sha> -- git history (pre-groundwork commits)`),
`docs/research/inbox/prior-experiments.md`) are the textbook instability signature (paralysis,
reward cliffs, degenerate Sharpe, no OOS). End-to-end DRL stays available in
`requirements-drl.txt` as a research sandbox, e.g. a small PPO/SAC **meta-labeler for bet-sizing**
on top of frozen GBM signals (research-plan week 7+).

## Advisor output (the "advice + confidence")
Per killzone bar the advisor emits:
- `direction ∈ {-1, 0, +1}` (flat = abstain / no-trade)
- `p̂` — **calibrated** probability of the predicted class (isotonic per fold; temperature if stacking)
- `conformal_set ⊆ {-1,0,+1}` — APS/RAPS set at 90–95% coverage (MAPIE or `models/calibration.py`)
- `tier` — confidence bucket from ensemble std + Brier/ECE

**Act rule (one rule, identical per fold and in the aggregate):** trade only when the conformal set is
the singleton `{win}` **and** `p̂_cal ≥ p_thresh`; otherwise abstain. The aggregate reuses the
per-event act flags, so with non-overlapping test windows `aggregate n_trades == Σ fold n_act`
exactly (asserted by a test; with overlapping windows the aggregate counts each event once).
`(alpha, p_thresh)` are tuned **once on the POOLED purged/embargoed val tails of all WFO folds**
(`train_advisor(tune_mode="pooled")`, the default — ROUND6: per-fold tails of ~20–40 events pick
extremes and the rule never fires, gbm-v3 acted on 0/858), with a feasibility filter: val act_rate
≥ `min_act_rate` (default 0.10) **and** val coverage within `coverage_band` (default [0.85, 0.95]);
objective = cost-aware net R on the pooled val tail. Per-fold tuning stays behind
`tune_mode="per_fold"`. The chosen pair is recorded in `runs/<run_id>/config.json`
(`tuned_alpha`, `tuned_p_thresh`, full `tuning.grid`) and in `metrics.json["tuning"]`.

## Training protocol
- Features: `data/processed/features.parquet`; labels: triple-barrier at confluence events
  (`labels.py`), MFE/MAE in R; sample weighting by label uniqueness (overlapping labels), CUSUM filter.
- CV: **anchored walk-forward** (train ≥1–2y, test 1–3 months, step 1 month) as the primary split;
  **purged/embargoed k-fold** (embargo ≥ label horizon) inside each training block (`eval/walkforward.py`).
- Class imbalance: `class_weight='balanced'`, SMOTE on train folds only if needed; optimise **PR-AUC**
  + Brier (not ROC-AUC).
- Hyperparams: **fold-size-aware mini-grid** (week-6, ROUND7) — see below; early stopping on the
  purged/embargoed val tail of each train block.
- **GBM defaults are fold-size-aware** (ROUND7 root cause: train folds carry only 35–56 events
  (858 events / ~33 folds), so week-5's `min_data_in_leaf=50` forbade ANY split and every fold's GBM
  emitted a constant 0.5 — PR-AUC 0.403 = base rate is "no model at all", not "no edge";
  `docs/council/ROUND7_WEEK5.md`): `min_data_in_leaf=10` (was 50), `num_leaves=7` (was 15/31),
  `lambda_l1=0.1`, `lambda_l2=1.0`, `feature_fraction=0.8`, `bagging_fraction=0.8`, `bagging_freq=1`,
  `n_estimators=400` as a **hard cap** (the real count comes from early stopping),
  `learning_rate=0.05` (`DEFAULT_LGBM_PARAMS` in `models/gbm.py`, re-exported from `train.py`).
  `n_estimators` + `lgb.early_stopping(early_stopping_rounds=50)` on the purged/embargoed val
  tail (`fit_gbm(eval_set=...)`) — never on the OOS test. Ablate/pin per run via
  `train_advisor(lgbm_params={...})` (pins override the grid); the selected params land in
  `config.json["lgbm_params"]` + `config.json/metrics.json["lgbm_tuning"]`.
- **Mini-grid selected on pooled val tails ONLY** (week-6): `LGBM_PARAM_GRID` =
  `num_leaves {7,15} × min_data_in_leaf {10,20} × feature_fraction {0.7,1.0} × lambda_l2 {0,1}`
  (16 combos, each fit is ms at 858 events × 33 folds). One param set per run, chosen by
  **max pooled val PR-AUC** over the concatenated purged/embargoed val tails of all folds
  (tie-break: val net R at the reference rule `p_cal ≥ 0.5`); the OOS test set is never touched
  before selection. Disable with `lgbm_param_grid={}`; override the grid with
  `lgbm_param_grid={...}`. Chosen combo + full scored grid recorded in `lgbm_tuning`.
- **Constant-model detector** (week-6): after each fold, if the OOS proba is constant
  (`nunique ≤ 1`) the fold row logs `CONSTANT_MODEL` in `warnings` + `constant_model: true`
  and a `UserWarning` is emitted; pooled `oos_proba_nunique` / `n_constant_folds` /
  `constant_model_folds` land in `metrics.json`. Tests assert a non-informative feature set
  triggers it and an informative one does not, and that sparse (~60 events/fold) strong-signal
  data yields `oos_proba_nunique > 5` with PR-AUC > 0.8.
- `min_train_events` default **30** (was 50 — too strict for 35–56-event folds; ROUND7).

## Confidence layer (ADR-0005, week-5 honest version; week-7 Mondrian + expanding-tail, ROUND8)
- Calibration: **isotonic by default**, Platt (logistic on the **logit** of p,
  `models/calibration.py::PlattCalibrator`) via `cal_method="platt"`, or `cal_method="auto"`
  which fits both and picks per fold by **val Brier only** (never OOS). Week-7 (ROUND8): the
  calibrator is fit on the **EXPANDING val tail** — all purged val events up to the fold (the
  pooled last-slices of WFO windows 0..wi, each held out from its own window's model), not just
  the last slice of the current window — to get more calibration data; `cal_brier` stays on the
  fold's **held-out tail** (`cal_brier_scope: "val_heldout"`, `cal_scope: "val_expanding"`,
  fold rows record `cal_n` vs `val_n`). It is *not* the in-sample 0.0 fingerprint (ROUND5 F3).
  OOS reliability curve + ECE on the calibrated proba are reported (`oos_reliability`,
  `oos_classification.ece`).
- Conformal prediction (`models/calibration.py::ConformalAdvisor`) → sets over
  `{loss, flat, win}`; singleton `{win}` = act. Week-7 (ROUND8): **Mondrian — per-killzone
  quantiles** (`MondrianConformalAdvisor`, `train_advisor(mondrian=True)`, default) fit on the
  **pooled purged val tails** with the events' `killzone` as the group key, so coverage is
  honest WITHIN each killzone (gbm-v5-w45's single pooled quantile under-covered OOS at 0.68 —
  below the [0.85, 0.95] band); unseen groups fall back to the pooled default quantile.
  `mondrian=False` keeps the week-5/6 single pooled quantile (ablation knob). OOS coverage is
  reported **per killzone and pooled** (`conformal_coverage_oos_per_killzone`,
  `conformal_coverage_oos` / gate key `conformal_coverage_oos`) and per fold
  (`folds[].coverage`, `folds[].coverage_per_killzone`) and must stay in [0.85, 0.95].
  If the val coverage at the smallest alpha in the grid is still below the band, the alpha
  grid is extended up to **0.35** and the extension recorded (`tuning.alpha_grid_extended`,
  `alpha_grid_extend_max` in `config.json`).
- **Flat-class mass is an explicit knob** (`flat_mass`, default 0.0; recorded in `config.json`):
  the old silent `1e-6` hardcode that made the 3-class set effectively binary is gone
  (`models/calibration.py::proba3`). `flat_mass > 0` lets the flat class enter sets
  (more abstention) — use it to trade act_rate vs coverage.
- Second uncertainty channel: ensemble std across seeds.

### W11 (ROUND12 follow-up, task `w11-coverage`): OOS under-coverage fix — per-killzone alpha margin, optional ACI, coverage-by-year

ROUND12 (ES runs) still showed OOS conformal coverage **0.72–0.77** vs the [0.85, 0.95] band even
with Mondrian quantiles: exchangeability is violated OOS by regime shifts between the pooled val
tails and the test windows, so a val-fit quantile under-covers OOS no matter how it is grouped.
W11 adds three things (all recorded, all default-safe):

- **Per-killzone effective alpha with a safety margin** — `train_advisor(alpha_margin=0.05)`
  (default; scalar or `{killzone: margin}` dict): each killzone's Mondrian quantile is fit on the
  pooled purged val tails at `alpha_eff = max(alpha - margin, ALPHA_EFF_MIN=0.02)`, i.e. targeting
  per-group val coverage `1 - alpha + margin`. The floor 0.02 keeps the quantile from
  degenerating to q=1 (cover-everything, never act). The per-killzone `alpha_eff` actually
  used is recorded in `metrics.json["tuning"]["alpha_eff_per_killzone"]` and
  `["conformal_alpha_eff_per_killzone"]`, in `folds[].alpha_eff_per_killzone`, and in
  `config.json`; the tuner's feasibility band is shifted by the margin
  (`tuning.coverage_band_effective = [0.85+m, min(0.95+m, 1.0)]`) because the margined quantile
  is *supposed* to cover more on val. Synthetic regime-shift test: plain alpha=0.20 under-covers
  OOS at 0.72; margin 0.15 (alpha_eff=0.05) lands at 0.87 ∈ [0.85, 0.95].
- **Optional adaptive conformal (ACI, Gibbs & Candès 2021)** — `train_advisor(adaptive_conformal=True)`
  (default OFF), step `aci_gamma=0.02`: after (alpha, p_thresh) selection, each group's quantile is
  refined online over the pooled val tail **in time order**
  (`MondrianConformalAdvisor.adapt_aci`: `q <- clip(q + gamma*(err - alpha_eff_g), 0, 1)`, a miss
  widens the set `{scores <= q}`). Held-out val events only — never OOS labels (that would leak).
  The record (`gamma`, `n_steps`, per-group `alpha_eff`/`q0`/`q_final`/`n_err`) lands in
  `tuning.aci`. Synthetic drift test: batch quantile under-covers the drifted OOS tail at 0.75,
  ACI lands at 0.94 ∈ band.
- **Coverage-by-year regime-drift diagnostics** — `conformal_coverage_oos_by_year` (pooled) and
  `conformal_coverage_oos_per_killzone_by_year` (nested killzone → year) in metrics.json, via
  `eval/metrics.py::coverage_by_year` / `coverage_by_group_year`. A drift across years is the
  visible signature of the exchangeability violation; stable in-band coverage across years is what
  the band expects.
- **ECE / Platt-auto audit** (why ECE was 0.07–0.12): `metrics.json["calibration"]["selected_counts"]`
  reports per-fold isotonic-vs-Platt picks under `cal_method="auto"` (selection on **val Brier
  only**). On the synthetic n≈600 run (expanding-tail cal_n 40–280) auto picked **isotonic 7/7
  folds** — at expanding-tail sizes isotonic does NOT overfit (the week-7 expanding tail already
  supplies enough calibration data; the residual ECE 0.05–0.09 there is label noise, not the
  calibrator: Platt-only had a marginally better Brier 0.107 vs 0.111 but worse ECE 0.097 vs
  0.088). Conclusion: keep the expanding val tail as the more-data fix, keep `auto` as the
  simpler-calibrator fallback for small/step-like tails; do not expect Platt to fix ECE on its own.

### W43: per-killzone conformal alpha (`--alpha-kz SB_PM=0.15,...`)

`train_advisor(alpha_kz=...)` (Modal: `--alpha-kz "SB_PM=0.15,SB_AM=0.10"`) overrides the **global
grid alpha** as the *base* miscoverage for the named killzones only, at every `(alpha, p_thresh)`
grid point: the group's Mondrian quantile is fit at
`alpha_eff_g = max(alpha_kz[g] - margin_g, ALPHA_EFF_MIN=0.02)` (margin from `alpha_margin` as in
W11). Validation lives in `sbdrl.models.calibration.parse_alpha_kz`: unknown killzone ->
`ValueError`; alpha must be in the **open** interval `(0, 0.5)`; empty -> `{}` =
**byte-identical pre-W43 behavior** (every group uses the global alpha). Semantics: a **larger**
alpha -> smaller `q_hat` -> narrower sets (lower coverage target) -> **more singleton {win} acts**
in that killzone. Legitimacy: Mondrian (per-class) conformal validity holds within each group
regardless of the alpha used by other groups (Barber, Candès, Ramdas & Tibshirani 2021,
"Conformal prediction beyond exchangeability", Ann. Statist. — the finite-sample guarantee
`coverage_g >= 1 - alpha_g` needs only within-group exchangeability), so a per-killzone alpha
changes only the per-group coverage *target*, never the validity of the procedure. This is a
**model/tuning knob, not a gate change** — `scripts/eval_gate.py` is untouched, so no ADR.
Recorded per run: `config.json["alpha_kz"]`, `metrics.json["tuning"]["alpha_kz"]` +
`["alpha_eff_per_killzone"]` (effective, post-margin), `metrics.json["conformal_alpha_kz"]`, and
the per-killzone acted n at the effective alpha in `metrics.json["acted_rule"]["per_killzone"]`
(`{kz: {n_events_oos, n_acted, alpha_eff}}` — the same n gate v4's INSUFFICIENT verdict keys on).
Design note: `docs/research/w43-perkz-alpha-2026-12-19.md`.

### W44: EV act rule (`--act-rule ev`, pipeline-audit 2026-12-19 Q7 / DO-NEXT #1)

`train_advisor(act_rule_mode="ev")` (Modal: `--act-rule ev`) replaces the flat `p_thresh` grid with a
**per-event expected-value threshold** (pipeline-audit Q7; Elkan, *Foundations of Cost-Sensitive
Learning*, IJCAI 2001: optimal threshold `p > C/(C+V)`; Kelly 1956: bet iff `p*(b+1) > 1`):

```
act iff  p_cal * b_e * mult > (1 - p_cal) + cost_R
```

- `b_e = min(dist_dol_R, tp_r)` — the per-event payoff estimate in R from **entry-time** feature
  values: `dist_dol_buy_R` for a long event, `dist_dol_sell_R` for a short (the same direction-specific
  DoL-distance columns `labels.py` uses for the DoL TP; both survive `DROP_COLS`), capped at
  `tp_r` (`--ev-tp-r`, default `cfg.barrier.tp_r`; label-variant arms pass their variant's tp_r).
  NaN (no DoL at entry) never acts.
- `cost_R` — the per-event cost in R from the **per-(symbol, killzone) cost model**
  (`features_label_summary_POOL.json` / `features_label_summary_<SYM>.json` on the runs dir — the
  same source the eval job and the gate's `--oos` recompute price at; scalar `cost` fallback when
  no summary is found, recorded as `ev_cost_source`).
- `mult` — the single tunable multiplier, default 1.0: `--ev-mult 0.8` pins it; empty = tuned on the
  pooled purged/embargoed val tails over `EV_MULT_GRID = (0.8, 1.0, 1.2)` exactly like the
  `(alpha, p_thresh)` grid (same objective — val net R at the per-event cost — same feasibility:
  `min_act_rate` + coverage band; tie-break fewer acts).

No lookahead: `b_e` and `cost_R` are entry-time values; `ret_R` is never read by the rule (test-pinned).
The conformal sets are still computed (coverage metrics/feasibility unchanged); the EV inequality
replaces only the flat `p_cal >= p_thresh` predicate. `mondrian_pthresh` (W33) is rejected in ev
mode (loud `ValueError` — the rule is already per-event). Default `act_rule_mode="threshold"` is
the pre-W44 rule, **byte-identical when not passed** (test-pinned: identical grid rows, no `mult`
key). Recorded per run: `config.json["act_rule_mode" | "ev_mult" | "ev_tp_r" | "ev_cost_source"]`,
`tuned_ev_mult`, `metrics.json["tuning"]["act_rule" | "ev_mult"]`,
`metrics.json["acted_rule"]["act_rule_mode" | "ev_mult" | "ev_tp_r"]` + the `act_rule` description
string, per-fold `ev_mult` in `folds[]`, and the model bundle ships `act_rule_mode`/`ev_mult`/
`ev_tp_r`/`ev_cost_model`/`ev_payoff_cols` so `advisor.advise_bars` applies the same rule in bar mode.
Design note: `docs/research/w44-actrule-2026-12-19.md`; results: `docs/analysis/w44/`.

### W45: frozen SSL encoder as a feature group (`dl_`, lit-dl-drl DO-NEXT #2)

The GBM signal is unchanged (ADR-0002); W45 adds a **self-supervised sequence encoder whose
frozen per-window embeddings enter the GBM as a new ablatable feature group `dl_`**
(`dl_emb_0..63`, registered in `FEATURE_GROUPS`, dropped with `--extra-drop-cols dl_`).
`src/sbdrl/models/ssl.py` holds the model: PatchTST-style masked-patch autoencoder (window
256 bars → 16 patches of 16 bars → patch projection to d_model=64 + CLS → 4-layer pre-norm
TransformerEncoder → LayerNorm; reconstruction head for pretraining; **embedding = the
normalized CLS token**). Pretraining is masked-patch reconstruction (40% of patches masked,
MSE on masked positions only) on the FULL 1m history of the 5 pool symbols (~8.6M bars,
self-supervised — no labels), per-window instance normalization (RevIN-style, causal).
Leakage contract: the embedding at `t` uses only the right-aligned window `[t−255, t]` —
future-mutation invariant (test-pinned). Modal jobs: `ssl-pretrain` (GPU →
`/models/ssl-<tag>/encoder.pt` + loss curve JSON, optional HF push), `ssl-embed` (GPU →
sidecar `dl_emb_<tag>.parquet` keyed `(event_time, symbol)`), `ssl-join` (CPU glue →
`features_pool_..._dlv3.parquet` = pool + `dl_`, zero-NaN asserted). Zero-NaN policy
enforced at channel construction, embed time, sidecar load, and join. torch is pinned only in
the Modal SSL image (`requirements-modal.txt` `image-ssl` section); the package imports
without torch (lazy import) so CI/local CPU are unaffected. Design:
`docs/research/w45-ssl-2026-12-19.md`; arms + verdict: `docs/analysis/w45-ssl/`;
tests: `tests/test_dl_ssl.py`.

## Registry & versioning (ADR-0006)
- Every run → `runs/<run_id>/{config.json, metrics.json, artifacts/}` (`run_id=<exp>-<git_sha>-<ts>`).
- Final model = one versioned bundle on **HF Hub** `h0d4r1/sbdrl-models/<name>@vX.Y.Z/` containing:
  GBM weights (joblib), calibrator, conformal quantiles, label spec, feature list, and a **model
  card** (metrics per killzone, seed, dataset revision, git sha, WFO config).
- **MLflow** (self-hosted, `requirements-ml.txt`) optional for experiment tracking; artifacts on the
  Modal `sbdrl-runs` Volume / `sbdrl-models` Volume. W&B only if the team grows.
- Model versions are tracked separately from code SemVer in `docs/models.md` + `docs/changes.md`;
  the serving app pins `MODEL_VERSION`.

## W15b layers on top of the frozen GBM (ADR-0012, W15.md §5–§6)

Two eval-side layers consume an existing run's `artifacts/oos_predictions.parquet` and never change
the signal path; both write additive sections into the run's `metrics.json` (`ts_eval`,
`meta_metrics`) — no existing key is overwritten.

- **TS filter baselines (`--job ts-eval`, CPU; `src/sbdrl/eval/ts_filters.py`)**: at confluence
  events only, expanding **pre-event** fits (bars strictly before the event, ADR-0009) of
  GARCH(1,1) (cumulative-σ forecast / ATR = `garch_cumvol_R`), ARIMA(1,0,1) (forecast cumulative
  abnormal return; sign agreement = `car_agree`) and a 2-state Gaussian HMM (high-vol posterior =
  `hmm_regime`). Hand-rolled on numpy/`scipy.optimize` — no new image deps. Reported per killzone
  + pooled: precision/expectancy of "TS filter AND GBM act" vs "GBM act only"
  (`gbm_act_only`/`garch_highvol`/`car_agree`/`hmm_highvol`/`all_three`), net of the realistic
  per-killzone cost. Filters only — never standalone trading.
- **RL meta-labeler/sizer (`--job meta-train`, GPU L40S 4 h cap; `src/sbdrl/meta.py`)**:
  ADR-0002-compliant — the GBM stays the signal; the meta only **filters/sizes** on the OOS acted
  set. Each fold's train block is replayed through the stored frozen fold model to get `p_cal`
  (expanding-tail calibrator + pooled Mondrian conformal refit, alignment-asserted), state =
  `[p_cal, conformal set size, cost_R, killzone one-hot, dist_dol_R]`, action = Discrete
  {abstain, 0.5R, 1R, 2R} (sizes clipped to `[0, cap_R]`, default 2R), reward = net R after cost
  (abstain = 0). PPO (clipped + GAE) and discrete SAC are implemented from scratch in numpy —
  sb3/torch are not in `requirements-modal.txt` and were deliberately not added (the job reuses
  TRAIN_IMAGE; the env is a contextual bandit, `gamma=0`). Trained on train folds only; evaluated
  on the OOS acted set (`meta_act = act & size > 0` — never originates a trade). Output:
  `runs/<run_id>-meta-<algo>/` with gate-compatible `oos_predictions.parquet`
  (`act`/`pos`/`size`/`meta_action`) + `metrics.json["meta_metrics"]` in the base run.

## W46 layers: HMM regime model + seed-bag ensemble (`models/hmm.py`, `train.py`, W46)

Design: `docs/research/w46-hmm-seedbag-2026-12-19.md`; results: `docs/analysis/w46-hmm/`.

- **Gaussian HMM regime model (`src/sbdrl/models/hmm.py`)**: K-state (default 3) Gaussian-
  emission HMM on 1h log returns, pure-numpy Baum-Welch (scaled forward-backward, relative-tol
  early stop, deterministic quantile init, states canonically sorted by mean per fit). It is a
  **feature source only** (`hmm_` group, docs/features.md §11) — never a filter/gate on events
  (lit-dl-drl DO-NEXT: regime as input, never a hard filter). Causal: rolling 60d window refit
  every 7 trading days on bars strictly before the refit day; per-bar forward-filtered
  posteriors broadcast from the 1h grid to 1m bars after the 1h bar closes; zero-NaN uniform
  fallback before the first refit. No new dependency (hmmlearn deliberately not added).
- **Seed-bag ensemble (`train.py::train_advisor(seed_bag=B)`, W46 / pipeline-audit Q6)**: after
  the single-seed lgbm mini-grid selection, the SELECTED combo is refit per WFO fold with B
  seeds `seed..seed+B-1` and the **calibrated probas are averaged across the B seeds before
  conformal** (the expanding-tail calibrator is fit on the bagged raw val proba). Variance
  `Var(mean) = sigma^2*(rho + (1-rho)/B)` (Breiman 1996) — the sqrt(B) CI-width lever. The
  16-combo grid selection itself stays single-seed (val-only). `seed_bag=1` (default) is
  byte-identical to pre-W46 (test-pinned: identical OOS probas). Recorded in
  `config.json` (`seed_bag`, `seed_bag_seeds`) and `metrics.json` (`seed_bag`); the shipped
  bundle gains `seed_bag`/`seed_bag_models` keys only when B>1. Modal passthrough:
  `--job train --seed-bag B` (and `--hmm-regimes K` for the hmm_ group).

## W47 layers: APS/RAPS conformal sets (`--conformal-mode {threshold,aps,raps}`, audit Q5)

Design: `docs/research/w47-aps-2026-12-19.md`; results: `docs/analysis/w47-aps/`.

- **Set-construction modes** (`src/sbdrl/models/calibration.py`, selected by
  `train_advisor(conformal_mode=...)` / Modal `--conformal-mode`):
  - `threshold` (DEFAULT, byte-identical to pre-W47): score `s = 1 - p_true`, set
    `{c : p_c >= 1 - q_hat}`.
  - `aps` — **adaptive prediction sets** (Romano et al. 2020, arXiv:2006.02544):
    `APSConformalAdvisor`, score = randomized cumulative proba up to and including
    the true class `cum_{j: p_(j)>p_y} p_(j) + U*p_y` (`U ~ U(0,1)`), set =
    `{y : cum + U*p_y <= q_hat}` with a fresh `U` per row. The set adapts to the
    whole proba vector (peaked proba -> small sets, flat proba -> large sets)
    instead of a single cutoff; the marginal `coverage >= 1 - alpha` guarantee
    holds for any conformity score.
  - `raps` — **regularized APS** (Angelopoulos et al. 2021, arXiv:2009.14715):
    `RAPSConformalAdvisor` adds `lambda * max(0, rank - k_reg)` to the score.
    NOTE: with K=3 classes, `k_reg >= 3` degenerates RAPS == APS, so the
    informative grid is `k_reg < 3` (defaults `k_reg=5, lambda=0.1` are the paper
    defaults; `--raps-k-reg 1,2,3,5 --raps-lambda 0.05,0.1,0.2` sweeps a small grid
    on the pooled val tail inside `tune_act_rule`).
- **Mondrian preserved**: `MondrianConformalAdvisor(conformal_mode=...)` builds one
  advisor of the selected class PER KILLZONE (per-group finite-sample guarantee
  holds for any conformity score); `predict_set` keeps the threshold fast path
  byte-identical and delegates to the per-group cumulative sets for aps/raps.
  The **act rule is unchanged**: singleton `{win}` AND `p_cal >= p_thresh`.
- **Deterministic randomization**: every `U` comes from
  `np.random.default_rng(conformal_seed)` (default = the run `seed`) re-seeded per
  call — sets are a pure function of (probas, seed), never the global RNG (the
  threshold mode draws nothing). Probas are clipped to [0,1] before sorting —
  zero NaN. ACI (`adaptive_conformal`) is threshold-only and raises for aps/raps.
- Recorded in `config.json` (`conformal_mode`, `raps_k_reg`, `raps_lambda`,
  `conformal_seed`), `metrics.json["tuning"]` + `metrics.json["conformal_mode"]`;
  the shipped bundle gains `conformal_mode`/`raps_*`/`conformal_seed` keys only
  when the mode is non-default (default bundle key-identical to pre-W47).
  Modal passthrough (all lowercase, end of the train region):
  `--job train --conformal-mode aps|raps [--raps-k-reg 1,2,3,5] [--raps-lambda 0.05,0.1,0.2]`.
  Tests: `tests/test_w47_aps.py` (marginal coverage on skewed synthetic probas,
  RAPS <= APS set size, byte-identical default, group-local leakage-free
  quantiles, validation).
