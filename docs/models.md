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
- Hyperparams: Optuna (train folds only), early stopping on the purged validation slice.
- **GBM defaults are regularized for small n** (ROUND6: at n=858 week-4 was overconfident —
  Brier 0.264 > base-rate 0.240, ECE 0.142): `num_leaves=15` (was 31), `min_data_in_leaf=50`,
  `feature_fraction=0.8`, `bagging_fraction=0.8`, `bagging_freq=1`, `n_estimators=400`,
  `learning_rate=0.05` (`DEFAULT_LGBM_PARAMS` in `train.py`). Ablate per run via
  `train_advisor(lgbm_params={...})`; the effective params land in `config.json["lgbm_params"]`.

## Confidence layer (ADR-0005, week-5 honest version)
- Per-fold **isotonic** (or Platt, `cal_method`) calibration fit on the **held-out purged val tail
  of each train block only** (never on the model's fit data); `cal_brier` is reported on that
  same held-out tail (`cal_brier_scope: "val_heldout"`) — it is *not* the in-sample 0.0
  fingerprint (ROUND5 F3). OOS reliability curve + ECE on the calibrated proba are reported
  (`oos_reliability`, `oos_classification.ece`).
- Conformal prediction (`models/calibration.py::ConformalAdvisor`) → sets over `{loss, flat, win}`;
  singleton `{win}` = act. The quantile is fit on the **pooled val tails** by default
  (see act rule above); OOS coverage is reported **per fold and pooled**
  (`folds[].coverage`, `oos_conformal_coverage` / gate key `conformal_coverage_oos`) and must
  stay in [0.85, 0.95].
- **Flat-class mass is an explicit knob** (`flat_mass`, default 0.0; recorded in `config.json`):
  the old silent `1e-6` hardcode that made the 3-class set effectively binary is gone
  (`models/calibration.py::proba3`). `flat_mass > 0` lets the flat class enter sets
  (more abstention) — use it to trade act_rate vs coverage.
- Second uncertainty channel: ensemble std across seeds.

## Registry & versioning (ADR-0006)
- Every run → `runs/<run_id>/{config.json, metrics.json, artifacts/}` (`run_id=<exp>-<git_sha>-<ts>`).
- Final model = one versioned bundle on **HF Hub** `h0d4r1/sbdrl-models/<name>@vX.Y.Z/` containing:
  GBM weights (joblib), calibrator, conformal quantiles, label spec, feature list, and a **model
  card** (metrics per killzone, seed, dataset revision, git sha, WFO config).
- **MLflow** (self-hosted, `requirements-ml.txt`) optional for experiment tracking; artifacts on the
  Modal `sbdrl-runs` Volume / `sbdrl-models` Volume. W&B only if the team grows.
- Model versions are tracked separately from code SemVer in `docs/models.md` + `docs/changes.md`;
  the serving app pins `MODEL_VERSION`.
