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

**Act rule:** trade only when `p̂ ≥ threshold` **and** conformal set is a singleton **and** ensemble
std is low; otherwise abstain (flat). This is how we "outline metrics that show confidence in the decision".

## Training protocol
- Features: `data/processed/features.parquet`; labels: triple-barrier at confluence events
  (`labels.py`), MFE/MAE in R; sample weighting by label uniqueness (overlapping labels), CUSUM filter.
- CV: **anchored walk-forward** (train ≥1–2y, test 1–3 months, step 1 month) as the primary split;
  **purged/embargoed k-fold** (embargo ≥ label horizon) inside each training block (`eval/walkforward.py`).
- Class imbalance: `class_weight='balanced'`, SMOTE on train folds only if needed; optimise **PR-AUC**
  + Brier (not ROC-AUC).
- Hyperparams: Optuna (train folds only), early stopping on the purged validation slice.

## Confidence layer (ADR-0005)
- Per-fold isotonic calibration on a purged calibration slice; report reliability diagram + ECE + Brier.
- Conformal prediction (`models/calibration.py` or MAPIE) → prediction sets; singleton = act.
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
