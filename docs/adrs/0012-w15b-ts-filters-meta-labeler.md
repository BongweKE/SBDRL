# ADR-0012: W15b — event-conditional TS filter baselines (`ts-eval`) + RL meta-labeler job (`meta-train`)
- **Status:** accepted
- **Date:** 2026-12-17
- **Deciders:** project owner + agent (W15 wave, `docs/plans/W15.md` §5–§6)

## Context
W15b (second tier of wave W15, `docs/plans/W15.md` §5–§6) adds two eval-side layers on top of an
existing W15a run, **without touching the GBM signal path**: (e) event-conditional traditional
time-series baselines (GARCH/ARIMA/HMM) as precision filters at confluence events, and (d) an
ADR-0002-compliant RL meta-labeler/sizer on the run's frozen GBM signals. Both are new Modal jobs
in `modal_app/app.py` (`--job ts-eval` CPU 1800 s; `--job meta-train` GPU L40S, 4 h cap) backed by
new modules `src/sbdrl/eval/ts_filters.py` and `src/sbdrl/meta.py`. Both consume an existing run's
`artifacts/oos_predictions.parquet` (+ the features parquet on the `sbdrl-data` volume) and write
their results as **new sections** in the run's `metrics.json` (`ts_eval`, `meta_metrics`) — no
existing key is ever overwritten. Leak rules ADR-0007/0009 apply unchanged.

## Decision
1. **`ts-eval` job + `src/sbdrl/eval/ts_filters.py`** — three strictly-causal event filters, joined
   only at the run's OOS confluence events (never standalone trading):
   - `garch11_fit_predict` — expanding pre-event GARCH(1,1) MLE (hand-rolled via
     `scipy.optimize` on the log-likelihood, warm-started across events) → cumulative-σ forecast
     over the label horizon; `garch_cumvol_R = cumvol / ATR(event)` is the volatility
     filter/scaler in R units. The "high-vol" threshold is the **expanding median over prior
     events only** (never the global median, which would peek at future events' filter values).
   - `arima101_event_car` — ARIMA(1,0,1) by conditional sum of squares on pre-event returns; the
     **forecast** cumulative abnormal return over the event window; `car_sign == direction` is
     the filter.
   - `hmm2_fit` — 2-state Gaussian HMM, hand-rolled Baum-Welch EM in numpy; posterior of the
     high-vol state at the last pre-event bar → `hmm_regime`.
   Every fit uses ONLY bars with index **strictly before** the event time
   (`searchsorted(side="left")`); events with fewer than `MIN_FIT_BARS=250` pre-event bars get NaN
   filters (excluded from the filtered variants only, kept in the base variant). The
   future-mutation test (`tests/test_ts_filters.py`) enforces this.
   **No new dependencies**: GARCH/ARIMA run on `scipy.optimize` and the HMM on numpy — both already
   in the Modal `image-base` (`scipy==1.18.1` pinned in `requirements-modal.txt`); `scipy>=1.11`
   is now declared explicitly in `requirements.txt` (it was previously only transitive via
   statsmodels). `hmmlearn`/`statsmodels` were deliberately NOT added to the CPU image
   (statsmodels lives in `image-train` only; hmmlearn is a new pin) — the hand-rolled EM is ~100
   lines and unit-tested. Output: `artifacts/ts_filters.parquet`,
   `artifacts/ts_eval_summary.json`, `metrics.json["ts_eval"]` with per-killzone + pooled
   precision/expectancy (net of the realistic per-killzone cost, multiplier 1.0) of
   "TS filter AND GBM act" vs "GBM act only" (`gbm_act_only`, `garch_highvol`, `car_agree`,
   `hmm_highvol`, `all_three`); PR-AUC on `proba_cal` is filter-invariant and reported once.
2. **`meta-train` job + `src/sbdrl/meta.py`** — ADR-0002-compliant meta-labeler on FROZEN GBM
   signals of an existing run (`--run-id`, `--algo ppo|sac`):
   - `replay_run_signals` rebuilds the WFO fold structure from the run's `config.json`, replays
     each fold's train block through the STORED fold model (`/models/<exp>/model.pkl`), refits the
     expanding-tail calibrator per fold (method from `metrics.json[folds][i].cal_method`) and the
     pooled Mondrian conformal on the pooled val tails (recorded `tuning.alpha`/`alpha_margin`/
     `flat_mass`) — so `p_cal` and the conformal set size are reproduced exactly, with an
     alignment assertion (rebuilt fold count must equal the stored model count).
   - State = `[p_cal, conformal_set_size, cost_R, killzone_onehot(3), dist_dol_R]` (7-dim,
     normalized); action = `Discrete(4)` = `{abstain, 0.5R, 1R, 2R}`; sizes are clipped to
     `[0, cap_R]` (default cap 2R). Reward = **net R of the trade after cost**
     (`size*ret_R - cost_R*size`, abstain = 0; `ret_R` trade-signed, never re-multiplied by
     direction) — the ADR-0002 reward. The env is a contextual bandit (each event's reward is
     independent of the future), so the agents default to `gamma=0` (advantage `r - V(s)`).
   - **PPO and discrete SAC are implemented from scratch in numpy** (tiny MLP + Adam, clipped
     surrogate + GAE / twin-Q + entropy temperature). stable-baselines3/torch are NOT in
     `requirements-modal.txt` (torch ships in no Modal image), so rather than adding a heavy pin
     the meta-train job reuses the existing TRAIN_IMAGE unchanged — dependency-light by decision:
     a 7-dim state with 4 actions needs nothing heavier, and everything is unit-tested on CPU.
   - Training uses the **train folds only**; evaluation is on the OOS **acted** set, and the
     policy is applied ONLY on GBM-acted OOS events (`meta_act = act & size>0`) — the meta never
     originates a trade, it only filters/sizes (ADR-0002). Output: `runs/<run_id>-meta-<algo>/`
     with a gate-compatible `artifacts/oos_predictions.parquet` (`act`/`pos`/`size`/`meta_action`
     set by the meta; usable by `--job eval --run-id <run_id>-meta-<algo>` and
     `scripts/eval_gate.py --oos`), its own `metrics.json`/`config.json`, and a `meta_metrics`
     section merged into the BASE run's `metrics.json` with per-killzone + pooled
     `gbm_act_only` vs `meta_acted` comparison (precision / expectancy net of per-killzone cost,
     cost scaled by size) and the OOS action distribution.
3. **Modal wiring** (`modal_app/app.py`): `ts_eval` (CPU, `BASE_IMAGE`, 1800 s) and `meta_train`
   (`TRAIN_IMAGE`, `META_TIMEOUT_S = 4 h`, GPU asserted visible via `_assert_gpu_visible` like
   train, cost printed at start); entrypoint `main()` gains `--job ts-eval|meta-train` with
   `--run-id`, `--algo {ppo,sac}`, `--total-timesteps`, `--seed`, `--size-cap-r`,
   `--meta-timeout-s`. Cost caps per W15.md §1: ts-eval ≤ $0.065/run, meta-train ≤ $7.96/run.

## Consequences
- The GBM signal path, act rule, gate thresholds, and all pre-W15b metrics keys are untouched;
  `ts_eval`/`meta_metrics` are additive sections, so `scripts/eval_gate.py` reads them as absent
  until the jobs run (missing key = not gated, never silently passed).
- ts-eval costs ≤ $0.065/run; meta-train ≤ $7.96/run at L40S — inside the W15b budget
  (≈ $7 expected, ≈ $25 cap).
- The hand-rolled GARCH/ARIMA/HMM and numpy PPO/SAC are covered by known-answer + causality
  (future-mutation) + reward-accounting + sizing-bounds tests; a full train→replay→meta-train
  e2e test runs on synthetic data (`tests/test_meta.py`).
- If the meta-labeler collapses to abstain-everything (the legacy DRL failure mode), the
  action-distribution record in `meta_metrics` makes it visible immediately; the SAC ablation
  run is the planned fix (W15.md §5).
