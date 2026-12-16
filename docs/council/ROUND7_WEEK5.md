# Council ROUND 7 — week-5 results + root cause of flat model (2026-12-16)

Branch `feat/groundwork-v2` @ `cd131d3`. Runs: `gbm-v4-cd131d3-20261216-155140` (L40S, artifacts in
`evals/` via volume; gate run locally).

## What week 5 delivered

- **w5-features** merged: `features/ict_ext.py` (+44 cols → 122 total, 92 after drops): enriched DoL
  map (prev-day/week/session H-L, equal-H/L clusters, HTF FVG), `dist_dol_R`, premium/discount
  `pd_pos*`, FVG size/age/mitigation/bars-to-return, MSS displacement, sweep wick quality, HTF
  slopes/alignment, `bars_since_kz_open`, `atr_pctile_20d`. All causal, future-mutation tested.
  Modal features job (run from the feature branch): 858 events unchanged, feature_shape
  (3,497,069 × 122). New columns verified populated and varying on event rows.
- **w5-actrule** merged: pooled purged-val tuning of (α, p_thresh) (one pair for the whole run,
  feasibility = val act_rate ≥ 0.10 ∧ val coverage ∈ [0.85, 0.95], fallback records
  `constraints_met=false`), single act rule everywhere (aggregate == Σ folds, tested), isotonic on
  held-out tail only, OOS reliability curve, `flat_mass` explicit knob, stronger GBM defaults
  (num_leaves 15, min_data_in_leaf 50, feature/bagging 0.8). 86 tests green.

## gbm-v4 results — and the root cause found

- run_id now carries the git sha (`gbm-v4-cd131d3-…`); cost print + GPU assert worked.
- Tuning picked α=0.15, p_thresh=0.5, val_act_rate 0.030 (< 0.10 → `constraints_met=false`),
  val_net_R +19.0 on 18 val acts. OOS: **7 trades, cum_R +2.0** — gate still FAIL (needs n≥300).
- **Root cause (Modal diag): the GBM is constant 0.5 on every fold.** Train folds have only
  **35–56 events** (858 events / 145 anchored windows; 365-day train ≈ 56 events), so
  `min_data_in_leaf=50` forbids any split (v3's default also produced constant 0.5 — proba_raw
  bit-identical across v3/v4 despite 48→92 features). PR-AUC 0.403 ≈ base 0.402 is therefore
  *no model at all*, not "no edge". Per-killzone differences (PM 0.506) are noise from
  fold-size weighting of a constant predictor.

## Week-6 plan (spawned as w6-tune + w6-events)

- **w6-tune** (`train.py`, `models/*`, `eval/metrics.py`, tests): fold-size-aware GBM —
  min_data_in_leaf ≈ 10, num_leaves ≈ 7, λl1/λl2, early stopping on the purged val tail;
  small hyperparameter grid selected ONLY on pooled purged val (never OOS); report per-fold
  pred variance (a constant-model detector: assert OOS proba nunique > 1 in tests).
- **w6-events** (`labels.py`, `pipeline.py`, `config.py`, `cli.py`): event-scarcity levers —
  confluence window 45 variant (already implemented, off), label-horizon sweep (vertical 60→30/20),
  possibly min_train_events 50→30; rerun Modal features job with variants and report event counts
  per config so gbm-v5 can train on a denser event set.
- Coordinator then runs `train --exp gbm-v5` (and variants) + `eval` job + gate; ROUND8 reviews
  whether a non-constant model clears base-rate PR-AUC with CI per killzone.
