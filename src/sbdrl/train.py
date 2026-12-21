"""Week-6 training: LightGBM win-probability classifier on confluence events under
anchored walk-forward WITH EMBARGO + purged/embargoed folds, honest (held-out)
calibration + conformal, ONE act rule whose (alpha, p_thresh) is tuned on the
POOLED purged/embargoed val tails of all folds, and sign-correct cost-aware trading
metrics. ADR-0002, ADR-0005, ADR-0007 (+2026-12-16 amendments), ADR-0009.
CPU is fine for the baseline (few thousand events).

ROUND5 P0 fixes implemented here (see ADR-0009):
- sign bug: ret_R is already trade-signed, so per-trade P&L is NOT multiplied by pos
  (strategy_pnl_R); short trades were double-flipped before (payoff_ratio 0.967 -> 2.0).
- one act rule everywhere: conformal singleton {win} AND p_cal >= p_thresh, per fold AND
  in the aggregate (the aggregate reuses the per-event act flags, so with non-overlapping
  test windows aggregate n_trades == sum of fold n_act exactly).
- isotonic + conformal quantile are fit on HELD-OUT data only: the model is fit on the
  purged fit part of each train block, the calibrator on that block's embargoed val tail,
  and the conformal quantile + (alpha, p_thresh) on the POOLED val tails of all folds.
- exact-name feature drops (DROP_COLS) so range_atr_ratio survives (was killed by the
  "atr" substring drop).
- embargo between train_end and test_start = label vertical horizon (config-driven).
- dataset revision + data hash recorded in runs/<run_id>/config.json; OOS per-event
  predictions saved to artifacts/oos_predictions.parquet.

ROUND6 week-5 fixes (w5-actrule; diagnosis items 1+2 in docs/council/ROUND6_WEEK4.md —
gbm-v3 acted on 0/858 events, ECE 0.142, Brier 0.264 > base-rate 0.240 at n=858):
- **pooled tuning of (alpha, p_thresh)** (default ``tune_mode="pooled"``): per-fold tuning
  on a ~20-40-event purged val tail picks extremes and the singleton rule never fires.
  One (alpha, p_thresh) for the whole run, chosen on the pooled val tails with a
  feasibility filter (val act_rate >= ``min_act_rate`` AND val coverage within
  ``coverage_band``), objective = cost-aware net R; recorded in config.json + metrics.json.
  Per-fold tuning stays available behind ``tune_mode="per_fold"``.
- **flat-class mass is an explicit knob** (``flat_mass``, default 0.0) instead of the
  silent 1e-6 hardcoded in _proba3 — see models/calibration.py::proba3.
- **stronger GBM regularization by default** (num_leaves 31->15, min_data_in_leaf 50,
  feature_fraction 0.8, bagging 0.8/1) because week-4 was overconfident at n=858
  (Brier above base-rate). Ablate via ``lgbm_params={...}`` overrides.
- OOS reliability curve + ECE on the calibrated proba, OOS conformal coverage per fold AND
  pooled, cal_brier on the held-out val tail (never ~0 in-sample).

ROUND7 week-6 fixes (w6-tune; root cause in docs/council/ROUND7_WEEK5.md — train folds
have only 35-56 events, so week-5's ``min_data_in_leaf=50`` forbade ANY split and every
fold's GBM emitted a constant 0.5, i.e. PR-AUC = base rate is "no model at all"):
- **fold-size-aware GBM defaults** (``models/gbm.py::DEFAULT_LGBM_PARAMS``, re-exported
  below): ``min_data_in_leaf=10``, ``num_leaves=7``, explicit ``lambda_l1``/``lambda_l2``;
  ``n_estimators`` is a hard cap and the real count comes from **early stopping on the
  purged/embargoed val tail** of each train block (``fit_gbm(eval_set=val_tail)``).
- **hyperparameter mini-grid** (``LGBM_PARAM_GRID``, 16 combos) selected ONCE per run on
  the **pooled purged/embargoed val tails** (never the OOS test) by val PR-AUC, tie-break
  val net R; the chosen combo + full scored grid are recorded in config.json/metrics.json
  under ``lgbm_tuning``. ``lgbm_params`` pins override the grid (ablation).
- **constant-model detector**: after each fold, if the OOS proba is constant
  (``nunique <= 1``) the fold row logs ``CONSTANT_MODEL`` (``warnings`` list +
  ``constant_model`` flag) and a ``UserWarning`` is emitted; pooled
  ``oos_proba_nunique`` / ``n_constant_folds`` land in metrics.json.
- ``min_train_events`` default 50 -> **30** (event scarcity; kwarg as before).

ROUND8 week-7 fixes (w7-confidence; ROUND8 gate FAIL items: OOS conformal coverage
0.68 < [0.85, 0.95], ECE 0.159, Brier 0.265 > base 0.236 on gbm-v5-w45):
- **Mondrian (per-killzone) conformal quantiles** (``mondrian=True``, default):
  one conformal quantile PER KILLZONE is fit on the POOLED purged/embargoed val
  tails (events carry ``killzone``), so coverage is honest within each killzone,
  not just pooled (a single pooled quantile under-covers the harder killzones).
  Implemented in ``models/calibration.py::MondrianConformalAdvisor``; the ONE act
  rule is unchanged (singleton {win} AND p_cal >= p_thresh) — only the set
  membership now uses the per-group quantile. (alpha, p_thresh) are still tuned
  once on the pooled val; if the val coverage at the SMALLEST alpha in the grid is
  still below the band lower bound, the alpha grid is extended UP TO 0.35 and the
  extension is recorded (``tuning.alpha_grid_extended`` in config/metrics).
  OOS coverage is reported per killzone (``conformal_coverage_oos_per_killzone``)
  AND pooled (``conformal_coverage_oos``, gate key) and per fold
  (``folds[].coverage`` + ``folds[].coverage_per_killzone``).
- **Calibration on the EXPANDING val tail**: the isotonic (or Platt) calibrator
  of each WFO fold is fit on ALL purged val events up to that fold (the pooled
  last-slices of windows 0..wi — each held out from its own window's model),
  not just the last slice of the current window, to get more calibration data;
  ``cal_brier`` stays on the fold's held-out tail (``cal_brier_scope=val_heldout``;
  fold rows also record ``cal_scope=val_expanding``, ``cal_n`` vs ``val_n``).
  ``cal_method`` kwarg: ``"isotonic"`` (default), ``"platt"`` (logistic on
  logit(p), ``models/calibration.py::PlattCalibrator``), ``"shrink"`` (W35:
  CV-selected shrinkage toward the base rate,
  ``models/calibration.py::ShrinkCalibrator``) or ``"auto"`` — fit all of
  ``CAL_METHODS`` on the expanding tail and pick per fold by VAL BRIER ONLY
  (never OOS), recorded as ``folds[].cal_method``. OOS reliability curve + ECE
  still reported (``oos_reliability``, ``oos_classification.ece``).
- **W35 per-killzone GBMs** (``per_kz_models=True``, gate v2 PM-ci lever): one GBM
  per killzone fit on that killzone's events pooled across symbols
  (``models/gbm.py::fit_per_kz_gbms``), each OOS event scored by its killzone's
  model, with a pooled default fallback for small/unseen killzones. The single
  pooled calibrator + conformal tuning is unchanged; only the raw proba source
  changes. Recorded in config.json (``per_kz_models``) and shipped in the
  model.pkl bundle (``models`` may then contain ``PerKillzoneGBMs``).

W11 (ROUND12 follow-up, task w11-coverage — OOS coverage 0.72-0.77 vs the
[0.85, 0.95] band even with Mondrian per-killzone quantiles: exchangeability is
still violated OOS by regime shifts between the pooled val tails and the test
windows):
- **Per-killzone effective alpha with a safety margin** (``alpha_margin`` kwarg,
  default 0.05): each killzone's Mondrian quantile is fit at
  ``alpha_eff = max(alpha - alpha_margin, ALPHA_EFF_MIN=0.02)`` on the pooled
  purged val tails (target per-group val coverage ``1 - alpha + margin``), so the
  sets carry a buffer against val->OOS drift. ``alpha_margin`` may also be a
  ``{killzone: margin}`` dict for a genuinely per-killzone selection. The
  per-killzone ``alpha_eff`` actually used is recorded in
  ``metrics.json["tuning"]["alpha_eff_per_killzone"]``, in ``folds[].alpha_eff_per_killzone``
  and in config.json; the tuner's feasibility band is shifted by the margin
  (``tuning.coverage_band_effective``) because the margined quantile is SUPPOSED to
  cover more on val.
- **Optional adaptive conformal (ACI, Gibbs & Candès 2021)** behind
  ``adaptive_conformal=True`` (default OFF), step ``aci_gamma`` (default 0.02):
  after (alpha, p_thresh) selection, each group's quantile is refined online over
  the pooled val tail IN TIME ORDER (``MondrianConformalAdvisor.adapt_aci``,
  ``q <- clip(q + gamma*(err - alpha_eff), 0, 1)`` — a miss widens the set) —
  held-out val events only, never OOS labels. The record lands in ``tuning.aci``.
- **Coverage-by-year regime-drift diagnostics**: pooled OOS conformal coverage per
  calendar year (``conformal_coverage_oos_by_year``) and per killzone per year
  (``conformal_coverage_oos_per_killzone_by_year``) via
  ``eval/metrics.py::coverage_by_year`` / ``coverage_by_group_year`` — a drift
  across years is the visible signature of the exchangeability violation.
- **Per-killzone conformal alpha override** (W43, ``alpha_kz`` kwarg, e.g.
  ``alpha_kz="SB_PM=0.15"``): each named killzone's Mondrian quantile is fit at
  ``alpha_eff_g = max(alpha_kz[g] - margin_g, ALPHA_EFF_MIN)`` INSTEAD of the global
  grid alpha at every grid point — Mondrian validity is per class (Barber et al.
  2021), so only the per-group coverage target moves, never the validity. Larger
  alpha -> narrower sets -> more singleton acts in that killzone (the PM power-wall
  lever). Default ``None`` -> ``{}`` = byte-identical pre-W43 behavior. Recorded in
  config.json (``alpha_kz``), ``metrics.json["tuning"]["alpha_kz"]``,
  ``metrics.json["conformal_alpha_kz"]``, and the per-killzone acted n at the
  effective alpha in ``metrics.json["acted_rule"]["per_killzone"]``.
- **ECE / cal_method="auto" audit**: ``metrics.json["calibration"]["selected_counts"]``
  reports how many folds picked isotonic vs platt at the expanding-tail size
  (synthetic n~600 run: see tests + docs/evaluation.md); selection stays on val
  Brier only. At small per-fold tails isotonic overfits (step-like map, ECE up),
  Platt-on-logit is the simpler calibrator and auto picks it there.

W46 (lit-dl-drl DO-NEXT "regime as input, never a hard filter" + pipeline-audit Q6):
- **``hmm_regimes``** (default 0 = off, byte-identical): computes the causal ``hmm_``
  regime group (features/hmm.py + models/hmm.py — rolling 60d window of 1h log returns
  per symbol, refit every 7 trading days on bars strictly before the refit day; per-bar
  FORWARD-FILTERED posteriors broadcast from the 1h grid to 1m bars after the 1h bar
  closes; zero-NaN uniform fallback before the first refit) from the features parquet's
  Close column inside ``load_event_dataset``. The group is a plain feature group
  (FEATURE_GROUPS["hmm_"], ablatable with ``--extra-drop-cols hmm_``) — never a filter.
- **``seed_bag``** (default 1 = off, byte-identical): after the single-seed lgbm
  mini-grid selection, the SELECTED combo is refit per fold with B seeds
  ``seed..seed+B-1`` and the CALIBRATED probas are averaged across the B seeds BEFORE
  conformal (the calibrator is fit on the bagged raw val proba of the expanding tail;
  Var(mean) = sigma^2*(rho+(1-rho)/B), Breiman 1996 — the sqrt(B) CI lever of audit Q6).
  Recorded in config.json ("seed_bag", "seed_bag_seeds") and metrics.json.

W47 (audit Q5 — APS/RAPS conformal sets, Romano et al. 2020 arXiv:2006.02544 /
Angelopoulos et al. 2021 arXiv:2009.14715, as ALTERNATIVES to the threshold
split-conformal set):
- **``conformal_mode``** — ``"threshold"`` (default = byte-identical pre-W47:
  score ``1 - p_y``, set ``{c : p_c >= 1 - q_hat}``), ``"aps"`` (randomized
  cumulative-proba sets, per-group Mondrian preserved), ``"raps"`` (APS +
  ``lambda * max(0, rank - k_reg)`` size regularization). Implemented as new
  classes in ``models/calibration.py`` (``APSConformalAdvisor`` /
  ``RAPSConformalAdvisor`` + the ``MondrianConformalAdvisor.conformal_mode``
  dispatch); the ACT RULE IS UNCHANGED (singleton {win} AND
  ``p_cal >= p_thresh``). Randomization is deterministic
  (``conformal_seed=seed``, re-seeded per call; the threshold mode draws
  nothing). ACI (``adaptive_conformal``) is threshold-only and raises for
  aps/raps.
- **``raps_k_reg`` / ``raps_lambda``** — comma lists (``"1,2,3,5"`` /
  ``"0.05,0.1,0.2"``) swept as an EXTRA grid dimension in
  ``tune_act_rule`` (defaults ``(5,)`` / ``(0.1,)`` = the paper defaults; with
  K=3 classes ``k_reg >= 3`` degenerates RAPS == APS, so the informative grid
  is ``k_reg < 3``). Selected with everything else on the pooled val tail by
  val net R under the same feasibility filter. Recorded in config.json
  (``conformal_mode``, ``raps_k_reg``, ``raps_lambda``) and
  ``metrics.json["tuning"]``; the bundle gains ``conformal_mode`` keys only
  when non-default (pre-W47 bundle key-identical).
"""

from __future__ import annotations

import hashlib
import os
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from sbdrl.config import Config, Paths
from sbdrl.eval.costs import (
    cost_R_map,
    is_pooled_cost_model,
    killzone_cost_series,
    pooled_cost_R_map,
)
from sbdrl.eval.metrics import (
    classification_metrics,
    coverage_by_group,
    coverage_by_group_year,
    coverage_by_year,
    deflated_sharpe,
    reliability_curve,
    trading_metrics_R,
)
from sbdrl.eval.sizing import (
    DEFAULT_CAP_R,
    SIZING_MODES,
    half_kelly_from_val_tails,
    size_series,
    sized_pnl_R,
)
from sbdrl.eval.walkforward import anchored_walk_forward, purged_embargoed_folds
from sbdrl.features.hmm import add_hmm_features
from sbdrl.features.htf import HTF_REF_RAW_COLS
from sbdrl.models.calibration import (
    ALPHA_EFF_MIN,
    CAL_METHODS,
    CONFORMAL_MODES,
    DEFAULT_RAPS_K_REG,
    DEFAULT_RAPS_LAMBDA,
    MondrianConformalAdvisor,
    apply_calibrator,
    apply_group_calibrators,
    fit_calibrator,
    fit_group_calibrators,
    make_conformal_advisor,
    parse_alpha_kz,
    parse_raps_grid,
    proba3,
    set_coverage,
)
from sbdrl.models.calibration import predict_set as conformal_predict_set
from sbdrl.models.checkpoint import append_metrics, save_checkpoint
from sbdrl.models.gbm import (
    CONSTANT_MODEL,
    DEFAULT_EARLY_STOPPING_ROUNDS,
    DEFAULT_LGBM_PARAMS,
    LGBM_PARAM_GRID,
    PerKillzoneGBMs,
    best_iteration_of,
    constant_proba_flag,
    fit_gbm,
    fit_per_kz_gbms,
    grid_combos,
)
from sbdrl.models.registry import new_run_id, save_run_artifact

# Absolute price-level / raw detector-level columns are NOT features (scale drifts
# 2010->2023). EXACT names only (ROUND5 P0-6): the old substring drop "atr" also
# killed range_atr_ratio — now it survives.
DROP_COLS = {
    "Open",
    "High",
    "Low",
    "Close",
    "Volume",
    "ATR",
    "swing_high",
    "swing_low",
    "fvg_bull_bot",
    "fvg_bull_top",
    "fvg_bear_bot",
    "fvg_bear_top",
    "pool_high",
    "pool_low",
    "prev_dh",
    "prev_dl",
    "dol_buy",
    "dol_sell",
    # W15-a4 overnight raw levels (the *_atr versions survive as features)
    "prev_sess_high",
    "prev_sess_low",
    "prev_sess_close",
    # W19 pooled multi-symbol frames (ADR-0014): the raw 'symbol' string column is
    # metadata, not a feature — the symbol SIGNAL is the numeric sym_<SYM> one-hots,
    # which are kept (select_feature_cols only drops non-numeric dtypes, so the string
    # column would be dropped anyway; this makes it explicit).
    "symbol",
}
# W16 idea 2 (ADR-0013): raw HTF/session reference LEVELS from features/htf.py (the
# scale-free *_atr distances survive as features)
DROP_COLS |= set(HTF_REF_RAW_COLS)
HTF_LEVEL_SUFFIXES = ("open", "high", "low", "close")

# Week-6 (ROUND7 root cause): the GBM defaults are FOLD-SIZE-AWARE and live in
# models/gbm.py::DEFAULT_LGBM_PARAMS (re-exported here for backward compatibility):
# min_data_in_leaf=10, num_leaves=7, lambda_l1=0.1, lambda_l2=1.0 — the week-5
# min_data_in_leaf=50 forbade every split at 35-56 train events/fold and produced a
# constant-0.5 model (gbm-v4 root cause, docs/council/ROUND7_WEEK5.md). Ablate per run
# with train_advisor(lgbm_params={...}) — the pinned values override the mini-grid and
# the effective (selected) params are recorded in runs/<run_id>/config.json under
# "lgbm_params" + "lgbm_tuning".

# Index of the "win" class (+1) in the 3-class conformal matrix [loss, flat, win].
WIN_CLASS_IDX = 2


def select_feature_cols(
    df: pd.DataFrame,
    htf_timeframes: tuple[str, ...] = ("15min", "1h", "4h", "1D"),
    extra_drop_cols: tuple[str, ...] = (),
) -> list[str]:
    """Numeric feature columns, dropping exact-name price levels (incl. HTF OHLC levels)
    plus any column whose name STARTS WITH one of ``extra_drop_cols`` (W16:
    ``--extra-drop-cols htf_`` drops the whole htf_ group for the features on/off arm —
    the off arm is a train-side prefix drop, not a second features run)."""
    drop = set(DROP_COLS)
    for tf in htf_timeframes:
        for s in HTF_LEVEL_SUFFIXES:
            drop.add(f"htf_{tf}_{s}")
    extra = tuple(p for p in extra_drop_cols if p)
    return [
        c
        for c in df.columns
        if c not in drop
        and not (extra and any(c.startswith(p) for p in extra))
        and pd.api.types.is_numeric_dtype(df[c])
    ]


# W40 (exit-sizing): per-event Kelly sizing modes driven by the calibrated probability
# of the event's OWN fold (causal — the calibrator is fit on the expanding purged val
# tail only, never OOS). ``kelly_p``: half-Kelly fraction from p_cal,
# ``f* = p - (1-p)/b`` with ``b`` = the fold's val payoff ratio (mean win / |mean loss|
# on the acted val tail), half = ``f*/2``, clamped ``[0, cap_R]`` — the size is per OOS
# event, no equity path. ``conf_kelly``: half-Kelly scaled by the confidence
# ``2*(p_cal - 0.5)`` (clipped at 0 for p < 0.5), i.e. size = half_kelly * (2p - 1).
W40_SIZING_MODES = ("kelly_p", "conf_kelly")
ALL_SIZING_MODES = (
    tuple(SIZING_MODES) + W40_SIZING_MODES
)  # none|fixed|half_kelly|kelly_p|conf_kelly


def kelly_p_size(
    p_cal: np.ndarray,
    payoff_R: np.ndarray,
    cap_R: float = DEFAULT_CAP_R,
    conf: bool = False,
) -> np.ndarray:
    """W40 per-event half-Kelly size in R (vectorized; mirrors
    ``eval.sizing.kelly_fraction`` with ``kelly_frac=0.5``).

    ``f_half = 0.5 * (p*b - q) / b`` with ``q = 1 - p``, clipped at 0 (never negative);
    ``conf=True`` (``conf_kelly``) multiplies by the confidence ``2*(p - 0.5)`` before the
    final clip to ``[0, cap_R]``. ``b <= 0`` / NaN / ``p`` outside [0, 1] -> size 0.
    """
    p = np.asarray(p_cal, dtype=float)
    b = np.asarray(payoff_R, dtype=float)
    valid = (b > 0) & np.isfinite(b) & (p >= 0.0) & (p <= 1.0)
    f = np.where(valid, 0.5 * (p * b - (1.0 - p)) / np.where(valid, b, 1.0), 0.0)
    f = np.maximum(f, 0.0)
    if conf:
        f = f * (2.0 * (p - 0.5))
    return np.clip(f, 0.0, float(cap_R))


def strategy_pnl_R(
    pos: np.ndarray, ret_R: np.ndarray, cost: float, size: np.ndarray | None = None
) -> np.ndarray:
    """Per-event strategy P&L in R. SIGN FIX (ROUND5 P0-2): ``ret_R`` is ALREADY
    trade-signed (+2 on a winning long, -1 on a losing long, +2 on a winning SHORT,
    -1 on a losing short), so it must NOT be multiplied by ``pos`` again — ``pos`` only
    gates whether the trade is taken. Cost is charged per traded event: cost * |pos|.

    W15-a3 (ADR-0011): optional ``size`` (R-units per acted event) scales both the P&L
    and the cost: ``where(pos != 0, size*ret_R, 0) - cost*size*|pos|`` (see
    ``eval/sizing.sized_pnl_R``). ``size=None`` keeps the exact pre-W15 formula
    (regression-tested byte-identical).
    """
    pos = np.asarray(pos, dtype=float)
    ret_R = np.asarray(ret_R, dtype=float)
    if size is None:
        return np.where(pos != 0, ret_R, 0.0) - cost * np.abs(pos)
    sz = np.asarray(size, dtype=float)
    return np.where(pos != 0, sz * ret_R, 0.0) - cost * sz * np.abs(pos)


def _proba3(p: np.ndarray, flat_mass: float = 0.0) -> np.ndarray:
    """3-class proba matrix [p_loss, p_flat, p_win] over classes [-1, 0, 1].

    Week-5: the flat-class mass is the explicit ``flat_mass`` knob (default 0.0) — the
    old silent ``1e-6`` is gone (see models/calibration.py::proba3, ROUND6 item 4).
    """
    return proba3(p, flat_mass=flat_mass)


KILLZONE_NAMES = ("SB_London", "SB_AM", "SB_PM")


def act_rule(sets: np.ndarray, p_cal: np.ndarray, p_thresh: float | np.ndarray) -> np.ndarray:
    """THE one act rule, used identically per fold, for pooled tuning, and in the
    aggregate: act iff the conformal set is the singleton {win} AND p_cal >= p_thresh.

    (With the default flat_mass=0.0 the flat class never enters a set, so "singleton"
    already implies {win} or {loss}; requiring the singleton to be {win} keeps the
    rule exact when flat_mass > 0.)
    """
    sets = np.asarray(sets)
    return (sets.sum(axis=1) == 1) & (sets[:, WIN_CLASS_IDX] == 1) & (np.asarray(p_cal) >= p_thresh)


# ---------------------------------------------------------------------------
# W44 EV act rule (pipeline-audit 2026-12-19 Q7 / DO-NEXT #1): mode "ev" —
# act iff ``p_cal * b_e * mult > (1 - p_cal) + cost_R`` with ``b_e`` the per-event
# payoff estimate ``min(dist_dol_R, tp_r)`` taken from ENTRY-TIME feature values
# (``dist_dol_buy_R`` for a long event, ``dist_dol_sell_R`` for a short — the same
# direction-specific DoL distance columns ``labels.py`` uses for the DoL TP) and
# ``cost_R`` the per-(symbol, killzone) cost-model value. Elkan (IJCAI 2001) optimal
# threshold ``p > C/(C+V)``; Kelly (1956) bet iff ``p*(b+1) > 1``. ``mult`` is the
# single tunable multiplier (default 1.0, tuned on the pooled val tail over
# :data:`EV_MULT_GRID` unless pinned). NaN ``b_e`` (no DoL at entry) never acts.
# Mode "threshold" (default) is the pre-W44 rule — byte-identical when not passed.
# ---------------------------------------------------------------------------
ACT_RULE_MODES = ("threshold", "ev")
EV_MULT_GRID: tuple[float, ...] = (0.8, 1.0, 1.2)  # W44: tunable EV-multiplier grid


def ev_payoff_R(
    direction: np.ndarray,
    dist_dol_buy_R: np.ndarray,
    dist_dol_sell_R: np.ndarray,
    tp_r: float,
) -> np.ndarray:
    """W44: per-event payoff estimate ``b_e = min(dist_dol_R, tp_r)`` in R.

    ``dist_dol_buy_R`` is the distance to the buy-side DoL (above close) and
    ``dist_dol_sell_R`` the sell-side one (below), both in R (= ATR units) and both
    ENTRY-TIME values. A long event (direction +1) targets the buy-side DoL, a short
    the sell-side one — exactly the ``dol_col`` choice in ``labels.py``. The cap at
    ``tp_r`` mirrors the ``dol_r`` TP mode. NaN distances propagate (no DoL -> no act).
    """
    d = np.where(
        np.asarray(direction, dtype=float) > 0,
        np.asarray(dist_dol_buy_R, dtype=float),
        np.asarray(dist_dol_sell_R, dtype=float),
    )
    return np.minimum(d, float(tp_r))


def act_rule_ev(
    p_cal: np.ndarray, b_e: np.ndarray, cost_R: np.ndarray, mult: float = 1.0
) -> np.ndarray:
    """W44 EV act rule: act iff ``p_cal * b_e * mult > (1 - p_cal) + cost_R``.

    ``b_e`` (per-event payoff in R, entry-time) and ``cost_R`` (per-event cost in R,
    per-symbol per-killzone from the cost model) are both entry-time values — no
    lookahead. NaN ``b_e`` compares False -> never acts (sound default).
    """
    p = np.asarray(p_cal, dtype=float)
    b = np.asarray(b_e, dtype=float)
    c = np.asarray(cost_R, dtype=float)
    return (p * b * float(mult)) > ((1.0 - p) + c)


def event_payoff_R(X: pd.DataFrame, meta: pd.DataFrame, tp_r: float) -> np.ndarray:
    """W44: ``b_e`` per event row from the FEATURE frame (entry-time only).

    Requires the ``dist_dol_buy_R`` / ``dist_dol_sell_R`` feature columns (they survive
    ``DROP_COLS`` — only the raw ``dol_buy``/``dol_sell`` levels are dropped) and the
    event ``direction`` in ``meta``. Raises loudly if the columns are missing (e.g. an
    ``extra_drop_cols`` prefix killed them) — the EV rule must never silently degrade.
    """
    for col in ("dist_dol_buy_R", "dist_dol_sell_R"):
        if col not in X.columns:
            raise ValueError(
                f"W44 ev act rule needs the entry-time payoff columns in X, missing {col!r} "
                "(check extra_drop_cols does not drop the dist_dol_ group)"
            )
    if "direction" not in meta.columns:
        raise ValueError("W44 ev act rule needs the event 'direction' column in meta")
    return ev_payoff_R(
        meta["direction"].to_numpy(dtype=float),
        X["dist_dol_buy_R"].to_numpy(dtype=float),
        X["dist_dol_sell_R"].to_numpy(dtype=float),
        tp_r,
    )


def _load_cost_model_json(paths: Paths, symbol_hint: str, pooled: bool) -> dict | None:
    """W44: the cost model from the features-run summary on the runs dir — the SAME
    source the eval job (and therefore the gate's ``--oos`` recompute) prices at.

    Pooled runs read ``features_label_summary_POOL.json`` (merged ``{SYM: {kz: …}}``);
    single-symbol runs read ``features_label_summary_<SYM>.json``, falling back to a scan
    of the other summaries (same fallback the Modal eval job uses). ``None`` when no
    summary carries a ``cost_model`` — callers then fall back to the scalar ``cost``.
    """
    import json

    runs = paths.runs
    if pooled:
        p = runs / "features_label_summary_POOL.json"
        if p.exists():
            try:
                return json.loads(p.read_text()).get("cost_model")
            except Exception:  # noqa: BLE001 - fall through to None
                return None
        return None
    if symbol_hint:
        p = runs / f"features_label_summary_{symbol_hint}.json"
        if p.exists():
            try:
                return json.loads(p.read_text()).get("cost_model")
            except Exception:  # noqa: BLE001
                pass
    for p in sorted(runs.glob("features_label_summary_*.json")):
        if p.name.endswith("_POOL.json"):
            continue
        try:
            cm = json.loads(p.read_text()).get("cost_model")
        except Exception:  # noqa: BLE001
            continue
        if cm:
            return cm
    return None


def event_cost_R(
    meta: pd.DataFrame, cost_model: dict | None, default_cost: float
) -> tuple[np.ndarray, str]:
    """W44: per-event cost in R aligned with ``meta`` rows (positional, pooled-safe).

    Pooled frames price each row at ``cost_model_pool[symbol][killzone]`` (ADR-0014);
    single-symbol frames at ``cost_model[killzone]``. Rows with a missing/NaN model
    entry fall back to the scalar ``default_cost`` (the pre-W44 ``cost``). Returns the
    array plus a source tag for the run record.
    """
    kz = killzone_array_pos(meta, np.arange(len(meta)))
    if cost_model is None:
        return np.full(len(meta), float(default_cost), dtype=float), "scalar_cost"
    if is_pooled_cost_model(cost_model) and "symbol" in meta.columns:
        pool = pooled_cost_R_map(cost_model)
        sym = meta["symbol"].astype(str).to_numpy()
        arr = np.array(
            [float(pool.get(str(s), {}).get(str(k), np.nan)) for s, k in zip(sym, kz, strict=True)],
            dtype=float,
        )
        src = "pooled_by_symbol"
    else:
        arr = killzone_cost_series(pd.Series(kz), cost_R_map(cost_model), default=float("nan")).to_numpy()
        src = "per_killzone"
    arr = np.where(np.isfinite(arr), arr, float(default_cost))
    return arr, src


def _tuned_act(
    tuning: dict,
    sets: np.ndarray,
    p_cal: np.ndarray,
    b_e: np.ndarray | None = None,
    cost_arr: np.ndarray | None = None,
) -> np.ndarray:
    """W44: dispatch the tuned act rule — EV mode uses the per-event payoff/cost,
    threshold mode is the pre-W44 rule verbatim."""
    if tuning.get("act_rule") == "ev":
        if b_e is None or cost_arr is None:
            raise ValueError("ev act rule needs b_e and cost_arr aligned with p_cal")
        return act_rule_ev(p_cal, b_e, cost_arr, float(tuning["ev_mult"]))
    return act_rule(sets, p_cal, tuning["p_thresh"])


# W39 (lit-review PR #81 top item A — AFML ch.3 meta-labeling act rule v2): the
# secondary "meta" GBM is fit on the POOLED purged/embargoed val tails ONLY, on
# features that are all available at act time — [p_cal, conformal set size, cost_R,
# killzone one-hots]. |ret| is NEVER a feature (it is the label side). The meta
# label is ``y_meta = 1{ret_R * pos - cost > 0}`` where ``pos`` is the PRIMARY's
# act flag on the val tail (0/1): "the primary's acted trade would have been net
# positive". At OOS the act rule v2 is ``act = primary_act & (meta_p >= meta_tau)``.
META_FEATURE_COLS: tuple[str, ...] = (
    ("p_cal", "set_size", "cost_R") + tuple(f"kz_{k}" for k in KILLZONE_NAMES) + ("kz_other",)
)
META_TAU_GRID: tuple[float, ...] = (0.5, 0.6, 0.7)  # tuned on pooled val net R only


def meta_feature_frame(
    p_cal: np.ndarray, set_size: np.ndarray, cost: float, kz: np.ndarray
) -> pd.DataFrame:
    """W39: the meta-labeler feature frame (same columns at train val time, OOS time,
    and in advisor.py bar mode — :data:`META_FEATURE_COLS`).

    ``cost_R`` is the per-event cost (scalar broadcast — train_advisor only carries
    the scalar ``cost``; the per-(symbol, killzone) realistic cost lives in the eval
    cost model, and the killzone one-hots let the meta GBM modulate by killzone).
    """
    p_cal = np.asarray(p_cal, dtype=float)
    set_size = np.asarray(set_size, dtype=float)
    kz = np.asarray(kz).astype(str)
    n = len(p_cal)
    if len(set_size) != n or len(kz) != n:
        raise ValueError("p_cal, set_size, kz must align")
    data: dict[str, np.ndarray] = {
        "p_cal": p_cal,
        "set_size": set_size,
        "cost_R": np.full(n, float(cost), dtype=float),
    }
    for k in KILLZONE_NAMES:
        data[f"kz_{k}"] = (kz == k).astype(float)
    data["kz_other"] = (~np.isin(kz, KILLZONE_NAMES)).astype(float)
    return pd.DataFrame(data, columns=list(META_FEATURE_COLS))


def meta_gate(
    meta_model,
    p_cal: np.ndarray,
    set_size: np.ndarray,
    cost: float,
    kz: np.ndarray,
    tau: float,
) -> np.ndarray:
    """W39: the meta gate — ``meta_model.predict_proba(meta_feats)[:, 1] >= tau``.

    Applied as ``act = primary_act & meta_gate(...)`` at OOS (and in advisor.py bar
    mode on top of the act_rule, combined with the per-kz p_thresh path).
    """
    X = meta_feature_frame(p_cal, set_size, cost, kz)
    return np.asarray(meta_model.predict_proba(X)[:, 1] >= float(tau), dtype=bool)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _update_config_json(run_dir: Path, updates: dict) -> None:
    """Merge ``updates`` into runs/<run_id>/config.json (selection results are recorded)."""
    import json

    p = run_dir / "config.json"
    d = json.loads(p.read_text())
    d.update(updates)
    p.write_text(json.dumps(d, indent=2, default=str))


def load_event_dataset(
    features_path: Path,
    labels_path: Path,
    extra_drop_cols: tuple[str, ...] = (),
    hmm_regimes: int = 0,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    feats = pd.read_parquet(features_path)
    labels = pd.read_parquet(labels_path)
    if hmm_regimes:
        # W46: compute the causal ``hmm_`` regime group (features/hmm.py + models/hmm.py)
        # on the FULL bar frame (causality needs the whole history, not just event rows)
        # from the parquet's Close column; per symbol for pooled frames. The group is
        # picked up by select_feature_cols like any other feature (droppable with the
        # ``hmm_`` extra-drop prefix). hmm_regimes=0 -> pre-W46 behavior, byte-identical.
        if not (2 <= int(hmm_regimes) <= 6):
            raise ValueError(f"hmm_regimes must be 0 (off) or 2..6, got {hmm_regimes!r}")
        hmm_df = add_hmm_features(feats, n_states=int(hmm_regimes))
        missing = [c for c in hmm_df.columns if c not in feats.columns]
        if missing:
            feats = pd.concat([feats, hmm_df[missing]], axis=1)
    meta_cols = [
        c
        for c in [
            "direction",
            "label",
            "ret_R",
            "mfe_R",
            "mae_R",
            "bars_held",
            "killzone",
            "symbol",  # W19 (ADR-0014): pooled label frames carry the symbol
        ]
        if c in labels.columns
    ]
    if "symbol" in labels.columns and "symbol" in feats.columns:
        # W19 pooled multi-symbol frame (ADR-0014): event times COINCIDE across symbols,
        # so the pooled index has duplicates — align rows on (event_time, symbol), never
        # by index label (.loc with duplicate labels is invalid / cartesian).
        return _load_pooled_event_dataset(feats, labels, extra_drop_cols, meta_cols)
    ev_idx = labels.index.intersection(feats.index)
    X = feats.loc[ev_idx, select_feature_cols(feats, extra_drop_cols=extra_drop_cols)]
    # TARGET = triple-barrier OUTCOME (win=+1 label), NOT the event direction — predicting direction
    # is trivial (the detectors encode it) and leaks. We predict P(win | confluence event).
    y = (labels.loc[ev_idx, "label"] == 1).astype(int)  # 1 = winning trade, 0 = losing
    meta = labels.loc[ev_idx, meta_cols].copy()
    # killzone of each event
    for kz in ["SB_London", "SB_AM", "SB_PM"]:
        if kz in feats.columns:
            meta[kz] = feats.loc[ev_idx, kz]
    return X, y, meta


def _load_pooled_event_dataset(
    feats: pd.DataFrame,
    labels: pd.DataFrame,
    extra_drop_cols: tuple[str, ...],
    meta_cols: list[str],
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """W19 (ADR-0014): align a pooled multi-symbol feature/label pair on (event_time, symbol).

    The pooled frames are built by :func:`sbdrl.pool.build_pool` — per-symbol rows
    concatenated with a ``symbol`` column (+ ``sym_*`` one-hots on the features). Bar
    and event times coincide across symbols, so the index is NOT unique; merging on
    ``(event_time, symbol)`` with ``validate="one_to_one"`` is the exact row alignment
    (the single-symbol path's ``index.intersection`` equivalent). Rows are then sorted
    by (event_time, symbol) so walk-forward windows see index[0] = min / index[-1] = max.
    ``X``/``y``/``meta`` share the same (duplicate-containing) DatetimeIndex in the same
    row order — downstream access is positional (see :func:`killzone_array_pos`).
    """
    tcol = labels.index.name or "event_time"
    lab = labels.reset_index()
    if tcol not in lab.columns:  # unnamed index resets to the "index" column
        lab = lab.rename(columns={lab.columns[0]: tcol})
    fcol = feats.index.name or "index"
    frt = feats.reset_index()
    if fcol not in frt.columns:
        frt = frt.rename(columns={frt.columns[0]: fcol})
    if fcol != tcol:
        frt = frt.rename(columns={fcol: tcol})
    feat_cols = select_feature_cols(feats, extra_drop_cols=extra_drop_cols)
    merged = lab.merge(frt, on=[tcol, "symbol"], how="inner", validate="one_to_one")
    merged = merged.sort_values([tcol, "symbol"], kind="stable").reset_index(drop=True)
    merged_i = merged.set_index(tcol)
    X = merged_i[feat_cols]
    # TARGET = triple-barrier OUTCOME (win=+1 label), NOT the event direction (see above).
    y = (merged_i["label"] == 1).astype(int)  # 1 = winning trade, 0 = losing
    meta = merged_i[meta_cols].copy()
    # killzone one-hots of each event (from the feature side, as in the single-symbol path)
    for kz in ["SB_London", "SB_AM", "SB_PM"]:
        if kz in feats.columns:
            meta[kz] = merged_i[kz]
    return X, y, meta


def _killzone_from_sb(M: np.ndarray, sb: list[str], n: int) -> np.ndarray:
    out = np.array(["unknown"] * n, dtype=object)
    any_on = M.sum(axis=1) > 0
    out[any_on] = [sb[i] for i in np.argmax(M[any_on], axis=1)]
    return out


def killzone_array(meta: pd.DataFrame, index: pd.Index) -> np.ndarray:
    """Killzone label per event row (week-7 Mondrian grouping key).

    Prefers the labels' ``killzone`` string column; falls back to the one-hot
    ``SB_*`` indicator columns in the feature/meta frame; ``"unknown"`` when
    neither is available (then Mondrian degenerates to a single group = pooled).

    LABEL-based: requires a unique ``meta`` index (single-symbol frames). For pooled
    frames (W19, ADR-0014 — duplicate event times across symbols) use
    :func:`killzone_array_pos`.
    """
    if "killzone" in meta.columns:
        return meta.loc[index, "killzone"].astype(str).to_numpy()
    sb = [k for k in KILLZONE_NAMES if k in meta.columns]
    if sb:
        M = meta.loc[index, sb].to_numpy(dtype=float)
        return _killzone_from_sb(M, sb, len(index))
    return np.array(["unknown"] * len(index), dtype=object)


def killzone_array_pos(meta: pd.DataFrame, pos: np.ndarray) -> np.ndarray:
    """Positional variant of :func:`killzone_array` — safe when ``meta``'s index has
    duplicates (W19 pooled frames: event times coincide across symbols).

    ``pos`` are row positions into ``meta`` (which is row-aligned with ``X`` — see
    :func:`load_event_dataset`). Identical results to the label-based call when the
    index is unique.
    """
    pos = np.asarray(pos)
    if "killzone" in meta.columns:
        return meta["killzone"].to_numpy()[pos].astype(str)
    sb = [k for k in KILLZONE_NAMES if k in meta.columns]
    if sb:
        M = meta[sb].to_numpy(dtype=float)[pos]
        return _killzone_from_sb(M, sb, len(pos))
    return np.array(["unknown"] * len(pos), dtype=object)


def _fit_lgbm(
    Xtr: pd.DataFrame,
    ytr: pd.Series,
    seed: int = 42,
    eval_set: tuple[pd.DataFrame, pd.Series] | None = None,
    early_stopping_rounds: int | None = DEFAULT_EARLY_STOPPING_ROUNDS,
    **overrides: Any,
):
    """Fit the GBM with the week-6 fold-size-aware DEFAULT_LGBM_PARAMS; ``overrides``
    (train_advisor kwarg ``lgbm_params``) ablate/pin individual knobs (e.g. back to
    num_leaves=31 for a week-4 comparison run). Week-6: early stopping on the
    purged/embargoed ``eval_set`` (the val tail) via models/gbm.py::fit_gbm."""
    params: dict[str, Any] = {**DEFAULT_LGBM_PARAMS, **overrides}
    return fit_gbm(
        Xtr,
        ytr,
        params,
        seed=seed,
        eval_set=eval_set,
        early_stopping_rounds=early_stopping_rounds,
    )


def _model_proba(model, X: pd.DataFrame, kz: np.ndarray | None) -> np.ndarray:
    """W35: P(win) of a fold model — per-killzone dispatch when the model is a
    :class:`PerKillzoneGBMs` (each row scored by its killzone's GBM), plain
    ``predict_proba(X)[:, 1]`` otherwise (pooled single GBM)."""
    if isinstance(model, PerKillzoneGBMs):
        if kz is None:
            raise ValueError("PerKillzoneGBMs needs the row killzones to score")
        return model.predict_proba_with_groups(X, np.asarray(kz))[:, 1]
    return model.predict_proba(X)[:, 1]


# Week-7 (ROUND8): if the val coverage at the SMALLEST alpha in the grid is still
# below the band lower bound, the alpha grid is extended UP TO this max and the
# extension is recorded (never silently).
ALPHA_GRID_EXTEND_MAX = 0.35

# W11 (w11-coverage): default safety margin for the per-killzone effective
# alpha (alpha_eff = max(alpha - margin, ALPHA_EFF_MIN)). 0.05 at the default
# alpha=0.10 targets per-group val coverage ~0.95 (top of the [0.85, 0.95] band),
# buying buffer against the val->OOS regime drift that made plain Mondrian
# under-cover OOS at 0.72-0.77.
DEFAULT_ALPHA_MARGIN = 0.05


def _margin_scalar(alpha_margin: float | dict) -> float:
    """W11: scalar margin value used to shift the feasibility band (dict -> max)."""
    if isinstance(alpha_margin, dict):
        return float(max(alpha_margin.values(), default=0.0))
    return float(alpha_margin)


def _norm_alpha_kz(alpha_kz: dict | str | None) -> dict[str, float]:
    """W43: normalize the per-killzone conformal alpha knob (dict or CLI string).

    ``None``/``""``/``{}`` -> ``{}`` (pre-W43 behavior: every killzone uses the
    global ``alpha``). Unknown killzone keys or alphas outside ``(0, 0.5)``
    raise ``ValueError`` via :func:`sbdrl.models.calibration.parse_alpha_kz` —
    never silently ignored.
    """
    return parse_alpha_kz(alpha_kz)


def tune_act_rule(
    p_cal: np.ndarray,
    y: np.ndarray,
    ret_R: np.ndarray,
    *,
    cost: float,
    alpha_grid: tuple[float, ...],
    p_thresh_grid: tuple[float, ...],
    flat_mass: float,
    min_act_rate: float,
    coverage_band: tuple[float, float],
    groups: np.ndarray | None = None,
    min_group_cal: int = 10,
    alpha_margin: float | dict = 0.0,  # W11: per-killzone alpha_eff = max(alpha - margin, 0.02)
    alpha_kz: dict | str | None = None,  # W43: per-killzone BASE alpha override (e.g. "SB_PM=0.15")
    adaptive_conformal: bool = False,  # W11: ACI refinement over the pooled val tail (off by default)
    aci_gamma: float = 0.02,  # W11: ACI step size
    mondrian_pthresh: bool = False,  # W33: per-killzone p_thresh refinement on the pooled val tail
    # W44 (pipeline-audit Q7 DO-NEXT #1): EV act rule — mode "ev" replaces the flat
    # p_thresh grid with the per-event EV inequality act iff p*b_e*mult > (1-p)+cost_R.
    # ``b_e`` / ``cost_arr`` are the per-event entry-time payoff and cost (aligned with
    # p_cal); ``ev_mult_fixed`` pins the multiplier (None -> tune over ``ev_mult_grid``).
    # Default "threshold" = pre-W44 behavior, byte-identical.
    act_rule_mode: str = "threshold",
    b_e: np.ndarray | None = None,
    cost_arr: np.ndarray | None = None,
    ev_mult_grid: tuple[float, ...] = EV_MULT_GRID,
    ev_mult_fixed: float | None = None,
    # W47 (audit Q5): conformal set-construction mode — "threshold" (default,
    # byte-identical pre-W47) | "aps" | "raps" (see models/calibration.py).
    # ``raps_k_reg`` / ``raps_lambda`` are swept as an extra grid dimension
    # (raps mode only; single-element defaults = the paper defaults 5 / 0.1).
    # ``conformal_seed`` seeds the aps/raps randomization (deterministic).
    conformal_mode: str = "threshold",
    raps_k_reg: tuple[int, ...] | str = (DEFAULT_RAPS_K_REG,),
    raps_lambda: tuple[float, ...] | str = (DEFAULT_RAPS_LAMBDA,),
    conformal_seed: int = 42,
) -> dict:
    """Grid-search (alpha, p_thresh) for the ONE act rule on a purged/embargoed val tail.

    Called on the POOLED val tails of all folds by default (``tune_mode="pooled"`` in
    train_advisor) — per-fold tails of ~20-40 events pick extremes and the rule never
    fires (ROUND6: gbm-v3 acted on 0/858 events). Objective: cost-aware net R on the
    val tail. Feasibility filter (ROUND6 targets): val act_rate >= ``min_act_rate``
    (default 0.10 — aim for >=10% of events acted) AND val conformal coverage within
    ``coverage_band`` (default [0.85, 0.95] — honest OOS coverage). If no grid point is
    feasible, fall back to max net R over the whole grid and record
    ``constraints_met=False`` (never silently relax the coverage band).
    Tie-break: fewer trades on equal net R.

    Week-7 (ROUND8, ``mondrian=True``): when ``groups`` (killzone per val event) is
    given, the conformal quantile is fit PER GROUP (Mondrian) on the pooled val tails
    (``MondrianConformalAdvisor``) so coverage is honest within each killzone; the
    feasibility filter then ALSO requires every group with at least ``min_group_cal``
    calibration points to have per-group coverage inside ``coverage_band`` (smaller
    groups are recorded in ``coverage_per_group`` but not gated — their quantile is
    an extreme). Per-group val coverage is recorded in every grid row. If the val
    coverage at the smallest alpha in the grid is still below ``coverage_band[0]``,
    the alpha grid is extended up to :data:`ALPHA_GRID_EXTEND_MAX` (0.35) and the
    extension is recorded (``alpha_grid_extended`` / ``alpha_grid_max``).

    W11 (w11-coverage): ``alpha_margin`` (scalar or ``{group: margin}`` dict) is passed to the
    Mondrian fit so each group's quantile is computed at
    ``alpha_eff_g = max(alpha - margin_g, ALPHA_EFF_MIN=0.02)`` on the pooled val tails (target
    per-group val coverage ``1 - alpha + margin``); the per-group ``alpha_eff`` is recorded in
    ``alpha_eff_per_killzone`` and the feasibility band is shifted by the margin
    (``coverage_band_effective``) because the margined quantile is SUPPOSED to cover more on val.
    ``adaptive_conformal=True`` additionally refines each group's quantile with ACI over the pooled
    val tail in the given (time) order — held-out val events only, never OOS labels — recorded in
    ``aci``.

    W43 (per-kz alpha): ``alpha_kz`` (dict or CLI string, e.g. ``"SB_PM=0.15"``) overrides the
    GLOBAL grid ``alpha`` as the base miscoverage for the named killzones only, at every grid
    point: the group's quantile is fit at ``alpha_eff_g = max(alpha_kz[g] - margin_g,
    ALPHA_EFF_MIN)`` (see ``MondrianConformalAdvisor``). Mondrian validity is per class
    (Barber et al. 2021), so this changes only the per-group coverage target. Recorded in
    ``alpha_kz`` / ``alpha_eff_per_killzone``. Default ``None`` -> ``{}`` = pre-W43 behavior.

    W44 (pipeline-audit Q7 DO-NEXT #1, EV act rule): ``act_rule_mode="ev"`` replaces the flat
    ``p_thresh`` grid with a per-event EV threshold — act iff
    ``p_cal * b_e * mult > (1 - p_cal) + cost_R`` — where ``b_e``/``cost_arr`` are the
    per-event entry-time payoff (``min(dist_dol_R, tp_r)``) and cost (per-symbol per-kz
    cost model) aligned with the val tail, and ``mult`` is the single tunable multiplier
    (``ev_mult_fixed`` pins it; otherwise tuned over ``ev_mult_grid`` = (0.8, 1.0, 1.2)).
    The objective/feasibility (val net R at the per-event cost, act_rate, coverage band)
    are unchanged; the chosen multiplier is recorded as ``ev_mult``. Default
    ``act_rule_mode="threshold"`` is the pre-W44 rule, byte-identical.

    W47 (audit Q5, APS/RAPS conformal sets): ``conformal_mode`` selects the
    set-construction mode (``threshold`` default = byte-identical pre-W47;
    ``aps``/``raps`` = cumulative-proba sets, see ``models/calibration.py``).
    The Mondrian per-killzone structure is preserved (one advisor per group,
    whatever the mode). For ``raps``, ``raps_k_reg`` x ``raps_lambda`` is
    swept as an extra grid dimension on the same pooled val tail, under the
    same feasibility filter and objective; the selected combo is recorded on
    the returned dict (``conformal_mode`` / ``raps_k_reg`` / ``raps_lambda``)
    and on every grid row. The act rule itself is UNCHANGED (singleton {win}
    AND p_cal >= p_thresh). ``adaptive_conformal`` (ACI) is threshold-only:
    combining it with aps/raps raises ``ValueError``.
    """
    p_cal = np.asarray(p_cal, dtype=float)
    y = np.asarray(y)
    ret_R = np.asarray(ret_R, dtype=float)
    y3 = np.where(y == 1, 1, -1)
    n = len(y3)
    if n == 0:
        raise ValueError("tune_act_rule needs a non-empty val tail")
    if groups is not None:
        groups = np.asarray(groups)
        if len(groups) != n:
            raise ValueError("groups must align with the val tail")
    alpha_kz_map = _norm_alpha_kz(alpha_kz)  # W43: validate (unknown kz / bad alpha -> ValueError)
    m_shift = _margin_scalar(alpha_margin)
    if m_shift < 0:
        raise ValueError(f"alpha_margin must be >= 0, got {alpha_margin!r}")
    # W44: validate the EV act-rule inputs (never silently degrade)
    if act_rule_mode not in ACT_RULE_MODES:
        raise ValueError(f"act_rule_mode must be one of {ACT_RULE_MODES}, got {act_rule_mode!r}")
    # W47: validate the conformal-mode knobs (loud, never silent)
    if conformal_mode not in CONFORMAL_MODES:
        raise ValueError(
            f"conformal_mode must be one of {CONFORMAL_MODES}, got {conformal_mode!r}"
        )
    k_reg_grid = parse_raps_grid(raps_k_reg, name="raps_k_reg", integer=True)
    lam_grid = parse_raps_grid(raps_lambda, name="raps_lambda", integer=False)
    if adaptive_conformal and conformal_mode != "threshold":
        raise ValueError(
            f"adaptive_conformal (ACI) is only defined for conformal_mode='threshold', "
            f"got {conformal_mode!r} (W47: aps/raps use the cumulative score)"
        )
    ev = act_rule_mode == "ev"
    if ev:
        if b_e is None or cost_arr is None:
            raise ValueError("act_rule_mode='ev' requires b_e and cost_arr aligned with p_cal")
        b_e = np.asarray(b_e, dtype=float)
        cost_arr = np.asarray(cost_arr, dtype=float)
        if len(b_e) != n or len(cost_arr) != n:
            raise ValueError("b_e / cost_arr must align with the val tail")
        if mondrian_pthresh:
            raise ValueError("mondrian_pthresh (W33 per-kz p_thresh) is not compatible with "
                             "act_rule_mode='ev' — the EV rule is already per-event")
        mults = [float(ev_mult_fixed)] if ev_mult_fixed is not None else [float(m) for m in ev_mult_grid]
    else:
        mults = []
    # W11: the margined quantile targets coverage 1 - alpha + margin on val, so the
    # feasibility band shifts up by the same margin (capped at 1.0)
    band_eff = (
        min(coverage_band[0] + m_shift, 1.0),
        min(coverage_band[1] + m_shift, 1.0),
    )

    # W47: raps combos are an extra grid dimension (raps mode only; threshold/aps
    # ignore the raps knobs but still record the requested values — single combo
    # by default, so the default grid is byte-identical to pre-W47)
    raps_combos: list[tuple[int, float]] = (
        [(k, lam) for k in k_reg_grid for lam in lam_grid]
        if conformal_mode == "raps"
        else [(int(k_reg_grid[0]), float(lam_grid[0]))]
    )

    def _fit_conf(alpha: float, p3: np.ndarray, k_reg: int = 0, lam: float = 0.0):
        if groups is None:
            # W47: pooled single advisor of the class selected by conformal_mode
            return make_conformal_advisor(
                conformal_mode,
                alpha,
                flat_mass=float(flat_mass),
                raps_k_reg=k_reg or int(k_reg_grid[0]),
                raps_lambda=lam if lam else float(lam_grid[0]),
                conformal_seed=int(conformal_seed),
            ).fit(p3, y3)
        return MondrianConformalAdvisor(
            alpha=alpha,
            flat_mass=float(flat_mass),
            alpha_margin=alpha_margin,
            alpha_kz=alpha_kz_map,  # W43: per-killzone base-alpha override
            # W47: set-construction mode + RAPS knobs + randomization seed
            conformal_mode=conformal_mode,
            raps_k_reg=k_reg or int(k_reg_grid[0]),
            raps_lambda=lam if lam else float(lam_grid[0]),
            conformal_seed=int(conformal_seed),
        ).fit(p3, y3, groups)

    def _scan(alphas: list[float], candidates: list[dict]) -> None:
        for k_reg, lam in raps_combos:  # W47: raps grid dimension (single combo unless raps)
            for alpha in alphas:
                p3 = proba3(p_cal, flat_mass)
                conf = _fit_conf(float(alpha), p3, k_reg, lam)
                sets = conformal_predict_set(conf, p3, groups)
                cov = set_coverage(y3, sets)
                cov_g = coverage_by_group(y3, sets, groups) if groups is not None else {}
                n_cal_g = dict(conf.n_cal) if isinstance(conf, MondrianConformalAdvisor) else {}
                # W44: threshold mode iterates the flat p_thresh grid (unchanged); EV mode
                # iterates the multiplier grid and acts on the per-event EV inequality
                thresh_iter: list[tuple[float | None, float | None]] = (
                    [(None, m) for m in mults] if ev else [(float(p_th), None) for p_th in p_thresh_grid]
                )
                for p_th, mult in thresh_iter:
                    if ev:
                        assert b_e is not None and cost_arr is not None and mult is not None
                        act = act_rule_ev(p_cal, b_e, cost_arr, float(mult))
                        net = float(
                            np.sum(np.where(act, ret_R, 0.0) - cost_arr * act.astype(float))
                        )
                    else:
                        assert p_th is not None
                        act = act_rule(sets, p_cal, float(p_th))
                        net = float(np.sum(strategy_pnl_R(np.where(act, 1.0, 0.0), ret_R, cost)))
                    n_act = int(act.sum())
                    act_rate = n_act / n if n else 0.0
                    feasible = (act_rate >= min_act_rate) and (band_eff[0] <= cov <= band_eff[1])
                    if groups is not None:
                        # Mondrian feasibility: pooled AND per-group (groups with enough
                        # calibration points) coverage inside the (margin-shifted) band
                        for g, c in cov_g.items():
                            if n_cal_g.get(g, 0) >= min_group_cal and not (
                                band_eff[0] <= c <= band_eff[1]
                            ):
                                feasible = False
                    row: dict = {
                        "alpha": float(alpha),
                        "p_thresh": float(p_th) if p_th is not None else None,
                        "n_act": n_act,
                        "act_rate": float(act_rate),
                        "coverage": float(cov),
                        "coverage_per_group": cov_g,
                        "net_R": net,
                        "feasible": bool(feasible),
                        "conformal": conf,
                        # W47: conformal mode + raps combo on every grid row
                        "conformal_mode": str(conformal_mode),
                        "raps_k_reg": int(k_reg),
                        "raps_lambda": float(lam),
                    }
                    if ev:  # W44: record the EV multiplier on the grid row (ev mode only)
                        assert mult is not None
                        row["mult"] = float(mult)
                    candidates.append(row)

    alphas = [float(a) for a in alpha_grid]
    candidates: list[dict] = []
    _scan(alphas, candidates)
    # week-7: if coverage at the smallest alpha is still below the band, extend the
    # alpha grid up to ALPHA_GRID_EXTEND_MAX and record the extension
    # (W11: compare against the margin-shifted band_eff — the margined quantile is
    # supposed to cover more on val)
    alpha_grid_extended: list[float] = []
    a0 = min(alphas)
    cov_a0 = next(c["coverage"] for c in candidates if c["alpha"] == a0)
    if cov_a0 < band_eff[0]:
        extra = [
            round(a, 4)
            for a in np.arange(max(alphas) + 0.05, ALPHA_GRID_EXTEND_MAX + 1e-9, 0.05)
            if round(a, 4) not in alphas
        ]
        alpha_grid_extended = extra
        _scan(extra, candidates)
    pool = [c for c in candidates if c["feasible"]] or candidates
    best = max(pool, key=lambda c: (c["net_R"], -c["n_act"]))
    # W11: per-killzone effective alpha actually used by the selected advisor
    conformal_best = best["conformal"]
    if isinstance(conformal_best, MondrianConformalAdvisor):
        alpha_eff_per_killzone = {k: float(v) for k, v in conformal_best.alpha_eff.items()}
    else:
        alpha_eff_per_killzone = {"default": float(conformal_best.alpha)}
    # W11: optional ACI refinement over the pooled val tail IN THE GIVEN ORDER
    # (fold_cache is built in window order, so the pooled arrays are time-ordered);
    # held-out val events only — never OOS labels
    aci_record: dict | None = None
    if adaptive_conformal:
        p3_best = proba3(p_cal, flat_mass)
        if isinstance(conformal_best, MondrianConformalAdvisor):
            assert groups is not None
            aci_record = conformal_best.adapt_aci(p3_best, y3, groups, gamma=aci_gamma)
        else:
            aci_record = conformal_best.adapt_aci(
                p3_best, y3, gamma=aci_gamma, alpha_eff=conformal_best.alpha
            )
    # W33 (mondrian_pthresh): refine p_thresh PER KILLZONE on the same pooled val tail —
    # PM's val base rate (~0.25) differs from AM's (~0.56), so one global threshold
    # under-trades PM (wide OOS CI). Each group's threshold maximizes that group's val
    # net R over the grid, keeping at least min_act_rate/2 of the group's events acted;
    # groups below min_group_cal keep the pooled threshold. Val only, never OOS.
    p_thresh_per_group: dict[str, float] = {}
    if mondrian_pthresh and groups is not None:
        sets_best = conformal_predict_set(conformal_best, proba3(p_cal, flat_mass), groups)
        for g in np.unique(groups):
            m = groups == g
            if int(m.sum()) < min_group_cal:
                continue
            best_g, best_net = float(best["p_thresh"]), -np.inf
            for p_th in p_thresh_grid:
                act_g = act_rule(sets_best[m], p_cal[m], float(p_th))
                if act_g.sum() == 0 or act_g.mean() < min_act_rate * 0.5:
                    continue
                net_g = float(np.sum(strategy_pnl_R(np.where(act_g, 1.0, 0.0), ret_R[m], cost)))
                if net_g > best_net:
                    best_net, best_g = net_g, float(p_th)
            p_thresh_per_group[str(g)] = best_g
    return {
        "alpha": best["alpha"],
        "p_thresh": best["p_thresh"],
        "p_thresh_per_group": p_thresh_per_group,
        # W44: act-rule mode + tuned/pinned EV multiplier (None in threshold mode)
        "act_rule": act_rule_mode,
        "ev_mult": (float(best["mult"]) if best.get("mult") is not None else None) if ev else None,
        "conformal": conformal_best,
        "n_val": int(n),
        "act_rate": best["act_rate"],
        "n_act": best["n_act"],
        "coverage": best["coverage"],
        "coverage_per_group": best["coverage_per_group"],
        "groups_n_cal": (
            dict(conformal_best.n_cal)
            if isinstance(conformal_best, MondrianConformalAdvisor)
            else {}
        ),
        "net_R": best["net_R"],
        "constraints_met": bool([c for c in candidates if c["feasible"]]),
        "mondrian": groups is not None,
        "min_group_cal": int(min_group_cal),
        "alpha_grid_extended": alpha_grid_extended,
        "alpha_grid_max": float(max([c["alpha"] for c in candidates])),
        # W11 (w11-coverage): margin + per-killzone alpha_eff + ACI record
        "alpha_margin": alpha_margin if isinstance(alpha_margin, dict) else float(alpha_margin),
        "alpha_eff_per_killzone": alpha_eff_per_killzone,
        "coverage_band_effective": [float(band_eff[0]), float(band_eff[1])],
        "alpha_eff_min": float(ALPHA_EFF_MIN),
        # W43 (per-kz alpha): requested per-killzone base-alpha override ({} = pre-W43)
        "alpha_kz": {k: float(v) for k, v in alpha_kz_map.items()},
        "adaptive_conformal": bool(adaptive_conformal),
        "aci": aci_record,
        # W47 (audit Q5): conformal set-construction mode + the selected raps combo
        # ("threshold" + the default single raps combo = byte-identical pre-W47 grid)
        "conformal_mode": str(conformal_mode),
        "raps_k_reg": int(best["raps_k_reg"]),
        "raps_lambda": float(best["raps_lambda"]),
        "raps_k_reg_grid": [int(k) for k in k_reg_grid],
        "raps_lambda_grid": [float(l) for l in lam_grid],
        "conformal_seed": int(conformal_seed),
        "grid": [{k: v for k, v in c.items() if k != "conformal"} for c in candidates],
    }


def train_advisor(
    features_path: Path,
    labels_path: Path,
    cfg: Config,
    paths: Paths,
    exp: str = "gbm-baseline",
    train_size_days: int = 365,
    test_size_days: int = 90,
    step_days: int = 30,
    embargo_bars: int | None = None,
    fold_embargo: int | None = None,  # purged-fold embargo in EVENTS (default = embargo_bars)
    cost: float = 0.0001,
    conformal_alpha: float = 0.10,
    val_folds: int = 5,
    alpha_grid: tuple[float, ...] = (0.05, 0.10, 0.15, 0.20),
    p_thresh_grid: tuple[float, ...] = (0.5, 0.6, 0.7, 0.8),
    tune_mode: str = "pooled",  # "pooled" (default, ROUND6) | "per_fold" (week-4 behavior)
    min_act_rate: float = 0.10,  # feasibility floor: val act_rate >= this fraction of events.
    # W13: raise (e.g. 0.30) to target the edge gate's n_trades >= 300 acted-trade floor —
    # recorded in config.json ("min_act_rate") and metrics.json["tuning"]["min_act_rate"]
    coverage_band: tuple[float, float] = (0.85, 0.95),  # OOS conformal coverage target
    flat_mass: float = 0.0,  # ROUND6 item 4: explicit flat-class mass (was silent 1e-6)
    cal_method: str = "isotonic",  # "isotonic" (default) | "platt" | "shrink" (W35) | "auto" (val Brier only)
    cal_mondrian: bool = False,  # W30: per-killzone calibrators on the expanding val tail
    mondrian_pthresh: bool = False,  # W33: per-killzone act threshold on the pooled val tail
    per_kz_models: bool = False,  # W35: one GBM per killzone (pooled across symbols) per fold
    mondrian: bool = True,  # ROUND8 week-7: per-killzone conformal quantiles (pooled val)
    min_group_cal: int = 10,  # groups with >= this many pooled val events gate feasibility
    alpha_margin: float
    | dict = DEFAULT_ALPHA_MARGIN,  # W11: per-killzone alpha_eff = max(alpha-margin, 0.02)
    # W43 (per-kz alpha): {killzone: alpha} or CLI string "SB_PM=0.15,SB_AM=0.10" — per-killzone
    # BASE conformal miscoverage replacing `alpha` for that killzone at every grid point
    # (Mondrian validity is per class, Barber et al. 2021 — only the coverage target moves).
    # Default None -> {} = byte-identical pre-W43 behavior. Recorded in config.json
    # ("alpha_kz") and metrics.json tuning ("alpha_kz", "alpha_eff_per_killzone") + acted_rule.
    alpha_kz: dict | str | None = None,
    adaptive_conformal: bool = False,  # W11: ACI refinement over the pooled val tail (default OFF)
    aci_gamma: float = 0.02,  # W11: ACI step size when adaptive_conformal=True
    lgbm_params: dict[str, Any] | None = None,  # ablation PIN overrides for DEFAULT_LGBM_PARAMS
    lgbm_param_grid: dict[str, Any]
    | None = None,  # None -> LGBM_PARAM_GRID (16 combos); {} disables tuning
    early_stopping_rounds: int = DEFAULT_EARLY_STOPPING_ROUNDS,  # early stop on the purged val tail
    seed: int = 42,
    min_train_events: int = 30,  # ROUND7 week-6: was 50 — too strict for 35-56-event folds
    resume: bool = False,
    run_id: str = "",
    dataset_revision: str | None = None,
    # W15-a3 (ADR-0011): eval-side position sizing. Fit on the POOLED purged/embargoed
    # val tails only (never OOS); the OOS oos_predictions.parquet gains a "size" column
    # (equity path shifted: size at t uses equity up to t-1) and metrics.json gains
    # "sizing" + "oos_trading_sized" (advisory — the unit-size "oos_trading" contract is
    # unchanged). "none" (default) = byte-identical pre-W15 artifacts.
    # W40 adds the per-event Kelly modes: sizing in ("kelly_p", "conf_kelly") sizes each
    # OOS event from the calibrated p of ITS fold (causal): half-Kelly
    # f*/2 = 0.5*(p - (1-p)/b) with b = the fold's val payoff ratio, clamped [0, cap_R];
    # "conf_kelly" additionally scales by the confidence 2*(p-0.5). The "size" column is
    # written the same way, so scripts/eval_gate.py --oos recomputes the sized series.
    sizing: str = "none",  # "none" | "fixed" | "half_kelly" | "kelly_p" | "conf_kelly"
    sizing_cap_R: float = DEFAULT_CAP_R,  # hard cap on the per-event size in R (5R)
    sizing_frac: float = 0.02,  # fixed_fractional: fraction of equity per event
    sizing_floor_R: float = 0.25,  # fixed_fractional: min size in R once acting
    sizing_kelly_frac: float = 0.5,  # half-Kelly fraction (0.5 = half-Kelly)
    # W16 (ADR-0013): extra feature-drop PREFIXES applied in select_feature_cols
    # (e.g. ("htf_",) drops the whole htf_ group for the features on/off arm); recorded in
    # runs/<run_id>/config.json under "extra_drop_cols".
    extra_drop_cols: tuple[str, ...] = (),
    # W39 (lit-review #81 item A, AFML ch.3 meta-labeling act rule v2): fit a second
    # small GBM (DEFAULT_LGBM_PARAMS) on the POOLED purged val tails ONLY, features =
    # META_FEATURE_COLS ([p_cal, set size, cost_R, killzone one-hots]; |ret| NEVER a
    # feature), label y_meta = 1{ret_R*pos - cost > 0} (pos = primary act flag: "the
    # primary's acted trade would have been net positive"). OOS act rule v2:
    # act = primary_act & (meta_p >= meta_tau); meta_tau tuned on the val grid
    # meta_tau_grid by val net R only. Requires tune_mode="pooled". The bundle ships
    # meta_model + meta_feature_cols + meta_tau + cost (advisor.py applies the gate).
    meta_label: bool = False,
    meta_tau_grid: tuple[float, ...] = META_TAU_GRID,
    # W44 (pipeline-audit Q7 DO-NEXT #1): EV act rule. ``act_rule_mode`` "threshold"
    # (default) = pre-W44 rule, byte-identical; "ev" = act iff p_cal*b_e*mult >
    # (1-p_cal)+cost_R with b_e = min(dist_dol_R, tp_r) from the entry-time feature
    # columns and cost_R the per-(symbol,killzone) cost-model value. ``ev_mult`` pins
    # the multiplier (None -> tuned on the pooled val tail over EV_MULT_GRID);
    # ``ev_tp_r`` overrides the payoff cap tp_r (None -> cfg.barrier.tp_r; label-variant
    # arms pass their variant's tp_r). Recorded in config.json ("act_rule", "ev_mult",
    # "ev_tp_r") and metrics.json (tuning.act_rule / tuning.ev_mult + act_rule record).
    act_rule_mode: str = "threshold",
    ev_mult: float | None = None,
    ev_tp_r: float | None = None,
    # W46 (lit-dl-drl DO-NEXT: regime as input, never a hard filter): ``hmm_regimes`` K>0
    # computes the causal ``hmm_`` regime group (features/hmm.py + models/hmm.py) from
    # the features parquet's Close column inside load_event_dataset (rolling 60d window
    # of 1h log returns fit on bars strictly before the refit day; per-bar filtered
    # posteriors; zero-NaN). 0 (default) = pre-W46 behavior, byte-identical.
    hmm_regimes: int = 0,
    # W46 (pipeline-audit 2026-12-19 Q6): seed-bag ensemble — after the (single-seed)
    # lgbm mini-grid selection, the SELECTED combo is refit per fold with B seeds
    # ``seed..seed+B-1`` and the CALIBRATED probas are averaged across the B seeds
    # BEFORE conformal (Var(mean) = sigma^2*(rho + (1-rho)/B) — Breiman 1996; the
    # sqrt(B) CI-width lever). B=1 (default) = pre-W46 behavior, byte-identical.
    seed_bag: int = 1,
    # W47 (audit Q5): APS/RAPS conformal sets as alternatives to the threshold
    # split-conformal set — ``conformal_mode`` "threshold" (default, byte-identical
    # pre-W47) | "aps" | "raps"; ``raps_k_reg`` / ``raps_lambda`` accept comma
    # strings ("1,2,3,5" / "0.05,0.1,0.2") or tuples and are swept as an extra
    # grid dimension in tune_act_rule (raps mode; defaults = paper defaults
    # 5 / 0.1). Mondrian per-killzone is preserved; the act rule is unchanged.
    # Recorded in config.json ("conformal_mode", "raps_k_reg", "raps_lambda",
    # "conformal_seed") and metrics.json["tuning"].
    conformal_mode: str = "threshold",
    raps_k_reg: tuple[int, ...] | str = (DEFAULT_RAPS_K_REG,),
    raps_lambda: tuple[float, ...] | str = (DEFAULT_RAPS_LAMBDA,),
    conformal_seed: int | None = None,  # None -> the run's `seed`
) -> dict:
    if tune_mode not in ("pooled", "per_fold"):
        raise ValueError(f"tune_mode must be 'pooled' or 'per_fold', got {tune_mode!r}")
    if act_rule_mode not in ACT_RULE_MODES:  # W44
        raise ValueError(f"act_rule_mode must be one of {ACT_RULE_MODES}, got {act_rule_mode!r}")
    if sizing not in ALL_SIZING_MODES:
        raise ValueError(f"sizing must be one of {ALL_SIZING_MODES}, got {sizing!r}")
    if cal_method not in (*CAL_METHODS, "auto"):
        raise ValueError(f"cal_method must be one of {CAL_METHODS} or 'auto', got {cal_method!r}")
    # W46: validate the hmm / seed-bag knobs (loud, never silent)
    hmm_regimes = int(hmm_regimes)
    if hmm_regimes != 0 and not (2 <= hmm_regimes <= 6):
        raise ValueError(f"hmm_regimes must be 0 (off) or 2..6, got {hmm_regimes!r}")
    seed_bag = int(seed_bag)
    if not (1 <= seed_bag <= 50):
        raise ValueError(f"seed_bag must be in 1..50, got {seed_bag!r}")
    # W47: validate + normalize the conformal-mode knobs (bad mode / bad raps
    # grid -> ValueError, loud; aci + non-threshold mode -> ValueError)
    if conformal_mode not in CONFORMAL_MODES:
        raise ValueError(
            f"conformal_mode must be one of {CONFORMAL_MODES}, got {conformal_mode!r}"
        )
    k_reg_grid = parse_raps_grid(raps_k_reg, name="raps_k_reg", integer=True)
    lam_grid = parse_raps_grid(raps_lambda, name="raps_lambda", integer=False)
    c_seed = int(seed if conformal_seed is None else conformal_seed)
    if adaptive_conformal and conformal_mode != "threshold":
        raise ValueError(
            f"adaptive_conformal (ACI) is only defined for conformal_mode='threshold', "
            f"got {conformal_mode!r} (W47)"
        )
    # W43: normalize + validate the per-killzone conformal alpha (unknown kz / bad alpha -> ValueError)
    alpha_kz_map = _norm_alpha_kz(alpha_kz)
    if embargo_bars is None:
        embargo_bars = cfg.walkforward.embargo_bars  # default = label vertical horizon
    if not alpha_grid:
        alpha_grid = (conformal_alpha,)
    if not p_thresh_grid:
        p_thresh_grid = (0.5,)
    if dataset_revision is None:
        dataset_revision = os.environ.get("SBDRL_DATASET_REVISION", cfg.data.hf_revision)
    dataset_revision_full = f"{cfg.data.hf_repo_id}@{dataset_revision}"
    data_hash = {
        "features_sha256": _sha256_file(features_path),
        "labels_sha256": _sha256_file(labels_path),
    }
    lgbm_effective = {**DEFAULT_LGBM_PARAMS, **(lgbm_params or {})}
    lgbm_grid = lgbm_param_grid if lgbm_param_grid is not None else LGBM_PARAM_GRID
    combos = grid_combos(lgbm_grid)

    X, y, meta = load_event_dataset(
        features_path, labels_path, extra_drop_cols=extra_drop_cols, hmm_regimes=hmm_regimes
    )
    idx = X.index
    # W44: EV act-rule per-event inputs — b_e from the entry-time dist_dol_* feature
    # columns, cost_R from the per-(symbol,killzone) cost model (the same source the
    # eval/gate prices at). Both are ENTRY-TIME values (no lookahead: ret_R is never used).
    ev_tp_r_eff = float(ev_tp_r) if ev_tp_r is not None else float(cfg.barrier.tp_r)
    b_all: np.ndarray | None = None
    cost_arr_all: np.ndarray | None = None
    ev_cost_src = "none"
    if act_rule_mode == "ev":
        b_all = event_payoff_R(X, meta, ev_tp_r_eff)
        cost_model_json = _load_cost_model_json(
            paths, cfg.data.symbol, pooled=("symbol" in meta.columns)
        )
        cost_arr_all, ev_cost_src = event_cost_R(meta, cost_model_json, cost)
    if run_id:
        # honor an externally supplied run_id (Modal passes <exp>-<git_sha>-<ts>; the container
        # has no .git, so new_run_id() would silently produce 'nogit' — ROUND5 HIGH-3)
        run_dir = paths.runs / run_id
        (run_dir / "artifacts").mkdir(parents=True, exist_ok=True)
    else:
        run_id, run_dir = new_run_id(exp, paths)
    save_run_artifact(
        run_dir,
        "config.json",
        {
            "exp": exp,
            # W19 (ADR-0014): the symbols list — pooled runs record the pooled symbols
            # (from the labels' symbol column); single-symbol runs record [cfg.data.symbol].
            "symbols": (
                sorted(pd.unique(meta["symbol"].astype(str)).tolist())
                if "symbol" in meta.columns
                else [cfg.data.symbol]
            ),
            # W15b: downstream jobs (meta-train/ts-eval) replay the run's exact inputs —
            # record the resolved file names so they don't have to guess from defaults.
            "features_file": Path(features_path).name,
            "labels_file": Path(labels_path).name,
            "n_events": int(len(X)),
            "n_features": int(X.shape[1]),
            "train_size_days": train_size_days,
            "test_size_days": test_size_days,
            "step_days": step_days,
            "embargo_bars": embargo_bars,
            "embargo_note": "embargo between train_end and test_start (1 bar = 1 min); "
            "default = BarrierConfig.vertical_bars = label vertical horizon (ROUND5 P0-1)",
            "cost": cost,
            "conformal_alpha": conformal_alpha,
            "val_folds": val_folds,
            "alpha_grid": list(alpha_grid),
            "p_thresh_grid": list(p_thresh_grid),
            # week-5 (ROUND6): pooled tuning knobs + explicit flat-mass knob
            "tune_mode": tune_mode,
            "min_act_rate": min_act_rate,
            "coverage_band": list(coverage_band),
            "flat_mass": flat_mass,
            "cal_method": cal_method,
            "cal_mondrian": cal_mondrian,  # W30: per-killzone calibrators (ECE gate arm)
            "meta_label": bool(meta_label),  # W39: AFML meta-labeling act rule v2
            "meta_tau_grid": [float(t) for t in meta_tau_grid],  # W39: val net-R grid
            "mondrian_pthresh": mondrian_pthresh,  # W33: per-killzone act threshold
            "per_kz_models": bool(per_kz_models),  # W35: per-killzone GBMs (PM-ci gate arm)
            # week-7 (ROUND8): Mondrian per-killzone quantiles + expanding-tail calibration
            "mondrian": mondrian,
            "min_group_cal": min_group_cal,
            # W11 (w11-coverage): per-killzone alpha margin + optional ACI
            "alpha_margin": alpha_margin if isinstance(alpha_margin, dict) else float(alpha_margin),
            # W43 (per-kz alpha): requested per-killzone base-alpha override ({} = pre-W43)
            "alpha_kz": {k: float(v) for k, v in alpha_kz_map.items()},
            "adaptive_conformal": adaptive_conformal,
            "aci_gamma": aci_gamma,
            "alpha_eff_min": ALPHA_EFF_MIN,
            "cal_tail": "val_expanding",  # calibrator fit on all purged val events up to the fold
            "alpha_grid_extend_max": ALPHA_GRID_EXTEND_MAX,
            "lgbm_params": {k: v for k, v in lgbm_effective.items()},
            # week-6 (ROUND7): GBM mini-grid + early stopping + fold-size knob recorded
            "lgbm_param_grid": {k: list(v) for k, v in lgbm_grid.items()},
            "early_stopping_rounds": early_stopping_rounds,
            "min_train_events": min_train_events,
            "seed": seed,
            # W46: hmm_ regime group + seed-bag ensemble knobs (recorded like every knob)
            "hmm_regimes": hmm_regimes,
            "seed_bag": seed_bag,
            "seed_bag_seeds": [seed + b for b in range(seed_bag)],
            # W47: conformal set-construction mode + raps knobs (threshold + the
            # single-default raps combo = byte-identical pre-W47 grid)
            "conformal_mode": conformal_mode,
            "raps_k_reg": [int(k) for k in k_reg_grid],
            "raps_lambda": [float(l) for l in lam_grid],
            "conformal_seed": c_seed,
            "act_rule": "conformal singleton {win} AND p_cal >= p_thresh; (alpha, p_thresh) "
            "tuned on the POOLED purged/embargoed val tails of all folds (tune_mode='pooled'; "
            "'per_fold' keeps the week-4 behavior); identical per fold and in the aggregate",
            # W44: EV act rule mode + knobs (mode "threshold" = the description above)
            "act_rule_mode": act_rule_mode,
            "ev_mult": ev_mult,
            "ev_tp_r": ev_tp_r_eff if act_rule_mode == "ev" else None,
            "ev_cost_source": ev_cost_src if act_rule_mode == "ev" else None,
            "extra_drop_cols": list(extra_drop_cols),  # W16 (ADR-0013): prefix drops
            "dataset_revision": dataset_revision_full,
            "data_hash": data_hash,
        },
    )

    windows = anchored_walk_forward(
        idx,
        pd.Timedelta(days=train_size_days),
        pd.Timedelta(days=test_size_days),
        pd.Timedelta(days=step_days),
        embargo=pd.Timedelta(minutes=embargo_bars),
    )
    # ---- pass 1: per-window purged fit/val split; GBM mini-grid per fold with early
    # stopping on the purged/embargoed val tail (ROUND7 week-6) ----
    fold_specs: list[dict] = []
    for wi, w in enumerate(windows):
        tr_mask = (idx >= w.train_start) & (idx < w.train_end)
        te_mask = (idx >= w.test_start) & (idx < w.test_end)
        Xtr, ytr = X[tr_mask], y[tr_mask]
        Xte, yte = X[te_mask], y[te_mask]
        if len(Xtr) < min_train_events or len(Xte) == 0:
            continue
        # purged/embargoed split inside train: last fold's TEST part = held-out val tail
        # sparse per-killzone folds: cap the event embargo so k purged folds still fit
        # (a 60-event embargo on an 11-event train set empties every fold — ROUND8)
        emb = (
            fold_embargo
            if fold_embargo is not None
            else min(embargo_bars, max(1, len(Xtr) // (val_folds + 1)))
        )
        folds = purged_embargoed_folds(
            len(Xtr),
            k=val_folds,
            embargo=emb,
        )
        fit_idx, val_idx = folds[-1]
        if len(fit_idx) < 5 or len(val_idx) < 3:
            continue
        # W19 (ADR-0014): meta access is POSITIONAL — pooled frames have duplicate event
        # times across symbols, so .loc by index label is invalid there. With a unique
        # index (single-symbol) the positional reads below are exactly the old .loc reads.
        tr_pos = np.where(tr_mask)[0]
        te_pos = np.where(te_mask)[0]
        val_pos = tr_pos[val_idx]
        X_val, y_val = Xtr.iloc[val_idx], ytr.iloc[val_idx]
        fold_specs.append(
            {
                "wi": wi,
                "w": w,
                "X_fit": Xtr.iloc[fit_idx],
                "y_fit": ytr.iloc[fit_idx],
                "X_val": X_val,
                "y_val": y_val,
                "ret_val": meta["ret_R"].to_numpy()[val_pos],
                # W39 (meta-labeling): direction per val event (the primary's side) —
                # needed to price the meta-gated val net R when tuning meta_tau
                "dir_val": meta["direction"].to_numpy()[val_pos],
                # W44: val positions (to slice the per-event EV payoff/cost arrays)
                "val_pos": val_pos,
                # week-7 (ROUND8): killzone per val/test event — the Mondrian grouping key
                "kz_val": killzone_array_pos(meta, val_pos),
                "kz_te": killzone_array_pos(meta, te_pos),
                # W35 (per_kz_models): killzone per FIT event — the per-killzone GBM grouping key
                "kz_fit": killzone_array_pos(meta, tr_pos[fit_idx]),
                "Xte": Xte,
                "yte": yte.to_numpy(),
                "te_pos": te_pos,
                "ret_te": meta["ret_R"].to_numpy()[te_pos],
                "dir_te": meta["direction"].to_numpy()[te_pos],
            }
        )

    # ---- week-6 (ROUND7): GBM mini-grid — ONE param set for the whole run, selected
    # ONLY on the pooled purged/embargoed val tails (never the OOS test) by val PR-AUC,
    # tie-break val net R (reference rule p_cal >= 0.5). Every combo is fit per fold on
    # the purged fit part ONLY, with early stopping on that fold's val tail. ----
    pin = lgbm_params or {}
    # week-7: "auto" resolves isotonic-vs-platt per fold on val Brier only, AFTER the
    # grid selection — the grid itself is scored with the base calibrator
    base_cal_method = "isotonic" if cal_method == "auto" else cal_method
    fitted: dict[tuple[int, int], dict] = {}
    combo_pool: list[dict[str, list]] = [{"p_cal": [], "y": [], "ret": []} for _ in combos]
    for spec in fold_specs:
        for ci, combo in enumerate(combos):
            params = {**DEFAULT_LGBM_PARAMS, **combo, **pin}
            if per_kz_models:
                # W35: one GBM per killzone on that killzone's fit events (pooled
                # across symbols) + pooled default fallback; per-group early
                # stopping on that group's purged val events only
                model = fit_per_kz_gbms(
                    spec["X_fit"],
                    spec["y_fit"],
                    spec["kz_fit"],
                    params,
                    seed=seed,
                    X_val=spec["X_val"],
                    y_val=spec["y_val"],
                    kz_val=spec["kz_val"],
                    early_stopping_rounds=early_stopping_rounds,
                    min_group_events=min_train_events,
                )
            else:
                model = fit_gbm(
                    spec["X_fit"],
                    spec["y_fit"],
                    params,
                    seed=seed,
                    eval_set=(spec["X_val"], spec["y_val"]),
                    early_stopping_rounds=early_stopping_rounds,
                )
            proba_val = _model_proba(model, spec["X_val"], spec["kz_val"])
            y_val_arr = spec["y_val"].to_numpy()
            # honest calibration: calibrator fit on the HELD-OUT val tail (never on fit data)
            calibrator = fit_calibrator(y_val_arr, proba_val, method=base_cal_method)
            p_cal_val = apply_calibrator(calibrator, proba_val)
            cal_brier = float(np.mean((p_cal_val - y_val_arr) ** 2))  # held-out Brier
            fitted[(spec["wi"], ci)] = {
                "model": model,
                "calibrator": calibrator,
                "proba_val": proba_val,  # RAW val proba — reused for the expanding-tail calibrator
                "p_cal_val": p_cal_val,
                "cal_brier": cal_brier,
                "best_iteration": best_iteration_of(model),
            }
            combo_pool[ci]["p_cal"].append(p_cal_val)
            combo_pool[ci]["y"].append(y_val_arr)
            combo_pool[ci]["ret"].append(np.asarray(spec["ret_val"], dtype=float))

    # pooled-val scoring of every combo + selection (Python max keeps the FIRST max ->
    # deterministic tie order); nan PR-AUC (single-class pooled val) sorts last
    grid_rows: list[dict] = []
    for ci, combo in enumerate(combos):
        p_pool = (
            np.concatenate(combo_pool[ci]["p_cal"]) if combo_pool[ci]["p_cal"] else np.array([])
        )
        y_pool = np.concatenate(combo_pool[ci]["y"]) if combo_pool[ci]["y"] else np.array([])
        ret_pool = np.concatenate(combo_pool[ci]["ret"]) if combo_pool[ci]["ret"] else np.array([])
        if y_pool.size and 0 < y_pool.sum() < y_pool.size:
            pr_auc = float(average_precision_score(y_pool, p_pool))
        else:
            pr_auc = float("nan")
        act_ref = (p_pool >= 0.5).astype(float) if p_pool.size else np.array([])
        net = float(np.sum(strategy_pnl_R(act_ref, ret_pool, cost))) if ret_pool.size else 0.0
        grid_rows.append(
            {
                **combo,
                "val_pr_auc": pr_auc,
                "val_net_R": net,
                "val_act_rate_p05": float(act_ref.mean()) if act_ref.size else 0.0,
                "n_val_pooled": int(y_pool.size),
            }
        )

    def _sel_key(ci: int) -> tuple[float, float]:
        row = grid_rows[ci]
        pr = row["val_pr_auc"]
        return (pr if pr == pr else float("-inf"), row["val_net_R"])  # nan -> -inf

    best_ci = max(range(len(combos)), key=_sel_key) if combos else 0
    selected_combo = dict(combos[best_ci]) if combos else {}
    selected_params = {**DEFAULT_LGBM_PARAMS, **selected_combo, **pin}
    lgbm_tuning_record = {
        "criterion": "max pooled val PR-AUC on the POOLED purged/embargoed val tails of all "
        "folds (never the OOS test); tie-break = val net R at the reference rule p_cal >= 0.5",
        "selected": selected_combo,
        "selected_params": selected_params,
        "n_combos": len(combos),
        "n_val_pooled": int(grid_rows[best_ci]["n_val_pooled"]) if grid_rows else 0,
        "early_stopping_rounds": early_stopping_rounds,
        "grid": grid_rows,
    }
    _update_config_json(
        run_dir, {"lgbm_params": selected_params, "lgbm_tuning": lgbm_tuning_record}
    )

    # ---- week-7 (ROUND8): calibrator fit on the EXPANDING val tail — all purged val
    # events up to the fold (the pooled last-slices of windows 0..wi, each held out
    # from its OWN window's model), not just the last slice of the current window.
    # cal_brier stays on the current fold's held-out tail (cal_brier_scope=val_heldout).
    # cal_method="auto" fits isotonic AND platt on the expanding tail and picks per
    # fold by VAL BRIER ONLY (never OOS); the choice is recorded in the fold row.
    def _fit_expanding_calibrator(
        p_exp: np.ndarray,
        y_exp: np.ndarray,
        p_cur: np.ndarray,
        y_cur: np.ndarray,
        g_exp: np.ndarray | None = None,
        g_cur: np.ndarray | None = None,
    ) -> tuple[object, str, dict | None]:
        # W30 (cal_mondrian): per-killzone calibrators on the same expanding tail;
        # "auto" still resolves isotonic-vs-platt on the CURRENT fold's held-out val
        # Brier only (group-applied), never on OOS.
        def _fit(m: str, pe, ye, ge):
            if cal_mondrian and ge is not None:
                return fit_group_calibrators(ye, pe, ge, method=m)
            return fit_calibrator(ye, pe, method=m)

        def _apply(c, p, g):
            if cal_mondrian and isinstance(c, dict) and g is not None:
                return apply_group_calibrators(c, p, g)
            return apply_calibrator(c, p)

        if cal_method == "auto":
            briers: dict[str, float] = {}
            cands: dict[str, object] = {}
            for m in CAL_METHODS:
                c = _fit(m, p_exp, y_exp, g_exp)
                briers[m] = float(np.mean((_apply(c, p_cur, g_cur) - y_cur) ** 2))
                cands[m] = c
            best_m = min(CAL_METHODS, key=lambda m: briers[m])  # val Brier only
            return cands[best_m], best_m, briers
        return _fit(cal_method, p_exp, y_exp, g_exp), cal_method, None

    # fold cache with the SELECTED combo only; the OOS proba is predicted here for the
    # first time — strictly AFTER the val-only selection (no OOS leakage, ROUND7)
    fold_cache: list[dict] = []
    exp_p: list[np.ndarray] = []  # expanding val tail: raw val proba of windows 0..wi
    exp_y: list[np.ndarray] = []
    exp_g: list[np.ndarray] = []  # W30: expanding-tail killzone groups for Mondrian cal
    cal_method_counts: dict[str, int] = {}
    for spec in fold_specs:  # window order (wi ascending) -> the tail really expands
        f = fitted[(spec["wi"], best_ci)]
        # W46 seed-bag: refit the SELECTED combo with B seeds (the 16-combo grid
        # selection above stays single-seed — val-only selection, documented). The bag
        # averages the CALIBRATED probas across seeds (the calibrator is fit on the
        # bagged RAW val proba of the expanding tail); B=1 reuses the grid fit and is
        # byte-identical to pre-W46.
        if seed_bag > 1:
            models_b = []
            pv_seeds = []
            pt_seeds = []
            for b in range(seed_bag):
                s_b = seed + b
                if per_kz_models:
                    m_b = fit_per_kz_gbms(
                        spec["X_fit"],
                        spec["y_fit"],
                        spec["kz_fit"],
                        selected_params,
                        seed=s_b,
                        X_val=spec["X_val"],
                        y_val=spec["y_val"],
                        kz_val=spec["kz_val"],
                        early_stopping_rounds=early_stopping_rounds,
                        min_group_events=min_train_events,
                    )
                else:
                    m_b = fit_gbm(
                        spec["X_fit"],
                        spec["y_fit"],
                        selected_params,
                        seed=s_b,
                        eval_set=(spec["X_val"], spec["y_val"]),
                        early_stopping_rounds=early_stopping_rounds,
                    )
                models_b.append(m_b)
                pv_seeds.append(
                    np.asarray(_model_proba(m_b, spec["X_val"], spec["kz_val"]), dtype=float)
                )
                pt_seeds.append(
                    np.asarray(_model_proba(m_b, spec["Xte"], spec["kz_te"]), dtype=float)
                )
            proba_val_bag = np.mean(np.stack(pv_seeds, axis=0), axis=0)
            proba_te_bag = np.mean(np.stack(pt_seeds, axis=0), axis=0)
            best_iter_bag = max(best_iteration_of(m) for m in models_b)
        else:
            models_b = [f["model"]]
            pv_seeds = [np.asarray(f["proba_val"], dtype=float)]
            pt_seeds = [
                np.asarray(_model_proba(f["model"], spec["Xte"], spec["kz_te"]), dtype=float)
            ]
            proba_val_bag = pv_seeds[0]
            proba_te_bag = pt_seeds[0]
            best_iter_bag = f["best_iteration"]
        exp_p.append(proba_val_bag)
        exp_y.append(np.asarray(spec["y_val"].to_numpy(), dtype=float))
        exp_g.append(np.asarray(spec["kz_val"]))
        p_exp = np.concatenate(exp_p)
        y_exp = np.concatenate(exp_y)
        g_exp = np.concatenate(exp_g) if cal_mondrian else None
        y_val_arr = spec["y_val"].to_numpy()
        calibrator, cal_method_sel, cal_briers = _fit_expanding_calibrator(
            p_exp,
            y_exp,
            proba_val_bag,
            y_val_arr,
            g_exp=g_exp,
            g_cur=np.asarray(spec["kz_val"]),
        )
        # W46: average the CALIBRATED per-seed probas (B=1 -> the single calibrated proba,
        # byte-identical); conformal is fit downstream on these bagged p_cal values
        if cal_mondrian and isinstance(calibrator, dict):
            p_cal_val = np.mean(
                [apply_group_calibrators(calibrator, ps, spec["kz_val"]) for ps in pv_seeds], axis=0
            )
        else:
            p_cal_val = np.mean([apply_calibrator(calibrator, ps) for ps in pv_seeds], axis=0)
        cal_brier = float(np.mean((p_cal_val - y_val_arr) ** 2))  # held-out val tail Brier
        cal_method_counts[cal_method_sel] = cal_method_counts.get(cal_method_sel, 0) + 1
        fold_cache.append(
            {
                "wi": spec["wi"],
                "w": spec["w"],
                "model": models_b[0],  # W46: first seed (provenance); models_b carries all
                "models_b": models_b,  # W46 seed-bag: the B per-fold models
                "calibrator": calibrator,  # week-7: fit on the EXPANDING val tail
                "te_pos": spec["te_pos"],
                "Xte_index": spec["Xte"].index,
                # W35: per-killzone models score each OOS event with its killzone's GBM;
                # W46: proba_te is the bagged raw proba (mean over seeds)
                "proba_te": proba_te_bag,
                "proba_te_seeds": pt_seeds,  # W46: per-seed OOS raw probas (bag input)
                "proba_val_seeds": pv_seeds,  # W46: per-seed val raw probas (bag input)
                "yte": spec["yte"],
                "ret_te": spec["ret_te"],
                "dir_te": spec["dir_te"],
                "kz_val": spec["kz_val"],
                "kz_te": spec["kz_te"],
                "p_cal_val": p_cal_val,
                "y_val": y_val_arr,
                "ret_val": np.asarray(spec["ret_val"], dtype=float),
                "dir_val": np.asarray(spec["dir_val"], dtype=float),  # W39: meta-label side
                "val_pos": np.asarray(spec["val_pos"]),  # W44: EV payoff/cost slice positions
                "cal_brier": cal_brier,
                "cal_brier_candidates": cal_briers,
                "cal_method": cal_method_sel,
                "cal_n": int(len(p_exp)),  # expanding tail size (all purged val up to this fold)
                "val_n": int(len(y_val_arr)),  # this fold's held-out tail size
                "best_iteration": int(best_iter_bag),
            }
        )

    # ---- pooled val tails across folds: ONE (alpha, p_thresh) for the whole run
    # (ROUND6 item 1) + the W15-a3 sizing fit (both use the pooled purged val tails only) ----
    pooled_tuning: dict | None = None
    p_pool = np.concatenate([fc["p_cal_val"] for fc in fold_cache]) if fold_cache else np.array([])
    y_pool = np.concatenate([fc["y_val"] for fc in fold_cache]) if fold_cache else np.array([])
    ret_pool = np.concatenate([fc["ret_val"] for fc in fold_cache]) if fold_cache else np.array([])
    dir_pool = (
        np.concatenate([np.asarray(fc["dir_val"], dtype=float) for fc in fold_cache])
        if fold_cache
        else np.array([])
    )
    # W44: per-event EV payoff/cost on the pooled val tails (positional slices, aligned
    # with p_pool/y_pool/ret_pool above; None in threshold mode -> byte-identical)
    b_pool: np.ndarray | None = None
    cost_pool: np.ndarray | None = None
    if act_rule_mode == "ev" and fold_cache:
        assert b_all is not None and cost_arr_all is not None
        b_pool = np.concatenate([b_all[fc["val_pos"]] for fc in fold_cache])
        cost_pool = np.concatenate([cost_arr_all[fc["val_pos"]] for fc in fold_cache])
    # week-7 (ROUND8): Mondrian — per-killzone quantiles on the pooled purged val tails
    groups_pool = (
        np.concatenate([np.asarray(fc["kz_val"]) for fc in fold_cache])
        if (mondrian and fold_cache)
        else None
    )
    if tune_mode == "pooled":
        if not fold_cache:
            raise ValueError("tune_mode='pooled' but no usable WFO fold was built")
        pooled_tuning = tune_act_rule(
            p_pool,
            y_pool,
            ret_pool,
            cost=cost,
            alpha_grid=alpha_grid,
            p_thresh_grid=p_thresh_grid,
            flat_mass=flat_mass,
            min_act_rate=min_act_rate,
            coverage_band=coverage_band,
            groups=groups_pool,
            min_group_cal=min_group_cal,
            alpha_margin=alpha_margin,  # W11
            alpha_kz=alpha_kz_map,  # W43: per-killzone base-alpha override
            adaptive_conformal=adaptive_conformal,  # W11
            aci_gamma=aci_gamma,  # W11
            mondrian_pthresh=mondrian_pthresh,  # W33
            act_rule_mode=act_rule_mode,  # W44: ev act rule
            b_e=b_pool,
            cost_arr=cost_pool,
            ev_mult_fixed=ev_mult,
            # W47: conformal mode + raps grid + randomization seed passthrough
            conformal_mode=conformal_mode,
            raps_k_reg=k_reg_grid,
            raps_lambda=lam_grid,
            conformal_seed=c_seed,
        )
        # record the chosen (alpha, p_thresh) in config.json (ROUND6: one pair, recorded)
        _update_config_json(
            run_dir,
            {
                "tuned_alpha": pooled_tuning["alpha"],
                "tuned_p_thresh": pooled_tuning["p_thresh"],
                "mondrian": pooled_tuning["mondrian"],
                # W44: the tuned/pinned EV multiplier (None in threshold mode)
                "tuned_ev_mult": pooled_tuning["ev_mult"],
                "tuning": {
                    **{k: v for k, v in pooled_tuning.items() if k not in ("conformal", "grid")},
                    "grid": pooled_tuning["grid"],
                },
            },
        )

    # ---- W39 (lit-review #81 item A, AFML ch.3 §3.6-3.7 meta-labeling act rule v2):
    # a SECOND small GBM fit on the POOLED purged/embargoed val tails ONLY (never OOS),
    # features = META_FEATURE_COLS = [p_cal, conformal set size, cost_R per event,
    # killzone one-hots] (|ret| is never a feature — it is the label side), label
    # y_meta = 1{ret_R * pos - cost > 0} with pos = the PRIMARY's act flag on the val
    # tail ("the primary's acted trade would have been net positive"). meta_tau is
    # tuned on the val grid by val net R of the meta-gated acts. At OOS:
    # act = primary_act & (meta_p >= meta_tau). ----
    meta_model = None
    meta_tau: float = 0.5
    meta_record: dict | None = None
    if meta_label:
        if pooled_tuning is None:
            raise ValueError(
                "meta_label=True requires tune_mode='pooled' (meta fit is pooled-val only)"
            )
        sets_pool = conformal_predict_set(
            pooled_tuning["conformal"], proba3(p_pool, flat_mass), groups_pool
        )
        ptg_pool = pooled_tuning.get("p_thresh_per_group") or {}
        if ptg_pool and groups_pool is not None and act_rule_mode != "ev":
            th_pool = np.array(
                [ptg_pool.get(str(k), float(pooled_tuning["p_thresh"])) for k in groups_pool],
                dtype=float,
            )
            act_pool = act_rule(sets_pool, p_pool, th_pool)
        else:
            # W44: dispatch the tuned act rule (ev mode uses b_pool/cost_pool)
            act_pool = _tuned_act(pooled_tuning, sets_pool, p_pool, b_pool, cost_pool)
        pos_pool = act_pool.astype(float)  # 0/1 act flag (NOT the direction — ret_R is signed)
        y_meta = ((ret_pool * pos_pool) - cost) > 0.0
        kz_meta_pool = (
            groups_pool if groups_pool is not None else np.array(["unknown"] * len(p_pool))
        )
        X_meta = meta_feature_frame(p_pool, sets_pool.sum(axis=1), cost, kz_meta_pool)
        meta_model = fit_gbm(
            X_meta,
            pd.Series(y_meta.astype(int)),
            {**DEFAULT_LGBM_PARAMS},  # the same small GBM defaults as the primary
            seed=seed,
            early_stopping_rounds=None,  # pooled val tail is the fit slice; no inner split
        )
        meta_p_pool = np.asarray(meta_model.predict_proba(X_meta)[:, 1], dtype=float)
        # tune meta_tau on the val grid {0.5, 0.6, 0.7} by val net R of the
        # meta-GATED acts (primary act & meta_p >= tau); tie-break fewer trades
        best_tau, best_net, best_n = 0.5, -np.inf, 0
        tau_rows: list[dict] = []
        for tau in meta_tau_grid:
            act_m = act_pool & (meta_p_pool >= float(tau))
            pos_m = np.where(act_m, dir_pool, 0.0)
            net_m = float(np.sum(strategy_pnl_R(pos_m, ret_pool, cost)))
            tau_rows.append({"tau": float(tau), "n_act": int(act_m.sum()), "val_net_R": net_m})
            if net_m > best_net + 1e-12 or (net_m == best_net and act_m.sum() < best_n):
                best_tau, best_net, best_n = float(tau), net_m, int(act_m.sum())
        meta_tau = float(best_tau)
        act_meta_pool = act_pool & (meta_p_pool >= meta_tau)
        pr_auc_meta = (
            float(average_precision_score(y_meta.astype(int), meta_p_pool))
            if 0 < y_meta.sum() < len(y_meta)
            else float("nan")
        )
        meta_record = {
            "enabled": True,
            "features": list(META_FEATURE_COLS),
            "label": "y_meta = 1{ret_R * pos - cost > 0}, pos = primary act flag on the pooled val tail",
            "n_val": int(len(p_pool)),
            "n_pos": int(y_meta.sum()),
            "tau": meta_tau,
            "tau_grid": tau_rows,
            "val_act_rate_primary": float(act_pool.mean()),
            "val_n_act_primary": int(act_pool.sum()),
            "val_net_R_primary": float(
                np.sum(strategy_pnl_R(np.where(act_pool, dir_pool, 0.0), ret_pool, cost))
            ),
            "val_act_rate_meta": float(act_meta_pool.mean()),
            "val_n_act_meta": int(act_meta_pool.sum()),
            "val_net_R_meta": best_net,
            "val_precision_meta": (
                float(y_meta[act_meta_pool].mean()) if act_meta_pool.any() else None
            ),
            "val_pr_auc_meta": pr_auc_meta,
            "gbm_params": {k: v for k, v in DEFAULT_LGBM_PARAMS.items()},
            "fit_slice": "pooled purged/embargoed val tails of all folds (never OOS)",
        }
        _update_config_json(
            run_dir, {"meta_label": True, "meta_tau": meta_tau, "meta_labeling": meta_record}
        )

    # ---- pass 2: apply the ONE act rule per fold, record OOS per-event flags ----
    fold_rows = []
    oos_true = np.full(len(X), -1)
    oos_proba_raw = np.full(len(X), np.nan)
    oos_proba_cal = np.full(len(X), np.nan)
    oos_act = np.zeros(len(X), dtype=bool)
    oos_act_primary = np.zeros(len(X), dtype=bool)  # W39: pre-meta-gate primary act flags
    oos_pos = np.zeros(len(X), dtype=float)
    oos_cover = np.full(len(X), np.nan)
    oos_fold = np.full(len(X), -1)
    models = []
    for fc in fold_cache:
        wi, w = fc["wi"], fc["w"]
        models.append(fc["model"])
        # W46 seed-bag: p_cal_te = mean over the B seeds of the per-seed CALIBRATED proba
        # (conformal below is applied to this bagged p_cal, i.e. averaging happens
        # BEFORE conformal as designed); B=1 -> the single calibrated proba (identical)
        if cal_mondrian and isinstance(fc["calibrator"], dict):
            p_cal_te = np.mean(
                [
                    apply_group_calibrators(fc["calibrator"], ps, fc["kz_te"])
                    for ps in fc["proba_te_seeds"]
                ],
                axis=0,
            )
        else:
            p_cal_te = np.mean(
                [apply_calibrator(fc["calibrator"], ps) for ps in fc["proba_te_seeds"]], axis=0
            )
        if tune_mode == "pooled":
            assert pooled_tuning is not None  # set above when tune_mode == "pooled"
            conformal = pooled_tuning["conformal"]
            alpha_c = pooled_tuning["alpha"]
            p_th_c = pooled_tuning["p_thresh"]
            tuning_cur: dict = pooled_tuning  # W44: ev_mult source for the pooled path
        else:  # per_fold (week-4 behavior, kept behind the flag)
            t = tune_act_rule(
                fc["p_cal_val"],
                fc["y_val"],
                fc["ret_val"],
                cost=cost,
                alpha_grid=alpha_grid,
                p_thresh_grid=p_thresh_grid,
                flat_mass=flat_mass,
                min_act_rate=min_act_rate,
                coverage_band=coverage_band,
                groups=np.asarray(fc["kz_val"]) if mondrian else None,
                min_group_cal=min_group_cal,
                alpha_margin=alpha_margin,  # W11
                alpha_kz=alpha_kz_map,  # W43: per-killzone base-alpha override
                adaptive_conformal=adaptive_conformal,  # W11
                aci_gamma=aci_gamma,  # W11
                mondrian_pthresh=mondrian_pthresh,  # W33
                act_rule_mode=act_rule_mode,  # W44: ev act rule (per-fold tuning path)
                b_e=(b_all[fc["val_pos"]] if (act_rule_mode == "ev" and b_all is not None) else None),
                cost_arr=(
                    cost_arr_all[fc["val_pos"]]
                    if (act_rule_mode == "ev" and cost_arr_all is not None)
                    else None
                ),
                ev_mult_fixed=ev_mult,
                # W47: conformal mode + raps grid + randomization seed (per-fold path)
                conformal_mode=conformal_mode,
                raps_k_reg=k_reg_grid,
                raps_lambda=lam_grid,
                conformal_seed=c_seed,
            )
            conformal = t["conformal"]
            alpha_c = t["alpha"]
            p_th_c = t["p_thresh"]
            tuning_cur = t  # W44: ev_mult source for the per-fold path
        # the SAME calibrated proba everywhere: conformal set, act threshold, reported metrics
        # week-7: Mondrian — each OOS event's set uses its KILLZONE's quantile
        kz_te = np.asarray(fc["kz_te"]) if mondrian else None
        sets_te = conformal_predict_set(conformal, proba3(p_cal_te, flat_mass), kz_te)
        # W33: per-killzone act threshold (tuned on the pooled val tail) when enabled
        ptg = (
            (pooled_tuning or {}).get("p_thresh_per_group") or {}
            if tune_mode == "pooled"
            else (t.get("p_thresh_per_group") or {})
        )
        if ptg and kz_te is not None and act_rule_mode != "ev":
            th_arr = np.array([ptg.get(str(k), float(p_th_c)) for k in kz_te], dtype=float)
            act = act_rule(sets_te, p_cal_te, th_arr)
        elif act_rule_mode == "ev":
            # W44: THE ev act rule — per-event entry-time payoff b_e and cost, tuned/pinned
            # multiplier from the pooled (or per-fold) tuning
            assert b_all is not None and cost_arr_all is not None
            te_pos_fc = np.asarray(fc["te_pos"])  # W44: positions BEFORE the record block
            act = act_rule_ev(
                p_cal_te,
                b_all[te_pos_fc],
                cost_arr_all[te_pos_fc],
                float(tuning_cur["ev_mult"]),
            )
        else:
            act = act_rule(sets_te, p_cal_te, p_th_c)  # THE act rule (per fold) — UNCHANGED
        # W39 (meta-labeling act rule v2): act = primary_act & (meta_p >= meta_tau) —
        # the meta gate combines with the per-kz p_thresh path too (applied after the
        # primary act rule above, on the same OOS rows)
        act_primary = act
        if meta_model is not None:
            kz_for_meta = kz_te if kz_te is not None else np.array(["unknown"] * len(act))
            act = act & meta_gate(
                meta_model, p_cal_te, sets_te.sum(axis=1), cost, kz_for_meta, meta_tau
            )
        # OOS conformal coverage: is the true class inside the predicted set?
        yte_arr = fc["yte"]
        y3_te = np.where(yte_arr == 1, 1, -1)
        cls_idx = np.array([{-1: 0, 0: 1, 1: 2}[int(v)] for v in y3_te])
        cover_te = sets_te[np.arange(len(y3_te)), cls_idx].astype(float)
        coverage = float(np.mean(cover_te)) if len(cover_te) else float("nan")
        # week-7: per-killzone OOS coverage within the fold (Mondrian audit)
        coverage_per_kz = coverage_by_group(y3_te, sets_te, fc["kz_te"])
        # record OOS
        te_pos = fc["te_pos"]
        oos_true[te_pos] = yte_arr
        oos_proba_raw[te_pos] = fc["proba_te"]
        oos_proba_cal[te_pos] = p_cal_te  # last writer wins on overlapping windows (documented)
        oos_act[te_pos] = act
        oos_act_primary[te_pos] = act_primary  # W39: primary act before the meta gate
        oos_cover[te_pos] = cover_te
        oos_fold[te_pos] = wi
        dir_te = fc["dir_te"]
        pos = np.where(act, dir_te, 0).astype(float)
        oos_pos[te_pos] = pos
        # per-fold trading: SIGN-CORRECT (ret_R already trade-signed, do not multiply by pos)
        retR_te = fc["ret_te"]
        strat = pd.Series(strategy_pnl_R(pos, retR_te, cost), index=fc["Xte_index"])
        tm = trading_metrics_R(strat)
        cm = classification_metrics(yte_arr, p_cal_te, pos_label=1)
        # week-6 (ROUND7) constant-model detector: a constant OOS proba (nunique <= 1)
        # means the GBM found no admissible split (fold smaller than min_data_in_leaf)
        # and is just the base rate — log CONSTANT_MODEL in the fold row + warn
        proba_te = fc["proba_te"]
        flag_raw = constant_proba_flag(proba_te)
        flag_cal = constant_proba_flag(p_cal_te)
        fold_warnings = [f for f in (flag_raw, flag_cal) if f]
        # dedupe, keep order
        fold_warnings = list(dict.fromkeys(fold_warnings))
        if fold_warnings:
            warnings.warn(
                f"{CONSTANT_MODEL}: fold {wi} OOS proba is constant "
                f"(nunique raw={np.unique(proba_te).size}, cal={np.unique(p_cal_te).size}, "
                f"n_test={len(yte_arr)}) — the GBM found no admissible split (train fold too "
                "small for min_data_in_leaf); check lgbm_params / min_train_events (ROUND7)",
                UserWarning,
                stacklevel=2,
            )
        row = {
            "fold": wi,
            "train": [str(w.train_start), str(w.train_end)],
            "test": [str(w.test_start), str(w.test_end)],
            "embargo_gap": str(w.test_start - w.train_end),
            "n_test": int(len(yte_arr)),
            "alpha": alpha_c,
            "p_thresh": p_th_c,
            # W44: EV multiplier used by this fold's ev act rule (None in threshold mode)
            "ev_mult": tuning_cur.get("ev_mult") if act_rule_mode == "ev" else None,
            # W11: per-killzone effective alpha used by this fold's sets (None if pooled advisor)
            "alpha_eff_per_killzone": (
                {k: float(v) for k, v in conformal.alpha_eff.items()}
                if isinstance(conformal, MondrianConformalAdvisor)
                else None
            ),
            "act_rate": float(act.mean()),
            "n_act": int(act.sum()),
            # W39 (meta-labeling): primary act count before the meta gate in this fold
            "n_act_primary": int(act_primary.sum()),
            "coverage": coverage,
            # week-7 (ROUND8): per-killzone OOS coverage in the fold + expanding-tail cal
            "coverage_per_killzone": coverage_per_kz,
            **cm,
            **tm,
            "cal_brier": fc["cal_brier"],  # honest: computed on the held-out val tail
            "cal_brier_scope": "val_heldout",
            "cal_scope": "val_expanding",  # calibrator fit on all purged val up to this fold
            "cal_method": fc["cal_method"],
            "cal_brier_candidates": fc["cal_brier_candidates"],
            "cal_n": fc["cal_n"],
            "val_n": fc["val_n"],
            # week-6 (ROUND7): constant-model detector + early-stopping audit
            "proba_nunique": int(np.unique(proba_te).size),
            "proba_cal_nunique": int(np.unique(p_cal_te).size),
            "constant_model": bool(fold_warnings),
            "warnings": fold_warnings,
            "best_iteration": int(fc["best_iteration"]),
        }
        fold_rows.append(row)
        append_metrics(run_dir, row)
        save_checkpoint(
            paths.models,
            exp,
            {"exp": exp, "fold": wi, "n_folds": len(windows), "models": len(models)},
        )

    # week-6 (ROUND7): pooled constant-model summary + one loud warning if any fold
    # collapsed to a constant predictor
    n_constant_folds = int(sum(1 for r in fold_rows if r["constant_model"]))
    if n_constant_folds:
        warnings.warn(
            f"{CONSTANT_MODEL}: {n_constant_folds}/{len(fold_rows)} folds produced a constant "
            "OOS proba — the model is the base rate on those folds (ROUND7 root cause: train "
            "folds of 35-56 events vs min_data_in_leaf); see folds[].constant_model",
            UserWarning,
            stacklevel=2,
        )

    # ---- W15-a3 (ADR-0011): sizing params fit on the POOLED purged val tails only ----
    # (never OOS); the OOS size at event t uses the unit-size equity path up to t-1
    # (shifted). sizing="none" (default) -> oos_size stays all-ones and NO "size"
    # column is written — the pre-W15 artifacts are byte-identical.
    # W40: "kelly_p" / "conf_kelly" instead size each OOS event from the calibrated p of
    # its OWN fold (causal): half-Kelly 0.5*(p - (1-p)/b) with b = the fold's val payoff
    # ratio, clamped [0, cap_R]; "conf_kelly" additionally scales by 2*(p-0.5).
    sizing_record: dict = {"mode": sizing, "cap_R": float(sizing_cap_R)}
    oos_size = np.ones(len(X))
    if sizing != "none":
        if pooled_tuning is not None:
            sets_pool = conformal_predict_set(
                pooled_tuning["conformal"], proba3(p_pool, flat_mass), groups_pool
            )
            # W44: dispatch the tuned act rule (ev mode uses b_pool/cost_pool)
            act_pool = _tuned_act(pooled_tuning, sets_pool, p_pool, b_pool, cost_pool)
        else:  # per_fold tuning: reference rule on the pooled val tail for the sizing fit
            act_pool = np.asarray(p_pool >= 0.5)
        ret_acted = np.asarray(ret_pool, dtype=float)[act_pool] if len(ret_pool) else np.array([])
        p_win_pool = float(np.asarray(y_pool)[act_pool].mean()) if act_pool.any() else None
        rec = half_kelly_from_val_tails(
            ret_acted, p_win=p_win_pool, kelly_frac=sizing_kelly_frac, cap_R=sizing_cap_R
        )
        per_fold: list[dict] = []
        for fc in fold_cache:  # per-fold val-tail values (recorded; the OOS size uses pooled)
            if pooled_tuning is not None:
                sets_f = conformal_predict_set(
                    pooled_tuning["conformal"],
                    proba3(np.asarray(fc["p_cal_val"], dtype=float), flat_mass),
                    np.asarray(fc["kz_val"]) if mondrian else None,
                )
                act_f = _tuned_act(
                    pooled_tuning,
                    sets_f,
                    fc["p_cal_val"],
                    (
                        b_all[fc["val_pos"]]
                        if (act_rule_mode == "ev" and b_all is not None)
                        else None
                    ),
                    (
                        cost_arr_all[fc["val_pos"]]
                        if (act_rule_mode == "ev" and cost_arr_all is not None)
                        else None
                    ),
                )
            else:
                act_f = np.asarray(fc["p_cal_val"]) >= 0.5
            r_f = np.asarray(fc["ret_val"], dtype=float)[act_f]
            p_f = float(np.asarray(fc["y_val"])[act_f].mean()) if act_f.any() else None
            per_fold.append(
                half_kelly_from_val_tails(
                    r_f, p_win=p_f, kelly_frac=sizing_kelly_frac, cap_R=sizing_cap_R
                )
            )
        sizing_record = {
            **rec,
            "mode": sizing,  # requested mode — rec carries the fit
            "frac": float(sizing_frac),
            "floor_R": float(sizing_floor_R),
            "per_fold": per_fold,
            "note": "fit on the pooled purged/embargoed val tails of all folds only (never "
            "OOS); OOS size at event t uses the unit-size equity path up to t-1 (shifted); "
            "cap_R applies, min size 0",
        }
        if sizing in ("fixed", "half_kelly"):
            # OOS equity path: cumulative UNIT-size strategy R, shifted by one event
            strat_unit_all = strategy_pnl_R(oos_pos, meta["ret_R"].to_numpy(), cost)
            equity = (
                pd.Series(np.cumsum(strat_unit_all), index=X.index).shift(1).fillna(0.0).to_numpy()
            )
            oos_size = size_series(
                equity,
                mode=sizing,
                f_kelly=rec["f_kelly"],
                frac=sizing_frac,
                floor_R=sizing_floor_R,
                cap_R=sizing_cap_R,
            )
        else:
            # W40 kelly_p / conf_kelly: per-event half-Kelly from the p_cal of the event's
            # OWN fold (causal — the fold calibrator is fit on the expanding val tail
            # only). b = the fold's val payoff ratio (per_fold fit above); fallback to
            # the pooled payoff, then to b=1 (documented in docs/research/exit-sizing).
            b_pooled = rec.get("payoff_R")
            b_pooled = float(b_pooled) if b_pooled is not None and b_pooled == b_pooled else 1.0
            b_map: dict[int, float] = {}
            for fc, pf in zip(fold_cache, per_fold, strict=True):
                b_f = pf.get("payoff_R")
                b_map[int(fc["wi"])] = (
                    float(b_f) if b_f is not None and b_f == b_f and b_f > 0 else b_pooled
                )
            p_ev = np.nan_to_num(oos_proba_cal, nan=0.5)  # fold's calibrated p (causal)
            b_ev = np.array([b_map.get(int(f), b_pooled) for f in oos_fold], dtype=float)
            oos_size = kelly_p_size(p_ev, b_ev, cap_R=sizing_cap_R, conf=(sizing == "conf_kelly"))
            sizing_record = {
                **sizing_record,
                "kelly_frac": 0.5,  # half-Kelly
                "payoff_R": rec.get("payoff_R"),
                "payoff_R_per_fold": {str(k): v for k, v in b_map.items()},
                "payoff_R_fallback": b_pooled,
                "note": "W40 per-event sizing: size = clip(0.5*(p_cal - (1-p_cal)/b), 0, "
                "cap_R) with b = the event's fold val payoff ratio (pooled fallback, "
                "then 1.0); conf_kelly multiplies by 2*(p_cal-0.5) before the clip. "
                "p_cal is the fold's calibrated proba (expanding val tail only — causal); "
                "no equity path is used.",
            }
        _update_config_json(run_dir, {"sizing": sizing_record})

    # aggregate OOS metrics — the SAME act rule as per fold (per-event act flags recorded above)
    mask = oos_true >= 0
    agg_cls = classification_metrics(oos_true[mask], oos_proba_cal[mask], pos_label=1)
    strat_all = pd.Series(strategy_pnl_R(oos_pos, meta["ret_R"].to_numpy(), cost), index=X.index)
    agg_trade = trading_metrics_R(strat_all)
    # W15-a3: sized advisory aggregate (unit-size agg_trade above is the gated contract)
    oos_trading_sized = None
    if sizing != "none":
        sized_all = pd.Series(
            sized_pnl_R(oos_pos[mask], meta["ret_R"].to_numpy()[mask], oos_size[mask], cost),
            index=X.index[mask],
        )
        oos_trading_sized = trading_metrics_R(sized_all)
    cover_agg = float(np.nanmean(oos_cover[mask])) if mask.any() else float("nan")
    # week-7 (ROUND8): pooled OOS coverage PER KILLZONE (Mondrian audit) + pooled
    # (positional — W19 pooled frames have a duplicate index, ADR-0014)
    kz_all = killzone_array_pos(meta, np.arange(len(X)))
    cover_per_kz: dict[str, float] = {}
    if mask.any():
        for kz in np.unique(kz_all[mask]):
            mm = mask & (kz_all == kz)
            cover_per_kz[str(kz)] = float(np.nanmean(oos_cover[mm])) if mm.any() else float("nan")
    # W11 (w11-coverage): coverage-BY-YEAR regime-drift diagnostics (pooled + per killzone)
    cover_by_year: dict[str, float] = {}
    cover_kz_year: dict[str, dict] = {}
    if mask.any():
        cover_by_year = coverage_by_year(X.index[mask], oos_cover[mask])
        cover_kz_year = coverage_by_group_year(X.index[mask], oos_cover[mask], kz_all[mask])
    sum_fold_n_act = int(sum(r["n_act"] for r in fold_rows))
    # per-killzone PR-AUC
    per_kz = {}
    kz_col = "killzone" if "killzone" in meta.columns else None
    kz_groups: dict[str, np.ndarray] = {}
    if kz_col is not None:
        kz_groups = {k: (meta[kz_col].to_numpy() == k) for k in ("SB_London", "SB_AM", "SB_PM")}
    else:
        kz_groups = {
            kz: (meta[kz].to_numpy() == 1)
            for kz in ["SB_London", "SB_AM", "SB_PM"]
            if kz in meta.columns
        }
    for kz, m in kz_groups.items():
        mm = m & mask
        if mm.sum() > 30:
            per_kz[kz] = classification_metrics(oos_true[mm], oos_proba_cal[mm], pos_label=1)
    metrics = {
        "n_events": int(len(X)),
        "n_features": int(X.shape[1]),
        "n_folds": len(fold_rows),
        "oos_classification": agg_cls,
        "oos_trading": agg_trade,
        # W15-a3 (ADR-0011): sizing record + sized advisory trading metrics (unit-size
        # "oos_trading" above stays the gated contract; None when sizing="none")
        "sizing": sizing_record,
        "oos_trading_sized": oos_trading_sized,
        "per_killzone": per_kz,
        "act_rule": "conformal singleton {win} AND p_cal >= p_thresh; (alpha, p_thresh) tuned on "
        f"the POOLED purged/embargoed val tails of all folds (tune_mode={tune_mode!r}); "
        "identical per fold and in the aggregate"
        + (
            "; W44 EV act rule: act iff p_cal*b_e*ev_mult > (1-p_cal)+cost_R with b_e = "
            f"min(dist_dol_R, tp_r={ev_tp_r_eff}) and cost_R the per-(symbol,killzone) cost "
            f"(source {ev_cost_src}), ev_mult={pooled_tuning.get('ev_mult') if pooled_tuning else None}"
            if act_rule_mode == "ev"
            else ""
        )
        + (
            "; week-7 Mondrian: conformal quantiles are PER KILLZONE on the pooled val tails"
            + (
                f"; W11: per-killzone alpha_eff = max(alpha - margin, {ALPHA_EFF_MIN}) "
                + ("+ ACI over the pooled val tail" if adaptive_conformal else "")
                if mondrian
                else ""
            )
            if mondrian
            else "; pooled (non-Mondrian) conformal quantile"
        ),
        # week-5 (ROUND6): tuning record + coverage per fold (in folds[].coverage) and pooled
        "tuning": (
            {
                "mode": "pooled",
                "alpha": pooled_tuning["alpha"],
                "p_thresh": pooled_tuning["p_thresh"],
                "n_val_pooled": pooled_tuning["n_val"],
                "val_act_rate": pooled_tuning["act_rate"],
                "val_n_act": pooled_tuning["n_act"],
                "val_coverage": pooled_tuning["coverage"],
                "val_net_R": pooled_tuning["net_R"],
                "constraints_met": pooled_tuning["constraints_met"],
                "min_act_rate": min_act_rate,
                "coverage_band": list(coverage_band),
                "flat_mass": flat_mass,
                # week-7 (ROUND8): Mondrian per-killzone quantiles + alpha-grid extension
                "mondrian": pooled_tuning["mondrian"],
                "min_group_cal": pooled_tuning["min_group_cal"],
                "val_coverage_per_group": pooled_tuning["coverage_per_group"],
                "groups_n_cal": pooled_tuning["groups_n_cal"],
                "alpha_grid_extended": pooled_tuning["alpha_grid_extended"],
                "alpha_grid_max": pooled_tuning["alpha_grid_max"],
                # W11 (w11-coverage): per-killzone alpha margin + ACI record
                "alpha_margin": pooled_tuning["alpha_margin"],
                "alpha_eff_per_killzone": pooled_tuning["alpha_eff_per_killzone"],
                "coverage_band_effective": pooled_tuning["coverage_band_effective"],
                "alpha_eff_min": pooled_tuning["alpha_eff_min"],
                # W43 (per-kz alpha): requested per-killzone base-alpha override ({} = pre-W43)
                "alpha_kz": pooled_tuning.get("alpha_kz", {}),
                "adaptive_conformal": pooled_tuning["adaptive_conformal"],
                "aci": pooled_tuning["aci"],
                # W44: act-rule mode + EV multiplier (threshold mode: "threshold"/None)
                "act_rule": pooled_tuning.get("act_rule", "threshold"),
                "ev_mult": pooled_tuning.get("ev_mult"),
                # W47: conformal set-construction mode + selected raps combo + grids
                "conformal_mode": pooled_tuning.get("conformal_mode", "threshold"),
                "raps_k_reg": pooled_tuning.get("raps_k_reg"),
                "raps_lambda": pooled_tuning.get("raps_lambda"),
                "raps_k_reg_grid": pooled_tuning.get("raps_k_reg_grid"),
                "raps_lambda_grid": pooled_tuning.get("raps_lambda_grid"),
                "conformal_seed": pooled_tuning.get("conformal_seed"),
                "grid": pooled_tuning["grid"],
            }
            if pooled_tuning is not None
            else {"mode": "per_fold", "mondrian": mondrian}
        ),
        # week-7 (ROUND8): calibrator method record (expanding val tail; auto = val Brier)
        "calibration": {
            "requested": cal_method,
            "tail": "val_expanding",
            "selected_counts": cal_method_counts,
        },
        "oos_conformal_coverage": cover_agg,
        "conformal_coverage_oos": cover_agg,  # gate key (scripts/eval_gate.py #11)
        "conformal_coverage_oos_per_killzone": cover_per_kz,  # week-7 Mondrian audit
        # W11 (w11-coverage): regime-drift diagnostics — coverage by calendar year
        "conformal_coverage_oos_by_year": cover_by_year,
        "conformal_coverage_oos_per_killzone_by_year": cover_kz_year,
        "conformal_alpha_eff_per_killzone": (
            pooled_tuning["alpha_eff_per_killzone"] if pooled_tuning is not None else {}
        ),
        # W43 (per-kz alpha): requested per-killzone base-alpha override ({} = pre-W43);
        # the effective (post-margin) per-kz alpha actually used is in
        # conformal_alpha_eff_per_killzone above
        "conformal_alpha_kz": (
            {k: float(v) for k, v in pooled_tuning.get("alpha_kz", {}).items()}
            if pooled_tuning is not None
            else {}
        ),
        # W47 (audit Q5): conformal set-construction mode used for the OOS sets
        # ("threshold" = pre-W47 byte-identical); the advisor object itself also
        # carries conformal_mode/raps_k_reg/raps_lambda/conformal_seed
        "conformal_mode": (
            pooled_tuning.get("conformal_mode", "threshold") if pooled_tuning is not None else "threshold"
        ),
        "raps_k_reg": (pooled_tuning.get("raps_k_reg") if pooled_tuning is not None else None),
        "raps_lambda": (pooled_tuning.get("raps_lambda") if pooled_tuning is not None else None),
        # week-6 (ROUND7): GBM mini-grid record + constant-model detector summary
        "lgbm_tuning": lgbm_tuning_record,
        "oos_proba_nunique": int(np.unique(oos_proba_raw[mask]).size) if mask.any() else 0,
        "n_constant_folds": n_constant_folds,
        "constant_model_folds": [r["fold"] for r in fold_rows if r["constant_model"]],
        "coverage_folds_mean": (
            float(np.mean([r["coverage"] for r in fold_rows])) if fold_rows else float("nan")
        ),
        "oos_reliability": reliability_curve(oos_true[mask], oos_proba_cal[mask]),
        "cal_brier_val_heldout_mean": (
            float(np.mean([r["cal_brier"] for r in fold_rows])) if fold_rows else float("nan")
        ),
        "acted_rule": {
            "n_trades": int(oos_act.sum()),
            "act_rate": float(oos_act[mask].mean()) if mask.any() else 0.0,
            "n_events_oos": int(mask.sum()),
            "sum_fold_n_act": sum_fold_n_act,
            # W39 (meta-labeling act rule v2): the act rule is now
            # "primary act & meta gate" — n_trades/act_rate above are the GATED
            # (final) values; the primary-only counts are recorded alongside
            "rule": (
                "conformal singleton {win} AND p_cal >= p_thresh AND meta_p >= meta_tau"
                if meta_model is not None
                else (
                    "W44 EV: p_cal*b_e*ev_mult > (1-p_cal)+cost_R (b_e = min(dist_dol_R, tp_r), "
                    "cost_R per-symbol per-kz cost model)"
                    if act_rule_mode == "ev"
                    else "conformal singleton {win} AND p_cal >= p_thresh"
                )
            ),
            # W44: act-rule mode + EV knobs on the acted-rule record
            "act_rule_mode": act_rule_mode,
            "ev_mult": (
                pooled_tuning.get("ev_mult") if pooled_tuning is not None else None
            ),
            "ev_tp_r": ev_tp_r_eff if act_rule_mode == "ev" else None,
            "n_trades_primary": int(oos_act_primary.sum()),
            "act_rate_primary": float(oos_act_primary[mask].mean()) if mask.any() else 0.0,
            # exact identity when test windows are disjoint (step == test_size); with
            # overlapping windows the aggregate counts each event once (last writer
            # wins) while folds double-count it — documented in docs/evaluation.md
            "aggregate_equals_sum_folds": bool(int(oos_act.sum()) == sum_fold_n_act),
            # W43 (per-kz alpha audit): per-killzone acted n at the EFFECTIVE alpha
            # (post-margin, from the selected Mondrian advisor) — the same n the gate's
            # --oos recompute and gate v4's INSUFFICIENT verdict (V4_MIN_N_KZ) key on
            "per_killzone": {
                kz: {
                    "n_events_oos": int((m & mask).sum()),
                    "n_acted": int((m & mask & oos_act).sum()),
                    "alpha_eff": (
                        pooled_tuning["alpha_eff_per_killzone"].get(kz)
                        if pooled_tuning is not None
                        else None
                    ),
                }
                for kz, m in kz_groups.items()
            },
        },
        "mean_act_rate": float(np.mean([r["act_rate"] for r in fold_rows])) if fold_rows else 0.0,
        "n_acted_trades": int(oos_act.sum()),
        # W39 (meta-labeling): val-fit record + OOS gate stats (meta fit is pooled-val
        # only; the OOS block counts how many primary acts the meta gate kept/dropped)
        "meta_labeling": (
            {
                **meta_record,
                "oos": {
                    "n_act_primary": int(oos_act_primary.sum()),
                    "n_act": int(oos_act.sum()),
                    "n_dropped_by_meta": int((oos_act_primary & ~oos_act).sum()),
                    "act_rate": float(oos_act[mask].mean()) if mask.any() else 0.0,
                    "act_rate_primary": float(oos_act_primary[mask].mean()) if mask.any() else 0.0,
                },
            }
            if meta_record is not None
            else {"enabled": False}
        ),
        "embargo_bars": embargo_bars,
        # W46: hmm_ regime group + seed-bag ensemble records
        "hmm_regimes": hmm_regimes,
        "seed_bag": seed_bag,
        "dataset_revision": dataset_revision_full,
        "folds": fold_rows,
        "dsr": deflated_sharpe(
            agg_trade.get("sharpe_per_trade", 0.0),
            n_trials=max(len(fold_rows), 1),
            skew=0.0,
            kurt=3.0,
            n_obs=max(agg_trade.get("n_trades", 1), 1),
        ),
        "base_rate_win": float((meta["label"] == 1).mean()) if len(meta) else None,
    }
    save_run_artifact(run_dir, "metrics.json", metrics)
    # per-event OOS prediction frame (auditability — review model-eval Q3.5)
    oos_df = pd.DataFrame(
        {
            "y": np.where(mask, oos_true, np.nan),
            "proba_raw": oos_proba_raw,
            "proba_cal": oos_proba_cal,
            "act": oos_act,
            # W39: the primary act flag before the meta gate (audit: what the meta
            # gate dropped); "act" stays the FINAL gated rule the gate prices
            "act_primary": oos_act_primary,
            "pos": oos_pos,
            "conformal_covered": oos_cover,
            "fold": oos_fold,
            "direction": meta["direction"],
            "ret_R": meta["ret_R"],
            "killzone": meta["killzone"] if "killzone" in meta.columns else "",
        },
        index=X.index,
    )
    if "symbol" in meta.columns:
        # W19 (ADR-0014): pooled runs carry the symbol per OOS row — the gate's --oos
        # recompute prices each row at cost_model_pool[symbol][killzone]. Single-symbol
        # runs have no symbol column here, so their oos parquet is unchanged.
        oos_df["symbol"] = meta["symbol"].to_numpy()
    if sizing != "none":
        # W15-a3: the OOS size column (equity path shifted for fixed/half_kelly; for the
        # W40 kelly_p/conf_kelly modes it is the per-event fold-p_cal half-Kelly — both
        # causal) lets scripts/eval_gate.py --oos recompute the sized series with pos*size
        oos_df["size"] = oos_size
    save_run_artifact(run_dir, "oos_predictions.parquet", oos_df[mask])
    import joblib

    # W35 (ADR-0010 follow-up): ship the FULL advisor bundle, not just the GBMs — the
    # published model.pkl must be self-contained for advise_bars (previously only
    # {models, feature_cols}, so the calibrator/conformal/act threshold had to be
    # reconstructed from run artifacts, see transfer-zero-shot note). Calibrator =
    # the LAST fold's expanding-tail calibrator (the largest held-out tail); conformal
    # + (alpha, p_thresh) = the pooled val-tail tuning. Dict calibrators (cal_mondrian)
    # are supported by advisor.py's apply_group_calibrators path.
    bundle = {
        "models": models,
        "feature_cols": list(X.columns),
        "calibrator": fold_cache[-1]["calibrator"] if fold_cache else None,
        "conformal": pooled_tuning["conformal"] if pooled_tuning else None,
        "p_thresh": (
            float(pooled_tuning["p_thresh"])
            if (pooled_tuning and pooled_tuning["p_thresh"] is not None)
            else (0.5 if not pooled_tuning else None)  # W44 ev mode: p_thresh unused (None)
        ),
        "p_thresh_per_group": (pooled_tuning.get("p_thresh_per_group") or {})
        if pooled_tuning
        else {},
        "alpha": float(pooled_tuning["alpha"]) if pooled_tuning else None,
        "flat_mass": float(flat_mass),
        "cal_mondrian": bool(cal_mondrian),
        "per_kz_models": bool(per_kz_models),  # W35: models may be PerKillzoneGBMs
        # W39 (meta-labeling act rule v2): the meta model + its feature contract, so
        # advisor.py's advise_bars applies the SAME gate after the act rule
        "meta_model": meta_model,  # None when meta_label=False
        "meta_feature_cols": list(META_FEATURE_COLS),
        "meta_tau": float(meta_tau),
        "cost": float(cost),  # per-event cost_R feature value for the meta gate
        # W44: EV act rule bundle keys (advisor.py applies the same rule in bar mode)
        "act_rule_mode": act_rule_mode,
        "ev_mult": (
            float(pooled_tuning["ev_mult"])
            if (pooled_tuning is not None and pooled_tuning.get("ev_mult") is not None)
            else None
        ),
        "ev_tp_r": ev_tp_r_eff if act_rule_mode == "ev" else None,
        "ev_cost_model": (
            _load_cost_model_json(paths, cfg.data.symbol, pooled=("symbol" in meta.columns))
            if act_rule_mode == "ev"
            else None
        ),
        "ev_payoff_cols": ("dist_dol_buy_R", "dist_dol_sell_R"),
        # W46: only present when the knobs are ON, so a default (hmm_regimes=0,
        # seed_bag=1) bundle is key-identical to pre-W46
        **({"hmm_regimes": hmm_regimes} if hmm_regimes else {}),
        **({"seed_bag": seed_bag, "seed_bag_models": {str(fc["wi"]): fc["models_b"] for fc in fold_cache}}
           if seed_bag > 1 else {}),
        # W47: only present when the conformal mode is NOT the default threshold,
        # so a default bundle is key-identical to pre-W47 (the advisor object in
        # "conformal" carries the mode either way)
        **({"conformal_mode": conformal_mode} if conformal_mode != "threshold" else {}),
        **({"raps_k_reg": pooled_tuning["raps_k_reg"], "raps_lambda": pooled_tuning["raps_lambda"]}
           if (conformal_mode == "raps" and pooled_tuning is not None) else {}),
        **({"conformal_seed": c_seed} if conformal_mode != "threshold" else {}),
        "run_id": run_id,
        "exp": exp,
    }
    (paths.models / exp).mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, paths.models / exp / "model.pkl")
    return {"run_id": run_id, "metrics": metrics}
