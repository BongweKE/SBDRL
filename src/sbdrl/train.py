"""Week-5 training: LightGBM win-probability classifier on confluence events under
anchored walk-forward WITH EMBARGO + purged/embargoed folds, honest (held-out)
calibration + conformal, ONE act rule whose (alpha, p_thresh) is tuned on the
POOLED purged/embargoed val tails of all folds, and sign-correct cost-aware trading
metrics. ADR-0002, ADR-0005, ADR-0007 (+2026-12-16 amendment), ADR-0009.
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
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from sbdrl.config import Config, Paths
from sbdrl.eval.metrics import (
    classification_metrics,
    deflated_sharpe,
    reliability_curve,
    trading_metrics_R,
)
from sbdrl.eval.walkforward import anchored_walk_forward, purged_embargoed_folds
from sbdrl.models.calibration import (
    ConformalAdvisor,
    apply_calibrator,
    fit_calibrator,
    proba3,
    set_coverage,
)
from sbdrl.models.checkpoint import append_metrics, save_checkpoint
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
}
HTF_LEVEL_SUFFIXES = ("open", "high", "low", "close")

# Week-5 (ROUND6 item 2): week-4 defaults (num_leaves=31, lgbm-default min_data_in_leaf=20,
# no subsampling) were overconfident at n=858 (Brier 0.264 > base-rate 0.240, ECE 0.142),
# so the DEFAULTS are strongly regularized. Ablate per run with
# train_advisor(lgbm_params={"num_leaves": 31, "min_data_in_leaf": 20, ...}) — the
# effective params are recorded in runs/<run_id>/config.json under "lgbm_params".
DEFAULT_LGBM_PARAMS: dict[str, Any] = {
    "objective": "binary",
    "learning_rate": 0.05,
    "n_estimators": 400,
    "num_leaves": 15,  # was 31
    "min_data_in_leaf": 50,  # was lgbm default 20
    "feature_fraction": 0.8,  # column subsampling per tree
    "bagging_fraction": 0.8,  # row subsampling ...
    "bagging_freq": 1,  # ... every iteration
    "class_weight": "balanced",
}

# Index of the "win" class (+1) in the 3-class conformal matrix [loss, flat, win].
WIN_CLASS_IDX = 2


def select_feature_cols(
    df: pd.DataFrame, htf_timeframes: tuple[str, ...] = ("15min", "1h", "4h", "1D")
) -> list[str]:
    """Numeric feature columns, dropping exact-name price levels (incl. HTF OHLC levels)."""
    drop = set(DROP_COLS)
    for tf in htf_timeframes:
        for s in HTF_LEVEL_SUFFIXES:
            drop.add(f"htf_{tf}_{s}")
    return [c for c in df.columns if c not in drop and pd.api.types.is_numeric_dtype(df[c])]


def strategy_pnl_R(pos: np.ndarray, ret_R: np.ndarray, cost: float) -> np.ndarray:
    """Per-event strategy P&L in R. SIGN FIX (ROUND5 P0-2): ``ret_R`` is ALREADY
    trade-signed (+2 on a winning long, -1 on a losing long, +2 on a winning SHORT,
    -1 on a losing short), so it must NOT be multiplied by ``pos`` again — ``pos`` only
    gates whether the trade is taken. Cost is charged per traded event: cost * |pos|.
    """
    pos = np.asarray(pos, dtype=float)
    ret_R = np.asarray(ret_R, dtype=float)
    return np.where(pos != 0, ret_R, 0.0) - cost * np.abs(pos)


def _proba3(p: np.ndarray, flat_mass: float = 0.0) -> np.ndarray:
    """3-class proba matrix [p_loss, p_flat, p_win] over classes [-1, 0, 1].

    Week-5: the flat-class mass is the explicit ``flat_mass`` knob (default 0.0) — the
    old silent ``1e-6`` is gone (see models/calibration.py::proba3, ROUND6 item 4).
    """
    return proba3(p, flat_mass=flat_mass)


def act_rule(sets: np.ndarray, p_cal: np.ndarray, p_thresh: float) -> np.ndarray:
    """THE one act rule, used identically per fold, for pooled tuning, and in the
    aggregate: act iff the conformal set is the singleton {win} AND p_cal >= p_thresh.

    (With the default flat_mass=0.0 the flat class never enters a set, so "singleton"
    already implies {win} or {loss}; requiring the singleton to be {win} keeps the
    rule exact when flat_mass > 0.)
    """
    sets = np.asarray(sets)
    return (sets.sum(axis=1) == 1) & (sets[:, WIN_CLASS_IDX] == 1) & (np.asarray(p_cal) >= p_thresh)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_event_dataset(
    features_path: Path, labels_path: Path
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    feats = pd.read_parquet(features_path)
    labels = pd.read_parquet(labels_path)
    ev_idx = labels.index.intersection(feats.index)
    X = feats.loc[ev_idx, select_feature_cols(feats)]
    # TARGET = triple-barrier OUTCOME (win=+1 label), NOT the event direction — predicting direction
    # is trivial (the detectors encode it) and leaks. We predict P(win | confluence event).
    y = (labels.loc[ev_idx, "label"] == 1).astype(int)  # 1 = winning trade, 0 = losing
    meta_cols = [
        c
        for c in ["direction", "label", "ret_R", "mfe_R", "mae_R", "bars_held", "killzone"]
        if c in labels.columns
    ]
    meta = labels.loc[ev_idx, meta_cols].copy()
    # killzone of each event
    for kz in ["SB_London", "SB_AM", "SB_PM"]:
        if kz in feats.columns:
            meta[kz] = feats.loc[ev_idx, kz]
    return X, y, meta


def _fit_lgbm(Xtr: pd.DataFrame, ytr: pd.Series, seed: int = 42, **overrides: Any):
    """Fit the GBM with the week-5 regularized DEFAULT_LGBM_PARAMS; ``overrides``
    (train_advisor kwarg ``lgbm_params``) ablate individual knobs (e.g. back to
    num_leaves=31 for a week-4 comparison run)."""
    import lightgbm as lgb

    params: dict[str, Any] = {**DEFAULT_LGBM_PARAMS, "random_state": seed, "verbose": -1}
    params.update(overrides)
    return lgb.LGBMClassifier(**params).fit(Xtr, ytr)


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
    """
    p_cal = np.asarray(p_cal, dtype=float)
    y = np.asarray(y)
    ret_R = np.asarray(ret_R, dtype=float)
    y3 = np.where(y == 1, 1, -1)
    n = len(y3)
    if n == 0:
        raise ValueError("tune_act_rule needs a non-empty val tail")
    candidates: list[dict] = []
    for alpha in alpha_grid:
        conf = ConformalAdvisor(alpha=float(alpha), flat_mass=float(flat_mass)).fit(
            proba3(p_cal, flat_mass), y3
        )
        sets = conf.predict_set(proba3(p_cal, flat_mass))
        cov = set_coverage(y3, sets)
        for p_th in p_thresh_grid:
            act = act_rule(sets, p_cal, float(p_th))
            n_act = int(act.sum())
            act_rate = n_act / n if n else 0.0
            net = float(np.sum(strategy_pnl_R(np.where(act, 1.0, 0.0), ret_R, cost)))
            feasible = (act_rate >= min_act_rate) and (coverage_band[0] <= cov <= coverage_band[1])
            candidates.append(
                {
                    "alpha": float(alpha),
                    "p_thresh": float(p_th),
                    "n_act": n_act,
                    "act_rate": float(act_rate),
                    "coverage": float(cov),
                    "net_R": net,
                    "feasible": bool(feasible),
                    "conformal": conf,
                }
            )
    pool = [c for c in candidates if c["feasible"]] or candidates
    best = max(pool, key=lambda c: (c["net_R"], -c["n_act"]))
    return {
        "alpha": best["alpha"],
        "p_thresh": best["p_thresh"],
        "conformal": best["conformal"],
        "n_val": int(n),
        "act_rate": best["act_rate"],
        "n_act": best["n_act"],
        "coverage": best["coverage"],
        "net_R": best["net_R"],
        "constraints_met": bool([c for c in candidates if c["feasible"]]),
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
    min_act_rate: float = 0.10,  # feasibility floor: val act_rate >= 10% of events
    coverage_band: tuple[float, float] = (0.85, 0.95),  # OOS conformal coverage target
    flat_mass: float = 0.0,  # ROUND6 item 4: explicit flat-class mass (was silent 1e-6)
    cal_method: str = "isotonic",  # calibrator fit on the held-out val tail only
    lgbm_params: dict[str, Any] | None = None,  # ablation overrides for DEFAULT_LGBM_PARAMS
    seed: int = 42,
    min_train_events: int = 50,
    resume: bool = False,
    run_id: str = "",
    dataset_revision: str | None = None,
) -> dict:
    if tune_mode not in ("pooled", "per_fold"):
        raise ValueError(f"tune_mode must be 'pooled' or 'per_fold', got {tune_mode!r}")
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

    X, y, meta = load_event_dataset(features_path, labels_path)
    idx = X.index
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
            "lgbm_params": {k: v for k, v in lgbm_effective.items()},
            "seed": seed,
            "act_rule": "conformal singleton {win} AND p_cal >= p_thresh; (alpha, p_thresh) "
            "tuned on the POOLED purged/embargoed val tails of all folds (tune_mode='pooled'; "
            "'per_fold' keeps the week-4 behavior); identical per fold and in the aggregate",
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
    # ---- pass 1: per-window model fit on the purged fit part + held-out val tail ----
    fold_cache: list[dict] = []
    for wi, w in enumerate(windows):
        tr_mask = (idx >= w.train_start) & (idx < w.train_end)
        te_mask = (idx >= w.test_start) & (idx < w.test_end)
        Xtr, ytr = X[tr_mask], y[tr_mask]
        Xte, yte = X[te_mask], y[te_mask]
        if len(Xtr) < min_train_events or len(Xte) == 0:
            continue
        # purged/embargoed split inside train: last fold's TEST part = held-out val tail
        folds = purged_embargoed_folds(
            len(Xtr),
            k=val_folds,
            embargo=fold_embargo if fold_embargo is not None else embargo_bars,
        )
        fit_idx, val_idx = folds[-1]
        if len(fit_idx) < 5 or len(val_idx) < 3:
            continue
        # fit the model on the purged fit part ONLY (not on the val tail)
        model = _fit_lgbm(Xtr.iloc[fit_idx], ytr.iloc[fit_idx], seed=seed, **(lgbm_params or {}))
        proba_val = model.predict_proba(Xtr.iloc[val_idx])[:, 1]
        y_val = ytr.iloc[val_idx].to_numpy()
        ret_val = meta.loc[Xtr.iloc[val_idx].index, "ret_R"].to_numpy()
        # honest calibration: calibrator fit on the HELD-OUT val tail (never on fit data)
        calibrator = fit_calibrator(y_val, proba_val, method=cal_method)
        p_cal_val = apply_calibrator(calibrator, proba_val)
        cal_brier = float(np.mean((p_cal_val - y_val) ** 2))  # held-out (from the model) Brier
        proba_te = model.predict_proba(Xte)[:, 1]
        fold_cache.append(
            {
                "wi": wi,
                "w": w,
                "model": model,
                "calibrator": calibrator,
                "te_pos": np.where(te_mask)[0],
                "Xte_index": Xte.index,
                "proba_te": proba_te,
                "yte": yte.to_numpy(),
                "ret_te": meta.loc[Xte.index, "ret_R"].to_numpy(),
                "dir_te": meta.loc[Xte.index, "direction"].to_numpy(),
                "p_cal_val": p_cal_val,
                "y_val": y_val,
                "ret_val": ret_val,
                "cal_brier": cal_brier,
            }
        )

    # ---- pooled tuning of (alpha, p_thresh): ONE pair for the whole run (ROUND6 item 1) ----
    pooled_tuning: dict | None = None
    if tune_mode == "pooled":
        if not fold_cache:
            raise ValueError("tune_mode='pooled' but no usable WFO fold was built")
        p_pool = np.concatenate([fc["p_cal_val"] for fc in fold_cache])
        y_pool = np.concatenate([fc["y_val"] for fc in fold_cache])
        ret_pool = np.concatenate([fc["ret_val"] for fc in fold_cache])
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
        )
        # record the chosen (alpha, p_thresh) in config.json (ROUND6: one pair, recorded)
        cfg_path = run_dir / "config.json"
        import json

        cfg_json = json.loads(cfg_path.read_text())
        cfg_json["tuned_alpha"] = pooled_tuning["alpha"]
        cfg_json["tuned_p_thresh"] = pooled_tuning["p_thresh"]
        cfg_json["tuning"] = {
            k: v for k, v in pooled_tuning.items() if k not in ("conformal", "grid")
        }
        cfg_json["tuning"]["grid"] = pooled_tuning["grid"]
        cfg_path.write_text(json.dumps(cfg_json, indent=2, default=str))

    # ---- pass 2: apply the ONE act rule per fold, record OOS per-event flags ----
    fold_rows = []
    oos_true = np.full(len(X), -1)
    oos_proba_raw = np.full(len(X), np.nan)
    oos_proba_cal = np.full(len(X), np.nan)
    oos_act = np.zeros(len(X), dtype=bool)
    oos_pos = np.zeros(len(X), dtype=float)
    oos_cover = np.full(len(X), np.nan)
    oos_fold = np.full(len(X), -1)
    models = []
    for fc in fold_cache:
        wi, w = fc["wi"], fc["w"]
        models.append(fc["model"])
        p_cal_te = apply_calibrator(fc["calibrator"], fc["proba_te"])
        if tune_mode == "pooled":
            assert pooled_tuning is not None  # set above when tune_mode == "pooled"
            conformal = pooled_tuning["conformal"]
            alpha_c = pooled_tuning["alpha"]
            p_th_c = pooled_tuning["p_thresh"]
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
            )
            conformal = t["conformal"]
            alpha_c = t["alpha"]
            p_th_c = t["p_thresh"]
        # the SAME calibrated proba everywhere: conformal set, act threshold, reported metrics
        sets_te = conformal.predict_set(proba3(p_cal_te, flat_mass))
        act = act_rule(sets_te, p_cal_te, p_th_c)  # THE act rule (per fold)
        # OOS conformal coverage: is the true class inside the predicted set?
        yte_arr = fc["yte"]
        y3_te = np.where(yte_arr == 1, 1, -1)
        cls_idx = np.array([{-1: 0, 0: 1, 1: 2}[int(v)] for v in y3_te])
        cover_te = sets_te[np.arange(len(y3_te)), cls_idx].astype(float)
        coverage = float(np.mean(cover_te)) if len(cover_te) else float("nan")
        # record OOS
        te_pos = fc["te_pos"]
        oos_true[te_pos] = yte_arr
        oos_proba_raw[te_pos] = fc["proba_te"]
        oos_proba_cal[te_pos] = p_cal_te  # last writer wins on overlapping windows (documented)
        oos_act[te_pos] = act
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
        row = {
            "fold": wi,
            "train": [str(w.train_start), str(w.train_end)],
            "test": [str(w.test_start), str(w.test_end)],
            "embargo_gap": str(w.test_start - w.train_end),
            "n_test": int(len(yte_arr)),
            "alpha": alpha_c,
            "p_thresh": p_th_c,
            "act_rate": float(act.mean()),
            "n_act": int(act.sum()),
            "coverage": coverage,
            **cm,
            **tm,
            "cal_brier": fc["cal_brier"],  # honest: computed on the held-out val tail
            "cal_brier_scope": "val_heldout",
        }
        fold_rows.append(row)
        append_metrics(run_dir, row)
        save_checkpoint(
            paths.models,
            exp,
            {"exp": exp, "fold": wi, "n_folds": len(windows), "models": len(models)},
        )

    # aggregate OOS metrics — the SAME act rule as per fold (per-event act flags recorded above)
    mask = oos_true >= 0
    agg_cls = classification_metrics(oos_true[mask], oos_proba_cal[mask], pos_label=1)
    strat_all = pd.Series(strategy_pnl_R(oos_pos, meta["ret_R"].to_numpy(), cost), index=X.index)
    agg_trade = trading_metrics_R(strat_all)
    cover_agg = float(np.nanmean(oos_cover[mask])) if mask.any() else float("nan")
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
        "per_killzone": per_kz,
        "act_rule": "conformal singleton {win} AND p_cal >= p_thresh; (alpha, p_thresh) tuned on "
        f"the POOLED purged/embargoed val tails of all folds (tune_mode={tune_mode!r}); "
        "identical per fold and in the aggregate",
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
                "grid": pooled_tuning["grid"],
            }
            if pooled_tuning is not None
            else {"mode": "per_fold"}
        ),
        "oos_conformal_coverage": cover_agg,
        "conformal_coverage_oos": cover_agg,  # gate key (scripts/eval_gate.py #11)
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
            # exact identity when test windows are disjoint (step == test_size); with
            # overlapping windows the aggregate counts each event once (last writer
            # wins) while folds double-count it — documented in docs/evaluation.md
            "aggregate_equals_sum_folds": bool(int(oos_act.sum()) == sum_fold_n_act),
        },
        "mean_act_rate": float(np.mean([r["act_rate"] for r in fold_rows])) if fold_rows else 0.0,
        "n_acted_trades": int(oos_act.sum()),
        "embargo_bars": embargo_bars,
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
            "pos": oos_pos,
            "conformal_covered": oos_cover,
            "fold": oos_fold,
            "direction": meta["direction"],
            "ret_R": meta["ret_R"],
            "killzone": meta["killzone"] if "killzone" in meta.columns else "",
        },
        index=X.index,
    )
    save_run_artifact(run_dir, "oos_predictions.parquet", oos_df[mask])
    import joblib

    (paths.models / exp).mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"models": models, "feature_cols": list(X.columns)}, paths.models / exp / "model.pkl"
    )
    return {"run_id": run_id, "metrics": metrics}
