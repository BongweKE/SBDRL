"""Week-4 training: LightGBM win-probability classifier on confluence events under
anchored walk-forward WITH EMBARGO + purged/embargoed folds, honest (held-out)
calibration + conformal, one unified act rule tuned per fold on a purged validation
tail, and sign-correct cost-aware trading metrics. ADR-0002, ADR-0005, ADR-0007, ADR-0009.
CPU is fine for the baseline (few thousand events).

ROUND5 P0 fixes implemented here (see ADR-0009):
- sign bug: ret_R is already trade-signed, so per-trade P&L is NOT multiplied by pos
  (strategy_pnl_R); short trades were double-flipped before (payoff_ratio 0.967 -> 2.0).
- one act rule everywhere: conformal singleton AND p_cal >= p_thresh, per fold AND in
  the aggregate; (alpha, p_thresh) tuned on a purged/embargoed validation tail of each
  train fold (objective: cost-aware net R on that tail).
- isotonic + conformal quantile are fit on that same HELD-OUT tail (never on the model's
  own fit data), and the calibrated proba is used for the conformal set, the act
  threshold and the reported OOS metrics; OOS conformal coverage is recorded.
- exact-name feature drops (DROP_COLS) so range_atr_ratio survives (was killed by the
  "atr" substring drop).
- embargo between train_end and test_start = label vertical horizon (config-driven).
- dataset revision + data hash recorded in runs/<run_id>/config.json; OOS per-event
  predictions saved to artifacts/oos_predictions.parquet.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np
import pandas as pd

from sbdrl.config import Config, Paths
from sbdrl.eval.metrics import (
    classification_metrics,
    deflated_sharpe,
    trading_metrics_R,
)
from sbdrl.eval.walkforward import anchored_walk_forward, purged_embargoed_folds
from sbdrl.models.calibration import ConformalAdvisor, apply_calibrator, fit_calibrator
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


def _proba3(p: np.ndarray) -> np.ndarray:
    """3-class proba matrix [p_short, p_flat, p_long] over classes [-1, 0, 1]."""
    p = np.asarray(p, dtype=float)
    return np.stack([1 - p, np.full_like(p, 1e-6), p], axis=1)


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


def _fit_lgbm(Xtr: pd.DataFrame, ytr: pd.Series, seed: int = 42):
    import lightgbm as lgb

    return lgb.LGBMClassifier(
        objective="binary",
        learning_rate=0.05,
        num_leaves=31,
        n_estimators=400,
        class_weight="balanced",
        random_state=seed,
        verbose=-1,
    ).fit(Xtr, ytr)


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
    min_train_events: int = 50,
    resume: bool = False,
    run_id: str = "",
    dataset_revision: str | None = None,
) -> dict:
    if embargo_bars is None:
        embargo_bars = cfg.walkforward.embargo_bars  # default = label vertical horizon
    if not alpha_grid:
        alpha_grid = (conformal_alpha,)
    if dataset_revision is None:
        dataset_revision = os.environ.get("SBDRL_DATASET_REVISION", cfg.data.hf_revision)
    dataset_revision_full = f"{cfg.data.hf_repo_id}@{dataset_revision}"
    data_hash = {
        "features_sha256": _sha256_file(features_path),
        "labels_sha256": _sha256_file(labels_path),
    }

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
            "act_rule": "conformal singleton AND p_cal >= p_thresh (tuned per fold on the "
            "purged/embargoed val tail); identical per fold and in the aggregate",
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
    fold_rows = []
    oos_true = np.full(len(X), -1)
    oos_proba_raw = np.full(len(X), np.nan)
    oos_proba_cal = np.full(len(X), np.nan)
    oos_act = np.zeros(len(X), dtype=bool)
    oos_pos = np.zeros(len(X), dtype=float)
    oos_cover = np.full(len(X), np.nan)
    oos_fold = np.full(len(X), -1)
    models = []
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
        model = _fit_lgbm(Xtr.iloc[fit_idx], ytr.iloc[fit_idx])
        models.append(model)
        proba_val = model.predict_proba(Xtr.iloc[val_idx])[:, 1]
        y_val = ytr.iloc[val_idx].to_numpy()
        ret_val = meta.loc[Xtr.iloc[val_idx].index, "ret_R"].to_numpy()
        # honest calibration: isotonic fit on the HELD-OUT val tail (never on fit data)
        calibrator = fit_calibrator(y_val, proba_val, method="isotonic")
        p_cal_val = apply_calibrator(calibrator, proba_val)
        cal_brier = float(np.mean((p_cal_val - y_val) ** 2))  # held-out Brier
        # tune (alpha, p_thresh) on the same held-out val tail; objective = cost-aware net R
        y3_val = np.where(y_val == 1, 1, -1)
        best = None
        for alpha in alpha_grid:
            conf = ConformalAdvisor(alpha=float(alpha)).fit(_proba3(p_cal_val), y3_val)
            sets_val = conf.predict_set(_proba3(p_cal_val))
            singleton = sets_val.sum(axis=1) == 1
            for p_th in p_thresh_grid:
                act_val = singleton & (p_cal_val >= p_th)
                net = float(np.sum(strategy_pnl_R(np.where(act_val, 1.0, 0.0), ret_val, cost)))
                key = (net, -float(act_val.sum()))  # tie-break: prefer fewer trades
                if best is None or key > best[0]:
                    best = (key, float(alpha), float(p_th), conf)
        assert best is not None
        _, alpha_c, p_th_c, conformal = best
        # apply to the test window with the SAME calibrated proba everywhere
        proba_te = model.predict_proba(Xte)[:, 1]
        p_cal_te = apply_calibrator(calibrator, proba_te)
        sets_te = conformal.predict_set(_proba3(p_cal_te))
        act = (sets_te.sum(axis=1) == 1) & (p_cal_te >= p_th_c)  # THE act rule (per fold)
        # OOS conformal coverage: is the true class inside the predicted set?
        yte_arr = yte.to_numpy()
        y3_te = np.where(yte_arr == 1, 1, -1)
        cls_idx = np.array([{-1: 0, 0: 1, 1: 2}[int(v)] for v in y3_te])
        cover_te = sets_te[np.arange(len(y3_te)), cls_idx].astype(float)
        coverage = float(np.mean(cover_te)) if len(cover_te) else float("nan")
        # record OOS
        te_pos = np.where(te_mask)[0]
        oos_true[te_pos] = yte_arr
        oos_proba_raw[te_pos] = proba_te
        oos_proba_cal[te_pos] = p_cal_te  # last writer wins on overlapping windows (documented)
        oos_act[te_pos] = act
        oos_cover[te_pos] = cover_te
        oos_fold[te_pos] = wi
        dir_te = meta.loc[Xte.index, "direction"].to_numpy()
        pos = np.where(act, dir_te, 0).astype(float)
        oos_pos[te_pos] = pos
        # per-fold trading: SIGN-CORRECT (ret_R already trade-signed, do not multiply by pos)
        retR_te = meta.loc[Xte.index, "ret_R"].to_numpy()
        strat = pd.Series(strategy_pnl_R(pos, retR_te, cost), index=Xte.index)
        tm = trading_metrics_R(strat)
        cm = classification_metrics(yte_arr, p_cal_te, pos_label=1)
        row = {
            "fold": wi,
            "train": [str(w.train_start), str(w.train_end)],
            "test": [str(w.test_start), str(w.test_end)],
            "embargo_gap": str(w.test_start - w.train_end),
            "n_test": int(len(Xte)),
            "alpha": alpha_c,
            "p_thresh": p_th_c,
            "act_rate": float(act.mean()),
            "n_act": int(act.sum()),
            "coverage": coverage,
            **cm,
            **tm,
            "cal_brier": cal_brier,  # honest: computed on the held-out val tail
            "cal_brier_scope": "val_heldout",
        }
        fold_rows.append(row)
        append_metrics(run_dir, row)
        save_checkpoint(
            paths.models,
            exp,
            {"exp": exp, "fold": wi, "n_folds": len(windows), "models": len(models)},
        )

    # aggregate OOS metrics — the SAME act rule as per fold (act flags recorded per event)
    mask = oos_true >= 0
    agg_cls = classification_metrics(oos_true[mask], oos_proba_cal[mask], pos_label=1)
    strat_all = pd.Series(strategy_pnl_R(oos_pos, meta["ret_R"].to_numpy(), cost), index=X.index)
    agg_trade = trading_metrics_R(strat_all)
    cover_agg = float(np.nanmean(oos_cover[mask])) if mask.any() else float("nan")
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
        "act_rule": "conformal singleton AND p_cal >= p_thresh; (alpha, p_thresh) tuned per "
        "fold on the purged/embargoed val tail; identical per fold and in the aggregate",
        "oos_conformal_coverage": cover_agg,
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
