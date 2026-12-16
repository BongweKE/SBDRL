"""Week-3 training: LightGBM direction classifier on confluence events under anchored
walk-forward + purged/embargoed folds, with isotonic calibration + conformal sets, and
cost-aware trading metrics per killzone. ADR-0002 (GBM not DRL), ADR-0005 (confidence),
ADR-0007 (eval protocol). CPU is fine for the baseline (few thousand events).
"""

from __future__ import annotations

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
from sbdrl.models.calibration import ConformalAdvisor, calibrate_probabilities
from sbdrl.models.checkpoint import append_metrics, save_checkpoint
from sbdrl.models.registry import new_run_id, save_run_artifact

# Absolute price-level columns are NOT features (scale drifts 2010->2023); keep returns/ratios/flags.
DROP_SUBSTR = (
    "open",
    "high",
    "low",
    "close",
    "volume",
    "atr",
    "swing_",
    "fvg_bull_bot",
    "fvg_bull_top",
    "fvg_bear_bot",
    "fvg_bear_top",
    "pool",
    "prev_d",
)


def select_feature_cols(df: pd.DataFrame) -> list[str]:
    cols = []
    for c in df.columns:
        cl = c.lower()
        if any(s in cl for s in DROP_SUBSTR):
            continue
        if pd.api.types.is_numeric_dtype(df[c]):
            cols.append(c)
    return cols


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
    meta = labels.loc[ev_idx, ["direction", "label", "ret_R", "mfe_R", "mae_R", "bars_held"]]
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
    embargo_bars: int = 60,
    cost: float = 0.0001,
    conformal_alpha: float = 0.10,
    resume: bool = False,
    run_id: str = "",
) -> dict:
    X, y, meta = load_event_dataset(features_path, labels_path)
    idx = X.index
    run_id, run_dir = (
        new_run_id(exp, paths) if not (resume and run_id) else (run_id, paths.runs / run_id)
    )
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
            "cost": cost,
            "conformal_alpha": conformal_alpha,
        },
    )

    windows = anchored_walk_forward(
        idx,
        pd.Timedelta(days=train_size_days),
        pd.Timedelta(days=test_size_days),
        pd.Timedelta(days=step_days),
    )
    fold_rows = []
    oos_proba = np.full(len(X), np.nan)
    oos_true = np.full(len(X), -1)
    models = []
    for wi, w in enumerate(windows):
        tr_mask = (idx >= w.train_start) & (idx < w.train_end)
        te_mask = (idx >= w.test_start) & (idx < w.test_end)
        Xtr, ytr = X[tr_mask], y[tr_mask]
        Xte, yte = X[te_mask], y[te_mask]
        if len(Xtr) < 50 or len(Xte) == 0:
            continue
        # purged/embargoed folds inside train for a calibration slice
        folds = purged_embargoed_folds(len(Xtr), k=5, embargo=embargo_bars)
        _cal_train_idx, cal_idx = folds[-1]  # last fold's test as calibration slice
        model = _fit_lgbm(Xtr, ytr)
        models.append(model)
        proba = model.predict_proba(Xte)[:, 1]
        # isotonic calibration fitted on the purged calibration slice
        cal_proba = model.predict_proba(Xtr.iloc[cal_idx])[:, 1]
        cal_true = ytr.iloc[cal_idx].to_numpy()
        cal, cal_stats = calibrate_probabilities(cal_true, cal_proba, method="isotonic")
        # conformal on calibration slice
        conformal = ConformalAdvisor(alpha=conformal_alpha)
        # build 3-class proba for conformal: [p_short, p_flat, p_long] with flat as middle mass
        proba3_cal = np.stack([1 - cal, np.full_like(cal, 1e-6), cal], axis=1)
        # map y (1=long,0=short) to class index in [-1,0,1] -> conformal expects labels in {-1,0,1}
        y3_cal = np.where(cal_true == 1, 1, -1)
        conformal.fit(proba3_cal, y3_cal)
        proba3_te = np.stack([1 - proba, np.full_like(proba, 1e-6), proba], axis=1)
        sets = conformal.predict_set(proba3_te)
        # record OOS
        oos_proba[te_mask] = proba
        oos_true[te_mask] = yte.to_numpy()
        # ADVISOR: trade direction = event direction; act only if conformal set is singleton AND p_win >= 0.5
        act = sets.sum(axis=1) == 1
        dir_te = meta.loc[Xte.index, "direction"].to_numpy()
        pos = pd.Series(np.where(act & (proba >= 0.5), dir_te, 0), index=Xte.index)
        act_rate = float(act.mean())
        # per-bar strategy return using ret_R of the event held to exit: approximate with ret_R * position
        retR = meta.loc[Xte.index, "ret_R"]
        strat = pos * retR - cost * pos.abs()
        tm = trading_metrics_R(strat)
        cm = classification_metrics(yte.to_numpy(), proba, pos_label=1)
        row = {
            "fold": wi,
            "train": [str(w.train_start), str(w.train_end)],
            "test": [str(w.test_start), str(w.test_end)],
            "n_test": int(len(Xte)),
            "act_rate": act_rate,
            **cm,
            **tm,
            "cal_brier": cal_stats.get("brier"),
        }
        fold_rows.append(row)
        append_metrics(run_dir, row)
        save_checkpoint(
            paths.models,
            exp,
            {"exp": exp, "fold": wi, "n_folds": len(windows), "models": len(models)},
        )

    # aggregate OOS metrics
    mask = oos_true >= 0
    agg_cls = classification_metrics(oos_true[mask], oos_proba[mask], pos_label=1)
    # overall trading: position = event direction when OOS p_win >= 0.5 (act), else 0
    p = pd.Series(oos_proba, index=X.index)
    dir_all = meta["direction"]
    pos_all = pd.Series(np.where(mask & (p >= 0.5), dir_all, 0), index=X.index)
    strat = pos_all * meta["ret_R"] - cost * pos_all.abs()
    agg_trade = trading_metrics_R(strat)
    # per-killzone PR-AUC
    per_kz = {}
    for kz in ["SB_London", "SB_AM", "SB_PM"]:
        if kz in meta.columns:
            m = (meta[kz] == 1) & mask
            if m.sum() > 30:
                per_kz[kz] = classification_metrics(oos_true[m], oos_proba[m], pos_label=1)
    metrics = {
        "n_events": int(len(X)),
        "n_features": int(X.shape[1]),
        "n_folds": len(fold_rows),
        "oos_classification": agg_cls,
        "oos_trading": agg_trade,
        "per_killzone": per_kz,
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
    import joblib

    joblib.dump(
        {"models": models, "feature_cols": list(X.columns)}, paths.models / exp / "model.pkl"
    )
    return {"run_id": run_id, "metrics": metrics}
