"""Fold-size-aware GBM fitting (ROUND7 week-6, branch ``fix/w6-tune``).

Root cause fixed here (docs/council/ROUND7_WEEK5.md): train folds carry only
**35-56 events** (858 events / ~33 usable WFO folds), so the week-5 default
``min_data_in_leaf=50`` forbade ANY split and every fold's GBM emitted a
constant 0.5 (proba_raw bit-identical across v3/v4; PR-AUC 0.403 = base rate —
"no model at all", not "no edge").

Decisions (ADR-0007 amendment 2026-12-16 week-6):
- **Fold-size-aware defaults**: ``min_data_in_leaf=10``, ``num_leaves=7`` (upper
  bound — with ~40 rows LightGBM can build at most ~4 leaves at min_data 10),
  plus explicit ``lambda_l1``/``lambda_l2`` regularization. ``n_estimators`` is a
  hard cap; the real count comes from **early stopping on the purged/embargoed
  val tail** of each train block (``eval_set`` + ``lgb.early_stopping``), never
  on OOS test.
- **Hyperparameter mini-grid** (``LGBM_PARAM_GRID``, 16 combos) selected ONCE per
  run on the **pooled purged val tails** of all folds by val PR-AUC (tie-break:
  val net R at a p_cal>=0.5 reference rule) — never on the OOS test set. The
  chosen combo + the full scored grid are recorded in ``config.json`` /
  ``metrics.json`` under ``lgbm_tuning``.
- **Constant-model detector**: ``constant_proba_flag`` returns ``"CONSTANT_MODEL"``
  when a proba vector has ``nunique <= 1``; ``train_advisor`` logs it in the fold
  row (``warnings``) and emits a ``UserWarning``.

W35 (gate v2 PM-ci blocker — PM base rate 0.245 vs AM 0.56 on the pool, so ONE pooled
GBM cannot serve every killzone):
- :class:`PerKillzoneGBMs` — **one GBM per group (killzone), fit on that group's
  events pooled across symbols**, plus a pooled ``default`` fallback for groups with
  too few fit events or unseen at predict time. ``predict_proba_with_groups(X, groups)``
  scores each row with its own group's model; the sklearn-like ``predict_proba(X)``
  (no groups) scores every row with the pooled default, so old call sites that do
  ``m.predict_proba(X)[:, 1]`` keep working (they just get the fallback).
- :func:`fit_per_kz_gbms` — builds the ensemble per WFO fold (per-group early
  stopping on that group's purged val events only, >= 3 events); used by
  ``train_advisor(per_kz_models=True)``.
"""

from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

# Week-6 (ROUND7 root cause): with 35-56 train events/fold, min_data_in_leaf=50
# forbids every split -> constant 0.5 model. Defaults are now fold-size-aware:
# small leaves, few leaves, L1/L2 regularization; n_estimators is only a cap
# (early stopping on the purged val tail picks the real iteration count).
DEFAULT_LGBM_PARAMS: dict[str, Any] = {
    "objective": "binary",
    "learning_rate": 0.05,
    "n_estimators": 400,  # hard cap; early stopping on the val tail usually stops way earlier
    "num_leaves": 7,  # was 15 (week-5) / 31 (week-4) — too many leaves for ~40 events
    "min_data_in_leaf": 10,  # was 50 (week-5) — 50 forbids ANY split at 35-56 events (ROUND7)
    "lambda_l1": 0.1,  # L1 regularization (week-6)
    "lambda_l2": 1.0,  # L2 regularization (week-6)
    "feature_fraction": 0.8,  # column subsampling per tree
    "bagging_fraction": 0.8,  # row subsampling ...
    "bagging_freq": 1,  # ... every iteration
    "class_weight": "balanced",
}

# Mini-grid tuned ONCE per run on the pooled purged val tails (16 combos).
# Each fit is milliseconds at 858 events x 33 folds, so the full grid is cheap.
LGBM_PARAM_GRID: dict[str, tuple[Any, ...]] = {
    "num_leaves": (7, 15),
    "min_data_in_leaf": (10, 20),
    "feature_fraction": (0.7, 1.0),
    "lambda_l2": (0.0, 1.0),
}

DEFAULT_EARLY_STOPPING_ROUNDS = 50

# Literal logged in the fold row + warning when a fold's OOS proba is constant.
CONSTANT_MODEL = "CONSTANT_MODEL"


def grid_combos(grid: Mapping[str, Sequence[Any]] | None) -> list[dict[str, Any]]:
    """Cartesian product of a param grid as a list of override dicts.

    ``None`` -> the default :data:`LGBM_PARAM_GRID`; an empty mapping -> ``[{}]``
    (a single fit with the effective params, i.e. tuning disabled).
    """
    if grid is None:
        grid = LGBM_PARAM_GRID
    keys = list(grid.keys())
    if not keys:
        return [{}]
    return [
        dict(zip(keys, vals, strict=True))
        for vals in itertools.product(*(list(grid[k]) for k in keys))
    ]


def fit_gbm(
    X: pd.DataFrame,
    y: pd.Series,
    params: dict[str, Any],
    *,
    seed: int = 42,
    eval_set: tuple[pd.DataFrame, pd.Series] | None = None,
    early_stopping_rounds: int | None = DEFAULT_EARLY_STOPPING_ROUNDS,
):
    """Fit a LightGBM classifier with week-6 fold-size-aware ``params``.

    When ``eval_set`` (the purged/embargoed val tail of the train block) and
    ``early_stopping_rounds`` are given, the fit early-stops on that val tail via
    ``lgb.early_stopping`` — the val tail is NEVER used for the split search, only
    as the stopping signal; the OOS test set is never touched here.
    """
    import lightgbm as lgb

    p: dict[str, Any] = {**params, "random_state": seed, "verbose": -1}
    model = lgb.LGBMClassifier(**p)
    if eval_set is not None and early_stopping_rounds:
        X_val, y_val = eval_set
        model.fit(
            X,
            y,
            eval_X=X_val,  # lgbm >= 4.5 keyword-only form (eval_set is deprecated)
            eval_y=y_val,
            callbacks=[lgb.early_stopping(int(early_stopping_rounds), verbose=False)],
        )
    else:
        model.fit(X, y)
    return model


def constant_proba_flag(proba: np.ndarray) -> str | None:
    """Return ``"CONSTANT_MODEL"`` if the proba vector is constant (``nunique <= 1``).

    A constant OOS proba means the GBM found no admissible split (fold too small
    for ``min_data_in_leaf`` — the ROUND7 root cause) and the "model" is just the
    base rate. ``train_advisor`` logs this flag in the fold row and warns.
    """
    p = np.asarray(proba, dtype=float)
    if p.size == 0 or np.unique(p).size <= 1:
        return CONSTANT_MODEL
    return None


def best_iteration_of(model) -> int:
    """Trees actually used (early stopping) — 0 when no early stopping happened.

    W35: a :class:`PerKillzoneGBMs` ensemble has no single ``best_iteration_``; report
    the max over its per-group models + pooled default (the fold-row audit value).
    """
    if isinstance(model, PerKillzoneGBMs):
        return max(
            [best_iteration_of(m) for m in model.models.values()] + [best_iteration_of(model.default)]
        )
    return int(getattr(model, "best_iteration_", 0) or 0)


# W35: per-killzone (per-group) GBM ensemble key for the pooled fallback model.
PER_KZ_DEFAULT_KEY = "__default__"


def _take_rows(obj, mask: np.ndarray):
    """Row-select ``obj`` by a boolean mask — works for DataFrame/Series (.iloc) and ndarray."""
    mask = np.asarray(mask)
    if hasattr(obj, "iloc"):
        return obj.iloc[np.where(mask)[0]]
    return obj[mask]


class PerKillzoneGBMs:
    """W35: one GBM per group (killzone) + a pooled ``default`` fallback.

    ``models`` maps ``str(group) -> fitted GBM``; groups missing from ``models`` (too
    few fit events at fit time, or unseen at predict time) fall back to ``default``.
    ``predict_proba_with_groups(X, groups)`` returns the sklearn-style ``(n, 2)``
    matrix, each row scored by its own group's model. ``predict_proba(X)`` WITHOUT
    groups scores every row with the pooled default — so legacy call sites doing
    ``m.predict_proba(X)[:, 1]`` keep working (they get the fallback, documented).
    """

    def __init__(self, models: dict[str, Any], default: Any) -> None:
        self.models = {str(k): v for k, v in models.items()}
        self.default = default

    def model_for(self, group) -> Any:
        return self.models.get(str(group), self.default)

    def predict_proba(self, X, groups: np.ndarray | None = None) -> np.ndarray:
        if groups is None:
            p1 = np.asarray(self.default.predict_proba(X)[:, 1], dtype=float)
            return np.stack([1.0 - p1, p1], axis=1)
        groups = np.asarray(groups)
        if len(groups) != len(X):
            raise ValueError("groups must align with X rows")
        out = np.empty((len(X), 2), dtype=float)
        for g in np.unique(groups):
            m = groups == g
            p1 = np.asarray(self.model_for(g).predict_proba(_take_rows(X, m))[:, 1], dtype=float)
            out[m, 1] = p1
            out[m, 0] = 1.0 - p1
        return out

    def predict_proba_with_groups(self, X, groups: np.ndarray) -> np.ndarray:
        """sklearn-style ``(n, 2)`` proba matrix, each row scored by its group's model."""
        return self.predict_proba(X, groups)


def fit_per_kz_gbms(
    X_fit: pd.DataFrame,
    y_fit: pd.Series,
    kz_fit: np.ndarray,
    params: dict[str, Any],
    *,
    seed: int = 42,
    X_val: pd.DataFrame | None = None,
    y_val: pd.Series | None = None,
    kz_val: np.ndarray | None = None,
    early_stopping_rounds: int | None = DEFAULT_EARLY_STOPPING_ROUNDS,
    min_group_events: int = 30,
) -> PerKillzoneGBMs:
    """W35: fit one GBM per group (killzone) on that group's fit events (pooled across
    symbols), plus a pooled default on ALL fit events.

    Groups with fewer than ``min_group_events`` fit events get NO dedicated model —
    they fall back to the pooled default at predict time (never silently pooled into
    a group model). Per-group early stopping uses ONLY that group's purged val events
    (``X_val``/``y_val``/``kz_val``, >= 3 events); without enough val events the group
    model fits without early stopping. The OOS test set is never touched here.
    """
    kz_fit = np.asarray(kz_fit)
    if len(kz_fit) != len(X_fit):
        raise ValueError("kz_fit must align with X_fit rows")
    models: dict[str, Any] = {}
    for g in np.unique(kz_fit):
        m = kz_fit == g
        if int(m.sum()) < min_group_events:
            continue
        eval_set = None
        if X_val is not None and y_val is not None and kz_val is not None:
            vm = np.asarray(kz_val) == g
            if int(vm.sum()) >= 3:
                eval_set = (_take_rows(X_val, vm), _take_rows(y_val, vm))
        models[str(g)] = fit_gbm(
            _take_rows(X_fit, m),
            _take_rows(y_fit, m),
            params,
            seed=seed,
            eval_set=eval_set,
            early_stopping_rounds=early_stopping_rounds if eval_set is not None else None,
        )
    default = fit_gbm(
        X_fit,
        y_fit,
        params,
        seed=seed,
        eval_set=(X_val, y_val) if X_val is not None and y_val is not None else None,
        early_stopping_rounds=early_stopping_rounds,
    )
    return PerKillzoneGBMs(models, default)
