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
    """Trees actually used (early stopping) — 0 when no early stopping happened."""
    return int(getattr(model, "best_iteration_", 0) or 0)
