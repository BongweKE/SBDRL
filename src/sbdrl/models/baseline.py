"""Primary signal model: LightGBM classifier on engineered 1-min features.

Rationale (docs/adrs/0002): supervised gradient boosting beats end-to-end DRL for
entry signals on tabular OHLCV (stability, sample efficiency, no reward hacking).
DRL is kept only as an optional bet-sizing meta-layer (requirements-drl.txt).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class GBMAdvisor:
    """Thin wrapper around LightGBM (fallback XGBoost) for 3-class {short, flat, long}."""

    params: dict = field(
        default_factory=lambda: dict(
            objective="multiclass",
            num_class=3,
            learning_rate=0.05,
            num_leaves=63,
            max_depth=-1,
            feature_fraction=0.8,
            bagging_fraction=0.8,
            bagging_freq=1,
            n_estimators=600,
            class_weight="balanced",
            random_state=42,
            verbose=-1,
        )
    )
    model = None
    feature_names_: list[str] = field(default_factory=list)

    def fit(self, X: pd.DataFrame, y: pd.Series) -> GBMAdvisor:
        import lightgbm as lgb  # local import keeps core deps light

        self.feature_names_ = list(X.columns)
        self.model = lgb.LGBMClassifier(**self.params)
        self.model.fit(X, y)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        assert self.model is not None, "fit() first"
        X = X[self.feature_names_]
        return np.asarray(self.model.predict_proba(X))

    def predict_direction(self, X: pd.DataFrame) -> np.ndarray:
        """Map class probs to direction: class order in LGBM is sorted classes [0,1,2] -> {0:flat? }.

        We train with y in {-1, 0, 1}; LGBM sorts classes to [0,1,2] mapping to [-1,0,1].
        Direction = argmax prob mapped back, with a flat threshold handled by caller.
        """
        assert self.model is not None, "fit() first"
        proba = self.predict_proba(X)
        classes = list(self.model.classes_)  # e.g. [-1, 0, 1]
        return np.array([classes[i] for i in proba.argmax(axis=1)])

    def save(self, path: Path) -> None:
        import joblib

        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {"model": self.model, "feature_names": self.feature_names_, "params": self.params}, path
        )

    @classmethod
    def load(cls, path: Path) -> GBMAdvisor:
        import joblib

        d = joblib.load(path)
        obj = cls(params=d["params"])
        obj.model = d["model"]
        obj.feature_names_ = d["feature_names"]
        return obj
