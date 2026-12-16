"""Confidence layer: probability calibration + conformal prediction sets.

Goal (ADR-0005): the advisor emits a calibrated probability AND a conformal
prediction set over {short, flat, long}. Act only when the set is a singleton
(high confidence); otherwise abstain. Reports Brier + ECE + reliability.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.isotonic import IsotonicRegression


def fit_calibrator(y_true: np.ndarray, proba: np.ndarray, method: str = "isotonic"):
    """Fit a probability calibrator on (y_true, proba) and return the fitted object.

    Fit this ONLY on a held-out (purged/embargoed) slice — fitting on the model's own
    training data makes cal_brier=0 in-sample (ROUND5 P0-4 leak).
    """
    p = proba[:, -1] if proba.ndim == 2 else proba
    if method == "isotonic":
        ir = IsotonicRegression(out_of_bounds="clip")
        ir.fit(p, y_true)
        return ir
    from sklearn.linear_model import LogisticRegression

    lr = LogisticRegression()
    lr.fit(p.reshape(-1, 1), y_true)
    return lr


def apply_calibrator(calibrator, proba: np.ndarray) -> np.ndarray:
    """Apply a fitted calibrator to new (held-out) probabilities."""
    p = proba[:, -1] if proba.ndim == 2 else proba
    if hasattr(calibrator, "predict_proba"):
        return calibrator.predict_proba(p.reshape(-1, 1))[:, 1]
    return calibrator.predict(p)


def calibrate_probabilities(
    y_true: np.ndarray, proba: np.ndarray, method: str = "isotonic"
) -> tuple[np.ndarray, dict]:
    """Fit on (y_true, proba) and score on the SAME data — only for smoke tests.

    For honest metrics use fit_calibrator on a held-out slice + apply_calibrator elsewhere
    and compute Brier there (see train.py).
    """
    p = proba[:, -1] if proba.ndim == 2 else proba
    calibrator = fit_calibrator(y_true, p, method)
    cal = apply_calibrator(calibrator, p)
    brier = float(np.mean((cal - y_true) ** 2))
    return cal, {"method": method, "brier": brier, "in_sample": True}


@dataclass
class ConformalAdvisor:
    """APS-style conformal set over 3 classes using calibrated probs.

    q_hat = (1-alpha) quantile of conformity scores s = 1 - p_true_class on a calibration set.
    Prediction set = {c : p_c >= 1 - q_hat}. Singleton => act; else abstain.
    """

    alpha: float = 0.10
    q_hat: float | None = None

    def fit(self, proba_cal: np.ndarray, y_true: np.ndarray) -> ConformalAdvisor:
        # classes assumed sorted [-1, 0, 1] -> indices 0,1,2
        class_index = {c: i for i, c in enumerate([-1, 0, 1])}
        scores: list[float] = []
        for p, y in zip(proba_cal, y_true, strict=False):
            yi = class_index[int(y)]
            scores.append(1.0 - p[yi])
        scores_arr = np.array(scores)
        n = len(scores_arr)
        k = int(np.ceil((n + 1) * (1 - self.alpha)))
        k = min(k, n)
        self.q_hat = float(np.sort(scores_arr)[k - 1])
        return self

    def predict_set(self, proba_cal: np.ndarray) -> np.ndarray:
        """Return a boolean matrix [n_samples, 3] of set membership; classes [-1,0,1]."""
        assert self.q_hat is not None, "fit() first"
        thresh = 1.0 - self.q_hat
        return (proba_cal >= thresh).astype("int8")

    def decide(self, proba_cal: np.ndarray) -> np.ndarray:
        """Direction if singleton set else 0 (abstain)."""
        sets = self.predict_set(proba_cal)
        out = np.zeros(len(proba_cal), dtype="int8")
        for i, s in enumerate(sets):
            if s.sum() == 1:
                out[i] = [-1, 0, 1][int(np.argmax(s))]
        return out
