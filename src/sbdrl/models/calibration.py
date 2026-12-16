"""Confidence layer: probability calibration + conformal prediction sets.

Goal (ADR-0005): the advisor emits a calibrated probability AND a conformal
prediction set over {short, flat, long}. Act only when the set is a singleton
(high confidence); otherwise abstain. Reports Brier + ECE + reliability.

Week-5 (ROUND6 diagnosis items 1+2, w5-actrule):
- ``proba3(p_long, flat_mass)`` — the 3-class proba matrix is built HERE, not in
  train.py, and the **flat-class mass is an explicit, documented knob**
  (``flat_mass``). It used to be a silent ``1e-6`` hardcoded in ``train.py``,
  which made the "3-class" conformal set effectively binary without anyone
  deciding it. Default ``flat_mass=0.0``: the binary P(win) model never puts
  mass on the flat class, so sets live on {short, long} and singletons are
  possible; set ``flat_mass > 0`` to make the flat class enter the set (more
  abstention) — recorded in ``config.json``.
- ``ConformalAdvisor.fit`` may be called on the POOLED purged/embargoed val
  tails of all WFO folds (one ``(alpha, p_thresh)`` for the whole run — default
  in ``train.py``) so the quantile is not estimated on a tiny per-fold tail.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.isotonic import IsotonicRegression

# Class order used everywhere for the 3-class conformal sets: [-1, 0, +1]
# (short/loss, flat, long/win). In train.py the binary model predicts P(win),
# so the matrix columns are [p_loss, p_flat, p_win] = [1-p, flat_mass, p].
CONFORMAL_CLASSES: tuple = (-1, 0, 1)


def proba3(p_long: np.ndarray, flat_mass: float = 0.0) -> np.ndarray:
    """3-class proba matrix ``[p_short, p_flat, p_long]`` over classes [-1, 0, +1].

    ``p_long`` is the calibrated P(win) (binary model). ``flat_mass`` is the
    probability mass assigned to the flat/abstain class — an explicit knob
    (ROUND6 item 4): the old silent ``1e-6`` default is replaced by ``0.0``
    (the binary model puts no mass on flat), so a singleton set is possible.
    With ``flat_mass >= 1 - q_hat`` the flat class enters the set and the advisor
    abstains — use it to trade off act_rate vs coverage.
    """
    p = np.asarray(p_long, dtype=float)
    if not 0.0 <= flat_mass <= 1.0:
        raise ValueError(f"flat_mass must be in [0, 1], got {flat_mass}")
    # rows sum to 1: p_short + flat_mass + p_long = 1
    p_short = np.clip(1.0 - p, 0.0, None) * (1.0 - flat_mass)
    p_long_adj = p * (1.0 - flat_mass)
    return np.stack([p_short, np.full_like(p, float(flat_mass)), p_long_adj], axis=1)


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


def set_coverage(y_true: np.ndarray, sets: np.ndarray, classes: tuple = CONFORMAL_CLASSES) -> float:
    """Empirical coverage: fraction of samples whose true class is in the predicted set."""
    class_index = {c: i for i, c in enumerate(classes)}
    y = np.asarray(y_true)
    sets = np.asarray(sets)
    if len(y) == 0:
        return float("nan")
    hits = [bool(sets[i, class_index[int(v)]]) for i, v in enumerate(y)]
    return float(np.mean(hits))


@dataclass
class ConformalAdvisor:
    """APS-style conformal set over 3 classes using calibrated probs.

    q_hat = (1-alpha) quantile of conformity scores s = 1 - p_true_class on a calibration set.
    Prediction set = {c : p_c >= 1 - q_hat}. Singleton => act; else abstain.

    Week-5: ``fit`` is called on the POOLED purged/embargoed val tails of all
    WFO folds by default (``train_advisor(tune_mode="pooled")``) — a per-fold
    tail of ~20-40 events estimates the (1-alpha) quantile at an extreme and
    the singleton rule then never fires (ROUND6: gbm-v3 acted on 0/858 events).
    ``n_cal`` records the calibration-set size so the quantile's reliability is
    auditable; OOS coverage must land in [0.85, 0.95] for alpha in {0.05..0.15}.
    """

    alpha: float = 0.10
    q_hat: float | None = None
    classes: tuple = CONFORMAL_CLASSES
    n_cal: int = 0
    flat_mass: float = 0.0

    def fit(self, proba_cal: np.ndarray, y_true: np.ndarray) -> ConformalAdvisor:
        class_index = {c: i for i, c in enumerate(self.classes)}
        proba_cal = np.asarray(proba_cal, dtype=float)
        scores = 1.0 - proba_cal[np.arange(len(y_true)), [class_index[int(v)] for v in y_true]]
        scores_arr = np.sort(np.asarray(scores, dtype=float))
        n = len(scores_arr)
        k = int(np.ceil((n + 1) * (1 - self.alpha)))
        k = min(k, n)
        self.q_hat = float(scores_arr[k - 1])
        self.n_cal = int(n)
        return self

    def predict_set(self, proba_cal: np.ndarray) -> np.ndarray:
        """Return a boolean matrix [n_samples, len(classes)] of set membership."""
        assert self.q_hat is not None, "fit() first"
        thresh = 1.0 - self.q_hat
        return (np.asarray(proba_cal, dtype=float) >= thresh).astype("int8")

    def coverage(self, y_true: np.ndarray, proba_cal: np.ndarray) -> float:
        """Empirical coverage of ``predict_set`` on (y_true, proba_cal)."""
        return set_coverage(y_true, self.predict_set(proba_cal), classes=self.classes)

    def decide(self, proba_cal: np.ndarray) -> np.ndarray:
        """Class label if singleton set else 0 (abstain)."""
        sets = self.predict_set(proba_cal)
        out = np.zeros(len(proba_cal), dtype="int8")
        for i, s in enumerate(sets):
            if s.sum() == 1:
                out[i] = list(self.classes)[int(np.argmax(s))]
        return out
