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

Week-7 (ROUND8, w7-confidence — OOS coverage was 0.68, below the [0.85, 0.95]
band, because ONE pooled quantile cannot cover heterogeneous killzones):
- ``MondrianConformalAdvisor`` — **per-group (per-killzone) conformal
  quantiles** fit on the pooled purged val tails: each killzone gets its own
  ``q_hat`` (finite-sample per-group guarantee ``coverage_g >= 1 - alpha`` on
  the group's own calibration points), plus a pooled ``default`` advisor as
  fallback for groups unseen at fit time. ``predict_set(proba, groups)`` uses
  each row's group quantile, so coverage is honest WITHIN each killzone, not
  just pooled. Use via ``train_advisor(mondrian=True)`` (default) and the
  module-level ``predict_set(conformal, proba, groups)`` dispatcher.
- ``PlattCalibrator`` — Platt scaling on the **logit** of p (logistic
  regression on ``logit(p)``), selectable via ``fit_calibrator(...,
  method="platt")`` / ``train_advisor(cal_method="platt")``; ``cal_method="auto"``
  fits both isotonic and Platt on the expanding val tail and picks the one with
  the lower val-tail Brier (selection on val Brier ONLY, never OOS).

W11 (ROUND12 follow-up, task w11-coverage — OOS coverage was 0.72-0.77 vs the
[0.85, 0.95] band even with Mondrian: exchangeability is still violated OOS by
regime shifts between the pooled val tails and the test windows):
- **Per-killzone effective alpha with a safety margin** —
  ``MondrianConformalAdvisor(alpha=..., alpha_margin=m)`` fits each group's
  quantile at ``alpha_eff_g = max(alpha - m, ALPHA_EFF_MIN=0.02)`` (the pooled
  fallback uses the same margined alpha), i.e. we target per-group val coverage
  ``1 - alpha + m`` instead of ``1 - alpha``. The margin buys buffer against the
  val->OOS regime drift that made the plain Mondrian quantiles under-cover OOS.
  The per-group ``alpha_eff`` is stored on the advisor (``advisor.alpha_eff``)
  and recorded in metrics (``tuning.alpha_eff_per_killzone``) so every set can be
  audited against the alpha actually used for its group.
- **Optional adaptive conformal (ACI, Gibbs & Candès 2021)** behind
  ``train_advisor(adaptive_conformal=True)`` (default OFF):
  ``adapt_aci(proba_cal, y_true, groups, gamma)`` walks the POOLED val tail in
  time order and updates each group's quantile online,
  ``q <- clip(q + gamma * (err - alpha_eff_g), 0, 1)`` with ``err_t`` the
  miss indicator (a miss widens the set) — no OOS label is ever touched (adapting
  on test labels would leak), the walk is over held-out val events only, which is
  the honest online-protocol analogue. The adaptation record (gamma, n_steps,
  per-group q0/q_final/n_err) is returned and stored in ``tuning.aci``.

W35 (gate v2 ECE blocker — isotonic/auto leave ECE at 0.063-0.084 OOS because the
raw GBM probas are overconfident at the extremes; global Platt passes ECE<=0.05 but
flips PM expectancy negative):
- :class:`ShrinkCalibrator` — **val-selected shrinkage toward the base rate**,
  ``p' = w*p + (1-w)*base``. Offline feasibility on the baseline OOS showed this cut
  ECE 0.0698 -> 0.041-0.044 at ``w in [0.7, 0.8]``; here ``w`` is chosen HONESTLY:
  5-fold CV WITHIN the given held-out (val) tail only, minimizing CV Brier over
  :data:`SHRINK_W_GRID`, with ``w=1.0`` (identity) in the grid so a well-calibrated
  tail keeps the raw proba. Ties resolve toward the LARGER ``w`` (identity-leaning).
  ``base`` is the fit slice's own base rate (refit on all of it after the CV), so the
  whole procedure never touches OOS. ``method="shrink"`` is in :data:`CAL_METHODS`,
  so ``cal_method="shrink"`` flows through ``fit_calibrator`` / the train.py
  expanding-tail auto loop / ``fit_group_calibrators`` (Mondrian per-killzone shrink)
  exactly like isotonic/platt.

W39 (lit-review PR #81 top item B — Kull & Nielsen 2019 beta calibration):
- :class:`BetaCalibrator` — the 3-parameter beta calibrator in logit space,
  ``p' = sigmoid(a*L + b + c*|L|)`` with ``L = logit(p)``. The ``c*|L|`` term is what
  makes it "beta" (asymmetric reshaping of the two logit tails — the raw GBM is
  overconfident at BOTH extremes, and isotonic at small n is step-like while Platt
  forces symmetry through the origin in L). ``(a, b, c)`` are fit by
  ``scipy.optimize.minimize`` (L-BFGS-B) on the held-out val slice only, minimizing
  the Bernoulli log-loss of ``p'`` — deterministic (fixed init ``a=1, b=0, c=0`` =
  identity). ``method="beta"`` is in :data:`CAL_METHODS`, so it flows through
  ``fit_calibrator`` / the train.py expanding-tail ``auto`` loop /
  ``fit_group_calibrators`` (Mondrian per-killzone beta) exactly like the others.

W43 (per-killzone conformal alpha, e.g. ``--alpha-kz SB_PM=0.15``):
- :func:`parse_alpha_kz` — parses/validates the CLI string into
  ``{killzone: alpha}`` (unknown killzone or alpha outside ``(0, 0.5)`` ->
  ``ValueError``; empty -> ``{}`` = pre-W43 behavior).
- :class:`MondrianConformalAdvisor` ``alpha_kz`` field — a per-group BASE alpha
  override applied before the W11 margin: ``alpha_eff_g = max(alpha_kz[g] -
  margin_g, ALPHA_EFF_MIN)``. Mondrian validity is per class (Barber et al.
  2021, "Conformal prediction beyond exchangeability": the finite-sample
  guarantee holds within each group regardless of what the other groups use),
  so a per-killzone alpha changes only the per-group coverage TARGET, never
  the validity of the procedure. Larger alpha -> narrower sets -> more
  singleton acts in that killzone (the PM power-wall lever).

W47 (audit Q5, APS/RAPS conformal sets — Romano et al. 2020 arXiv:2006.02544;
Angelopoulos et al. 2021 arXiv:2009.14715), selected by
``--conformal-mode {threshold,aps,raps}`` (default ``threshold`` =
byte-identical pre-W47):
- :class:`APSConformalAdvisor` — **adaptive prediction sets**: the conformity
  score of a sample is the RANDOMIZED cumulative probability up to and
  including the true class, ``s = cum_{j: p_(j) > p_y} p_(j) + U*p_y`` with
  ``U ~ U(0,1)`` (sorted descending by proba, stable tie-break), and the set
  at prediction is ``{y : cum_{j: p_(j) > p_y} p_(j) + U*p_y <= q_hat}`` with a
  FRESH ``U`` per row. Unlike the threshold score ``1 - p_y`` (which ignores
  the rest of the distribution), the APS score adapts to the whole proba
  vector, so a skewed proba (one dominant class) yields small sets and a
  flat proba yields large sets — the set size tracks the model's own
  uncertainty instead of a single cutoff. Marginal coverage
  ``P(Y in C(X)) >= 1 - alpha`` holds for ANY conformity score (finite-sample,
  exchangeable), so APS keeps the guarantee while typically producing MORE
  singletons at the same alpha when the proba is peaked.
- :class:`RAPSConformalAdvisor` — **regularized APS**: adds the size penalty
  ``lambda * max(0, rank - k_reg)`` to the score (rank 1-indexed in the sorted
  order), both at fit (calibration scores) and at prediction (set
  membership). NOTE for our K=3 classes: with ``k_reg >= 3`` the penalty is
  always 0 and RAPS == APS exactly, so the informative grid is
  ``k_reg < K`` (e.g. ``--raps-k-reg 1,2,3,5``); the defaults
  ``k_reg=5, lambda=0.1`` are the paper defaults.
- Randomization is DETERMINISTIC: every draw comes from
  ``np.random.default_rng(self.rng_seed)`` (default 42) re-seeded per call,
  so sets are a pure function of (proba rows, seed) — no global RNG state, no
  NaN (probas are clipped to [0, 1] before sorting; degenerate all-zero rows
  get score 0 everywhere and are covered by any ``q_hat >= 0``).
- Mondrian is preserved: :class:`MondrianConformalAdvisor` gains
  ``conformal_mode`` / ``raps_k_reg`` / ``raps_lambda`` / ``conformal_seed``
  and builds the per-group advisor class selected by ``conformal_mode``
  (threshold -> the existing fast path, byte-identical; aps/raps -> per-group
  cumulative sets). The module-level :func:`predict_set` dispatcher is
  unchanged. ACI (``adapt_aci``) is only defined for threshold mode and
  raises ``ValueError`` otherwise. The ACT RULE IS UNCHANGED: singleton set
  {win} AND ``p_cal >= p_thresh``.
- :func:`parse_raps_grid` validates the CLI strings (``--raps-k-reg "1,2,3"``,
  ``--raps-lambda "0.05,0.1,0.2"``) into tuples — ``k_reg`` ints >= 1,
  ``lambda`` floats >= 0; anything else raises ``ValueError``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.isotonic import IsotonicRegression

# Calibrator methods supported by fit_calibrator. "auto" (isotonic vs platt vs
# shrink vs beta, chosen on val Brier only) is resolved in train.py, not here.
CAL_METHODS: tuple = ("isotonic", "platt", "shrink", "beta")

# W35: shrinkage grid for ShrinkCalibrator — w=1.0 is the identity (kept in the grid
# so a well-calibrated tail keeps the raw proba); CV picks the Brier-minimizing w.
SHRINK_W_GRID: tuple = (0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 1.0)
SHRINK_CV_FOLDS: int = 5

# Class order used everywhere for the 3-class conformal sets: [-1, 0, +1]
# (short/loss, flat, long/win). In train.py the binary model predicts P(win),
# so the matrix columns are [p_loss, p_flat, p_win] = [1-p, flat_mass, p].
CONFORMAL_CLASSES: tuple = (-1, 0, 1)

# W11 (w11-coverage): floor for the per-group effective miscoverage alpha
# ``alpha_eff = max(alpha - alpha_margin, ALPHA_EFF_MIN)`` — the margin buys
# coverage buffer against val->OOS regime drift, but the quantile must never
# degenerate to alpha=0 (q_hat=1 covers everything and nothing ever acts).
ALPHA_EFF_MIN: float = 0.02

# W43 (per-kz alpha): bound for a per-killzone conformal miscoverage alpha —
# must lie in the open interval (0, ALPHA_KZ_MAX). 0 would degenerate the
# quantile (q_hat = max score -> empty sets -> act on everything); >= 0.5 is
# not a "confidence" set anymore (below coin-flip coverage target).
ALPHA_KZ_MAX: float = 0.5

# W47 (APS/RAPS conformal modes): the set-construction mode selected by
# --conformal-mode. "threshold" = the pre-W47 score 1 - p_y (default,
# byte-identical); "aps" = randomized cumulative-proba sets (Romano et al.
# 2020); "raps" = APS + size regularization (Angelopoulos et al. 2021).
CONFORMAL_MODES: tuple = ("threshold", "aps", "raps")

# W47: RAPS defaults (the paper defaults). NOTE: with K=3 classes and
# k_reg >= 3 the regularizer is identically 0 (RAPS == APS), so the useful
# grid is k_reg < K — the CLI accepts comma lists (--raps-k-reg 1,2,3,5).
DEFAULT_RAPS_K_REG: int = 5
DEFAULT_RAPS_LAMBDA: float = 0.1
# W47: seed for the APS/RAPS randomization U ~ U(0,1) — re-seeded per call, so
# sets are a deterministic function of (probas, seed); never touches the
# global RNG (the default threshold mode draws nothing at all).
DEFAULT_CONFORMAL_SEED: int = 42


def parse_raps_grid(raw, *, name: str, integer: bool = False):
    """W47: parse a RAPS hyperparameter CLI value into a validated tuple.

    Accepts a comma string (``"1,2,3"`` / ``"0.05,0.1"``), a single scalar, or
    an iterable. ``integer=True`` -> ``k_reg`` entries (ints >= 1); else
    ``lambda`` entries (floats >= 0, finite). Empty/None -> the single
    default (``DEFAULT_RAPS_K_REG`` / ``DEFAULT_RAPS_LAMBDA``). Anything
    invalid raises ``ValueError`` (loud, never silently clamped).
    """
    default = DEFAULT_RAPS_K_REG if integer else DEFAULT_RAPS_LAMBDA
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return (default,)
    parts: list
    if isinstance(raw, str):
        parts = [p.strip() for p in raw.split(",") if p.strip()]
    elif isinstance(raw, (int, float)):
        parts = [raw]
    else:
        parts = list(raw)
    if not parts:
        return (default,)
    out: list = []
    for p in parts:
        try:
            v = float(p)
        except (TypeError, ValueError) as e:
            raise ValueError(f"bad {name} entry {p!r}: {e}") from e
        if not np.isfinite(v):
            raise ValueError(f"{name} entry {p!r} is not finite")
        if integer:
            if not float(v).is_integer() or int(v) < 1:
                raise ValueError(f"{name} entries must be integers >= 1, got {p!r}")
            out.append(int(v))
        else:
            if v < 0.0:
                raise ValueError(f"{name} entries must be >= 0, got {p!r}")
            out.append(float(v))
    # dedupe, keep order
    return tuple(dict.fromkeys(out))


def make_conformal_advisor(
    mode: str,
    alpha: float,
    flat_mass: float = 0.0,
    raps_k_reg: int = DEFAULT_RAPS_K_REG,
    raps_lambda: float = DEFAULT_RAPS_LAMBDA,
    conformal_seed: int = DEFAULT_CONFORMAL_SEED,
) -> ConformalAdvisor:
    """W47: factory for the per-group/pooled conformal advisor class by mode.

    ``threshold`` -> :class:`ConformalAdvisor` (pre-W47, byte-identical);
    ``aps`` -> :class:`APSConformalAdvisor`; ``raps`` ->
    :class:`RAPSConformalAdvisor`. Unknown mode -> ``ValueError``.
    """
    if mode == "threshold":
        return ConformalAdvisor(alpha=alpha, flat_mass=float(flat_mass))
    if mode == "aps":
        return APSConformalAdvisor(
            alpha=alpha, flat_mass=float(flat_mass), rng_seed=int(conformal_seed)
        )
    if mode == "raps":
        return RAPSConformalAdvisor(
            alpha=alpha,
            flat_mass=float(flat_mass),
            raps_k_reg=int(raps_k_reg),
            raps_lambda=float(raps_lambda),
            rng_seed=int(conformal_seed),
        )
    raise ValueError(f"conformal mode must be one of {CONFORMAL_MODES}, got {mode!r}")


def parse_alpha_kz(raw: str | dict | None) -> dict[str, float]:
    """W43: parse ``--alpha-kz "SB_PM=0.15,SB_AM=0.10"`` into ``{"SB_PM": 0.15, ...}``.

    Empty/None -> ``{}`` (the default: byte-identical pre-W43 behavior — every
    group uses the global ``alpha``). Validation: each key must be a known
    killzone (``sbdrl.labels.KILLZONE_COLS``) and each value a float in the
    OPEN interval ``(0, ALPHA_KZ_MAX)``; anything else raises ``ValueError``
    (unknown killzone -> error, never silently ignored). A dict input is
    validated the same way and returned as ``{str(k): float(v)}``.
    """
    from sbdrl.labels import KILLZONE_COLS

    if raw is None:
        return {}
    if isinstance(raw, str):
        if not raw.strip():
            return {}
        items: list[tuple[str, str]] = []
        for part in raw.split(","):
            part = part.strip()
            if not part:
                continue
            if "=" not in part:
                raise ValueError(
                    f"bad --alpha-kz item {part!r}: expected '<KILLZONE>=<alpha>' "
                    f"(e.g. 'SB_PM=0.15,SB_AM=0.10')"
                )
            kz, _, val = part.partition("=")
            items.append((kz.strip(), val.strip()))
        raw_dict: dict[str, str] = dict(items)
    elif isinstance(raw, dict):
        raw_dict = {str(k): v for k, v in raw.items()}
    else:
        raise ValueError(f"--alpha-kz must be a string or dict, got {type(raw).__name__}")
    out: dict[str, float] = {}
    for kz, val in raw_dict.items():
        if kz not in KILLZONE_COLS:
            raise ValueError(
                f"unknown killzone {kz!r} in --alpha-kz (known: {list(KILLZONE_COLS)})"
            )
        try:
            a = float(val)
        except (TypeError, ValueError) as e:
            raise ValueError(f"bad alpha {val!r} for killzone {kz!r} in --alpha-kz: {e}") from e
        if not 0.0 < a < ALPHA_KZ_MAX:
            raise ValueError(
                f"--alpha-kz alpha for {kz!r} must be in the open interval "
                f"(0, {ALPHA_KZ_MAX}), got {a}"
            )
        out[kz] = a
    return out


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


def _logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Logit of p with clipping so p=0/1 stays finite (Platt input)."""
    p = np.clip(np.asarray(p, dtype=float), eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


class PlattCalibrator:
    """Platt scaling on the LOGIT of the probability (week-7 alternative to isotonic).

    Fits ``logistic regression on logit(p)`` — the standard Platt scaling — so the
    calibrated output is a sigmoid of the logit, well behaved at the extremes where
    isotonic can be step-like. Selected over isotonic via ``cal_method="auto"`` on
    val Brier only (see train.py); default remains isotonic.
    """

    def __init__(self) -> None:
        from sklearn.linear_model import LogisticRegression

        self.lr = LogisticRegression()

    def fit(self, p: np.ndarray, y_true: np.ndarray) -> PlattCalibrator:
        self.lr.fit(_logit(p).reshape(-1, 1), np.asarray(y_true))
        return self

    def predict(self, p: np.ndarray) -> np.ndarray:
        return self.lr.predict_proba(_logit(p).reshape(-1, 1))[:, 1]


class ShrinkCalibrator:
    """W35: val-selected shrinkage toward the base rate — ``p' = w*p + (1-w)*base``.

    Motivation (gate v2 ECE blocker): the raw GBM probas are overconfident at the
    extremes, so isotonic/auto leave OOS ECE at 0.063-0.084; shrinking toward the
    base rate cut ECE 0.0698 -> 0.041-0.044 at ``w in [0.7, 0.8]`` on the baseline OOS
    (offline feasibility). This class makes that HONEST: ``w`` is chosen by
    ``cv_folds``-fold cross-validation WITHIN the given (held-out val) slice only,
    minimizing CV Brier over ``w_grid`` — never touching OOS. ``w=1.0`` (identity) is
    in the grid, so a well-calibrated slice keeps the raw proba; ties resolve toward
    the LARGER ``w`` (identity-leaning, conservative against over-shrinking).

    ``base`` is the mean of ``y_true`` on the WHOLE fit slice (refit after the CV) —
    the same held-out data the CV used, so the entire procedure is val-only.
    Degenerate slices (n < 2 or a single class) keep the identity ``w=1.0``: there is
    no signal to calibrate against, so the raw proba is left alone.

    Attributes after ``fit``: ``w_`` (selected weight), ``base_`` (base rate),
    ``cv_brier_`` ({w: CV Brier}), ``cv_brier_best_``, ``n_``.
    """

    def __init__(
        self,
        w_grid: tuple = SHRINK_W_GRID,
        cv_folds: int = SHRINK_CV_FOLDS,
    ) -> None:
        self.w_grid = tuple(float(w) for w in w_grid)
        if not self.w_grid or any(not 0.0 <= w <= 1.0 for w in self.w_grid):
            raise ValueError(f"w_grid must be weights in [0, 1], got {w_grid!r}")
        self.cv_folds = int(cv_folds)
        self.w_: float = 1.0
        self.base_: float = 0.5
        self.cv_brier_: dict[float, float] = {}
        self.cv_brier_best_: float | None = None
        self.n_: int = 0

    def fit(self, y_true: np.ndarray, p: np.ndarray) -> ShrinkCalibrator:
        from sklearn.model_selection import KFold

        y = np.asarray(y_true, dtype=float)
        p = np.clip(np.asarray(p, dtype=float), 0.0, 1.0)
        if len(y) != len(p):
            raise ValueError("y_true must align with p")
        n = len(y)
        self.n_ = int(n)
        self.base_ = float(y.mean()) if n else 0.5
        if n < 2 or np.unique(y).size < 2:
            # degenerate slice: no signal to calibrate against -> identity
            self.w_ = 1.0
            self.cv_brier_ = {w: float("nan") for w in self.w_grid}
            self.cv_brier_best_ = None
            return self
        k = max(2, min(self.cv_folds, n))
        # time-ordered folds (shuffle=False): the CV stays conservative under
        # regime drift inside the val tail; fully deterministic (no seed needed)
        splitter = KFold(n_splits=k, shuffle=False)
        sse = {w: 0.0 for w in self.w_grid}
        for tr, te in splitter.split(p):
            base_tr = float(y[tr].mean())
            for w in self.w_grid:
                p_te = w * p[te] + (1.0 - w) * base_tr
                sse[w] += float(np.sum((p_te - y[te]) ** 2))
        self.cv_brier_ = {w: sse[w] / n for w in self.w_grid}
        # ties -> LARGER w (identity-leaning): iterate descending, replace only on a
        # strict improvement
        best_w, best_b = 1.0, float("inf")
        for w in sorted(self.w_grid, reverse=True):
            b = self.cv_brier_[w]
            if b < best_b - 1e-12:
                best_w, best_b = w, b
        self.w_ = float(best_w)
        self.cv_brier_best_ = float(best_b)
        return self

    def predict(self, p: np.ndarray) -> np.ndarray:
        """Shrunk probability ``w*p + (1-w)*base``, clipped to [0, 1]."""
        p = np.clip(np.asarray(p, dtype=float), 0.0, 1.0)
        return np.clip(self.w_ * p + (1.0 - self.w_) * self.base_, 0.0, 1.0)


class BetaCalibrator:
    """W39: 3-parameter BETA calibration (Kull & Nielsen 2019) in logit space.

    ``p' = sigmoid(a*L + b + c*|L|)`` with ``L = logit(p)``. The ``c*|L|`` term makes
    the map asymmetric in the two logit tails — that is the beta calibrator (it is
    the logistic form of the Beta-CDF mapping; Platt is the ``c=0`` special case,
    so beta strictly generalizes it). Raw GBM probas are overconfident at BOTH
    extremes; isotonic at small n is step-like. ``(a, b, c)`` are fit by
    ``scipy.optimize.minimize`` (L-BFGS-B, deterministic fixed init ``(1, 0, 0)`` =
    identity) minimizing the Bernoulli log-loss of ``p'`` on the given (held-out
    val) slice ONLY — never OOS. Degenerate slices (n < 2 or single class) keep the
    identity ``(1, 0, 0)``.

    Attributes after ``fit``: ``a_``, ``b_``, ``c_``, ``nll_`` (mean NLL at the
    optimum), ``n_``.
    """

    _EPS = 1e-6

    def __init__(self) -> None:
        self.a_: float = 1.0
        self.b_: float = 0.0
        self.c_: float = 0.0
        self.nll_: float | None = None
        self.n_: int = 0

    def _map(self, p: np.ndarray) -> np.ndarray:
        L = _logit(p, eps=self._EPS)
        z = self.a_ * L + self.b_ + self.c_ * np.abs(L)
        # numerically stable sigmoid
        return np.where(z >= 0, 1.0 / (1.0 + np.exp(-z)), np.exp(z) / (1.0 + np.exp(z)))

    def fit(self, y_true: np.ndarray, p: np.ndarray) -> BetaCalibrator:
        from scipy.optimize import minimize

        y = np.asarray(y_true, dtype=float)
        p = np.clip(np.asarray(p, dtype=float), self._EPS, 1.0 - self._EPS)
        if len(y) != len(p):
            raise ValueError("y_true must align with p")
        n = len(y)
        self.n_ = int(n)
        if n < 2 or np.unique(y).size < 2:
            # degenerate slice: no signal to calibrate against -> identity (1, 0, 0)
            self.a_, self.b_, self.c_ = 1.0, 0.0, 0.0
            self.nll_ = None
            return self
        L = _logit(p, eps=self._EPS)
        absL = np.abs(L)

        def nll(theta: np.ndarray) -> float:
            a, b, c = theta
            z = a * L + b + c * absL
            # log-loss via log-sigmoid (stable): -(y*log(sig(z)) + (1-y)*log(1-sig(z)))
            # = mean(softplus(z) - y*z)
            return float(np.mean(np.logaddexp(0.0, z) - y * z))

        res = minimize(
            nll,
            x0=np.array([1.0, 0.0, 0.0]),  # identity init — deterministic
            method="L-BFGS-B",
            bounds=[(0.0, 20.0), (-20.0, 20.0), (-20.0, 20.0)],
        )
        self.a_, self.b_, self.c_ = (float(v) for v in res.x)
        self.nll_ = float(res.fun)
        return self

    def predict(self, p: np.ndarray) -> np.ndarray:
        """Calibrated probability ``sigmoid(a*L + b + c*|L|)`` in [0, 1]."""
        return np.clip(self._map(np.asarray(p, dtype=float)), 0.0, 1.0)


def fit_calibrator(y_true: np.ndarray, proba: np.ndarray, method: str = "isotonic"):
    """Fit a probability calibrator on (y_true, proba) and return the fitted object.

    Fit this ONLY on a held-out (purged/embargoed) slice — fitting on the model's own
    training data makes cal_brier=0 in-sample (ROUND5 P0-4 leak). Week-7: in
    ``train.py`` the calibrator is fit on the EXPANDING val tail (all purged val
    events up to the fold), while ``cal_brier`` stays on the held-out tail.

    ``method``: ``"isotonic"`` (default), ``"platt"`` (logistic on logit(p)),
    ``"shrink"`` (W35: CV-selected shrinkage toward the base rate, see
    :class:`ShrinkCalibrator`), or ``"beta"`` (W39: 3-parameter beta calibration,
    see :class:`BetaCalibrator`). ``"auto"`` is resolved by the caller on val Brier
    only (see train.py).
    """
    p = proba[:, -1] if proba.ndim == 2 else proba
    if method == "isotonic":
        ir = IsotonicRegression(out_of_bounds="clip")
        ir.fit(p, y_true)
        return ir
    if method == "platt":
        return PlattCalibrator().fit(p, y_true)
    if method == "shrink":
        return ShrinkCalibrator().fit(y_true, p)
    if method == "beta":
        return BetaCalibrator().fit(y_true, p)
    raise ValueError(
        f"method must be one of {CAL_METHODS} (or 'auto' resolved by the caller), got {method!r}"
    )


def apply_calibrator(calibrator, proba: np.ndarray) -> np.ndarray:
    """Apply a fitted calibrator to new (held-out) probabilities."""
    p = proba[:, -1] if proba.ndim == 2 else proba
    if hasattr(calibrator, "predict_proba"):
        return calibrator.predict_proba(p.reshape(-1, 1))[:, 1]
    return calibrator.predict(p)


# W30: Mondrian calibration — one calibrator per group (killzone). Motivation: pooled
# OOS base rates differ sharply per killzone (AM ~0.56, PM ~0.25 on the 3sym pool),
# so a single global isotonic/Platt curve cannot be calibrated everywhere; per-group
# calibrators fit on the same held-out expanding val tail fix exactly the low-bin /
# top-bin miscalibration that drove ECE to 0.06+ (see ROUND22). Groups with fewer
# than ``min_group_n`` expanding-tail events fall back to the global calibrator.
GROUP_CAL_DEFAULT_KEY = "__default__"


def fit_group_calibrators(
    y_true: np.ndarray,
    proba: np.ndarray,
    groups: np.ndarray,
    method: str = "isotonic",
    min_group_n: int = 30,
) -> dict:
    """Fit one calibrator per group on the SAME held-out slice; plus a global fallback."""
    p = proba[:, -1] if proba.ndim == 2 else proba
    groups = np.asarray(groups)
    out: dict = {GROUP_CAL_DEFAULT_KEY: fit_calibrator(y_true, p, method=method)}
    for g in np.unique(groups):
        m = groups == g
        if int(m.sum()) >= min_group_n:
            out[g] = fit_calibrator(np.asarray(y_true)[m], p[m], method=method)
    return out


def apply_group_calibrators(calibrators: dict, proba: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Apply per-group calibrators row-wise; unknown groups use the global fallback."""
    p = proba[:, -1] if proba.ndim == 2 else proba
    groups = np.asarray(groups)
    out = np.empty(p.shape, dtype=float)
    default = calibrators[GROUP_CAL_DEFAULT_KEY]
    for g in np.unique(groups):
        m = groups == g
        out[m] = apply_calibrator(calibrators.get(g, default), p[m])
    return out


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
    """Threshold split-conformal set over 3 classes using calibrated probs.

    q_hat = (1-alpha) quantile of conformity scores s = 1 - p_true_class on a calibration set.
    Prediction set = {c : p_c >= 1 - q_hat}. Singleton => act; else abstain.

    Week-5: ``fit`` is called on the POOLED purged/embargoed val tails of all
    WFO folds by default (``train_advisor(tune_mode="pooled")``) — a per-fold
    tail of ~20-40 events estimates the (1-alpha) quantile at an extreme and
    the singleton rule then never fires (ROUND6: gbm-v3 acted on 0/858 events).
    ``n_cal`` records the calibration-set size so the quantile's reliability is
    auditable; OOS coverage must land in [0.85, 0.95] for alpha in {0.05..0.15}.

    W47: ``mode`` is ``"threshold"`` here (the pre-W47 score); the subclasses
    :class:`APSConformalAdvisor` / :class:`RAPSConformalAdvisor` override
    :meth:`_conformity_scores` and :meth:`predict_set` with the cumulative
    rules. ``fit`` below is shared: it sorts whatever
    :meth:`_conformity_scores` returns and takes the same finite-sample
    quantile ``ceil((n+1)(1-alpha))`` (capped at n).
    """

    alpha: float = 0.10
    q_hat: float | None = None
    classes: tuple = CONFORMAL_CLASSES
    n_cal: int = 0
    flat_mass: float = 0.0
    mode: str = "threshold"  # W47: "threshold" | "aps" | "raps" (subclasses)

    def _conformity_scores(self, proba_cal: np.ndarray, y_true: np.ndarray) -> np.ndarray:
        """Conformity score per calibration sample (threshold: ``1 - p_true``).

        W47: subclasses override (APS/RAPS use the randomized cumulative
        score); the parent expression is kept verbatim so the default mode is
        byte-identical to pre-W47.
        """
        class_index = {c: i for i, c in enumerate(self.classes)}
        return 1.0 - proba_cal[np.arange(len(y_true)), [class_index[int(v)] for v in y_true]]

    def fit(self, proba_cal: np.ndarray, y_true: np.ndarray) -> ConformalAdvisor:
        proba_cal = np.asarray(proba_cal, dtype=float)
        scores_arr = np.sort(np.asarray(self._conformity_scores(proba_cal, y_true), dtype=float))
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

    def adapt_aci(
        self,
        proba_cal: np.ndarray,
        y_true: np.ndarray,
        gamma: float = 0.02,
        alpha_eff: float | None = None,
    ) -> dict:
        """W11: adaptive conformal inference (Gibbs & Candès 2021) update of ``q_hat``.

        Walks the calibration sequence IN ORDER and applies the ACI recursion in
        score space, ``q <- clip(q + gamma * (err_t - alpha_eff), 0, 1)`` with
        ``err_t = 1`` iff the true class fell outside the set ``{scores <= q}`` built
        from the previous ``q`` — a miss widens the set, a hit narrows it, so the
        long-run miss rate tracks ``alpha_eff``. Use ONLY on held-out data (the
        pooled purged val tails in time order) — adapting on OOS/test labels would
        leak. ``alpha_eff`` defaults to ``self.alpha``. Returns the adaptation
        record ``{gamma, n_steps, q0, q_final, n_err}``.

        W47: only defined for the threshold mode (the ACI recursion is written
        in ``1 - p_y`` score space); aps/raps modes raise ``ValueError``.
        """
        assert self.q_hat is not None, "fit() first"
        if self.mode != "threshold":  # W47: ACI recursion is threshold-score space only
            raise ValueError(
                f"adapt_aci is only defined for conformal mode 'threshold', got {self.mode!r} "
                "(W47: aps/raps use the cumulative score, not 1 - p_y)"
            )
        if not 0.0 < gamma <= 1.0:
            raise ValueError(f"gamma must be in (0, 1], got {gamma}")
        a_eff = float(self.alpha if alpha_eff is None else alpha_eff)
        class_index = {c: i for i, c in enumerate(self.classes)}
        proba_cal = np.asarray(proba_cal, dtype=float)
        y_true = np.asarray(y_true)
        if len(y_true) != proba_cal.shape[0]:
            raise ValueError("y_true must align with proba_cal rows")
        q0 = float(self.q_hat)
        q = q0
        n_err = 0
        for i in range(len(y_true)):
            hit = proba_cal[i, class_index[int(y_true[i])]] >= 1.0 - q
            err = 0.0 if hit else 1.0
            n_err += int(err)
            q = min(1.0, max(0.0, q + gamma * (err - a_eff)))
        self.q_hat = float(q)
        return {
            "gamma": float(gamma),
            "alpha_eff": a_eff,
            "n_steps": int(len(y_true)),
            "q0": q0,
            "q_final": float(q),
            "n_err": int(n_err),
        }


@dataclass
class APSConformalAdvisor(ConformalAdvisor):
    """W47: APS — adaptive prediction sets (Romano et al. 2020, arXiv:2006.02544).

    Conformity score of a sample with true class ``y``:
    ``s = sum_{j: p_(j) > p_y} p_(j) + U * p_y`` — the RANDOMIZED cumulative
    probability up to and including the true class in the descending-sorted
    proba row (stable tie-break by class index), ``U ~ U(0,1)``. The prediction
    set is ``{y : cum_{j: p_(j) > p_y} p_(j) + U*p_y <= q_hat}`` with a FRESH
    ``U`` per row and ``q_hat`` the same finite-sample quantile as the parent
    (``ceil((n+1)(1-alpha))/n`` of the calibration scores). Because the score
    is non-decreasing in the rank, the set is always a PREFIX of the sorted
    classes. Marginal coverage ``P(Y in C(X)) >= 1 - alpha`` holds exactly
    like for any conformity score (finite sample, exchangeable).

    Determinism / zero-NaN: every ``U`` is drawn from
    ``np.random.default_rng(self.rng_seed)`` re-seeded PER CALL (fit draws
    ``n_cal`` values; predict_set draws ``n_rows``), so the sets are a pure
    function of (proba rows, seed) and never touch the global RNG. Probas are
    clipped to [0, 1] before sorting (no NaN can enter); an all-zero row gets
    score 0 everywhere and is covered by any ``q_hat >= 0``.
    """

    mode: str = "aps"
    rng_seed: int = DEFAULT_CONFORMAL_SEED

    def _u(self, n: int) -> np.ndarray:
        """Deterministic uniform draw of length n from the seeded RNG."""
        return np.random.default_rng(int(self.rng_seed)).random(int(n))

    def _sorted(self, proba: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (sorted_proba [n,K] desc, order [n,K]) with stable ties; proba clipped."""
        p = np.clip(np.asarray(proba, dtype=float), 0.0, 1.0)
        if p.ndim != 2:
            raise ValueError(f"proba must be 2-D [n, K], got shape {p.shape}")
        order = np.argsort(-p, axis=1, kind="stable")
        return np.take_along_axis(p, order, axis=1), order

    def _reg(self, ranks0: np.ndarray) -> np.ndarray:
        """RAPS size regularization on 0-indexed ranks — 0 for plain APS."""
        return np.zeros_like(ranks0, dtype=float)

    def _score_matrix(self, proba: np.ndarray, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(S, order): S[i, r] = score of the class at sorted rank r in row i.

        ``S[i, r] = cum_{l<r} p_(l) + u_i * p_(r) + reg(r)`` (reg = 0 for APS).
        Non-decreasing in r, so ``S <= q_hat`` is a prefix of the sorted order.
        """
        ps, order = self._sorted(proba)
        cum = np.cumsum(ps, axis=1)
        cum_before = cum - ps
        ranks0 = np.arange(ps.shape[1])[None, :]
        S = cum_before + u[:, None] * ps + self._reg(ranks0)
        return S, order

    def _conformity_scores(self, proba_cal: np.ndarray, y_true: np.ndarray) -> np.ndarray:
        """APS calibration scores: randomized cumulative proba at the true class rank."""
        proba_cal = np.asarray(proba_cal, dtype=float)
        y_true = np.asarray(y_true)
        if len(y_true) != proba_cal.shape[0]:
            raise ValueError("y_true must align with proba_cal rows")
        class_index = {c: i for i, c in enumerate(self.classes)}
        y_col = np.array([class_index[int(v)] for v in y_true])
        u = self._u(len(y_true))
        S, order = self._score_matrix(proba_cal, u)
        # rank (0-indexed) of the true class within each row's sorted order
        rank_of = (order == y_col[:, None]).argmax(axis=1)
        return S[np.arange(len(y_true)), rank_of]

    def predict_set(self, proba_cal: np.ndarray) -> np.ndarray:
        """Boolean set matrix [n, K]: class at rank r in the set iff ``S[i, r] <= q_hat``."""
        assert self.q_hat is not None, "fit() first"
        proba_cal = np.asarray(proba_cal, dtype=float)
        u = self._u(proba_cal.shape[0])  # fresh, deterministic per call
        S, order = self._score_matrix(proba_cal, u)
        in_set_sorted = (S <= float(self.q_hat)).astype("int8")
        out = np.zeros(proba_cal.shape, dtype="int8")
        np.put_along_axis(out, order, in_set_sorted, axis=1)
        return out


@dataclass
class RAPSConformalAdvisor(APSConformalAdvisor):
    """W47: RAPS — regularized APS (Angelopoulos et al. 2021, arXiv:2009.14715).

    Adds the size penalty ``lambda * max(0, rank - k_reg)`` (rank 1-indexed) to
    the APS score, both in the calibration scores and in the set membership —
    classes beyond the ``k_reg``-th sorted class must "pay" ``lambda`` each,
    which shrinks the sets when the proba mass is spread over many classes.
    Still a valid conformity score, so the marginal ``>= 1 - alpha`` coverage
    guarantee is unchanged; only the EFFICIENCY (set size) moves.

    NOTE: with K classes and ``k_reg >= K`` the penalty is identically 0 and
    RAPS == APS (our K=3, so the paper default ``k_reg=5`` degenerates — the
    informative grid is ``k_reg < K``, e.g. ``--raps-k-reg 1,2,3,5``).
    """

    mode: str = "raps"
    raps_k_reg: int = DEFAULT_RAPS_K_REG
    raps_lambda: float = DEFAULT_RAPS_LAMBDA

    def __post_init__(self) -> None:
        k = int(self.raps_k_reg)
        lam = float(self.raps_lambda)
        if k < 1:
            raise ValueError(f"raps_k_reg must be an integer >= 1, got {self.raps_k_reg!r}")
        if not np.isfinite(lam) or lam < 0.0:
            raise ValueError(f"raps_lambda must be a finite float >= 0, got {self.raps_lambda!r}")
        self.raps_k_reg = k
        self.raps_lambda = lam

    def _reg(self, ranks0: np.ndarray) -> np.ndarray:
        """lambda * max(0, (rank0 + 1) - k_reg) broadcast over rows."""
        return float(self.raps_lambda) * np.maximum(0, ranks0 + 1 - int(self.raps_k_reg))


@dataclass
class MondrianConformalAdvisor:
    """Mondrian (per-group) conformal sets — week-7 (ROUND8, w7-confidence).

    ONE pooled quantile cannot give honest coverage when the groups are
    heterogeneous (gbm-v5-w45: pooled OOS coverage 0.68, below the
    [0.85, 0.95] band, because the pooled quantile under-covers the harder
    killzones). Mondrian: fit one :class:`ConformalAdvisor` per group (killzone)
    on the pooled purged val tails, so each group gets its own finite-sample
    guarantee ``coverage_g >= 1 - alpha`` on its own calibration points; a
    pooled ``default`` advisor is kept as the fallback for groups unseen at fit
    time (OOS killzone with no val events).

    ``fit(proba_cal, y_true, groups)`` / ``predict_set(proba_cal, groups)`` —
    the group of each row selects the quantile used for that row. The act rule
    itself is UNCHANGED (singleton {win} AND p_cal >= p_thresh — the sets just
    come from the per-group quantiles now).

    W11 (w11-coverage): ``alpha_margin`` (default 0.0) gives each group its own
    EFFECTIVE miscoverage ``alpha_eff_g = max(alpha - alpha_margin, ALPHA_EFF_MIN)``
    — a documented safety margin targeting per-group val coverage
    ``1 - alpha + margin`` to absorb val->OOS regime drift (OOS coverage was
    0.72-0.77 with plain per-group alpha). ``alpha_eff`` records the per-group
    value actually used (including the pooled fallback under ``"default"``).
    ``adapt_aci`` then optionally refines each group's quantile online (ACI)
    over the pooled val tail in time order.

    W43 (per-kz alpha, e.g. ``--alpha-kz SB_PM=0.15``): ``alpha_kz`` is a
    ``{killzone: alpha}`` dict that REPLACES the global ``alpha`` as the base
    miscoverage for that group only — ``alpha_eff_g = max(alpha_kz[g] -
    margin_g, ALPHA_EFF_MIN)`` — before the margin is applied (parse/validate
    via :func:`parse_alpha_kz`). Mondrian validity is per class (Barber et
    al. 2021), so a different alpha per group keeps the finite-sample
    per-group guarantee ``coverage_g >= 1 - alpha_kz[g]``; only the TARGET
    changes, not the validity. Semantics: LARGER alpha -> smaller q_hat ->
    NARROWER sets (lower coverage target) -> MORE singleton acts in that
    killzone. Default ``{}`` = every group uses ``alpha`` — byte-identical
    to the pre-W43 behavior. ``alpha_eff`` still records the effective
    (post-margin) alpha actually used per group.

    W47 (APS/RAPS): ``conformal_mode`` (``threshold`` default = byte-identical
    pre-W47), ``raps_k_reg`` / ``raps_lambda`` / ``conformal_seed`` select the
    per-group advisor CLASS via :func:`make_conformal_advisor` — Mondrian is
    preserved (one advisor per killzone, per-group finite-sample guarantee
    ``coverage_g >= 1 - alpha_g`` holds for ANY conformity score, so it holds
    for the APS/RAPS cumulative scores too). ``predict_set`` keeps the
    threshold fast path byte-identical and delegates to the per-group
    cumulative ``predict_set`` for aps/raps. ``adapt_aci`` is threshold-only
    (raises for aps/raps). The act rule is unchanged (singleton {win} AND
    ``p_cal >= p_thresh``).
    """

    alpha: float = 0.10
    flat_mass: float = 0.0
    classes: tuple = CONFORMAL_CLASSES
    alpha_margin: float | dict = (
        0.0  # W11: scalar or {group: margin}; alpha_eff = max(alpha - margin, ALPHA_EFF_MIN)
    )
    alpha_kz: dict = field(default_factory=dict)  # W43: {killzone: base alpha} override
    # W47: conformal set-construction mode (threshold = pre-W47 byte-identical)
    # + RAPS regularization + the APS/RAPS randomization seed
    conformal_mode: str = "threshold"
    raps_k_reg: int = DEFAULT_RAPS_K_REG
    raps_lambda: float = DEFAULT_RAPS_LAMBDA
    conformal_seed: int = DEFAULT_CONFORMAL_SEED
    advisors: dict = field(default_factory=dict)  # group str -> ConformalAdvisor
    default: ConformalAdvisor | None = None  # pooled fallback for unseen groups
    n_cal: dict = field(default_factory=dict)  # group str -> n calibration points
    alpha_eff: dict = field(default_factory=dict)  # group str -> effective alpha used

    def __post_init__(self) -> None:
        # W43: validate the per-kz alpha dict at construction (unknown group
        # keys and out-of-range alphas fail loudly here, not at fit time).
        if self.alpha_kz is None:
            self.alpha_kz = {}
        ak = {str(k): float(v) for k, v in dict(self.alpha_kz).items()}
        for k, a in ak.items():
            if not 0.0 < a < ALPHA_KZ_MAX:
                raise ValueError(
                    f"alpha_kz[{k!r}] must be in the open interval (0, {ALPHA_KZ_MAX}), got {a}"
                )
        self.alpha_kz = ak
        # W47: validate the conformal mode + RAPS knobs at construction (loud)
        if self.conformal_mode not in CONFORMAL_MODES:
            raise ValueError(
                f"conformal_mode must be one of {CONFORMAL_MODES}, got {self.conformal_mode!r}"
            )
        kreg = int(self.raps_k_reg)
        lam = float(self.raps_lambda)
        if kreg < 1:
            raise ValueError(f"raps_k_reg must be an integer >= 1, got {self.raps_k_reg!r}")
        if not np.isfinite(lam) or lam < 0.0:
            raise ValueError(f"raps_lambda must be a finite float >= 0, got {self.raps_lambda!r}")
        self.raps_k_reg = kreg
        self.raps_lambda = lam
        self.conformal_seed = int(self.conformal_seed)

    def _make_advisor(self, alpha: float) -> ConformalAdvisor:
        """W47: per-group advisor of the class selected by ``conformal_mode``."""
        return make_conformal_advisor(
            self.conformal_mode,
            alpha,
            flat_mass=self.flat_mass,
            raps_k_reg=self.raps_k_reg,
            raps_lambda=self.raps_lambda,
            conformal_seed=self.conformal_seed,
        )

    def _alpha_eff(self, alpha: float, group: str | None = None) -> float:
        """W11: effective miscoverage with the safety margin, floored at ALPHA_EFF_MIN.

        ``alpha_margin`` is a scalar (same margin every group) or a
        ``{group: margin}`` dict for a genuinely per-killzone selection; the
        pooled fallback group key is ``"default"``.
        """
        m = self.alpha_margin
        if isinstance(m, dict):
            m = float(m.get(group, m.get("default", 0.0)))
        return float(max(alpha - float(m), ALPHA_EFF_MIN))

    def fit(
        self, proba_cal: np.ndarray, y_true: np.ndarray, groups: np.ndarray
    ) -> MondrianConformalAdvisor:
        proba_cal = np.asarray(proba_cal, dtype=float)
        y_true = np.asarray(y_true)
        groups = np.asarray(groups)
        if len(groups) != len(y_true):
            raise ValueError("groups must align with y_true")
        # pooled default — also the fallback for groups unseen at predict time
        # (W11: also margined, so unseen OOS groups get the conservative quantile)
        # W43: the per-kz base alpha overrides the global alpha for that group
        # (parse_alpha_kz); "default" may be overridden with the key "default"
        a_def = self._alpha_eff(float(self.alpha_kz.get("default", self.alpha)), "default")
        # W47: the pooled fallback is the advisor class selected by conformal_mode
        self.default = self._make_advisor(a_def).fit(proba_cal, y_true)
        self.alpha_eff = {"default": a_def}
        self.advisors = {}
        self.n_cal = {}
        for g in np.unique(groups):
            m = groups == g
            a_g = self._alpha_eff(float(self.alpha_kz.get(str(g), self.alpha)), str(g))
            adv = self._make_advisor(a_g).fit(proba_cal[m], y_true[m])
            self.advisors[str(g)] = adv
            self.n_cal[str(g)] = int(m.sum())
            self.alpha_eff[str(g)] = a_g
        return self

    def adapt_aci(
        self,
        proba_cal: np.ndarray,
        y_true: np.ndarray,
        groups: np.ndarray,
        gamma: float = 0.02,
    ) -> dict:
        """W11: per-group ACI (Gibbs & Candès 2021) refinement of the quantiles.

        Walks the sequence IN ORDER; for each row the group's current quantile
        builds the set, the miss indicator drives the ACI recursion in score space
        ``q_g <- clip(q_g + gamma * (err_t - alpha_eff_g), 0, 1)`` (a miss widens
        the set ``{scores <= q_g}``), and the group advisor's ``q_hat`` is updated
        in place. Held-out (pooled val) data ONLY — never call this on OOS/test
        labels. Returns
        ``{gamma, n_steps, groups: {g: {alpha_eff, q0, q_final, n_err}}}``.
        """
        assert self.default is not None, "fit() first"
        if self.conformal_mode != "threshold":  # W47: ACI recursion is threshold-score space only
            raise ValueError(
                f"adapt_aci is only defined for conformal mode 'threshold', got "
                f"{self.conformal_mode!r} (W47: aps/raps use the cumulative score)"
            )
        if not 0.0 < gamma <= 1.0:
            raise ValueError(f"gamma must be in (0, 1], got {gamma}")
        class_index = {c: i for i, c in enumerate(self.classes)}
        proba_cal = np.asarray(proba_cal, dtype=float)
        y_true = np.asarray(y_true)
        groups = np.asarray(groups)
        if len(groups) != len(y_true) or len(groups) != proba_cal.shape[0]:
            raise ValueError("groups must align with proba_cal rows and y_true")
        q_state: dict[str, float] = {}
        rec: dict = {"gamma": float(gamma), "n_steps": int(len(y_true)), "groups": {}}
        for i in range(len(y_true)):
            g = str(groups[i])
            if g not in q_state:
                q_state[g] = self._q_hat(g)
                rec["groups"][g] = {
                    "alpha_eff": float(self.alpha_eff.get(g, self.alpha_eff["default"])),
                    "q0": float(q_state[g]),
                    "n_err": 0,
                }
            adv = self.advisors.get(g, self.default)
            assert adv is not None and adv.q_hat is not None
            hit = proba_cal[i, class_index[int(y_true[i])]] >= 1.0 - q_state[g]
            err = 0.0 if hit else 1.0
            if err:
                rec["groups"][g]["n_err"] += 1
            a_eff = float(self.alpha_eff.get(g, self.alpha_eff["default"]))
            q_state[g] = min(1.0, max(0.0, q_state[g] + gamma * (err - a_eff)))
            adv.q_hat = float(q_state[g])
        for g, r in rec["groups"].items():
            r["q_final"] = float(q_state[g])
        return rec

    def _q_hat(self, group) -> float:
        adv = self.advisors.get(str(group), self.default)
        assert adv is not None and adv.q_hat is not None
        return float(adv.q_hat)

    def predict_set(self, proba_cal: np.ndarray, groups: np.ndarray) -> np.ndarray:
        """Boolean set matrix [n, len(classes)] using each row's GROUP quantile.

        W47: ``conformal_mode="threshold"`` keeps the pre-W47 fast path
        (``p_c >= 1 - q_hat``, byte-identical); aps/raps delegate each group's
        rows to that group advisor's cumulative :meth:`predict_set`.
        """
        assert self.default is not None, "fit() first"
        proba_cal = np.asarray(proba_cal, dtype=float)
        groups = np.asarray(groups)
        if len(groups) != proba_cal.shape[0]:
            raise ValueError("groups must align with proba_cal rows")
        out = np.zeros(proba_cal.shape, dtype="int8")
        if self.conformal_mode == "threshold":
            for g in np.unique(groups):
                m = groups == g
                thresh = 1.0 - self._q_hat(g)
                out[m] = (proba_cal[m] >= thresh).astype("int8")
            return out
        # W47 aps/raps: per-group cumulative sets via the group advisor
        for g in np.unique(groups):
            m = groups == g
            adv = self.advisors.get(str(g), self.default)
            out[m] = adv.predict_set(proba_cal[m])
        return out

    def coverage(self, y_true: np.ndarray, proba_cal: np.ndarray, groups: np.ndarray) -> float:
        return set_coverage(y_true, self.predict_set(proba_cal, groups), classes=self.classes)

    def coverage_by_group(
        self, y_true: np.ndarray, proba_cal: np.ndarray, groups: np.ndarray
    ) -> dict:
        """Per-group empirical coverage {group: coverage} on (y_true, proba_cal, groups)."""
        class_index = {c: i for i, c in enumerate(self.classes)}
        y = np.asarray(y_true)
        sets = self.predict_set(proba_cal, groups)
        groups = np.asarray(groups)
        out: dict[str, float] = {}
        for g in np.unique(groups):
            idx = np.where(groups == g)[0]
            if idx.size == 0:
                continue
            hits = [bool(sets[j, class_index[int(v)]]) for j, v in zip(idx, y[idx], strict=True)]
            out[str(g)] = float(np.mean(hits)) if hits else float("nan")
        return out


def predict_set(conformal, proba_cal: np.ndarray, groups: np.ndarray | None = None) -> np.ndarray:
    """Dispatch ``predict_set`` for pooled OR Mondrian advisors.

    - ``MondrianConformalAdvisor`` requires ``groups`` (one quantile per group).
    - plain :class:`ConformalAdvisor` uses its single pooled quantile (``groups``
      ignored) — the week-5/6 behavior, kept behind ``mondrian=False``.
    """
    if isinstance(conformal, MondrianConformalAdvisor):
        if groups is None:
            raise ValueError("MondrianConformalAdvisor.predict_set needs groups")
        return conformal.predict_set(proba_cal, groups)
    return conformal.predict_set(proba_cal)
