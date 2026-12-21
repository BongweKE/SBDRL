"""W46 — 2-3 state Gaussian HMM regime model (lit-dl-drl DO-NEXT: regime as INPUT,
never a hard filter).

Pure-numpy Baum-Welch (no new dependency — hmmlearn would need an ADR + image rebuild;
the 1-D Gaussian-emission HMM is ~120 lines and fully deterministic). Used ONLY as a
feature source (:mod:`sbdrl.features.hmm` produces the ``hmm_`` group) — the HMM never
gates/filters events (W16-W18 hard-filter falsification; the lit review's "regime as
input, never a hard filter" rule).

Design (all causal, ADR-0009; zero-NaN):
- Fit on **1h log-returns per symbol** (the 1m grid is resampled ``closed='left',
  label='left'`` — the repo's HTF convention), rolling ``window_days`` window.
- Refit every ``refit_every_days`` trading days; a refit at day ``d`` uses ONLY 1h bars
  with date < d, so the parameters applied to bar ``t`` are always fitted on bars
  strictly before ``t`` (rolling window; expanding until ``window_days`` of history
  exist, but never before ``min_history_days`` — before the first refit the features
  are the uniform fallback, documented below).
- Per-bar posteriors are **forward-filtered** (causal) posteriors
  ``P(state_t | returns up to t)`` on the 1h grid, then broadcast to each 1m bar as the
  posterior of the **last completed 1h bar** (1h posterior shifted by one 1h bar, then
  ffilled onto the 1m index). Smoothing (forward-backward) would use bars after ``t``
  within the day — that is lookahead, so we filter. This is the documented deviation
  from "smoothed": filtered = causal; the difference is intraday only.
- State identity is canonical: after each fit the states are sorted by mean return
  ascending, so ``hmm_state0`` is (locally) the lowest-mean state. ``hmm_vol_state`` is
  the state with the highest emission VARIANCE of the active fit (the high-vol regime),
  constant within a refit segment.
- Zero-NaN: bars before the first possible refit get uniform posteriors ``1/K``,
  ``hmm_regime=0``, ``hmm_vol_state=0`` (deterministic fallback, distinguishable from a
  real fit by the uniform block).

Emissions: Gaussian on log returns with a variance floor. Determinism: quantile init,
fixed iteration cap + tol; no RNG anywhere (``seed`` is accepted for API symmetry but
unused — the fit is fully deterministic, which the future-mutation leakage test in
``tests/test_w46_hmm_bag.py`` relies on).
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

VAR_FLOOR = 1e-12
_LOG_2PI = math.log(2.0 * math.pi)


def _log_gauss(x: np.ndarray, mean: float, var: float) -> np.ndarray:
    """Vectorized log N(x | mean, var) (1-D)."""
    return -0.5 * (_LOG_2PI + math.log(var) + (x - mean) ** 2 / var)


class GaussianHMM:
    """K-state Gaussian-emission HMM on a 1-D observation series (log returns).

    Baum-Welch EM in scaled form (Rabiner 1989). Deterministic: means initialized at
    the empirical quantiles ``(i+0.5)/K``, variances at the sample variance, transition
    matrix 0.9 self / 0.1 spread; after each fit the states are re-ordered by mean
    ascending so state indices are canonical across refits.
    """

    def __init__(
        self,
        n_states: int = 3,
        n_iter: int = 25,
        tol: float = 1e-4,
        var_floor: float = VAR_FLOOR,
    ) -> None:
        if not (2 <= int(n_states) <= 6):
            raise ValueError(f"n_states must be in 2..6, got {n_states!r}")
        self.n_states = int(n_states)
        self.n_iter = int(n_iter)
        self.tol = float(tol)
        self.var_floor = float(var_floor)
        self.startprob_: np.ndarray | None = None
        self.transmat_: np.ndarray | None = None
        self.means_: np.ndarray | None = None
        self.vars_: np.ndarray | None = None
        self.loglik_: float | None = None
        self.converged_: bool = False
        self.n_obs_: int = 0

    # -- internals -----------------------------------------------------------
    def _init_params(self, x: np.ndarray) -> None:
        k = self.n_states
        self.means_ = np.quantile(x, [(i + 0.5) / k for i in range(k)])
        v = float(np.var(x)) if len(x) > 1 else self.var_floor
        self.vars_ = np.full(k, max(v, self.var_floor))
        a = np.full((k, k), 0.1 / (k - 1))
        np.fill_diagonal(a, 0.9)
        a = a / a.sum(axis=1, keepdims=True)
        self.transmat_ = a
        self.startprob_ = np.full(k, 1.0 / k)

    def _log_b(self, x: np.ndarray) -> np.ndarray:
        """(T, K) log emission matrix."""
        assert self.means_ is not None and self.vars_ is not None
        return np.stack(
            [
                _log_gauss(x, float(self.means_[j]), float(self.vars_[j]))
                for j in range(self.n_states)
            ],
            axis=1,
        )

    def _forward(self, log_b: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        """Scaled forward recursion. Returns (loglik, alpha_hat (T,K), scales c (T,))."""
        assert self.startprob_ is not None and self.transmat_ is not None
        t_n, k = log_b.shape
        alpha = np.empty((t_n, k))
        c = np.empty(t_n)
        b0 = np.exp(log_b[0])
        a = self.startprob_ * b0
        c[0] = a.sum()
        if c[0] <= 0:
            c[0] = 1e-300
        alpha[0] = a / c[0]
        loglik = math.log(c[0])
        for t in range(1, t_n):
            a = (alpha[t - 1] @ self.transmat_) * np.exp(log_b[t])
            ct = a.sum()
            if ct <= 0:
                ct = 1e-300
            alpha[t] = a / ct
            c[t] = ct
            loglik += math.log(ct)
        return loglik, alpha, c

    def _backward(self, log_b: np.ndarray, c: np.ndarray) -> np.ndarray:
        """Scaled backward recursion. Returns beta_hat (T,K) with beta[T-1]=1."""
        assert self.transmat_ is not None
        t_n, k = log_b.shape
        beta = np.empty((t_n, k))
        beta[t_n - 1] = 1.0
        for t in range(t_n - 2, -1, -1):
            beta[t] = (self.transmat_ @ (np.exp(log_b[t + 1]) * beta[t + 1])) / c[t + 1]
        return beta

    def _sort_states(self) -> None:
        """Canonical state order: sort by mean ascending (reorder all params)."""
        assert self.means_ is not None and self.vars_ is not None
        assert self.transmat_ is not None and self.startprob_ is not None
        order = np.argsort(self.means_)
        self.means_ = self.means_[order]
        self.vars_ = self.vars_[order]
        self.transmat_ = self.transmat_[np.ix_(order, order)]
        self.startprob_ = self.startprob_[order]

    # -- public API ----------------------------------------------------------
    def fit(self, x: np.ndarray) -> GaussianHMM:
        x = np.asarray(x, dtype=float)
        x = x[np.isfinite(x)]
        k = self.n_states
        if len(x) < 3 * k:
            # degenerate short window: still produce a valid (uninformative) model
            self.means_ = np.linspace(
                float(np.min(x)) if len(x) else 0.0, float(np.max(x)) if len(x) else 0.0, k
            )
            self.vars_ = np.full(
                k, max(float(np.var(x)) if len(x) > 1 else self.var_floor, self.var_floor)
            )
            self.transmat_ = np.full((k, k), 1.0 / k)
            self.startprob_ = np.full(k, 1.0 / k)
            self.loglik_ = float("nan")
            self.converged_ = True
            self.n_obs_ = int(len(x))
            self._sort_states()
            return self
        self._init_params(x)
        prev_ll = -np.inf
        self.converged_ = False
        for _ in range(self.n_iter):
            log_b = self._log_b(x)
            loglik, alpha, c = self._forward(log_b)
            beta = self._backward(log_b, c)
            gamma = alpha * beta
            gamma = gamma / gamma.sum(axis=1, keepdims=True)
            # xi summed over t, vectorized: xi[i,j] = sum_t alpha[t,i] A[i,j] B[t+1,j] beta[t+1,j]/c[t+1]
            assert self.transmat_ is not None
            w_next = np.exp(log_b[1:]) * beta[1:] / c[1:, None]
            xi = np.einsum("ti,ij,tj->ij", alpha[:-1], self.transmat_, w_next, optimize=True)
            # M-step
            assert self.startprob_ is not None
            self.startprob_ = gamma[0] / gamma[0].sum()
            denom = gamma[:-1].sum(axis=0)
            denom[denom <= 0] = 1e-300
            self.transmat_ = xi / denom[:, None]
            gsum = gamma.sum(axis=0)
            gsum[gsum <= 0] = 1e-300
            self.means_ = (gamma * x[:, None]).sum(axis=0) / gsum
            self.vars_ = (gamma * (x[:, None] - self.means_[None, :]) ** 2).sum(axis=0) / gsum
            self.vars_ = np.maximum(self.vars_, self.var_floor)
            self.loglik_ = float(loglik)
            self.n_obs_ = int(len(x))
            # relative tolerance (an absolute tol never fires at T~1e3 loglik scale)
            if abs(loglik - prev_ll) < self.tol * (1.0 + abs(prev_ll)):
                self.converged_ = True
                break
            prev_ll = loglik
        self._sort_states()
        return self

    def filter_posteriors(self, x: np.ndarray) -> np.ndarray:
        """Causal filtered posteriors ``P(q_t | x_1..t)`` — (T, K), rows sum to 1."""
        x = np.asarray(x, dtype=float)
        if len(x) == 0:
            return np.zeros((0, self.n_states))
        log_b = self._log_b(x)
        _, alpha, _ = self._forward(log_b)
        return alpha

    def smooth_posteriors(self, x: np.ndarray) -> np.ndarray:
        """Forward-backward smoothed posteriors (NOT causal — offline/tests only)."""
        x = np.asarray(x, dtype=float)
        if len(x) == 0:
            return np.zeros((0, self.n_states))
        log_b = self._log_b(x)
        _, alpha, c = self._forward(log_b)
        beta = self._backward(log_b, c)
        gamma = alpha * beta
        return gamma / gamma.sum(axis=1, keepdims=True)

    @property
    def vol_state(self) -> int:
        """State index with the highest emission variance (the high-vol regime)."""
        assert self.vars_ is not None
        return int(np.argmax(self.vars_))


def rolling_hmm_posteriors(
    index: pd.DatetimeIndex,
    close: pd.Series | np.ndarray,
    *,
    n_states: int = 3,
    window_days: int = 60,
    refit_every_days: int = 7,
    min_history_days: int = 20,
    resample: str = "1h",
    n_iter: int = 25,
    tol: float = 1e-4,
) -> pd.DataFrame:
    """Causal per-bar HMM regime frame on the native (1m) grid.

    Returns a DataFrame indexed by ``index`` with columns ``hmm_state0..K-1``
    (filtered posterior of the last COMPLETED ``resample`` bar, ffilled), ``hmm_regime``
    (argmax posterior) and ``hmm_vol_state`` (highest-variance state of the active fit).

    Causality: a refit at trading day ``d`` fits on ``resample``-bars with date < d only;
    within a segment the forward filter consumes returns up to the current bar; each 1m
    bar inherits the posterior of the last completed 1h bar (shift(1) at the 1h grid,
    then ffill). Bars before the first refit (fewer than ``min_history_days`` of history)
    get the uniform fallback ``1/K`` / regime 0 / vol_state 0 — finite everywhere
    (zero-NaN policy).
    """
    if not isinstance(index, pd.DatetimeIndex):
        index = pd.DatetimeIndex(index)
    close_s = pd.Series(np.asarray(close, dtype=float), index=index)
    k = int(n_states)
    cols = [f"hmm_state{j}" for j in range(k)] + ["hmm_regime", "hmm_vol_state"]

    # 1h grid (repo HTF convention: closed='left', label='left')
    c_h = close_s.resample(resample, label="left", closed="left").last().dropna()
    if len(c_h) < 2:
        out = pd.DataFrame(1.0 / k, index=index, columns=[f"hmm_state{j}" for j in range(k)])
        out["hmm_regime"] = 0.0
        out["hmm_vol_state"] = 0.0
        return out[cols]
    r_h = np.log(c_h / c_h.shift(1)).dropna()
    t_h = r_h.index
    x_h = r_h.to_numpy(dtype=float)
    day_id = np.searchsorted(t_h.normalize().unique(), t_h.normalize(), side="right") - 1

    first_refit = int(min_history_days)
    post_h = np.full((len(x_h), k), 1.0 / k)  # uniform fallback until the first refit
    vol_h = np.zeros(len(x_h), dtype=float)
    regime_h = np.zeros(len(x_h), dtype=float)

    model: GaussianHMM | None = None
    alpha_prev: np.ndarray | None = None
    for t in range(len(x_h)):
        d = int(day_id[t])
        first_bar_of_day = t == 0 or int(day_id[t - 1]) != d
        # refit ONCE per refit day (at its first 1h bar), on bars strictly before that day
        if first_bar_of_day and d >= first_refit and (d - first_refit) % int(refit_every_days) == 0:
            lo = max(0, d - int(window_days))
            mask = (day_id < d) & (day_id >= lo)
            model = GaussianHMM(n_states=k, n_iter=n_iter, tol=tol).fit(x_h[mask])
            assert model.startprob_ is not None
            alpha_prev = model.startprob_.copy()  # reset the filter at the refit
        if model is None or alpha_prev is None:
            post_h[t] = 1.0 / k
            regime_h[t] = 0.0
            vol_h[t] = 0.0
            continue
        # one forward-filter step with the ACTIVE params (causal: x up to t only)
        assert model.transmat_ is not None and model.means_ is not None and model.vars_ is not None
        log_b_t = np.array(
            [
                _log_gauss(np.array([x_h[t]]), float(model.means_[j]), float(model.vars_[j]))[0]
                for j in range(k)
            ]
        )
        a = (alpha_prev @ model.transmat_) * np.exp(log_b_t)
        s = a.sum()
        if s <= 0:
            s = 1e-300
        alpha_prev = a / s
        post_h[t] = alpha_prev
        regime_h[t] = float(np.argmax(alpha_prev))
        vol_h[t] = float(model.vol_state)

    # broadcast 1h -> 1m: a 1h bar labeled h closes at h+1h, so its posterior is visible
    # to 1m bars from h+1h on -> shift(1) at the 1h grid, then ffill onto the 1m index
    post_df = pd.DataFrame(post_h, index=t_h, columns=[f"hmm_state{j}" for j in range(k)])
    post_df["hmm_regime"] = regime_h
    post_df["hmm_vol_state"] = vol_h
    post_df = post_df.shift(1)  # visible only AFTER the 1h bar closes
    out = post_df.reindex(index, method="ffill")
    # zero-NaN fallback for 1m bars before the first completed 1h bar
    out = out.fillna(
        {f"hmm_state{j}": 1.0 / k for j in range(k)} | {"hmm_regime": 0.0, "hmm_vol_state": 0.0}
    )
    return out[cols]
