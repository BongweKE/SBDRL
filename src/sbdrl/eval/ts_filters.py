"""Event-conditional traditional time-series baselines at SB confluence events (W15-b2, ADR-0012).

Three classic TS filters are evaluated **only at confluence events of an existing run**,
joined to that run's ``artifacts/oos_predictions.parquet`` — never standalone (no trading
without an SB event):

- ``garch11_fit_predict`` — expanding pre-event GARCH(1,1) MLE (hand-rolled via
  ``scipy.optimize``, per W15.md §6) forecasting cumulative sigma over the label horizon;
  ``garch_cumvol_R`` = cumvol / ATR(event) is the volatility filter/scaler in R units.
- ``arima101_event_car`` — ARIMA(1,0,1) (conditional-sum-of-squares via ``scipy.optimize``)
  on pre-event returns; the **forecast** cumulative abnormal return over the event window
  (entry→horizon); ``car_sign`` agreeing with the event direction is the filter.
- ``hmm2_fit`` — 2-state Gaussian HMM (hand-rolled Baum-Welch EM in numpy); the posterior
  of the high-vol state at the last pre-event bar is the regime feature ``hmm_regime``.

STRICT CAUSALITY (ADR-0007/0009, W15.md §10): every fit uses ONLY bars with index
**strictly before** the event time ``t`` (``searchsorted(t, side="left")``) — no event-window
bars, no same-bar data. The GARCH "high-vol" threshold is the **expanding median over prior
events only** (never the global median, which would peek at future events' filter values).
The future-mutation test in ``tests/test_ts_filters.py`` enforces this.

No new dependencies: GARCH/ARIMA are hand-rolled on ``scipy.optimize`` and the HMM on numpy
(both already in the Modal ``image-base`` section of ``requirements-modal.txt``); adding
``hmmlearn``/``statsmodels`` to the CPU image was rejected to keep it light (ADR-0012).

Outputs (``run_ts_eval``): ``artifacts/ts_filters.parquet`` (oos + filter columns),
``artifacts/ts_eval_summary.json``, and a ``ts_eval`` section merged into the run's
``metrics.json`` (existing keys are never overwritten).
"""

from __future__ import annotations

import json
from math import log as _flog
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from sbdrl.eval.costs import ES_COST_MODEL_R, apply_cost_R, cost_R_map, killzone_cost_series
from sbdrl.eval.metrics import classification_metrics, expectancy_ci_by_day, trading_metrics_R
from sbdrl.models.registry import save_run_artifact

KILLZONE_NAMES = ("SB_London", "SB_AM", "SB_PM")

# Fits use the expanding pre-event window [pos-MAX_FIT_BARS, pos); events with fewer than
# MIN_FIT_BARS pre-event bars get NaN filters (excluded from the filtered variants only).
MIN_FIT_BARS = 250
MAX_FIT_BARS = 1000
DEFAULT_HORIZON = 60  # = BarrierConfig.vertical_bars default (the label horizon)

_LOG2PI = float(np.log(2.0 * np.pi))


# ---------------------------------------------------------------------------
# GARCH(1,1) — expanding pre-event MLE + cumulative-vol forecast
# ---------------------------------------------------------------------------


def _garch11_nll(params: np.ndarray, r: list[float]) -> tuple[float, float, float]:
    """Negative log-likelihood of a constant-mean GARCH(1,1); returns (nll, sigma2_T, e_T)."""
    mu, omega, alpha, beta = (float(v) for v in params)
    if not (omega > 0.0) or alpha < 0.0 or beta < 0.0 or alpha + beta >= 0.999:
        return 1e12, 0.0, 0.0
    s2 = omega / max(1e-8, 1.0 - alpha - beta)
    nll = 0.0
    e_prev = 0.0
    half_log2pi = 0.5 * _LOG2PI
    for x in r:  # hot loop: plain floats + math.log (np.log on scalars is ~10x slower here)
        e = x - mu
        s2 = omega + alpha * e_prev * e_prev + beta * s2
        if s2 <= 1e-12:
            return 1e12, 0.0, 0.0
        nll += half_log2pi + 0.5 * _flog(s2) + 0.5 * e * e / s2
        e_prev = e
    return nll, s2, e_prev


def garch11_fit_predict(
    ret: np.ndarray,
    horizon: int = DEFAULT_HORIZON,
    init: np.ndarray | None = None,
    min_bars: int = MIN_FIT_BARS,
) -> dict:
    """Fit GARCH(1,1) (constant mean) by MLE on ``ret`` (ALL pre-event bars) and forecast
    the cumulative volatility over the next ``horizon`` bars.

    Returns ``{"cumvol", "mu", "omega", "alpha", "beta", "converged"}`` — ``cumvol`` is
    ``sqrt(sum sigma2_{T+h})`` over the horizon; NaN fields when the fit fails or there is
    too little history. ``init`` warm-starts the optimizer (expanding windows).
    """
    r = np.asarray(ret, dtype=float)
    r = r[np.isfinite(r)]
    out = {
        "cumvol": float("nan"),
        "mu": float("nan"),
        "omega": float("nan"),
        "alpha": float("nan"),
        "beta": float("nan"),
        "converged": False,
    }
    if len(r) < min_bars or horizon < 1:
        return out
    rl = [float(v) for v in r.tolist()]
    var = float(np.var(rl))
    if var <= 0.0:
        var = 1e-8
    if init is None:
        init = np.array([float(np.mean(rl)), 0.1 * var, 0.07, 0.90])
    x0 = np.asarray(init, dtype=float)

    def obj(p: np.ndarray) -> float:
        return _garch11_nll(p, rl)[0]

    bounds = [(-10 * np.sqrt(var), 10 * np.sqrt(var)), (1e-14, 1e4), (0.0, 0.99), (0.0, 0.99)]
    try:
        res = minimize(
            obj,
            x0,
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": 60, "ftol": 1e-7, "gtol": 1e-5},
        )
        params = np.asarray(res.x, dtype=float)
        nll, s2_T, e_T = _garch11_nll(params, rl)
        if not np.isfinite(nll) or nll >= 1e12:
            return out
        mu, omega, alpha, beta = (float(v) for v in params)
        # forecast: sigma2_{T+1} = omega + alpha*e_T^2 + beta*sigma2_T; then
        # sigma2_{T+h} = omega + (alpha+beta)*sigma2_{T+h-1}  (E[e^2] = sigma2)
        s2 = omega + alpha * e_T * e_T + beta * s2_T
        tot = s2
        for _ in range(1, horizon):
            s2 = omega + (alpha + beta) * s2
            tot += s2
        out = {
            "cumvol": float(np.sqrt(max(tot, 0.0))),
            "mu": mu,
            "omega": omega,
            "alpha": alpha,
            "beta": beta,
            "converged": bool(res.success),
        }
    except Exception:  # noqa: BLE001 — a failed fit must not kill the eval job
        return out
    return out


# ---------------------------------------------------------------------------
# ARIMA(1,0,1) — conditional-sum-of-squares on pre-event returns + CAR forecast
# ---------------------------------------------------------------------------


def _arma11_css(params: np.ndarray, r: list[float]) -> tuple[float, float]:
    """CSS objective of ARIMA(1,0,1) with mean; returns (sse, e_T)."""
    mu, phi, theta = (float(v) for v in params)
    if abs(phi) >= 0.999 or abs(theta) >= 0.999:
        return 1e12, 0.0
    sse = 0.0
    e_prev = 0.0
    r_prev = r[0]
    for x in r[1:]:
        e = x - mu - phi * r_prev - theta * e_prev
        sse += e * e
        e_prev = e
        r_prev = x
    return sse, e_prev


def arima101_event_car(
    ret: np.ndarray,
    horizon: int = DEFAULT_HORIZON,
    init: np.ndarray | None = None,
    min_bars: int = MIN_FIT_BARS,
) -> dict:
    """Fit ARIMA(1,0,1) by CSS on ``ret`` (ALL pre-event bars) and return the FORECAST
    cumulative abnormal return over the next ``horizon`` bars (entry→event window).

    The forecast uses only pre-event data (the realized event-window returns are never in
    the fit); ``car_sign = sign(car)`` is the event-study filter. Returns
    ``{"car", "mu", "phi", "theta", "converged"}``.
    """
    r = np.asarray(ret, dtype=float)
    r = r[np.isfinite(r)]
    out = {
        "car": float("nan"),
        "mu": float("nan"),
        "phi": float("nan"),
        "theta": float("nan"),
        "converged": False,
    }
    if len(r) < min_bars or horizon < 1:
        return out
    rl = [float(v) for v in r.tolist()]
    sd = float(np.std(rl)) or 1e-8
    if init is None:
        init = np.array([float(np.mean(rl)), 0.1, 0.0])

    def obj(p: np.ndarray) -> float:
        return _arma11_css(p, rl)[0]

    bounds = [(-10 * sd, 10 * sd), (-0.99, 0.99), (-0.99, 0.99)]
    try:
        res = minimize(
            obj,
            np.asarray(init, dtype=float),
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": 100},
        )
        params = np.asarray(res.x, dtype=float)
        sse, e_T = _arma11_css(params, rl)
        if not np.isfinite(sse) or sse >= 1e12:
            return out
        mu, phi, theta = (float(v) for v in params)
        # forecast recursion: rhat_{T+1} = mu + phi*r_T + theta*e_T;
        # rhat_{T+h} = mu + phi*rhat_{T+h-1} for h >= 2 (future innovations are 0)
        car = 0.0
        rhat = rl[-1]
        for h in range(1, horizon + 1):
            rhat_next = mu + phi * rhat + (theta * e_T if h == 1 else 0.0)
            car += rhat_next
            rhat = rhat_next
        out = {
            "car": float(car),
            "mu": mu,
            "phi": phi,
            "theta": theta,
            "converged": bool(res.success),
        }
    except Exception:  # noqa: BLE001
        return out
    return out


# ---------------------------------------------------------------------------
# 2-state Gaussian HMM — hand-rolled Baum-Welch EM on pre-event returns
# ---------------------------------------------------------------------------


def _gauss_pdf(x: np.ndarray, mu: float, var: float) -> np.ndarray:
    sd = np.sqrt(max(var, 1e-12))
    return np.exp(-0.5 * ((x - mu) / sd) ** 2) / (sd * np.sqrt(2.0 * np.pi))


def hmm2_fit(
    ret: np.ndarray,
    n_iter: int = 100,
    tol: float = 1e-4,
    min_bars: int = MIN_FIT_BARS,
    init: dict | None = None,
) -> dict:
    """Fit a 2-state Gaussian HMM by Baum-Welch EM on ``ret`` (ALL pre-event bars).

    States are ordered so that state 1 is the HIGH-volatility state. Returns
    ``{"mu", "var", "A", "pi", "loglik", "post_highvol_last"}`` — the smoothed posterior
    ``gamma[-1, 1]`` of the high-vol state at the last pre-event bar is the regime feature.
    """
    x = np.asarray(ret, dtype=float)
    x = x[np.isfinite(x)]
    out = {
        "mu": np.array([float("nan"), float("nan")]),
        "var": np.array([float("nan"), float("nan")]),
        "A": np.full((2, 2), float("nan")),
        "pi": np.array([float("nan"), float("nan")]),
        "loglik": float("nan"),
        "post_highvol_last": float("nan"),
    }
    n = len(x)
    if n < min_bars:
        return out
    if init is not None and np.isfinite(np.asarray(init["var"], dtype=float)).all():
        mu = np.asarray(init["mu"], dtype=float).copy()
        var = np.asarray(init["var"], dtype=float).copy()
        A = np.asarray(init["A"], dtype=float).copy()
        pi = np.asarray(init["pi"], dtype=float).copy()
        if var[0] > var[1]:  # keep state 1 = high vol
            mu = mu[::-1]
            var = var[::-1]
            A = A[::-1, :][:, ::-1]
            pi = pi[::-1]
    else:
        med = float(np.median(x))
        dev = np.abs(x - med)
        low = x[dev <= np.median(dev)]
        high = x[dev > np.median(dev)]
        mu = np.array(
            [
                float(low.mean()) if len(low) else med - float(np.std(x)),
                float(high.mean()) if len(high) else med + float(np.std(x)),
            ]
        )
        var = np.array(
            [
                max(float(low.var()) if len(low) else 1e-8, 1e-12),
                max(float(high.var()) if len(high) else 1e-8, 1e-12),
            ]
        )
        if var[0] > var[1]:  # order: state 0 = low vol, state 1 = high vol
            mu = mu[::-1]
            var = var[::-1]
        A = np.array([[0.95, 0.05], [0.05, 0.95]])
        pi = np.array([0.5, 0.5])
    loglik_prev = -np.inf
    gamma = np.zeros((n, 2))
    for _ in range(n_iter):
        B = np.stack([_gauss_pdf(x, mu[0], var[0]), _gauss_pdf(x, mu[1], var[1])], axis=1)
        B = np.maximum(B, 1e-300)
        alpha = np.zeros((n, 2))
        scale = np.zeros(n)
        alpha[0] = pi * B[0]
        scale[0] = alpha[0].sum()
        alpha[0] /= scale[0]
        for t in range(1, n):
            alpha[t] = (alpha[t - 1] @ A) * B[t]
            scale[t] = alpha[t].sum()
            alpha[t] /= scale[t]
        beta = np.zeros((n, 2))
        beta[n - 1] = 1.0
        for t in range(n - 2, -1, -1):
            beta[t] = A @ (B[t + 1] * beta[t + 1]) / scale[t + 1]
        gamma = alpha * beta
        gamma /= gamma.sum(axis=1, keepdims=True)
        xi_sum = np.zeros((2, 2))
        for t in range(n - 1):
            xi = alpha[t][:, None] * A * B[t + 1][None, :] * beta[t + 1][None, :] / scale[t + 1]
            xi_sum += xi
        loglik = float(np.sum(np.log(scale)))
        # M-step
        pi = gamma[0].copy()
        A = xi_sum / np.maximum(xi_sum.sum(axis=1, keepdims=True), 1e-300)
        gsum = np.maximum(gamma.sum(axis=0), 1e-300)
        mu = (gamma * x[:, None]).sum(axis=0) / gsum
        var = np.maximum((gamma * (x[:, None] - mu[None, :]) ** 2).sum(axis=0) / gsum, 1e-12)
        if var[0] > var[1]:  # keep state 1 = high vol
            mu = mu[::-1]
            var = var[::-1]
            A = A[::-1, :][:, ::-1]
            pi = pi[::-1]
            gamma = gamma[:, ::-1]
        if abs(loglik - loglik_prev) < tol * (abs(loglik_prev) + 1e-8):  # relative tol
            loglik_prev = loglik
            break
        loglik_prev = loglik
    out = {
        "mu": mu,
        "var": var,
        "A": A,
        "pi": pi,
        "loglik": loglik_prev,
        "post_highvol_last": float(gamma[-1, 1]),
    }
    return out


# ---------------------------------------------------------------------------
# Joining the filters to confluence events (strictly causal)
# ---------------------------------------------------------------------------


def attach_ts_filters(
    features: pd.DataFrame,
    events: pd.DataFrame,
    horizon: int = DEFAULT_HORIZON,
    min_bars: int = MIN_FIT_BARS,
    max_bars: int = MAX_FIT_BARS,
) -> pd.DataFrame:
    """Compute the three TS filters at each event time and join them to ``events``.

    ``features`` is the bar-level feature frame (needs ``Close``/``ret_1`` and ``ATR``);
    ``events`` is indexed by event (entry) time and must carry ``direction``. Every fit uses
    ONLY bars with index strictly before the event time (``searchsorted(side="left")``) —
    the event bar and the event window are never in the fit (ADR-0009).

    Adds columns: ``garch_cumvol_R`` (cumvol/ATR(event), R units), ``garch_omega/alpha/beta``,
    ``garch_converged``, ``car_forecast`` + ``car_sign``, ``hmm_highvol_post`` +
    ``hmm_regime``, and the ready-made boolean filters ``garch_highvol`` (cumvol_R above the
    EXPANDING median over prior events), ``car_agree`` (car_sign == direction).
    """
    feats = features.copy()
    feats.index = pd.DatetimeIndex(feats.index)
    if "ret_1" in feats.columns:
        bar_ret = pd.Series(feats["ret_1"].to_numpy(dtype=float), index=feats.index)
    else:
        bar_ret = feats["Close"].pct_change()
    atr = (
        pd.Series(feats["ATR"].to_numpy(dtype=float), index=feats.index)
        if "ATR" in feats.columns
        else pd.Series(np.nan, index=feats.index)
    )
    r = bar_ret.to_numpy(dtype=float)
    bar_index = feats.index

    ev_index = pd.DatetimeIndex(events.index)
    atr_at = atr.reindex(atr.index.union(ev_index)).ffill().reindex(ev_index).to_numpy(dtype=float)
    direction = pd.Series(events["direction"]).reindex(ev_index).to_numpy(dtype=float)

    n = len(ev_index)
    cols = {
        "garch_cumvol_R": np.full(n, np.nan),
        "garch_omega": np.full(n, np.nan),
        "garch_alpha": np.full(n, np.nan),
        "garch_beta": np.full(n, np.nan),
        "garch_converged": np.zeros(n, dtype=bool),
        "car_forecast": np.full(n, np.nan),
        "car_sign": np.zeros(n, dtype=float),
        "hmm_highvol_post": np.full(n, np.nan),
        "hmm_regime": np.zeros(n, dtype=float),
    }
    garch_init: np.ndarray | None = None
    arima_init: np.ndarray | None = None
    hmm_init: dict | None = None
    for i, t in enumerate(ev_index):
        pos = int(bar_index.searchsorted(t, side="left"))  # bars strictly before t
        lo = max(0, pos - max_bars)
        if pos - lo < min_bars:
            continue  # not enough pre-event history -> NaN filters
        window = r[lo:pos]
        g = garch11_fit_predict(window, horizon=horizon, init=garch_init, min_bars=min_bars)
        garch_init = np.array([g["mu"], g["omega"], g["alpha"], g["beta"]])
        a = arima101_event_car(window, horizon=horizon, init=arima_init, min_bars=min_bars)
        arima_init = np.array([a["mu"], a["phi"], a["theta"]])
        h = hmm2_fit(window, min_bars=min_bars, init=hmm_init)
        hmm_init = {"mu": h["mu"], "var": h["var"], "A": h["A"], "pi": h["pi"]}
        a_t = atr_at[i]
        cols["garch_cumvol_R"][i] = (
            g["cumvol"] / a_t if np.isfinite(g["cumvol"]) and a_t > 0 else np.nan
        )
        cols["garch_omega"][i] = g["omega"]
        cols["garch_alpha"][i] = g["alpha"]
        cols["garch_beta"][i] = g["beta"]
        cols["garch_converged"][i] = g["converged"]
        cols["car_forecast"][i] = a["car"]
        cols["car_sign"][i] = np.sign(a["car"]) if np.isfinite(a["car"]) else 0.0
        cols["hmm_highvol_post"][i] = h["post_highvol_last"]
        cols["hmm_regime"][i] = 1.0 if h["post_highvol_last"] > 0.5 else 0.0

    out = pd.DataFrame(cols, index=ev_index)
    # strictly causal thresholds: expanding median over PRIOR events only
    exp_med = out["garch_cumvol_R"].expanding(min_periods=20).median()
    out["garch_highvol"] = (out["garch_cumvol_R"] > exp_med).fillna(False).astype(bool)
    out["car_agree"] = (
        ((out["car_sign"] != 0) & (out["car_sign"] == direction)).fillna(False).astype(bool)
    )
    out["hmm_highvol"] = out["hmm_regime"] > 0.5
    return events.join(out)


# ---------------------------------------------------------------------------
# Comparison table: 'TS filter AND GBM act' vs 'GBM act only'
# ---------------------------------------------------------------------------


def compare_filter_variants(
    oos: pd.DataFrame,
    filt: pd.DataFrame,
    cost_R_by_killzone: dict | None = None,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict:
    """Per-killzone + pooled precision/expectancy of each filtered act variant vs GBM-act-only.

    Variants: ``gbm_act_only`` (the run's act rule alone), ``garch_highvol``, ``car_agree``,
    ``hmm_highvol``, ``all_three`` (each AND-ed with ``act``; NaN filter values exclude the
    event from that variant only). Expectancy is net of the realistic per-killzone cost
    (multiplier 1.0 of the run's cost model; :data:`ES_COST_MODEL_R` fallback), charged once
    per acted event (``dpos = |pos|``). PR-AUC on ``proba_cal`` is filter-invariant and
    reported once.
    """
    cost_map = cost_R_map(cost_R_by_killzone) if cost_R_by_killzone else dict(ES_COST_MODEL_R)
    y = oos["y"].to_numpy(dtype=float)
    proba = oos["proba_cal"].to_numpy(dtype=float)
    act = oos["act"].to_numpy(dtype=bool)
    pos = oos["pos"].to_numpy(dtype=float)
    ret_R = oos["ret_R"].to_numpy(dtype=float)
    kz = (
        oos["killzone"].astype(str).to_numpy()
        if "killzone" in oos.columns
        else np.array([""] * len(oos))
    )
    cost_per_event = killzone_cost_series(pd.Series(kz, index=oos.index), cost_map, default=0.1)

    cls = classification_metrics(y, proba, pos_label=1)
    variants: dict[str, np.ndarray] = {
        "gbm_act_only": np.ones(len(oos), dtype=bool),
        "garch_highvol": filt["garch_highvol"].to_numpy(dtype=bool),
        "car_agree": filt["car_agree"].to_numpy(dtype=bool),
        "hmm_highvol": filt["hmm_highvol"].to_numpy(dtype=bool),
    }
    variants["all_three"] = (
        variants["garch_highvol"] & variants["car_agree"] & variants["hmm_highvol"]
    )

    def _row(mask: np.ndarray) -> dict:
        acted = act & mask
        p = np.where(acted, pos, 0.0)
        strat = apply_cost_R(
            pd.Series(ret_R, index=oos.index),
            pd.Series(p, index=oos.index),
            dpos=pd.Series(np.abs(p), index=oos.index),
            cost_per_event=cost_per_event,
        )
        tm = trading_metrics_R(strat)
        lo, hi = expectancy_ci_by_day(pd.DatetimeIndex(oos.index), strat, n_boot=n_boot, seed=seed)
        return {
            "n_trades": int(acted.sum()),
            "precision": float(np.nanmean(y[acted])) if acted.any() else None,
            "expectancy_R": tm["expectancy_R"],
            "expectancy_ci": [lo, hi],
            "expectancy_ci_lower": lo,
            "cum_R": tm["cum_R"],
            "hit_rate": tm["hit_rate"],
            "payoff_ratio": tm["payoff_ratio"],
            "sharpe_per_trade": tm["sharpe_per_trade"],
        }

    table: dict = {
        "pr_auc_oos": cls["pr_auc"],
        "base_rate_win": float(np.nanmean(y)),
        "cost_model": cost_map,
        "variants": {},
    }
    for name, mask in variants.items():
        entry = {"pooled": _row(mask), "per_killzone": {}}
        for k in KILLZONE_NAMES:
            entry["per_killzone"][k] = _row(mask & (kz == k))
        table["variants"][name] = entry
    return table


# ---------------------------------------------------------------------------
# Run-level driver (used by the Modal `ts-eval` job)
# ---------------------------------------------------------------------------


def run_ts_eval(
    run_dir: Path,
    features_path: Path,
    cost_model: dict | None = None,
    horizon: int = DEFAULT_HORIZON,
    min_bars: int = MIN_FIT_BARS,
    max_bars: int = MAX_FIT_BARS,
) -> dict:
    """Evaluate the TS filters on an existing run's OOS confluence events (CPU, causal).

    Reads ``run_dir/metrics.json`` + ``run_dir/artifacts/oos_predictions.parquet`` and the
    bar-level ``features_path``; writes ``artifacts/ts_filters.parquet`` +
    ``artifacts/ts_eval_summary.json`` and merges a ``ts_eval`` section into
    ``run_dir/metrics.json`` (existing keys are preserved, only ``ts_eval`` is set).
    """
    run_dir = Path(run_dir)
    metrics = json.loads((run_dir / "metrics.json").read_text())
    oos = pd.read_parquet(run_dir / "artifacts" / "oos_predictions.parquet")
    feats = pd.read_parquet(features_path)

    filt = attach_ts_filters(feats, oos, horizon=horizon, min_bars=min_bars, max_bars=max_bars)
    cost = cost_model if cost_model is not None else metrics.get("cost_model")
    table = compare_filter_variants(oos, filt, cost_R_by_killzone=cost)
    summary = {
        "run_id": run_dir.name,
        "horizon": int(horizon),
        "n_events_oos": int(len(oos)),
        "n_acted_gbm": int(pd.Series(oos["act"]).sum()),
        "n_filters_computed": int(filt["garch_cumvol_R"].notna().sum()),
        "comparison": table,
        "note": "TS filters are precision filters on the GBM act rule, evaluated ONLY at "
        "confluence events; all fits use bars strictly before the event (ADR-0009/0012). "
        "No standalone trading.",
    }
    save_run_artifact(run_dir, "ts_filters.parquet", filt)
    # summary JSON lives next to the parquet in artifacts/ (save_run_artifact would put a
    # .json at the run-dir root)
    (run_dir / "artifacts").mkdir(parents=True, exist_ok=True)
    (run_dir / "artifacts" / "ts_eval_summary.json").write_text(
        json.dumps(summary, indent=2, default=str)
    )
    metrics["ts_eval"] = summary  # new section; every other existing key is untouched
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str))
    return summary
