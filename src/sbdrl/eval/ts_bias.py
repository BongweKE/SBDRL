"""W16 1h time-series bias layer (owner idea 1 — ADR-0013, docs/plans/W16.md §2.2/§3).

A per-1h-block directional bias (ARIMA(p,d,q) by AIC/BIC, d from ADF/KPSS) plus a
conditional-volatility read (GARCH(1,1) vs EGARCH(1,1) by AIC, hand-rolled MLE on pinned
scipy; optional HAR-RV(1,5,22) cross-check), used ONLY as a **filter on the frozen GBM act
rule** at Silver Bullet events (ADR-0002: never a co-signal, never a side) in 3
pre-registered arms: ``same`` (act ∧ sign(bias)==direction), ``opp`` (act ∧ sign==−direction,
sanity control), ``none`` (identity).

No separate 1h source exists: 1h bars are resampled from the 1m frame, **NY-hour-aligned**
(ADR-0003): the UTC index is converted to America/New_York and resampled on the tz-aware
index (IANA DST handling — on fall-back the two 01:00 hours stay distinct blocks), empty bins
(overnight/weekend) are dropped, and the result is stored back in UTC. Block ``[b, b+1h)``
closes at ``b+1h``; each Silver Bullet killzone is exactly one block.

STRICT CAUSALITY (ADR-0007/0009): every fit uses only blocks with label **strictly before**
the predicted block's open (expanding window capped at ``max_blocks`` closed blocks, refit
every ``refit_sessions`` sessions, forward-filled between refits); the per-block bias frame
is ``shift(1)``-ed and pulled onto the 1m index with ``pd.merge_asof(direction="backward")``
— the identical contract as ``temporal.add_htf_context``: a 1m bar ``t`` carries the bias of
the last 1h block that closed at or before ``t``, and that block's fit used only blocks before
its own open. Enforced by future-mutation tests at 1h granularity (tests/test_ts_bias.py).

Reuses the W15b helpers from ``sbdrl.eval.ts_filters`` (``garch11_fit_predict`` /
``_garch11_nll``) — no duplication, no edits to ts_filters.py, no new pip dependency
(statsmodels + scipy already pinned in requirements-modal.txt).

Outputs: the per-block bias frame (``ts_bias_1h_<sym>.parquet``), the 1m features frame with
the merged ``h1_*`` columns (``features_<sym>_h1.parquet``), and — via ``run_ts_arms`` — the
arm parquets ``oos_predictions_bias_<arm>.parquet`` / ``oos_predictions_mindol<k>_bias_<arm>.parquet``
plus a ``ts_arms`` section merged into the run's ``metrics.json`` (existing keys untouched).
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from sbdrl.eval.ts_filters import _garch11_nll, garch11_fit_predict

NY_TZ = "America/New_York"

# Refit cadence / window caps for expanding_bias_table (W16.md §3: refit every 5 sessions,
# expanding window capped at 500 closed blocks).
DEFAULT_REFIT_SESSIONS = 5
DEFAULT_MAX_BLOCKS = 500
DEFAULT_MIN_BLOCKS = 60  # minimum closed blocks before the first refit

ARIMA_PQ_GRID = (0, 1, 2)  # p,q in {0,1,2} -> 9 candidates per refit

# merged 1m column names (block-level -> 1m rename map)
H1_RENAME = {
    "bias_1h_sign": "h1_bias",
    "bias_1h_strength": "h1_bias_conf",
    "garch_sigma_fc": "h1_garch_sigma_fc",
    "vol_regime": "h1_vol_regime",
    "har_rv_fc": "h1_har_rv_fc",
    "arima_order": "h1_arima_order",
    "arima_aic": "h1_arima_aic",
    "arima_bic": "h1_arima_bic",
    "arima_d": "h1_arima_d",
    "garch_aic": "h1_garch_aic",
    "garch_model": "h1_garch_model",
}

ARMS = ("none", "same", "opp", "same_soft")


# ---------------------------------------------------------------------------
# 1h resample (NY-hour-aligned, empty bins dropped, stored UTC)
# ---------------------------------------------------------------------------


def resample_1h_ny(df: pd.DataFrame) -> pd.DataFrame:
    """Resample a 1m OHLCV frame to NY-hour-aligned 1h bars, stored back in UTC (ADR-0003).

    The UTC index is converted to America/New_York and resampled on the TZ-AWARE index
    (``resample("1h", closed="left", label="left")``) so DST is handled by the IANA tz:
    on spring-forward the nonexistent 02:00 NY hour is skipped, on fall-back the two 01:00
    hours remain distinct blocks. (Resampling the naive wall-clock index instead would
    merge the two fall-back hours into one bin — wrong.) Empty bins (overnight/weekend
    gaps, which carry no information — same as ``temporal.add_htf_context``) are dropped.
    Block ``[b, b+1h)`` is labeled ``b`` (label=left) and closes at ``b+1h``.
    """
    d = df.copy()
    d.index = pd.DatetimeIndex(d.index)
    if d.index.tz is None:
        d.index = d.index.tz_localize("UTC")
    ny = d.tz_convert(NY_TZ)
    h = ny.resample("1h", closed="left", label="left").agg(
        {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
    )
    h = h.dropna(subset=["Close"])  # empty bins carry no information
    return h.tz_convert("UTC")


# ---------------------------------------------------------------------------
# Stationarity (ADF/KPSS) + ARIMA(p,d,q) grid by AIC (BIC tie-break)
# ---------------------------------------------------------------------------


def adf_kpss_d(window: np.ndarray) -> tuple[int, float, float]:
    """ADF/KPSS stationarity probe -> ``(d, adf_p, kpss_p)`` with ``d in {0, 1}``.

    d = 0 if ADF rejects the unit root (p < 0.05) else 1; KPSS is recorded as a
    diagnostic only (its null is stationarity, so a KPSS rejection with ADF acceptance
    is the classic "difference-stationary vs trend-stationary" ambiguity — we keep d=0
    and let the AIC grid decide). statsmodels is pinned (requirements-modal.txt).
    """
    from statsmodels.tsa.stattools import adfuller, kpss

    x = np.asarray(window, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 30:  # too short for a reliable ADF -> difference (safe default)
        return 1, float("nan"), float("nan")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            adf_p = float(adfuller(x, autolag="AIC")[1])
            kpss_p = float(kpss(x, regression="c", nlags="auto")[1])
    except Exception:  # noqa: BLE001 — a failed probe must not kill the job
        return 1, float("nan"), float("nan")
    d = 0 if adf_p < 0.05 else 1
    return d, adf_p, kpss_p


def fit_arima_grid(logp_window: np.ndarray, d: int) -> dict:
    """ARIMA(p,d,q), p,q in {0,1,2} on ``logp_window`` (block log-closes), min AIC with BIC
    tie-break (statespace MLE, pinned statsmodels). Returns the 1-block-ahead forecast as a
    RETURN forecast ``ret_fc = fc1 - logp[-1]`` with ``sigma_fc`` = 1-step forecast stderr, plus
    audit fields. NaN fields when too short / all fits fail."""
    from statsmodels.tsa.arima.model import ARIMA

    x = np.asarray(logp_window, dtype=float)
    x = x[np.isfinite(x)]
    out = {
        "order": "nan",
        "aic": float("nan"),
        "bic": float("nan"),
        "fc1": float("nan"),
        "ret_fc": float("nan"),
        "sigma_fc": float("nan"),
        "converged": False,
    }
    if len(x) < max(12, 3 * (max(ARIMA_PQ_GRID) + 1) + d + 2):
        return out
    best = None
    for p in ARIMA_PQ_GRID:
        for q in ARIMA_PQ_GRID:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    # NB: statsmodels>=0.15 removed the `disp` kwarg — silence via warnings
                    res = ARIMA(x, order=(p, d, q), trend="c" if d == 0 else "n").fit()
                aic = float(res.aic)
                bic = float(res.bic)
                if not np.isfinite(aic):
                    continue
                key = (aic, bic)  # min AIC, BIC tie-break
                if best is None or key < best[0]:
                    fc = res.get_forecast(1)
                    fc1 = float(np.asarray(fc.predicted_mean)[0])
                    se = float(np.asarray(fc.se_mean)[0])
                    best = (
                        key,
                        {
                            "order": f"{p},{d},{q}",
                            "aic": aic,
                            "bic": bic,
                            "fc1": fc1,
                            "ret_fc": fc1 - float(x[-1]),
                            "sigma_fc": max(se, 1e-12),
                            "converged": bool(
                                getattr(res, "mle_retvals", {}).get("converged", True)
                            ),
                        },
                    )
            except Exception:  # noqa: BLE001 — skip failed candidates
                continue
    if best is None:
        return out
    return best[1]


# ---------------------------------------------------------------------------
# Conditional vol: GARCH(1,1) (reuse ts_filters) vs EGARCH(1,1) by AIC; HAR-RV cross-check
# ---------------------------------------------------------------------------


def garch11_mle(ret_window: np.ndarray, min_bars: int = 30) -> dict:
    """GARCH(1,1) sigma_{T+1} via the W15b helper ``ts_filters.garch11_fit_predict`` (h=1),
    plus an AIC (k=4: mu, omega, alpha, beta) computed from the same likelihood
    (``ts_filters._garch11_nll``) so it can be compared with EGARCH on AIC."""
    r = np.asarray(ret_window, dtype=float)
    r = r[np.isfinite(r)]
    out = {
        "sigma_fc": float("nan"),
        "aic": float("nan"),
        "omega": float("nan"),
        "alpha": float("nan"),
        "beta": float("nan"),
        "uncond_sigma": float("nan"),
        "converged": False,
    }
    if len(r) < min_bars:
        return out
    g = garch11_fit_predict(r, horizon=1, min_bars=min_bars)
    if not np.isfinite(g["cumvol"]):
        return out
    nll, _s2, _e = _garch11_nll(
        np.array([g["mu"], g["omega"], g["alpha"], g["beta"]]), [float(v) for v in r.tolist()]
    )
    persist = g["alpha"] + g["beta"]
    out.update(
        sigma_fc=float(g["cumvol"]),  # h=1 -> cumvol == sigma_{T+1}
        aic=float(2 * 4 + 2 * nll) if np.isfinite(nll) else float("nan"),
        omega=g["omega"],
        alpha=g["alpha"],
        beta=g["beta"],
        uncond_sigma=float(np.sqrt(g["omega"] / max(1e-8, 1.0 - persist)))
        if persist < 0.999
        else float("nan"),
        converged=bool(g["converged"]),
    )
    return out


def _egarch11_nll(params: np.ndarray, r: list[float]) -> tuple[float, float, float]:
    """EGARCH(1,1) NLL: log s2_t = w + b*log s2_{t-1} + a*(|z_{t-1}| - sqrt(2/pi)) + g*z_{t-1}.

    Returns (nll, log_s2_T, z_T)."""
    mu, w, a, g, b = (float(v) for v in params)
    if abs(b) >= 0.999:
        return 1e12, 0.0, 0.0
    c = float(np.sqrt(2.0 / np.pi))
    ls2 = float(np.log(max(float(np.var(r)) if len(r) else 1e-8, 1e-12)))  # start at unconditional
    nll = 0.0
    half_log2pi = 0.5 * float(np.log(2.0 * np.pi))
    for x in r:
        e = x - mu
        s2 = float(np.exp(min(max(ls2, -60.0), 50.0)))
        if s2 <= 1e-12:
            return 1e12, 0.0, 0.0
        z = e / np.sqrt(s2)
        nll += half_log2pi + 0.5 * ls2 + 0.5 * z * z
        # next period: log s2_{t+1} = w + b*log s2_t + a*(|z_t| - E|z|) + g*z_t
        ls2 = max(w + b * ls2 + a * (abs(z) - c) + g * z, -60.0)
    return nll, ls2, z


def egarch11_mle(ret_window: np.ndarray, min_bars: int = 30) -> dict:
    """Hand-rolled EGARCH(1,1) Gaussian MLE (scipy L-BFGS-B, bounded — no new dependency).
    Returns sigma_{T+1} forecast + AIC (k=5: mu, w, a, g, b) + unconditional sigma."""
    from scipy.optimize import minimize

    r = np.asarray(ret_window, dtype=float)
    r = r[np.isfinite(r)]
    out = {
        "sigma_fc": float("nan"),
        "aic": float("nan"),
        "uncond_sigma": float("nan"),
        "converged": False,
    }
    if len(r) < min_bars:
        return out
    rl = [float(v) for v in r.tolist()]
    var = max(float(np.var(rl)), 1e-8)
    c = float(np.sqrt(2.0 / np.pi))

    def obj(p: np.ndarray) -> float:
        return _egarch11_nll(p, rl)[0]

    x0 = np.array([float(np.mean(rl)), 0.1 * np.log(var), 0.1, 0.0, 0.9])
    bounds = [
        (-10 * np.sqrt(var), 10 * np.sqrt(var)),
        (-20.0, 20.0),
        (0.0, 5.0),
        (-5.0, 5.0),
        (-0.999, 0.999),
    ]
    try:
        res = minimize(obj, x0, method="L-BFGS-B", bounds=bounds, options={"maxiter": 80})
        params = np.asarray(res.x, dtype=float)
        nll, ls2_T, z_T = _egarch11_nll(params, rl)
        if not np.isfinite(nll) or nll >= 1e12:
            return out
        mu, w, a, g, b = (float(v) for v in params)
        ls2_fc = w + b * ls2_T + a * (abs(z_T) - c) + g * z_T
        out.update(
            sigma_fc=float(np.exp(0.5 * min(ls2_fc, 50.0))),
            aic=float(2 * 5 + 2 * nll),
            uncond_sigma=float(np.exp(0.5 * (w / max(1e-8, 1.0 - b)))),
            converged=bool(res.success),
        )
    except Exception:  # noqa: BLE001
        return out
    return out


def har_rv_fc(rv_window: np.ndarray) -> float:
    """HAR(1,5,22) OLS 1-block-ahead realized-vol forecast on the block RV window
    (rv = squared block returns). Optional vol cross-check (W16.md §2.2). NaN when the
    window is too short for the 22-block monthly leg."""
    rv = np.asarray(rv_window, dtype=float)
    rv = rv[np.isfinite(rv)]
    if len(rv) < 25:
        return float("nan")
    s = pd.Series(rv)
    daily = s.shift(1)
    weekly = s.shift(1).rolling(5, min_periods=5).mean()
    monthly = s.shift(1).rolling(22, min_periods=22).mean()
    X = pd.concat([daily, weekly, monthly], axis=1).dropna()
    y = s.loc[X.index]
    if len(X) < 25:
        return float("nan")
    A = np.column_stack([np.ones(len(X)), X.to_numpy(dtype=float)])
    beta, *_ = np.linalg.lstsq(A, y.to_numpy(dtype=float), rcond=None)
    fc = float(
        beta[0]
        + beta[1] * rv[-1]
        + beta[2] * float(np.mean(rv[-5:]))
        + beta[3] * float(np.mean(rv[-22:]))
    )
    return fc


# ---------------------------------------------------------------------------
# Expanding per-block bias table (fits on blocks strictly before each refit block)
# ---------------------------------------------------------------------------


def expanding_bias_table(
    df_1h: pd.DataFrame,
    refit_sessions: int = DEFAULT_REFIT_SESSIONS,
    max_blocks: int = DEFAULT_MAX_BLOCKS,
    min_blocks: int = DEFAULT_MIN_BLOCKS,
) -> pd.DataFrame:
    """Per-1h-block bias frame (indexed by block label, UTC, one row per block, ffilled
    between refits).

    Refit at the first block of a session once ``refit_sessions`` sessions have elapsed
    since the last refit (and at least ``min_blocks`` closed blocks exist); each fit uses
    ONLY blocks with label strictly before the refit block's open — the expanding window of
    the last ``max_blocks`` such blocks. Emits per block: ``bias_1h_sign`` (sign of the
    1-block ARIMA return forecast), ``bias_1h_strength`` (|ret_fc|/sigma_fc),
    ``garch_sigma_fc`` (GARCH(1,1) vs EGARCH(1,1) by min AIC), ``vol_regime`` (1 = high vs the
    model's unconditional sigma, else 0), ``har_rv_fc`` and audit columns (``arima_order``,
    ``arima_aic/bic/d``, ``garch_aic``, ``garch_model``).
    """
    idx = pd.DatetimeIndex(df_1h.index)
    if idx.tz is None:
        idx = idx.tz_localize("UTC")
    close = df_1h["Close"].to_numpy(dtype=float)
    n = len(df_1h)
    logp = np.log(close)
    ret = pd.Series(logp).diff().to_numpy(dtype=float)
    rv = ret**2
    # session (NY date) of each block label
    sess = pd.Series(idx.tz_convert(NY_TZ).date).to_numpy()

    # refit positions: first block of a session, every `refit_sessions` sessions
    refit_pos: list[int] = []
    sessions_seen = 0
    prev_sess = None
    for i in range(n):
        if sess[i] != prev_sess:
            sessions_seen += 1
            prev_sess = sess[i]
            if sessions_seen >= refit_sessions and i >= min_blocks:
                refit_pos.append(i)
                sessions_seen = 0

    cols = {
        "bias_1h_sign": np.full(n, np.nan),
        "bias_1h_strength": np.full(n, np.nan),
        "garch_sigma_fc": np.full(n, np.nan),
        "vol_regime": np.full(n, np.nan),
        "har_rv_fc": np.full(n, np.nan),
        "arima_order": np.full(n, "", dtype=object),
        "arima_aic": np.full(n, np.nan),
        "arima_bic": np.full(n, np.nan),
        "arima_d": np.full(n, np.nan),
        "garch_aic": np.full(n, np.nan),
        "garch_model": np.full(n, "", dtype=object),
    }
    for i in refit_pos:
        lo = max(0, i - max_blocks)
        window = slice(lo, i)  # blocks with label strictly before block i's open
        d, _adf_p, _kpss_p = adf_kpss_d(logp[window])
        ar = fit_arima_grid(logp[window], d)
        vol_min_bars = max(10, min_blocks)  # GARCH/EGARCH need a floor of usable blocks
        g = garch11_mle(ret[window], min_bars=vol_min_bars)
        e = egarch11_mle(ret[window], min_bars=vol_min_bars)
        # GARCH vs EGARCH by AIC (fall back to whichever converged when AIC is NaN)
        if np.isfinite(g["aic"]) and (not np.isfinite(e["aic"]) or g["aic"] <= e["aic"]):
            garch, model = g, "garch11"
        elif np.isfinite(e["aic"]):
            garch, model = e, "egarch11"
        else:
            garch, model = g, "garch11"
        sigma_fc = garch["sigma_fc"]
        uncond = garch.get("uncond_sigma", float("nan"))
        reg = np.nan
        if np.isfinite(sigma_fc) and np.isfinite(uncond) and uncond > 0:
            reg = 1.0 if sigma_fc > uncond else 0.0
        sign = np.sign(ar["ret_fc"]) if np.isfinite(ar["ret_fc"]) else 0.0
        strength = (
            abs(ar["ret_fc"]) / ar["sigma_fc"]
            if np.isfinite(ar["ret_fc"]) and ar["sigma_fc"] > 0
            else np.nan
        )
        cols["bias_1h_sign"][i] = sign
        cols["bias_1h_strength"][i] = strength
        cols["garch_sigma_fc"][i] = sigma_fc
        cols["vol_regime"][i] = reg
        cols["har_rv_fc"][i] = har_rv_fc(rv[window])
        cols["arima_order"][i] = ar["order"]
        cols["arima_aic"][i] = ar["aic"]
        cols["arima_bic"][i] = ar["bic"]
        cols["arima_d"][i] = float(d)
        cols["garch_aic"][i] = garch["aic"]
        cols["garch_model"][i] = model

    out = pd.DataFrame(cols, index=idx.tz_convert("UTC"))
    out["vol_regime"] = out["vol_regime"].astype("float64")
    out = out.ffill()  # ffill between refits (constant bias within a refit window)
    return out


# ---------------------------------------------------------------------------
# Causal merge onto the 1m frame (shift(1) + merge_asof — add_htf_context contract)
# ---------------------------------------------------------------------------


def merge_bias_causal(df_1m: pd.DataFrame, bias_1h: pd.DataFrame) -> pd.DataFrame:
    """Merge the per-block bias onto the 1m frame, strictly causal.

    ``bias_1h`` (one row per 1h block label = block open) is ``shift(1)``-ed first, then pulled
    onto the 1m index with ``pd.merge_asof(direction="backward")`` — the identical contract
    as ``temporal.add_htf_context``: a 1m bar ``t`` carries the bias of the LAST 1h block that
    closed at or before ``t`` (block label <= t - 1h after the shift), and that block's fit
    used only blocks before its own open — bars strictly before ``t``. Columns are renamed to
    the ``h1_*`` names (:data:`H1_RENAME`).
    """
    ts_col = "_sbdrl_ts"
    base = df_1m.reset_index()
    base = base.rename(columns={base.columns[0]: ts_col})
    base = base.sort_values(ts_col).reset_index(drop=True)
    b = bias_1h.shift(1)  # row at label L now carries the block that CLOSED at L
    if b.index.tz is None and base[ts_col].dt.tz is not None:
        b.index = b.index.tz_localize(base[ts_col].dt.tz)
    elif b.index.tz is not None and base[ts_col].dt.tz is None:
        b.index = b.index.tz_convert("UTC").tz_localize(None)
    h = b.reset_index()
    h_ts = "_sbdrl_h1_ts"
    h = h.rename(columns={h.columns[0]: h_ts}).sort_values(h_ts)
    base = pd.merge_asof(base, h, left_on=ts_col, right_on=h_ts, direction="backward")
    base = base.drop(columns=[h_ts])
    base = base.rename(columns=H1_RENAME)
    out = base.set_index(ts_col)
    out.index.name = df_1m.index.name
    return out[list(df_1m.columns) + [c for c in out.columns if c not in df_1m.columns]]


def bias_at_events(df_1m_h1: pd.DataFrame, event_index: pd.DatetimeIndex) -> pd.Series:
    """``h1_bias`` sign at each event time. Event times are 1m bar timestamps, so this is an
    exact/asof lookup of the already-causally-merged ``h1_bias`` column at the event bar."""
    s = df_1m_h1["h1_bias"]
    ev = pd.DatetimeIndex(event_index)
    if s.index.tz is None and ev.tz is not None:
        s = s.copy()
        s.index = s.index.tz_localize(ev.tz)
    elif s.index.tz is not None and ev.tz is None:
        s = s.copy()
        s.index = s.index.tz_convert("UTC").tz_localize(None)
    pos = s.index.searchsorted(ev, side="right") - 1
    out = pd.Series(np.nan, index=ev)
    ok = pos >= 0
    out.iloc[np.where(ok)[0]] = s.to_numpy(dtype=float)[pos[ok]]
    return out


# ---------------------------------------------------------------------------
# Arms: deterministic filters on the frozen OOS act rule (ADR-0002)
# ---------------------------------------------------------------------------


def apply_arms(
    oos: pd.DataFrame,
    bias_at_events: pd.Series,
    arms: tuple[str, ...] = ARMS,
    mindol_mask: pd.Series | None = None,
    out_dir: Path | None = None,
    mindol_r: float = 2.0,
    bias_conf_at_events: pd.Series | None = None,
) -> dict:
    """Write one arm parquet per arm: ``act`` AND-ed with the pre-registered bias mask.

    ``none`` = identity (the run's own act); ``same`` = act ∧ sign(h1_bias) == direction;
    ``opp`` = act ∧ sign(h1_bias) == −direction (sanity control). With ``mindol_mask`` (opposing
    DoL distance at entry >= mindol_r) the additional ``oos_predictions_mindol<k>_bias_<arm>``
    parquets are written (k = int(round(mindol_r*10))). Returns per-arm row counts; when
    ``out_dir`` is given the parquets land there (gate path: ``eval_gate.py --oos <parquet>``).
    """
    for a in arms:
        if a not in ARMS:
            raise ValueError(f"unknown arm {a!r} (expected one of {ARMS})")
    direction = pd.Series(oos["direction"].to_numpy(dtype=float), index=oos.index)
    act = pd.Series(oos["act"].to_numpy(dtype=bool), index=oos.index)
    sign = pd.Series(bias_at_events.reindex(oos.index).to_numpy(dtype=float), index=oos.index)
    sign = sign.fillna(0.0)

    # W18: soft same-direction arm — sign agrees AND |h1_bias_conf| >= the event-median
    # confidence (deterministic, pre-registered; keeps more trades than the hard "same").
    if bias_conf_at_events is not None:
        conf = pd.Series(
            bias_conf_at_events.reindex(oos.index).to_numpy(dtype=float), index=oos.index
        ).fillna(0.0)
        conf_thr = float(conf.abs().median())
    else:
        # no confidence column: same_soft degenerates to "same" (thr 0, conf all 0)
        conf = pd.Series(0.0, index=oos.index)
        conf_thr = 0.0

    def mask_for(arm: str) -> pd.Series:
        if arm == "none":
            return pd.Series(True, index=oos.index)
        if arm == "same":
            return sign == direction
        if arm == "same_soft":
            return (sign == direction) & (conf.abs() >= conf_thr)
        return sign == -direction  # "opp"

    k = int(round(mindol_r * 10))
    counts: dict = {"n_events": int(len(oos)), "n_acted_base": int(act.sum()), "arms": {}}
    for arm in arms:
        m = mask_for(arm)
        act_arm = act & m
        counts["arms"][arm] = {"n_rows": int(len(oos)), "n_acted": int(act_arm.sum())}
        if out_dir is not None:
            out = oos.copy()
            out["act"] = act_arm
            out.to_parquet(Path(out_dir) / f"oos_predictions_bias_{arm}.parquet")
        if mindol_mask is not None:
            mm = pd.Series(
                mindol_mask.reindex(oos.index).fillna(True).to_numpy(dtype=bool), index=oos.index
            )
            act_m = act_arm & mm
            counts["arms"][f"mindol{k}_{arm}"] = {
                "n_rows": int(len(oos)),
                "n_acted": int(act_m.sum()),
            }
            if out_dir is not None:
                out = oos.copy()
                out["act"] = act_m
                out.to_parquet(Path(out_dir) / f"oos_predictions_mindol{k}_bias_{arm}.parquet")
    return counts


def _mindol_mask(features: pd.DataFrame, oos: pd.DataFrame, mindol_r: float) -> pd.Series:
    """mindol mask at the OOS event times: opposing DoL distance in R >= mindol_r
    (``dist_dol_buy_R`` for direction +1, ``dist_dol_sell_R`` for -1, entry-time values)."""
    d = pd.Series(oos["direction"].to_numpy(dtype=float), index=oos.index)
    buy = (
        features["dist_dol_buy_R"].reindex(oos.index)
        if "dist_dol_buy_R" in features.columns
        else pd.Series(np.nan, index=oos.index)
    )
    sell = (
        features["dist_dol_sell_R"].reindex(oos.index)
        if "dist_dol_sell_R" in features.columns
        else pd.Series(np.nan, index=oos.index)
    )
    opp = pd.Series(np.where(d.to_numpy() >= 0, buy.to_numpy(), sell.to_numpy()), index=oos.index)
    return (opp >= mindol_r) | opp.isna()


# ---------------------------------------------------------------------------
# Run-level drivers (used by the Modal `ts-bias` / `ts-arms` jobs)
# ---------------------------------------------------------------------------


def run_ts_bias_features(
    features_path: Path,
    out_features_h1: Path | None = None,
    out_bias: Path | None = None,
    summary_path: Path | None = None,
    refit_sessions: int = DEFAULT_REFIT_SESSIONS,
    max_blocks: int = DEFAULT_MAX_BLOCKS,
    min_blocks: int = DEFAULT_MIN_BLOCKS,
) -> dict:
    """Compute the 1h bias frame from the 1m features parquet and merge it (causal) onto the
    1m frame. Writes ``features_<sym>_h1.parquet`` (features + ``h1_*`` columns),
    ``ts_bias_1h_<sym>.parquet`` (per-block frame) and a summary JSON. Returns the summary."""
    features_path = Path(features_path)
    feats = pd.read_parquet(features_path)
    df_1h = resample_1h_ny(feats)
    bias = expanding_bias_table(
        df_1h, refit_sessions=refit_sessions, max_blocks=max_blocks, min_blocks=min_blocks
    )
    merged = merge_bias_causal(feats, bias)
    if out_features_h1 is not None:
        merged.to_parquet(out_features_h1)
    if out_bias is not None:
        bias.to_parquet(out_bias)
    summary = {
        "features_path": str(features_path),
        "features_h1_path": str(out_features_h1) if out_features_h1 else None,
        "bias_path": str(out_bias) if out_bias else None,
        "n_1m_bars": int(len(feats)),
        "n_1h_blocks": int(len(df_1h)),
        "refit_sessions": int(refit_sessions),
        "max_blocks": int(max_blocks),
        "n_blocks_with_bias": int(bias["bias_1h_sign"].notna().sum()),
        "n_refits": int(bias["arima_order"].ne("").sum()),
        "h1_columns": [H1_RENAME[c] for c in bias.columns],
        "note": "1h bars resampled from the 1m frame, NY-hour-aligned (IANA tz), empty bins "
        "dropped, stored UTC; fits use only blocks strictly before each refit block; merge is "
        "shift(1)+merge_asof (add_htf_context contract). Filter-only use (ADR-0002/0013).",
    }
    if summary_path is not None:
        Path(summary_path).parent.mkdir(parents=True, exist_ok=True)
        Path(summary_path).write_text(json.dumps(summary, indent=2, default=str))
    return summary


def run_ts_arms(
    run_dir: Path,
    features_path: Path,
    arms: tuple[str, ...] = ARMS,
    mindol_r: float = 2.0,
) -> dict:
    """Apply the pre-registered arms to a run's frozen OOS act rule (CPU, causal).

    Reads ``run_dir/artifacts/oos_predictions.parquet`` + the 1m features frame (the
    ``features_<sym>_h1.parquet`` written by ``--job ts-bias``; if the ``h1_*`` columns are
    absent the bias is recomputed in memory from the plain features parquet). Writes the arm
    parquets + ``artifacts/ts_arms_summary.json`` and merges a ``ts_arms`` section into
    ``run_dir/metrics.json`` (existing keys untouched). No standalone trading.
    """
    run_dir = Path(run_dir)
    features_path = Path(features_path)
    metrics = json.loads((run_dir / "metrics.json").read_text())
    oos = pd.read_parquet(run_dir / "artifacts" / "oos_predictions.parquet")
    feats = pd.read_parquet(features_path)
    if "h1_bias" not in feats.columns:  # plain features parquet -> compute the bias in memory
        df_1h = resample_1h_ny(feats)
        bias = expanding_bias_table(df_1h)
        feats = merge_bias_causal(feats, bias)
    sign = bias_at_events(feats, pd.DatetimeIndex(oos.index))
    conf = (
        pd.Series(feats["h1_bias_conf"].to_numpy(), index=pd.DatetimeIndex(feats.index))
        if "h1_bias_conf" in feats.columns
        else None
    )
    mmask = (
        _mindol_mask(feats, oos, mindol_r)
        if {"dist_dol_buy_R", "dist_dol_sell_R"} <= set(feats.columns)
        else None
    )
    counts = apply_arms(
        oos,
        sign,
        arms=arms,
        mindol_mask=mmask,
        out_dir=run_dir / "artifacts",
        mindol_r=mindol_r,
        bias_conf_at_events=conf,
    )
    summary = {
        "run_id": run_dir.name,
        "features_path": str(features_path),
        "arms": list(arms),
        "mindol_r": float(mindol_r),
        "n_bias_nan_at_events": int(sign.reindex(oos.index).isna().sum()),
        "counts": counts,
        "note": "Deterministic post-hoc filters on the frozen GBM act rule (ADR-0002/0013): "
        "act AND sign(h1_bias)==direction ('same') / ==-direction ('opp') / unchanged "
        "('none'); mindol<k> arms additionally require opposing-DoL distance >= mindol_r at "
        "entry. Gate each arm via scripts/eval_gate.py --oos artifacts/oos_predictions_bias_<arm>.parquet.",
    }
    (run_dir / "artifacts").mkdir(parents=True, exist_ok=True)
    (run_dir / "artifacts" / "ts_arms_summary.json").write_text(
        json.dumps(summary, indent=2, default=str)
    )
    metrics["ts_arms"] = summary  # new section; every other existing key is untouched
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str))
    return summary
