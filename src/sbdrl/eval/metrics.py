"""Metrics: classification (PR-AUC, Brier, ECE, MCC) + trading (expectancy, Sharpe/DSR, PBO, drawdown).

ROUND5 fixes in this module (docs/council/ROUND5_COUNCIL.md P1):
- **F4 (MCC label bug)**: MCC is now computed as
  ``matthews_corrcoef(y_bin, (p_pos > 0.5).astype(int))`` — both sides in {0,1}.
  The old code compared ``y_true ∈ {0,1}`` against predictions mapped to {-1,1},
  so sklearn built a 3-label confusion matrix and the MCC was meaningless.
- **ECE**: the last bin now includes p = 1.0 (``[0.9, 1.0]``); previously p=1 was
  silently dropped from every bin.
- ``pbo_from_returns`` is now the REAL CPCV implementation (see
  ``eval/overfit.py``); the week-3 half-split stub is gone.
- ``deflated_sharpe`` is the naive legacy formula (ROUND5 F6 artifact: it
  double-counts sqrt(n) when given a per-trade Sharpe). It is kept only behind the
  explicit ``artifact=True`` flag and emits a warning otherwise; real values come
  from ``deflated_sharpe_corrected`` (re-exported here from ``eval/overfit.py``).
- Added: block-bootstrap CIs (by day, fixed seed) for PR-AUC / expectancy,
  Brier vs base-rate reference, conformal coverage from fold entries.

ROUND8 week-7 (w7-confidence): ``coverage_by_group`` — per-group (per-killzone)
empirical conformal coverage for the Mondrian sets, so coverage is audited
WITHIN each killzone, not only pooled (gbm-v5-w45 pooled OOS coverage was 0.68,
below the [0.85, 0.95] band).

W11 (w11-coverage): ``coverage_by_year`` / ``coverage_by_group_year`` — OOS
conformal coverage bucketed by calendar year (pooled, and per killzone), the
regime-drift diagnostic: a monotone or step drift across years is the signature
of the exchangeability violation that makes pooled-val quantiles under-cover OOS
(0.72-0.77 vs [0.85, 0.95]); reported as ``conformal_coverage_oos_by_year`` and
``conformal_coverage_oos_per_killzone_by_year`` in metrics.json.

W40 (trading metrics spec, docs/research/trading-metrics-spec-2026-12-19.md):
``trading_metrics_ext`` — the traditional trading-metric set on a per-trade R
series (per-trade AND annualized Sharpe/Sortino, Calmar/MAR, profit factor,
payoff, Kelly, CPC, R and % drawdowns, ulcer index, streaks, time-in-market).
``trading_metrics_R`` is unchanged (backward compatible); the extended set lives
in the NEW function so existing keys keep their exact legacy values.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, matthews_corrcoef

from sbdrl.eval.overfit import (  # re-exported (see __all__)
    PBOResult,
    cpcv_partitions,
    deflated_sharpe_corrected,
    dsr_per_group,
    pbo_from_returns,
    sharpe_per_obs,
)

__all__ = [
    "classification_metrics",
    "classification_metrics_with_ci",
    "expected_calibration_error",
    "reliability_curve",
    "brier_vs_base_rate",
    "conformal_coverage",
    "coverage_by_group",
    "coverage_by_year",
    "coverage_by_group_year",
    "mean_fold_coverage",
    "block_bootstrap_indices",
    "block_bootstrap_ci",
    "block_bootstrap_stat_ci",
    "expectancy_ci_by_day",
    "trading_metrics_returns",
    "trading_metrics_R",
    "trading_metrics_ext",
    "trading_metrics",
    "deflated_sharpe",
    "deflated_sharpe_corrected",
    "dsr_per_group",
    "pbo_from_returns",
    "sharpe_per_obs",
    "cpcv_partitions",
    "PBOResult",
]


def _pos_proba(
    y_true: np.ndarray, proba: np.ndarray, pos_label: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return (y_bin, p_pos): binary labels in {0,1} and positive-class probability."""
    y_bin = (np.asarray(y_true) == pos_label).astype(int)
    p = proba[:, -1] if np.asarray(proba).ndim == 2 else np.asarray(proba, dtype=float)
    return y_bin, np.asarray(p, dtype=float)


def classification_metrics(y_true: np.ndarray, proba: np.ndarray, pos_label: int = 1) -> dict:
    """PR-AUC (not ROC-AUC under imbalance), Brier, ECE, MCC for the positive (trade) class.

    MCC fix (ROUND5 F4): ``matthews_corrcoef(y_bin, (p > 0.5).astype(int))`` — both
    arguments in {0,1}. The old code passed predictions in {-1,1} against labels in
    {0,1}, which made sklearn score a 3-class confusion matrix (meaningless MCC).
    """
    y_bin, p = _pos_proba(y_true, proba, pos_label)
    if len(y_bin) == 0 or y_bin.sum() == 0:
        return {
            "pr_auc": float("nan"),
            "brier": float("nan"),
            "ece": float("nan"),
            "mcc": float("nan"),
            "base_rate": float(y_bin.mean()) if len(y_bin) else float("nan"),
        }
    ece = expected_calibration_error(y_bin, p)
    base = float(y_bin.mean())
    return {
        "pr_auc": float(average_precision_score(y_bin, p)),
        "brier": float(brier_score_loss(y_bin, p)),
        "brier_base_rate": float(base * (1.0 - base)),
        "base_rate": base,
        "ece": float(ece),
        "mcc": float(matthews_corrcoef(y_bin, (p > 0.5).astype(int))),
    }


def expected_calibration_error(y_true: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    """ECE with equal-width bins on [0,1]; the last bin is closed (includes p=1.0)."""
    y = np.asarray(y_true).astype(float)
    p = np.asarray(p, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (p >= lo) & (p <= hi) if i == n_bins - 1 else (p >= lo) & (p < hi)
        if not m.any():
            continue
        ece += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(ece)


def reliability_curve(y_true: np.ndarray, p: np.ndarray, n_bins: int = 10) -> list[dict]:
    """Per-bin reliability data for the OOS reliability diagram (week-5: reported next to ECE).

    Returns one dict per non-empty bin: ``{bin, lo, hi, n, mean_p, frac_pos}`` with
    equal-width bins on [0, 1]; the last bin is closed (includes p = 1.0).
    ECE = sum over bins of n/N * |frac_pos - mean_p| (see expected_calibration_error).
    """
    y = np.asarray(y_true).astype(float)
    p = np.asarray(p, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    out: list[dict] = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (p >= lo) & (p <= hi) if i == n_bins - 1 else (p >= lo) & (p < hi)
        if not m.any():
            continue
        out.append(
            {
                "bin": i,
                "lo": float(lo),
                "hi": float(hi),
                "n": int(m.sum()),
                "mean_p": float(p[m].mean()),
                "frac_pos": float(y[m].mean()),
            }
        )
    return out


# backward-compatible alias (old private name)
_expected_calibration_error = expected_calibration_error


def brier_vs_base_rate(y_true: np.ndarray, proba: np.ndarray, pos_label: int = 1) -> dict:
    """Brier score vs the base-rate constant predictor (Brier_base = base*(1-base)).

    A probability output is only useful if it beats the constant base-rate
    predictor: ``brier_skill = 1 - brier/brier_base`` > 0. (Week-3 run: Brier
    0.319 > 0.2195 base-rate -> actively harmful, not just uninformative.)
    """
    y_bin, p = _pos_proba(y_true, proba, pos_label)
    base = float(y_bin.mean()) if len(y_bin) else float("nan")
    brier = float(brier_score_loss(y_bin, p)) if len(y_bin) else float("nan")
    brier_base = base * (1.0 - base)
    return {
        "brier": brier,
        "base_rate": base,
        "brier_base_rate": float(brier_base),
        "brier_skill": float(1.0 - brier / brier_base) if brier_base > 0 else float("nan"),
    }


def conformal_coverage(y_true: np.ndarray, sets: np.ndarray, classes: tuple = (-1, 0, 1)) -> float:
    """Empirical coverage = fraction of samples whose true class is in the conformal set."""
    class_index = {c: i for i, c in enumerate(classes)}
    y = np.asarray(y_true)
    sets = np.asarray(sets)
    if len(y) == 0:
        return float("nan")
    hits = [bool(sets[i, class_index[int(v)]]) for i, v in enumerate(y)]
    return float(np.mean(hits))


def mean_fold_coverage(fold_rows: list[dict]) -> float:
    """Mean OOS conformal coverage from metrics.json fold entries (key ``coverage``)."""
    vals = [float(f["coverage"]) for f in fold_rows if f.get("coverage") is not None]
    return float(np.mean(vals)) if vals else float("nan")


def coverage_by_group(
    y_true: np.ndarray,
    sets: np.ndarray,
    groups: np.ndarray,
    classes: tuple = (-1, 0, 1),
) -> dict:
    """Per-group empirical conformal coverage ``{group: coverage}`` (week-7 Mondrian audit).

    ``sets`` is the boolean [n, len(classes)] set matrix (pooled OR Mondrian —
    coverage is computed per group either way); ``groups`` carries each row's
    group label (killzone). Used for the per-killzone OOS coverage report
    (``conformal_coverage_oos_per_killzone`` in metrics.json).
    """
    class_index = {c: i for i, c in enumerate(classes)}
    y = np.asarray(y_true)
    sets = np.asarray(sets)
    groups = np.asarray(groups)
    out: dict[str, float] = {}
    for g in np.unique(groups):
        idx = np.where(groups == g)[0]
        if idx.size == 0:
            continue
        hits = [bool(sets[j, class_index[int(v)]]) for j, v in zip(idx, y[idx], strict=True)]
        out[str(g)] = float(np.mean(hits)) if hits else float("nan")
    return out


def coverage_by_year(dates: pd.DatetimeIndex | Sequence, covered: np.ndarray) -> dict:
    """W11 regime-drift diagnostic: OOS conformal coverage per calendar year ``{year: coverage}``.

    ``covered`` is the per-event hit array (1.0 = true class inside the predicted
    set, NaN where the event is not OOS). Years with no valid events map to NaN.
    A drift across years is the signature of the val->OOS exchangeability
    violation; stable in-band coverage across years is what the [0.85, 0.95]
    band expects. Used for ``conformal_coverage_oos_by_year`` in metrics.json.
    """
    d = pd.DatetimeIndex(pd.to_datetime(list(dates), utc=True)).tz_localize(None)
    c = np.asarray(covered, dtype=float)
    if len(c) != len(d):
        raise ValueError("covered must align with dates")
    years = d.year.to_numpy()
    out: dict[str, float] = {}
    for y in np.unique(years):
        v = c[years == y]
        v = v[~np.isnan(v)]
        out[str(int(y))] = float(np.mean(v)) if v.size else float("nan")
    return out


def coverage_by_group_year(
    dates: pd.DatetimeIndex | Sequence, covered: np.ndarray, groups: np.ndarray
) -> dict:
    """W11: per-group (per-killzone) OOS conformal coverage per calendar year.

    Returns ``{group: {year: coverage}}`` — the nested regime-drift diagnostic
    (``conformal_coverage_oos_per_killzone_by_year`` in metrics.json): a killzone
    whose coverage collapses in specific years is where the pooled/margined
    quantile under-covers OOS.
    """
    d = pd.DatetimeIndex(pd.to_datetime(list(dates), utc=True)).tz_localize(None)
    c = np.asarray(covered, dtype=float)
    g = np.asarray(groups)
    if not (len(c) == len(d) == len(g)):
        raise ValueError("covered, dates and groups must align")
    out: dict[str, dict] = {}
    for grp in np.unique(g):
        m = g == grp
        out[str(grp)] = coverage_by_year(d[m], c[m])
    return out


# ---------------------------------------------------------------------------
# Block bootstrap (by day) with a fixed seed — ROUND5 P1: CIs for pooled OOS
# metrics must resample whole days, not individual events (events within a day
# are correlated).
# ---------------------------------------------------------------------------


def block_bootstrap_indices(
    dates: pd.DatetimeIndex | Sequence, n_boot: int = 2000, seed: int = 42
) -> list[np.ndarray]:
    """Resample whole days (with replacement) and return row-index arrays per bootstrap."""
    d = pd.DatetimeIndex(pd.to_datetime(list(dates), utc=True)).tz_localize(None).normalize()
    days = d.unique()
    day_arr = d
    groups = [np.where(day_arr == day)[0] for day in days]
    rng = np.random.default_rng(seed)
    out: list[np.ndarray] = []
    for _ in range(int(n_boot)):
        chosen = rng.integers(0, len(days), size=len(days))
        out.append(np.concatenate([groups[c] for c in chosen]))
    return out


def block_bootstrap_ci(
    dates: pd.DatetimeIndex | Sequence,
    y: np.ndarray,
    score: np.ndarray,
    metric_fn=average_precision_score,
    n_boot: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Percentile block-bootstrap CI (by day, fixed seed) for a metric on pooled data.

    Default metric is PR-AUC (average precision) on pooled OOS (y, score).
    """
    y = np.asarray(y)
    score = np.asarray(score, dtype=float)
    stats: list[float] = []
    for idx in block_bootstrap_indices(dates, n_boot=n_boot, seed=seed):
        yy = y[idx]
        if yy.size == 0 or yy.sum() == 0 or yy.sum() == yy.size:
            continue  # metric undefined (single class)
        stats.append(float(metric_fn(yy, score[idx])))
    if not stats:
        return float("nan"), float("nan")
    lo, hi = np.percentile(stats, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
    return float(lo), float(hi)


def block_bootstrap_stat_ci(
    dates: pd.DatetimeIndex | Sequence,
    values: np.ndarray,
    stat_fn=np.mean,
    n_boot: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Percentile block-bootstrap CI (by day, fixed seed) for a statistic of `values`."""
    v = np.asarray(values, dtype=float)
    stats: list[float] = []
    for idx in block_bootstrap_indices(dates, n_boot=n_boot, seed=seed):
        stats.append(float(stat_fn(v[idx])))
    if not stats:
        return float("nan"), float("nan")
    lo, hi = np.percentile(stats, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
    return float(lo), float(hi)


def expectancy_ci_by_day(
    dates: pd.DatetimeIndex | Sequence,
    strat_R: pd.Series,
    n_boot: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Block-bootstrap CI for per-trade net expectancy (R) — resamples whole days of trades."""
    s = pd.Series(strat_R).dropna()
    trades = s[s != 0]
    if len(trades) < 2:
        return float("nan"), float("nan")
    return block_bootstrap_stat_ci(
        trades.index, trades.to_numpy(), stat_fn=np.mean, n_boot=n_boot, seed=seed, alpha=alpha
    )


def classification_metrics_with_ci(
    dates: pd.DatetimeIndex | Sequence,
    y_true: np.ndarray,
    proba: np.ndarray,
    pos_label: int = 1,
    n_boot: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict:
    """classification_metrics + block-bootstrap (by day) CI for pooled PR-AUC."""
    m = classification_metrics(y_true, proba, pos_label=pos_label)
    y_bin, p = _pos_proba(y_true, proba, pos_label)
    lo, hi = block_bootstrap_ci(dates, y_bin, p, n_boot=n_boot, seed=seed, alpha=alpha)
    m["pr_auc_ci"] = [lo, hi]
    m["pr_auc_ci_lower"] = lo
    m["pr_auc_ci_upper"] = hi
    m["n_boot"] = int(n_boot)
    m["seed"] = int(seed)
    return m


# ---------------------------------------------------------------------------
# Trading metrics
# ---------------------------------------------------------------------------


def trading_metrics_returns(returns: pd.Series, periods_per_year: int = 252 * 390) -> dict:
    """Trading metrics for FRACTIONAL per-bar returns (equity = cumprod(1+r))."""
    return trading_metrics(returns, periods_per_year)


def trading_metrics_R(strat_R: pd.Series) -> dict:
    """Trading metrics when the PnL series is in R-multiples (can be -1, +2, ...).

    Equity = cumulative sum of R (not cumprod(1+r), which breaks at r=-1). Sharpe is per-trade.
    """
    s = strat_R.dropna()
    trades = s[s != 0]
    wins = trades[trades > 0]
    losses = trades[trades < 0]
    cum_R = s.cumsum()
    peak = cum_R.cummax()
    dd = cum_R - peak  # in R
    n = len(trades)
    hit = len(wins) / n if n else 0.0
    payoff = (
        (wins.mean() / abs(losses.mean())) if len(losses) and losses.mean() != 0 else float("inf")
    )
    expectancy = trades.mean() if n else 0.0
    sharpe = float(trades.mean() / trades.std() * np.sqrt(n)) if n > 1 and trades.std() > 0 else 0.0
    return {
        "n": int(len(s)),
        "n_trades": int(n),
        "cum_R": float(cum_R.iloc[-1]) if len(cum_R) else 0.0,
        "hit_rate": float(hit),
        "payoff_ratio": float(payoff),
        "expectancy_R": float(expectancy),
        "sharpe_per_trade": sharpe,
        "max_drawdown_R": float(dd.min()) if len(dd) else 0.0,
    }


def _streaks(signs: np.ndarray) -> tuple[int, int]:
    """Longest run of +1s and of -1s in a sign array (trade order)."""
    best_win = best_loss = cur_win = cur_loss = 0
    for s in signs:
        if s > 0:
            cur_win += 1
            cur_loss = 0
        elif s < 0:
            cur_loss += 1
            cur_win = 0
        best_win = max(best_win, cur_win)
        best_loss = max(best_loss, cur_loss)
    return best_win, best_loss


def trading_metrics_ext(
    strat_R: pd.Series, event_times: pd.DatetimeIndex | Sequence | None = None
) -> dict:
    """Extended trading metrics on a per-event R series (W40 spec:
    docs/research/trading-metrics-spec-2026-12-19.md).

    Equity (linear) = cumsum of R; compounded equity C = cumprod(1+R) is used only
    for the % metrics (max_drawdown_pct_equity, ulcer_index, cpc, mar) and is valid
    only while every R > -1 (ruin -> cpc=0, max_drawdown_pct_equity=-1).

    ``event_times`` (optional) must align 1:1 with ``strat_R``; when None, a
    DatetimeIndex of ``strat_R`` is used. Without any timestamps all time-based keys
    (annualized ratios, calmar/mar, trades_per_year, time_in_market_frac, ...) are
    NaN — never silently zero. Annualization is event-based: trades_per_year =
    (n_trades / n_unique_days) * 252, i.e. mean events per day * act_rate * 252
    (spec §2 — read per-trade and annualized together; serial correlation and
    non-normal R make the sqrt(N) scaling optimistic/pessimistic respectively).

    Keys (see spec §4 for the exact JSON contract consumed by the gate v3 + dashboard):
    n, n_trades, cum_R, expectancy_R, win_rate, avg_win, avg_loss, payoff_ratio,
    profit_factor, sharpe_per_trade (UNSCALED mean/std — legacy trading_metrics_R
    multiplies by sqrt(n)), sharpe_annualized, sortino_per_trade (downside-dev
    denominator over ALL trades), sortino_annualized, kelly_f (raw f* = p-(1-p)/b,
    NOT clipped), half_kelly, max_drawdown_R, max_drawdown_pct_equity, ulcer_index,
    calmar, mar, cpc, longest_win_streak, longest_loss_streak, n_days, years_span,
    events_per_day, trades_per_day, trades_per_year, time_in_market_frac.
    """
    s = pd.Series(strat_R).dropna()
    r = s.to_numpy(dtype=float)
    trades = r[r != 0]
    wins = trades[trades > 0]
    losses = trades[trades < 0]
    n = len(r)
    n_trades = len(trades)

    # --- event timestamps (optional) -------------------------------------------
    ts: pd.DatetimeIndex | None = None
    if event_times is not None:
        ts = pd.DatetimeIndex(pd.to_datetime(list(event_times), utc=True)).tz_localize(None)
        if len(ts) != n:
            raise ValueError(f"event_times length {len(ts)} does not align with strat_R length {n}")
    elif isinstance(s.index, pd.DatetimeIndex):
        ts = pd.DatetimeIndex(s.index)
        try:
            ts = ts.tz_localize(None) if ts.tz is not None else ts
        except TypeError:
            ts = pd.DatetimeIndex(pd.to_datetime(list(s.index), utc=True)).tz_localize(None)

    n_days = years_span = events_per_day = trades_per_day = trades_per_year = float("nan")
    time_in_market_frac = float("nan")
    if ts is not None and n > 0:
        order = np.argsort(ts.to_numpy())
        ts_sorted = ts[order]
        days = ts_sorted.normalize().unique()
        n_days = float(len(days))
        span_sec = (ts_sorted[-1] - ts_sorted[0]).total_seconds()
        years_span = span_sec / (365.25 * 86400.0)
        if n_days > 0:
            events_per_day = n / n_days
            trades_per_day = n_trades / n_days
            trades_per_year = trades_per_day * 252.0
        if span_sec > 0:
            # time in market: each acted event holds until the NEXT event (or span end)
            r_sorted = r[order]
            ts_np = ts_sorted.to_numpy()  # datetime64[ns], tz-naive
            nxt_ns = np.concatenate([np.diff(ts_np), np.array([0], dtype="timedelta64[ns]")])
            acted = r_sorted != 0
            held_ns = int(nxt_ns[acted].astype("int64").sum())
            time_in_market_frac = held_ns / (span_sec * 1e9)

    # --- core trade stats -------------------------------------------------------
    win_rate = len(wins) / n_trades if n_trades else float("nan")
    avg_win = float(wins.mean()) if len(wins) else float("nan")
    avg_loss = float(losses.mean()) if len(losses) else float("nan")  # negative
    gross_win = float(wins.sum())
    gross_loss = float(losses.sum())  # negative
    expectancy = float(trades.mean()) if n_trades else float("nan")
    if len(wins) and len(losses) and avg_loss != 0:
        payoff = avg_win / abs(avg_loss)
    elif len(wins) and not len(losses):
        payoff = float("inf")  # no losses
    elif len(losses) and not len(wins):
        payoff = 0.0  # no wins
    else:
        payoff = float("nan")
    profit_factor = (
        gross_win / abs(gross_loss)
        if len(losses) and gross_loss != 0
        else (float("inf") if len(wins) else 0.0)
    )
    mean = expectancy
    std = float(trades.std(ddof=1)) if n_trades > 1 else 0.0
    sharpe_per_trade = float(mean / std) if n_trades > 1 and std > 0 else 0.0
    downside_dev = float(np.sqrt(np.mean(np.minimum(trades, 0.0) ** 2))) if n_trades else 0.0
    if downside_dev > 0:
        sortino_per_trade = float(mean / downside_dev)
    else:
        sortino_per_trade = float("inf") if mean > 0 else (float("-inf") if mean < 0 else 0.0)
    # Kelly f* = p - (1-p)/b (raw, unclipped — sizing.kelly_fraction clips at 0 for sizing)
    if n_trades == 0:
        kelly_f = float("nan")
    elif math.isinf(payoff):
        kelly_f = float(win_rate)  # no losses: (1-p)/inf -> 0
    elif payoff == 0:
        kelly_f = float("-inf")  # no wins, losses exist
    else:
        kelly_f = float(win_rate - (1.0 - win_rate) / payoff)
    half_kelly = kelly_f / 2.0  # nan/inf propagate

    sharpe_annualized = (
        sharpe_per_trade * np.sqrt(trades_per_year)
        if not math.isnan(trades_per_year)
        else float("nan")
    )
    sortino_annualized = (
        sortino_per_trade * np.sqrt(trades_per_year)
        if not math.isnan(trades_per_year)
        else float("nan")
    )

    # --- drawdowns / equity curves ----------------------------------------------
    cum_R = np.cumsum(r)
    peak = np.maximum.accumulate(cum_R)
    dd_R = cum_R - peak
    max_drawdown_R = float(dd_R.min()) if n else float("nan")
    # compounded equity C = cumprod(1+R); ruin (C <= 0) when any R <= -1
    one_plus = 1.0 + r
    ruined = bool(np.any(one_plus <= 0))
    c = np.cumprod(one_plus)
    peak_c = np.maximum.accumulate(c)
    with np.errstate(divide="ignore", invalid="ignore"):
        dd_pct = (c - peak_c) / peak_c
    if ruined:
        # equity wiped out from the first R <= -1 onward: drawdown is -100%
        dd_pct = np.where(c <= 0, -1.0, dd_pct)
    else:
        dd_pct = np.where(peak_c > 0, dd_pct, 0.0)
    max_drawdown_pct = float(dd_pct.min()) if n else float("nan")
    ulcer = float(np.sqrt(np.mean(dd_pct**2))) if n else float("nan")
    cpc = 0.0 if (n and ruined) else (float(c[-1]) if n else float("nan"))

    # calmar: linear-R annualized return / |maxDD_R| (robust to R<=-1); zero DD -> +-inf
    ann_ret_R = expectancy * trades_per_year
    if math.isnan(trades_per_year) or math.isnan(max_drawdown_R):
        calmar = float("nan")
    elif max_drawdown_R == 0:
        calmar = (
            float("inf") if ann_ret_R > 0 else (float("-inf") if ann_ret_R < 0 else float("nan"))
        )
    else:
        calmar = ann_ret_R / abs(max_drawdown_R)
    # mar: compounded CAGR / |maxDD_pct| (needs calendar span; NaN on ruin/short span)
    if not math.isnan(years_span) and years_span > 0 and not ruined and cpc > 0:
        # log-space CAGR with overflow guard: cpc ** (1/years_span) can overflow on
        # short spans with strong growth (short-span annualization pitfall, spec §2)
        log_growth = math.log(cpc) / years_span
        try:
            cagr = math.exp(log_growth) - 1.0
        except OverflowError:
            cagr = float("inf")
        if max_drawdown_pct == 0:
            mar = float("inf") if cagr > 0 else (float("-inf") if cagr < 0 else float("nan"))
        else:
            mar = cagr / abs(max_drawdown_pct)
    else:
        mar = float("nan")

    best_win, best_loss = _streaks(np.sign(trades)) if n_trades else (0, 0)

    return {
        "n": int(n),
        "n_trades": int(n_trades),
        "cum_R": float(cum_R[-1]) if n else 0.0,
        "expectancy_R": float(expectancy) if n_trades else float("nan"),
        "win_rate": float(win_rate),
        "avg_win": avg_win,
        "avg_loss": avg_loss,
        "payoff_ratio": float(payoff),
        "profit_factor": float(profit_factor),
        "sharpe_per_trade": float(sharpe_per_trade),
        "sharpe_annualized": float(sharpe_annualized),
        "sortino_per_trade": float(sortino_per_trade),
        "sortino_annualized": float(sortino_annualized),
        "kelly_f": float(kelly_f),
        "half_kelly": float(half_kelly),
        "max_drawdown_R": max_drawdown_R,
        "max_drawdown_pct_equity": max_drawdown_pct,
        "ulcer_index": ulcer,
        "calmar": float(calmar),
        "mar": float(mar),
        "cpc": cpc,
        "longest_win_streak": int(best_win),
        "longest_loss_streak": int(best_loss),
        "n_days": float(n_days),
        "years_span": float(years_span),
        "events_per_day": float(events_per_day),
        "trades_per_day": float(trades_per_day),
        "trades_per_year": float(trades_per_year),
        "time_in_market_frac": float(time_in_market_frac),
    }


def trading_metrics(returns: pd.Series, periods_per_year: int = 252 * 390) -> dict:
    """Expectancy, hit rate, payoff ratio, max drawdown, Sharpe, Sortino from a per-bar return series."""
    r = returns.dropna()
    if len(r) == 0 or r.std() == 0:
        return {"n": int(len(r)), "total_return": 0.0, "sharpe": 0.0}
    equity = (1 + r).cumprod()
    peak = equity.cummax()
    dd = (equity - peak) / peak
    trades = r[r != 0]
    wins = trades[trades > 0]
    losses = trades[trades < 0]
    hit = len(wins) / max(len(trades), 1)
    payoff = (
        (wins.mean() / abs(losses.mean())) if len(losses) and losses.mean() != 0 else float("inf")
    )
    expectancy = (wins.sum() + losses.sum()) / max(len(trades), 1)
    sharpe = float(r.mean() / r.std() * np.sqrt(periods_per_year))
    downside = r[r < 0].std()
    sortino = (
        float(r.mean() / downside * np.sqrt(periods_per_year))
        if downside and downside > 0
        else float("nan")
    )
    return {
        "n": int(len(r)),
        "n_trades": int(len(trades)),
        "total_return": float(equity.iloc[-1] - 1),
        "hit_rate": float(hit),
        "payoff_ratio": float(payoff),
        "expectancy": float(expectancy),
        "max_drawdown": float(dd.min()),
        "sharpe": sharpe,
        "sortino": sortino,
    }


def deflated_sharpe(
    sharpe: float,
    n_trials: int,
    skew: float,
    kurt: float,
    n_obs: int,
    var_sr: float = 1.0,
    *,
    artifact: bool = False,
) -> float:
    """Naive legacy DSR — **KNOWN ARTIFACT (ROUND5 F6), do not use for claims**.

    When ``sharpe`` is a per-trade Sharpe ``mean/std*sqrt(n)`` and ``n_obs`` is the
    same n again, the ``/n_obs`` below divides out a second sqrt(n) and the result
    is ~1.0 regardless of the data (week-3 run reported DSR=1.0 this way). The
    N-trials benchmark term of Bailey & Lopez de Prado is also missing here.

    The formula is kept ONLY behind the explicit ``artifact=True`` flag (and must
    be reported under the key ``dsr_naive_artifact``); without the flag it warns.
    Use :func:`deflated_sharpe_corrected` for real values.
    """
    if not artifact:
        warnings.warn(
            "deflated_sharpe() is the naive ROUND5-F6 artifact formula (sqrt(n) "
            "double-count, no N-trials benchmark). Pass artifact=True to acknowledge, "
            "or use deflated_sharpe_corrected(); report this value only as "
            "'dsr_naive_artifact'.",
            UserWarning,
            stacklevel=2,
        )
    from scipy.stats import norm

    if n_trials <= 1:
        return 0.0
    sr_var = var_sr * (1 - skew * sharpe + (kurt - 1) / 4 * sharpe**2) / n_obs
    if sr_var <= 0:
        return 0.0
    dsr = (sharpe - 0.0) / np.sqrt(sr_var)
    return float(norm.cdf(dsr))
