"""Metrics: classification (PR-AUC, Brier, ECE, MCC) + trading (expectancy, Sharpe/DSR, PBO, drawdown)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, matthews_corrcoef


def classification_metrics(y_true: np.ndarray, proba: np.ndarray, pos_label: int = 1) -> dict:
    """PR-AUC (not ROC-AUC under imbalance), Brier, ECE, MCC for the positive (trade) class."""
    if proba.ndim == 2:
        # assume columns for classes [-1,0,1]; positive class prob is the last column
        p = proba[:, -1]
    else:
        p = proba
    y_bin = (y_true == pos_label).astype(int)
    if len(y_bin) == 0 or y_bin.sum() == 0:
        return {
            "pr_auc": float("nan"),
            "brier": float("nan"),
            "ece": float("nan"),
            "mcc": float("nan"),
        }
    ece = _expected_calibration_error(y_bin, p)
    return {
        "pr_auc": float(average_precision_score(y_bin, p)) if y_bin.sum() > 0 else float("nan"),
        "brier": float(brier_score_loss(y_bin, p)),
        "ece": float(ece),
        "mcc": float(
            matthews_corrcoef(
                y_true,
                np.argmax(proba, axis=1) - 1 if proba.ndim == 2 else (p > 0.5).astype(int) * 2 - 1,
            )
        ),
    }


def _expected_calibration_error(y_true: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        m = (p >= bins[i]) & (p < bins[i + 1])
        if m.sum() == 0:
            continue
        ece += m.mean() * abs(y_true[m].mean() - p[m].mean())
    return ece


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
    sharpe: float, n_trials: int, skew: float, kurt: float, n_obs: int, var_sr: float = 1.0
) -> float:
    """Deflated Sharpe (Bailey & Lopez de Prado): probability true SR>0 given n_trials."""
    from scipy.stats import norm

    if n_trials <= 1:
        return 0.0
    sr_var = var_sr * (1 - skew * sharpe + (kurt - 1) / 4 * sharpe**2) / n_obs
    if sr_var <= 0:
        return 0.0
    dsr = (sharpe - 0.0) / np.sqrt(sr_var)
    return float(norm.cdf(dsr))


def pbo_from_returns(equity_curves: list[pd.Series], n_bins: int = 16) -> float:
    """Probability of backtest overfitting via combinatorial-purged CV (simplified).

    Fraction of CPCV combinations where the OOS Sharpe is negative while IS Sharpe > 0.
    """
    if not equity_curves:
        return float("nan")
    is_sharpe, oos_sharpe = [], []
    for curve in equity_curves:
        r = curve.pct_change().dropna()
        if len(r) < 2 or r.std() == 0:
            continue
        is_sharpe.append(r.iloc[: len(r) // 2].mean() / r.iloc[: len(r) // 2].std())
        oos_sharpe.append(r.iloc[len(r) // 2 :].mean() / r.iloc[len(r) // 2 :].std())
    if not is_sharpe:
        return float("nan")
    is_arr = np.array(is_sharpe)
    oos_arr = np.array(oos_sharpe)
    return float(np.mean((is_arr > 0) & (oos_arr < 0)))
