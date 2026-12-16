"""Evaluation: purged walk-forward, anti-overfitting metrics, cost-aware backtest."""

from sbdrl.eval.backtest import run_backtest
from sbdrl.eval.metrics import (
    classification_metrics,
    deflated_sharpe,
    pbo_from_returns,
    trading_metrics,
)
from sbdrl.eval.walkforward import anchored_walk_forward, purged_embargoed_folds

__all__ = [
    "classification_metrics",
    "trading_metrics",
    "deflated_sharpe",
    "pbo_from_returns",
    "anchored_walk_forward",
    "purged_embargoed_folds",
    "run_backtest",
]
