"""Validation splits: anchored walk-forward + purged/embargoed folds (Lopez de Prado).

Walk-forward is the primary protocol for trading ML. Inside each training block we
add purged k-fold with an embargo >= label horizon so overlapping labels don't leak.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class WFWindow:
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp


def anchored_walk_forward(
    index: pd.DatetimeIndex,
    train_size: pd.Timedelta,
    test_size: pd.Timedelta,
    step: pd.Timedelta,
) -> list[WFWindow]:
    """Anchored (expanding) walk-forward windows over a datetime index."""
    windows: list[WFWindow] = []
    start = index[0]
    while True:
        tr_end = start + train_size
        te_end = tr_end + test_size
        if te_end > index[-1]:
            break
        windows.append(WFWindow(start, tr_end, tr_end, te_end))
        start = start + step
    return windows


def purged_embargoed_folds(
    n: int,
    k: int = 5,
    embargo: int = 0,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Purged k-fold indices with embargo: train excludes test fold and +/-embargo around it."""
    fold_sizes = np.full(k, n // k, dtype=int)
    fold_sizes[: n % k] += 1
    folds: list[tuple[np.ndarray, np.ndarray]] = []
    current = 0
    for size in fold_sizes:
        test = np.arange(current, current + size)
        lo = max(0, current - embargo)
        hi = min(n, current + size + embargo)
        train = np.concatenate([np.arange(0, lo), np.arange(hi, n)])
        folds.append((train, test))
        current += size
    return folds
