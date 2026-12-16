"""Cost model: per-trade cost in R (spread + commission + slippage) and cost sweeps.

ROUND5 P1: the week-3 run used a flat ``cost=1e-4`` per ``|pos|`` per event, which
hides the fact that realistic ES/SPX costs (~0.1-0.5R per trade on a 1R stop) flip
the headline cum_R negative (breakeven was ~0.033R/trade). This module provides the
reusable cost sweep used by the trainer and the eval gate.

Conventions (same as ``eval/backtest.py:23``):
- ``ret_R`` is the TRADE-SIGNED outcome in R (+2 TP / -1 SL, ``labels.py``) — it is
  NOT multiplied by the position again (that was the ROUND5 sign bug, F1).
- ``pos`` is the position in {-1, 0, +1}; cost is charged as ``cost_R * |Δpos|``.
- At event level each acted event is one round trip: pass ``dpos=pos.abs()`` to
  charge once per trade (entry only); the default ``|Δpos|`` on a bar grid charges
  entry and exit, exactly like the bar-level backtest.
"""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

from sbdrl.eval.metrics import trading_metrics_R

# ROUND5 P1 default cost grid, in R per unit |Δpos| (spread+commission+slippage)
DEFAULT_COST_GRID_R: tuple[float, ...] = (0.0, 0.02, 0.05, 0.1, 0.2)

# gate reference cost (ROUND5 edge gate: expectancy at 0.1R cost must be >= 0.05R)
GATE_COST_R = 0.1


def apply_cost_R(
    ret_R: pd.Series,
    pos: pd.Series,
    cost_R: float,
    dpos: pd.Series | None = None,
) -> pd.Series:
    """Cost-aware strategy P&L in R: ``ret_R.where(acted) - cost_R * |Δpos|``.

    ``ret_R`` is trade-signed (labels.py), so no ``pos * ret_R`` (that double-flips
    shorts — ROUND5 F1). ``dpos`` defaults to ``pos.diff().abs()`` (backtest.py:23
    convention on a bar grid); for event-level round trips pass ``dpos=pos.abs()``.
    """
    ret = pd.Series(ret_R).astype(float)
    p = pd.Series(pos).reindex(ret.index).fillna(0.0).astype(float)
    if dpos is None:
        dp = p.diff().abs().fillna(p.abs())
    else:
        dp = pd.Series(dpos).reindex(ret.index).fillna(0.0).abs()
    acted = p != 0
    return (ret.where(acted, 0.0) - float(cost_R) * dp).rename("strat_R")


def breakeven_cost_R(
    ret_R: pd.Series,
    pos: pd.Series,
    dpos: pd.Series | None = None,
) -> float:
    """Cost (R per unit |Δpos|) at which cum_R = 0: c* = gross_R / Σ|Δpos|.

    Any per-trade cost above this makes the strategy net negative in R.
    """
    ret = pd.Series(ret_R).astype(float)
    p = pd.Series(pos).reindex(ret.index).fillna(0.0).astype(float)
    if dpos is None:
        dp = p.diff().abs().fillna(p.abs())
    else:
        dp = pd.Series(dpos).reindex(ret.index).fillna(0.0).abs()
    gross = float(ret.where(p != 0, 0.0).sum())
    units = float(dp.sum())
    if units <= 0:
        return float("nan")
    return gross / units


def cost_sweep(
    ret_R: pd.Series,
    pos: pd.Series,
    grid: Sequence[float] = DEFAULT_COST_GRID_R,
    dpos: pd.Series | None = None,
) -> list[dict]:
    """Cost sweep: trading metrics at each per-trade cost in R, plus breakeven.

    Each row: ``{"cost_R": c, **trading_metrics_R(strat), "breakeven_cost_R": c*}``.
    The trainer should persist this list as ``cost_sweep`` in metrics.json
    (docs/evaluation.md contract) and the gate reads the 0.1R entry.
    """
    be = breakeven_cost_R(ret_R, pos, dpos=dpos)
    rows: list[dict] = []
    for c in grid:
        strat = apply_cost_R(ret_R, pos, float(c), dpos=dpos)
        row = {"cost_R": float(c), **trading_metrics_R(strat), "breakeven_cost_R": be}
        rows.append(row)
    return rows


def cost_sweep_with_ci(
    ret_R: pd.Series,
    pos: pd.Series,
    grid: Sequence[float] = DEFAULT_COST_GRID_R,
    dpos: pd.Series | None = None,
    n_boot: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> list[dict]:
    """cost_sweep + block-bootstrap (by day, fixed seed) CI on per-trade net expectancy.

    ``ret_R`` must be indexed by event timestamps (used as the bootstrap day blocks).
    Adds ``expectancy_ci`` / ``expectancy_ci_lower`` / ``expectancy_ci_upper`` to each
    row — the ROUND5 edge gate requires the 0.1R entry to have expectancy >= 0.05R
    with CI lower bound > 0.
    """
    from sbdrl.eval.metrics import expectancy_ci_by_day

    ret = pd.Series(ret_R).astype(float)
    idx = pd.DatetimeIndex(pd.to_datetime(pd.Series(ret.index), utc=True))
    rows = cost_sweep(ret, pos, grid=grid, dpos=dpos)
    for row in rows:
        strat = apply_cost_R(ret, pos, row["cost_R"], dpos=dpos)
        strat.index = idx
        lo, hi = expectancy_ci_by_day(strat.index, strat, n_boot=n_boot, seed=seed, alpha=alpha)
        row["expectancy_ci"] = [lo, hi]
        row["expectancy_ci_lower"] = lo
        row["expectancy_ci_upper"] = hi
    return rows
