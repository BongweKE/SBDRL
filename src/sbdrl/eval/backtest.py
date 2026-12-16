"""Cost-aware backtest of the advisor on 1-minute bars.

Position = signal direction {-1,0,+1} (only non-zero inside killzones). Per-bar
return = position * ret_1 * scale - cost * |Δposition|. No lookahead: signal at bar t
uses features up to and including t, applied to the NEXT bar's return (execution at t+1 open).
"""

from __future__ import annotations

import pandas as pd


def run_backtest(
    df: pd.DataFrame,
    signal: pd.Series,
    cost: float = 0.0001,
    scale: float = 1.0,
    ret_col: str = "ret_1",
) -> pd.Series:
    """Return the per-bar strategy return series (aligned to df.index)."""
    ret = df[ret_col].fillna(0.0)
    pos = signal.reindex(df.index).fillna(0).shift(1).fillna(0)  # execute next bar
    dpos = pos.diff().abs().fillna(pos.abs())
    strat = pos * ret * scale - cost * dpos
    return strat.rename("strategy_ret")
