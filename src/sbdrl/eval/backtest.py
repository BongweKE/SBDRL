"""Cost-aware backtest of the advisor on 1-minute bars.

Position = signal direction {-1,0,+1} (only non-zero inside killzones). Per-bar
return = position * ret_1 * scale - cost * |Δposition|. No lookahead: signal at bar t
uses features up to and including t, applied to the NEXT bar's return (execution at t+1 open).

W15-a3 (ADR-0011): optional per-bar ``size`` (R-units, e.g. from ``eval/sizing.py``).
When given, the position is scaled — ``pos*size`` — and cost is charged on
``|Δ(pos*size)|``: ``strat = pos*size*ret*scale - cost*|Δ(pos*size)|``. The size series
is shifted by one bar like the signal (size at bar t must only use equity up to t-1).
``size=None`` keeps the exact pre-W15 code path (byte-identical unit-size results).
"""

from __future__ import annotations

import pandas as pd


def run_backtest(
    df: pd.DataFrame,
    signal: pd.Series,
    cost: float = 0.0001,
    scale: float = 1.0,
    ret_col: str = "ret_1",
    size: pd.Series | None = None,
) -> pd.Series:
    """Return the per-bar strategy return series (aligned to df.index).

    ``size=None`` -> unit-size path (unchanged). Otherwise ``sz`` is reindexed to
    ``df.index``, filled 0 and shifted by 1 (causal), and the traded position is
    ``pos * sz`` with cost on ``|Δ(pos*sz)|``.
    """
    ret = df[ret_col].fillna(0.0)
    pos = signal.reindex(df.index).fillna(0).shift(1).fillna(0)  # execute next bar
    if size is None:
        dpos = pos.diff().abs().fillna(pos.abs())
        strat = pos * ret * scale - cost * dpos
    else:
        sz = size.reindex(df.index).fillna(0).shift(1).fillna(0)  # causal size (equity to t-1)
        pos_sz = pos * sz
        dpos = pos_sz.diff().abs().fillna(pos_sz.abs())
        strat = pos_sz * ret * scale - cost * dpos
    return strat.rename("strategy_ret")
