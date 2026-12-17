"""Position sizing in R units (W15-a3, ADR-0011) — EVAL-SIDE ONLY.

The act rule decides WHETHER to trade (pos in {-1,0,+1}); sizing decides HOW MANY R-units
to risk per acted event. Sizing never changes the unit-size metrics: ``size=None`` /
``sizing="none"`` reproduces the old behaviour byte-identically (regression-tested).

Two sizers (both map an equity path in R to a per-event size in R, clipped to
``[0, cap_R]`` with ``cap_R = 5.0`` default, min 0):

- :func:`fixed_fractional` — ``size = clip(frac * equity_R, floor_R, cap_R)``
  (default frac 0.02, floor 0.25R, cap 5R).
- :func:`half_kelly_from_val_tails` — half-Kelly fraction
  ``f* = 0.5 * (p_win * payoff_R - q) / payoff_R`` (clipped at 0) fit ONLY on the
  pooled purged/embargoed val tails of the WFO folds (never OOS);
  ``size = clip(f* * equity_R, 0, cap_R)``.

:func:`sized_pnl_R` is the sized per-event P&L in R — the same contract as
``train.strategy_pnl_R`` with a size multiplier:
``where(pos != 0, size * ret_R, 0) - cost_R * size * |pos|`` (cost scales with size).

Leak rules (ADR-0007/0009): sizing parameters are fit on the pooled purged val tails
only; the OOS ``size`` at event t uses the equity path up to t-1 (shifted — no same-bar
P&L in sizing). ``eval_gate.py --oos`` recomputes the sized advisory series with
``pos * size`` when the oos parquet carries a ``size`` column; gate thresholds are
unchanged (unit-size rows stay the gated contract).
"""

from __future__ import annotations

from typing import Any

import numpy as np

DEFAULT_CAP_R: float = 5.0  # hard cap on any per-event size, in R
DEFAULT_FRAC: float = 0.02  # fixed_fractional default fraction of equity
DEFAULT_FLOOR_R: float = 0.25  # fixed_fractional floor (min size once acting)
DEFAULT_KELLY_FRAC: float = 0.5  # half-Kelly default

SIZING_MODES = ("none", "fixed", "half_kelly")


def fixed_fractional(
    equity_R: float,
    frac: float = DEFAULT_FRAC,
    floor_R: float = DEFAULT_FLOOR_R,
    cap_R: float = DEFAULT_CAP_R,
) -> float:
    """Fixed-fractional size in R: ``clip(frac * equity_R, floor_R, cap_R)``."""
    return float(np.clip(frac * float(equity_R), floor_R, cap_R))


def kelly_fraction(
    p_win: float,
    payoff_R: float,
    kelly_frac: float = DEFAULT_KELLY_FRAC,
) -> float:
    """Kelly fraction of equity per 1R risked: ``f* = kelly_frac * (p*b - q) / b``.

    Clipped at 0 (never negative — no shorting the strategy); ``payoff_R`` must be > 0.
    """
    p = float(p_win)
    b = float(payoff_R)
    if not (b > 0) or not (0.0 <= p <= 1.0):
        return 0.0
    q = 1.0 - p
    f = kelly_frac * (p * b - q) / b
    return float(max(f, 0.0))


def half_kelly_from_val_tails(
    ret_R: np.ndarray,
    p_win: float | None = None,
    kelly_frac: float = DEFAULT_KELLY_FRAC,
    cap_R: float = DEFAULT_CAP_R,
) -> dict[str, Any]:
    """Fit the half-Kelly sizing parameters on the POOLED purged val tails only.

    ``ret_R`` = the trade-signed R outcomes of the val tail's ACTED trades (the pooled
    purged/embargoed val tails of all WFO folds — never OOS). ``p_win`` defaults to the
    val hit rate; ``payoff_R`` = mean win / |mean loss| (NaN when either side is empty ->
    f = 0). Returns a record dict ``{mode, f_kelly, kelly_frac, cap_R, p_win, payoff_R,
    n_val_acted}`` — cap ``cap_R`` (default 5R), min 0 applied downstream in
    :func:`size_series`.
    """
    ret = np.asarray(ret_R, dtype=float)
    ret = ret[~np.isnan(ret)]
    n = int(ret.size)
    if n == 0:
        return {
            "mode": "half_kelly",
            "f_kelly": 0.0,
            "kelly_frac": float(kelly_frac),
            "cap_R": float(cap_R),
            "p_win": None,
            "payoff_R": None,
            "n_val_acted": 0,
        }
    if p_win is None:
        p_win = float((ret > 0).mean())
    wins = ret[ret > 0]
    losses = ret[ret < 0]
    payoff = float(wins.mean() / abs(losses.mean())) if len(wins) and len(losses) else float("nan")
    f = kelly_fraction(p_win, payoff, kelly_frac) if payoff == payoff else 0.0
    return {
        "mode": "half_kelly",
        "f_kelly": float(f),
        "kelly_frac": float(kelly_frac),
        "cap_R": float(cap_R),
        "p_win": float(p_win),
        "payoff_R": payoff if payoff == payoff else None,
        "n_val_acted": n,
    }


def size_series(
    equity_R: np.ndarray,
    mode: str = "none",
    f_kelly: float = 0.0,
    frac: float = DEFAULT_FRAC,
    floor_R: float = DEFAULT_FLOOR_R,
    cap_R: float = DEFAULT_CAP_R,
) -> np.ndarray:
    """Per-event size in R from the equity path (``equity_R`` must already be causal —
    the equity up to t-1 at each event t).

    ``mode="none"`` -> all-ones (unit size, byte-identical to the unsized path);
    ``"fixed"`` -> :func:`fixed_fractional` per row; ``"half_kelly"`` ->
    ``clip(f_kelly * equity_R, 0, cap_R)`` (min 0, cap ``cap_R``).
    """
    if mode not in SIZING_MODES:
        raise ValueError(f"unknown sizing mode {mode!r} (expected one of {SIZING_MODES})")
    eq = np.asarray(equity_R, dtype=float)
    if mode == "none":
        return np.ones_like(eq)
    if mode == "fixed":
        return np.clip(frac * eq, floor_R, cap_R)
    return np.clip(float(f_kelly) * eq, 0.0, float(cap_R))


def sized_pnl_R(
    pos: np.ndarray,
    ret_R: np.ndarray,
    size: np.ndarray,
    cost_R: float,
) -> np.ndarray:
    """Sized per-event strategy P&L in R: ``where(pos != 0, size*ret_R, 0) -
    cost_R*size*|pos|`` (ret_R is trade-signed; cost scales with size — one round trip
    per acted event at event level, ``dpos = |pos|``)."""
    pos = np.asarray(pos, dtype=float)
    ret_R = np.asarray(ret_R, dtype=float)
    size = np.asarray(size, dtype=float)
    return np.where(pos != 0, size * ret_R, 0.0) - float(cost_R) * size * np.abs(pos)
