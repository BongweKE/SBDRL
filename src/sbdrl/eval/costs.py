"""Cost model: per-trade cost in R (spread + commission + slippage), flat or
per-killzone, plus cost sweeps.

ROUND5 P1: the week-3 run used a flat ``cost=1e-4`` per ``|pos|`` per event, which
hides the fact that realistic ES/SPX costs (~0.1-0.5R per trade on a 1R stop) flip
the headline cum_R negative (breakeven was ~0.033R/trade). This module provides the
reusable cost sweep used by the trainer and the eval gate.

W9-B per-killzone cost model (ROUND11 diagnosis item 2): the flat 0.1R gate understated
RTH cost 2-4x and the 03:00 (SB_London) killzone 10-30x. Here the cost in R per killzone
is derived from a spread in POINTS and the measured R size (median ATR at event time
per killzone): ``cost_R[kz] = spread_pts(kz) / R_size_pt[kz]`` — see
:func:`r_size_per_killzone`, :func:`spread_cost_R_per_killzone`,
:func:`cost_model_per_killzone` and ``CostConfig`` in ``sbdrl.config`` (default 0.3 pt
SPX CFD RTH, 1.5 pt at 03:00 SB_London).

Conventions (same as ``eval/backtest.py:23``):
- ``ret_R`` is the TRADE-SIGNED outcome in R (+2 TP / -1 SL, ``labels.py``) — it is
  NOT multiplied by the position again (that was the ROUND5 sign bug, F1).
- ``pos`` is the position in {-1, 0, +1}; cost is charged as ``cost_R * |Δpos|``.
- At event level each acted event is one round trip: pass ``dpos=pos.abs()`` to
  charge once per trade (entry only); the default ``|Δpos|`` on a bar grid charges
  entry and exit, exactly like the bar-level backtest.
- Per-event costs: ``cost_per_event`` (a Series aligned to ``ret_R``'s index) charges each
  event its own cost in R per unit |Δpos|; ``cost_sweep(..., killzone=..., cost_R_by_killzone=...)``
  builds it from the per-killzone model (each grid value ``c`` is a multiplier on the
  realistic per-killzone cost, so ``c=1.0`` is the realistic cost and ``c=0.0`` is free).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import pandas as pd

from sbdrl.config import CostConfig
from sbdrl.eval.metrics import trading_metrics_R

# ROUND5 P1 default cost grid, in R per unit |Δpos| (spread+commission+slippage).
# Extended to 0-1.0R (ROUND11 diagnosis item 2: the gate must see realistic costs,
# London killzone alone is ~0.9-2.7R); the gate's 0.1R entry is kept.
DEFAULT_COST_GRID_R: tuple[float, ...] = (0.0, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0)

# gate reference cost (ROUND5 edge gate: expectancy at 0.1R cost must be >= 0.05R)
GATE_COST_R = 0.1


# ---------------------------------------------------------------------------
# Per-killzone cost model (W9-B, ROUND11 diagnosis item 2)
# ---------------------------------------------------------------------------


def r_size_per_killzone(labels: pd.DataFrame, atr: pd.Series) -> dict[str, float]:
    """R size in POINTS per killzone = median ATR at the event entry times.

    ``labels`` is a label frame indexed by event (entry) time with a ``killzone`` column
    (as written by ``labels.py``); ``atr`` is the bar-level ATR series (indexed by bar
    time). R = ATR under the default SL=1xATR, so the median ATR at event time is the
    per-killzone R size in points (ROUND11: ~1.13 pt at 03:00, 2.43 pt at 10:00,
    1.80 pt at 14:00 on 2023 SPX).
    """
    if len(labels) == 0 or "killzone" not in labels.columns:
        return {}
    a = pd.Series(atr).reindex(labels.index)
    out: dict[str, float] = {}
    for kz, g in labels.groupby("killzone"):
        vals = a.loc[g.index].dropna()
        out[str(kz)] = float(vals.median()) if len(vals) else float("nan")
    return out


def spread_cost_R_per_killzone(
    r_size_pt: Mapping[str, float],
    spread_pts: float | Mapping[str, float],
) -> dict[str, float]:
    """Spread cost in R per killzone: ``cost_R[kz] = spread_pts(kz) / R_size_pt[kz]``.

    ``spread_pts`` is either one point spread for all killzones or a per-killzone mapping
    (see ``CostConfig``). Killzones with R size 0/NaN map to NaN.
    """
    out: dict[str, float] = {}
    for kz, r in r_size_pt.items():
        sp = float(spread_pts[kz]) if isinstance(spread_pts, Mapping) else float(spread_pts)
        out[kz] = sp / r if r and r > 0 and not pd.isna(r) else float("nan")
    return out


def cost_model_per_killzone(
    labels: pd.DataFrame,
    atr: pd.Series,
    cost_cfg: CostConfig | None = None,
) -> dict[str, dict[str, float]]:
    """Full per-killzone cost model: ``{killzone: {"r_size_pt", "spread_pts", "cost_R"}}``.

    Combines :func:`r_size_per_killzone` with the configured spread (``CostConfig``
    defaults: 0.3 pt RTH, 1.5 pt at SB_London 03:00). ``cost_R`` is the one-way spread
    cost in R; a round trip is ~2x this.
    """
    cost_cfg = cost_cfg or CostConfig()
    r_size = r_size_per_killzone(labels, atr)
    out: dict[str, dict[str, float]] = {}
    for kz, r in r_size.items():
        sp = cost_cfg.spread_pts_for(kz)
        out[kz] = {
            "r_size_pt": r,
            "spread_pts": sp,
            "cost_R": (sp / r) if r and r > 0 and not pd.isna(r) else float("nan"),
        }
    return out


def killzone_cost_series(
    killzone: pd.Series,
    cost_R_by_killzone: Mapping[str, float],
    default: float = 0.0,
) -> pd.Series:
    """Per-event cost in R (aligned to ``killzone``'s index) from a per-killzone map."""
    kz = pd.Series(killzone)
    return kz.map(lambda k: float(cost_R_by_killzone.get(str(k), default))).astype(float)


def _per_killzone_breakdown(
    strat: pd.Series,
    killzone: pd.Series,
    cost_R: float,
) -> dict[str, dict]:
    """Per-killzone trading-metric breakdown of a strategy-R series."""
    kz = pd.Series(killzone).reindex(strat.index)
    out: dict[str, dict] = {}
    for k, g in strat.groupby(kz):
        m = trading_metrics_R(g)
        out[str(k)] = {
            "cost_R": float(cost_R),
            "n_trades": m["n_trades"],
            "expectancy_R": m["expectancy_R"],
            "cum_R": m["cum_R"],
            "hit_rate": m["hit_rate"],
        }
    return out


def apply_cost_R(
    ret_R: pd.Series,
    pos: pd.Series,
    cost_R: float | Mapping[str, float] | None = 0.0,
    dpos: pd.Series | None = None,
    cost_per_event: pd.Series | None = None,
    killzone: pd.Series | None = None,
) -> pd.Series:
    """Cost-aware strategy P&L in R: ``ret_R.where(acted) - cost * |Δpos|``.

    ``ret_R`` is trade-signed (labels.py), so no ``pos * ret_R`` (that double-flips
    shorts — ROUND5 F1). ``dpos`` defaults to ``pos.diff().abs()`` (backtest.py:23
    convention on a bar grid); for event-level round trips pass ``dpos=pos.abs()``.

    Cost can be given three ways (W9-B per-killzone model):
      - ``cost_R`` float: flat cost in R per unit |Δpos| (default behaviour);
      - ``cost_R`` mapping + ``killzone`` series: per-event cost
        ``cost_R.get(kz, default=0.0)`` (see :func:`killzone_cost_series`);
      - ``cost_per_event``: an explicit per-event cost Series aligned to ``ret_R``'s
        index (highest precedence; wins over ``cost_R``/``killzone``).
    """
    ret = pd.Series(ret_R).astype(float)
    p = pd.Series(pos).reindex(ret.index).fillna(0.0).astype(float)
    if dpos is None:
        dp = p.diff().abs().fillna(p.abs())
    else:
        dp = pd.Series(dpos).reindex(ret.index).fillna(0.0).abs()
    acted = p != 0
    if cost_per_event is not None:
        cpe = pd.Series(cost_per_event).reindex(ret.index).fillna(0.0).astype(float)
        return (ret.where(acted, 0.0) - cpe * dp).rename("strat_R")
    if isinstance(cost_R, Mapping):
        if killzone is None:
            raise ValueError("killzone series is required when cost_R is a mapping")
        cpe = killzone_cost_series(pd.Series(killzone).reindex(ret.index), cost_R, default=0.0)
        return (ret.where(acted, 0.0) - cpe * dp).rename("strat_R")
    flat = float(cost_R) if cost_R is not None else 0.0
    return (ret.where(acted, 0.0) - flat * dp).rename("strat_R")


def breakeven_cost_R(
    ret_R: pd.Series,
    pos: pd.Series,
    dpos: pd.Series | None = None,
    cost_per_event: pd.Series | None = None,
) -> float:
    """Cost at which cum_R = 0: c* = gross_R / Σ|Δpos| for a flat cost.

    With ``cost_per_event`` (a per-event base cost vector, e.g. the per-killzone model),
    returns the breakeven MULTIPLIER λ* on that vector: net = gross − λ·Σ(cost·|Δpos|) = 0.
    Any per-trade cost above the result makes the strategy net negative in R.
    """
    ret = pd.Series(ret_R).astype(float)
    p = pd.Series(pos).reindex(ret.index).fillna(0.0).astype(float)
    if dpos is None:
        dp = p.diff().abs().fillna(p.abs())
    else:
        dp = pd.Series(dpos).reindex(ret.index).fillna(0.0).abs()
    gross = float(ret.where(p != 0, 0.0).sum())
    if cost_per_event is not None:
        cpe = pd.Series(cost_per_event).reindex(ret.index).fillna(0.0).astype(float)
        units = float((cpe * dp).sum())
    else:
        units = float(dp.sum())
    if units <= 0:
        return float("nan")
    return gross / units


def _base_cost_vector(
    ret_R: pd.Series,
    killzone: pd.Series | None,
    cost_R_by_killzone: Mapping[str, float] | None,
    cost_per_event: pd.Series | None,
) -> pd.Series | None:
    """Per-event base cost vector aligned to ``ret_R`` (None = flat cost per grid value)."""
    ret = pd.Series(ret_R)
    if cost_per_event is not None:
        return pd.Series(cost_per_event).reindex(ret.index).fillna(0.0).astype(float)
    if cost_R_by_killzone is not None:
        if killzone is None:
            raise ValueError("killzone series is required with cost_R_by_killzone")
        return killzone_cost_series(
            pd.Series(killzone).reindex(ret.index), cost_R_by_killzone, default=1.0
        )
    return None


def cost_sweep(
    ret_R: pd.Series,
    pos: pd.Series,
    grid: Sequence[float] = DEFAULT_COST_GRID_R,
    dpos: pd.Series | None = None,
    killzone: pd.Series | None = None,
    cost_R_by_killzone: Mapping[str, float] | None = None,
    cost_per_event: pd.Series | None = None,
) -> list[dict]:
    """Cost sweep: trading metrics at each per-trade cost in R, plus breakeven.

    Each row: ``{"cost_R": c, **trading_metrics_R(strat), "breakeven_cost_R": c*}``.
    The trainer should persist this list as ``cost_sweep`` in metrics.json
    (docs/evaluation.md contract) and the gate reads the 0.1R entry.

    W9-B per-killzone costs: pass ``killzone`` (event-indexed killzone series) and
    ``cost_R_by_killzone`` (the realistic per-killzone cost in R, e.g. from
    :func:`spread_cost_R_per_killzone` / :func:`cost_model_per_killzone`), or an explicit
    ``cost_per_event`` base vector. Each grid value ``c`` is then a MULTIPLIER on that
    per-event base cost (``c=1.0`` = realistic per-killzone cost, ``c=0.0`` = free), and
    each row gains a ``"per_killzone"`` breakdown when ``killzone`` is given. Without a
    base vector the behaviour is unchanged: flat ``c`` R per unit |Δpos|.
    """
    ret = pd.Series(ret_R).astype(float)
    base = _base_cost_vector(ret_R, killzone, cost_R_by_killzone, cost_per_event)
    if base is not None:
        be = breakeven_cost_R(ret_R, pos, dpos=dpos, cost_per_event=base)
    else:
        be = breakeven_cost_R(ret_R, pos, dpos=dpos)
    kz = pd.Series(killzone).reindex(ret.index) if killzone is not None else None
    rows: list[dict] = []
    for c in grid:
        if base is not None:
            strat = apply_cost_R(ret, pos, 0.0, dpos=dpos, cost_per_event=float(c) * base)
        else:
            strat = apply_cost_R(ret, pos, float(c), dpos=dpos)
        row = {"cost_R": float(c), **trading_metrics_R(strat), "breakeven_cost_R": be}
        if kz is not None:
            row["per_killzone"] = _per_killzone_breakdown(strat, kz, float(c))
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
    killzone: pd.Series | None = None,
    cost_R_by_killzone: Mapping[str, float] | None = None,
    cost_per_event: pd.Series | None = None,
) -> list[dict]:
    """cost_sweep + block-bootstrap (by day, fixed seed) CI on per-trade net expectancy.

    ``ret_R`` must be indexed by event timestamps (used as the bootstrap day blocks).
    Adds ``expectancy_ci`` / ``expectancy_ci_lower`` / ``expectancy_ci_upper`` to each
    row — the ROUND5 edge gate requires the 0.1R entry to have expectancy >= 0.05R
    with CI lower bound > 0. Per-killzone costs pass through to :func:`cost_sweep`.
    """
    from sbdrl.eval.metrics import expectancy_ci_by_day

    ret = pd.Series(ret_R).astype(float)
    idx = pd.DatetimeIndex(pd.to_datetime(pd.Series(ret.index), utc=True))
    rows = cost_sweep(
        ret,
        pos,
        grid=grid,
        dpos=dpos,
        killzone=killzone,
        cost_R_by_killzone=cost_R_by_killzone,
        cost_per_event=cost_per_event,
    )
    base = _base_cost_vector(ret, killzone, cost_R_by_killzone, cost_per_event)
    for row in rows:
        if base is not None:
            strat = apply_cost_R(ret, pos, 0.0, dpos=dpos, cost_per_event=row["cost_R"] * base)
        else:
            strat = apply_cost_R(ret, pos, row["cost_R"], dpos=dpos)
        strat.index = idx
        lo, hi = expectancy_ci_by_day(strat.index, strat, n_boot=n_boot, seed=seed, alpha=alpha)
        row["expectancy_ci"] = [lo, hi]
        row["expectancy_ci_lower"] = lo
        row["expectancy_ci_upper"] = hi
    return rows


# ---------------------------------------------------------------------------
# ES futures realistic per-killzone cost model (ROUND12 / W11 gate v2)
# ---------------------------------------------------------------------------

# Realistic per-killzone cost in R for ES futures 1-min
# (syncster-data/historical-market-data @ eff0dac5, ingested W9-A), as measured by the
# W9-B features run on ES: ``cost_R[kz] = spread_pts(kz) / R_size_pt[kz]`` with the default
# ``CostConfig`` spreads (0.3 pt RTH, 1.5 pt at the 03:00 SB_London window) against the ES
# median ATR(14) at event time (R size ~ 2.68 pt SB_AM, 2.40 pt SB_PM, 1.25 pt SB_London):
#   SB_AM      0.3 / 2.68  ~= 0.112R
#   SB_PM      0.3 / 2.40  =  0.125R
#   SB_London  1.5 / 1.25  =  1.20R
# Gate v2 (``scripts/eval_gate.py --profile v2``) gates expectancy at this per-killzone
# cost: the cost_sweep row with ``cost_R == 1.0`` is multiplier 1.0 on this model, i.e. the
# realistic per-killzone cost (rows are multipliers when the sweep is run with
# ``cost_R_by_killzone=cost_model``; ``DEFAULT_COST_GRID_R`` contains 1.0).
ES_COST_MODEL_R: dict[str, float] = {
    "SB_AM": 0.112,
    "SB_PM": 0.125,
    "SB_London": 1.2,
}


def cost_R_map(cost_model: Mapping[str, object] | None) -> dict[str, float]:
    """Normalize a per-killzone cost model to a plain ``{killzone: cost_R}`` map.

    Accepts both the features-run summary form (``pipeline.py`` writes
    ``label_summary["cost_model"] = {kz: {"r_size_pt": ..., "spread_pts": ..., "cost_R": c}}``,
    which the eval job copies into ``metrics.json["cost_model"]``) and a plain
    ``{kz: c}`` map (e.g. :data:`ES_COST_MODEL_R` or a ``--costs`` JSON file passed to
    ``scripts/eval_gate.py``). Non-numeric / NaN entries are dropped.
    """
    out: dict[str, float] = {}
    if not isinstance(cost_model, Mapping):
        return out
    for kz, v in cost_model.items():
        c = v.get("cost_R") if isinstance(v, Mapping) else v
        if isinstance(c, (int, float)) and not isinstance(c, bool) and not pd.isna(c):
            out[str(kz)] = float(c)
    return out


def blended_cost_R(
    cost_model: Mapping[str, object] | None,
    n_by_killzone: Mapping[str, float],
) -> float:
    """Pooled realistic per-trade cost in R: ``sum(cost_R[kz] * n_kz) / sum(n_kz)``.

    ``n_by_killzone`` is the acted-trade count per killzone (e.g. from
    ``metrics.json["cost_sweep"][cost_R == 1.0]["per_killzone"][kz]["n_trades"]``).
    Returns NaN when there are no trades, or when a killzone with trades has no cost
    entry — a partial cost model must not silently understate the pooled cost.
    """
    cmap = cost_R_map(cost_model)
    num = den = 0.0
    for kz, n in n_by_killzone.items():
        n = float(n)
        if n <= 0:
            continue
        c = cmap.get(str(kz))
        if c is None:
            return float("nan")
        num += c * n
        den += n
    if den <= 0:
        return float("nan")
    return num / den
