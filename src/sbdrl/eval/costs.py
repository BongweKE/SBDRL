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
- W19 pooled multi-symbol (ADR-0014): ``cost_sweep(..., symbol=..., killzone=...,
  cost_R_by_symbol_killzone=pool)`` prices each row at ``pool[symbol][killzone]`` from the
  merged pool cost model (``features_label_summary_POOL.json`` →
  ``metrics.json["cost_model"]`` = ``{SYM: {kz: {…}}}``; see :func:`is_pooled_cost_model`,
  :func:`pooled_cost_R_map`, :func:`symbol_killzone_cost_series`). Single-symbol behaviour
  is unchanged (:func:`cost_R_map` returns ``{}`` for a pooled model).

W20 (ADR-0015, spec Part B-7): **limit-fill probability haircut** ``p_fill`` — the
retrace/limit entries (``entry_mode="fvg_retrace"`` / ``tick<n>`` / ``ote*``) are
touch-sensitive, so a fill is not guaranteed. ``p_fill`` (default ``None`` = 1.0 =
current behaviour, byte-identical) applies an expected-value haircut to each acted
event: ``strat = p_fill * (ret_R.where(acted) - cost*|dpos|)`` — a limit order that fills
with probability ``p`` realizes ``p`` times the net (the spread cost is only paid on a
fill). Accepts a scalar in (0, 1] or a per-event Series aligned to ``ret_R``'s index (NaN ->
1.0). Threaded through :func:`apply_cost_R`, :func:`cost_sweep` and
:func:`cost_sweep_with_ci`; the gate's ``--fill-prob`` flag passes it on the ``--oos``
recompute path. ``breakeven_cost_R`` is unchanged (``p`` scales net linearly, so the
breakeven cost is the same).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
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


def _p_fill_series(p_fill: float | pd.Series | None, index: pd.Index) -> pd.Series | None:
    """Normalize ``p_fill`` to a per-event Series aligned to ``index`` (None = off).

    W20 (ADR-0015, spec B-7): scalar in (0, 1] broadcast, or a Series (reindexed; NaN ->
    1.0). Values outside (0, 1] raise — a fill probability is a probability.
    """
    if p_fill is None:
        return None
    if isinstance(p_fill, (int, float)) and not isinstance(p_fill, bool):
        v = float(p_fill)
        if not (0.0 < v <= 1.0):
            raise ValueError(f"p_fill must be in (0, 1], got {p_fill!r}")
        return pd.Series(v, index=index)
    s = pd.Series(p_fill, dtype=float).reindex(index).fillna(1.0)
    bad = (s <= 0.0) | (s > 1.0)
    if bool(bad.any()):
        raise ValueError(f"p_fill values must be in (0, 1], got {s[bad].tolist()[:5]}")
    return s


def apply_cost_R(
    ret_R: pd.Series,
    pos: pd.Series,
    cost_R: float | Mapping[str, float] | None = 0.0,
    dpos: pd.Series | None = None,
    cost_per_event: pd.Series | None = None,
    killzone: pd.Series | None = None,
    p_fill: float | pd.Series | None = None,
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

    W20 (ADR-0015, spec B-7) ``p_fill``: limit-fill probability — the net per acted
    event is scaled by ``p_fill`` (expected value: a limit fill with probability ``p``
    realizes ``p`` x net; the cost is paid only on a fill). ``None``/``1.0`` = off, the
    result is byte-identical to the historical behaviour.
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
        net = ret.where(acted, 0.0) - cpe * dp
    elif isinstance(cost_R, Mapping):
        if killzone is None:
            raise ValueError("killzone series is required when cost_R is a mapping")
        cpe = killzone_cost_series(pd.Series(killzone).reindex(ret.index), cost_R, default=0.0)
        net = ret.where(acted, 0.0) - cpe * dp
    else:
        flat = float(cost_R) if cost_R is not None else 0.0
        net = ret.where(acted, 0.0) - flat * dp
    pf = _p_fill_series(p_fill, ret.index)
    if pf is not None:
        net = net * pf  # W20 EV haircut on retrace/limit fills (p_fill=1.0 -> unchanged)
    return net.rename("strat_R")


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
    symbol: pd.Series | None = None,
    cost_R_by_symbol_killzone: Mapping[str, Mapping[str, float]] | None = None,
) -> pd.Series | None:
    """Per-event base cost vector aligned to ``ret_R`` (None = flat cost per grid value).

    W19 pooled precedence: ``cost_per_event`` > ``cost_R_by_symbol_killzone`` (needs
    ``symbol`` AND ``killzone`` — per-row cost ``pool[symbol][killzone]``, ADR-0014)
    > ``cost_R_by_killzone`` (needs ``killzone``).
    """
    ret = pd.Series(ret_R)
    if cost_per_event is not None:
        return pd.Series(cost_per_event).reindex(ret.index).fillna(0.0).astype(float)
    if cost_R_by_symbol_killzone is not None:
        if symbol is None or killzone is None:
            raise ValueError(
                "symbol and killzone series are required with cost_R_by_symbol_killzone"
            )
        return symbol_killzone_cost_series(
            pd.Series(symbol).reindex(ret.index),
            pd.Series(killzone).reindex(ret.index),
            cost_R_by_symbol_killzone,
            default=1.0,
        )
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
    symbol: pd.Series | None = None,
    cost_R_by_symbol_killzone: Mapping[str, Mapping[str, float]] | None = None,
    p_fill: float | pd.Series | None = None,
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

    W19 pooled multi-symbol (ADR-0014): pass ``symbol`` (event-indexed symbol series,
    e.g. the ``symbol`` column of a pooled OOS parquet) and
    ``cost_R_by_symbol_killzone`` (the merged pool cost model
    ``{SYM: {kz: cost_R}}``, see :func:`pooled_cost_R_map`) — the per-event base cost
    is then ``pool[symbol][killzone]`` per row (missing pair -> multiplier default 1.0),
    and each grid value ``c`` is a multiplier on it, exactly like the per-killzone case.

    W20 (ADR-0015, spec B-7) ``p_fill``: limit-fill probability EV haircut applied to every
    row (see :func:`apply_cost_R`); ``None``/``1.0`` = byte-identical.
    """
    ret = pd.Series(ret_R).astype(float)
    base = _base_cost_vector(
        ret_R, killzone, cost_R_by_killzone, cost_per_event, symbol, cost_R_by_symbol_killzone
    )
    if base is not None:
        be = breakeven_cost_R(ret_R, pos, dpos=dpos, cost_per_event=base)
    else:
        be = breakeven_cost_R(ret_R, pos, dpos=dpos)
    kz = pd.Series(killzone).reindex(ret.index) if killzone is not None else None
    rows: list[dict] = []
    for c in grid:
        if base is not None:
            strat = apply_cost_R(
                ret, pos, 0.0, dpos=dpos, cost_per_event=float(c) * base, p_fill=p_fill
            )
        else:
            strat = apply_cost_R(ret, pos, float(c), dpos=dpos, p_fill=p_fill)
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
    symbol: pd.Series | None = None,
    cost_R_by_symbol_killzone: Mapping[str, Mapping[str, float]] | None = None,
    p_fill: float | pd.Series | None = None,
    dates: pd.DatetimeIndex | Sequence | None = None,
) -> list[dict]:
    """cost_sweep + block-bootstrap (by day, fixed seed) CI on per-trade net expectancy.

    ``ret_R`` must be indexed by event timestamps (used as the bootstrap day blocks),
    or pass ``dates`` explicitly (W33: pooled OOS frames use a unique RangeIndex with
    the event time in a column — without ``dates`` the ints would collapse into one
    1970 'day' and the CI degenerates to the point estimate).
    Adds ``expectancy_ci`` / ``expectancy_ci_lower`` / ``expectancy_ci_upper`` to each
    row — the ROUND5 edge gate requires the 0.1R entry to have expectancy >= 0.05R
    with CI lower bound > 0. Per-killzone costs pass through to :func:`cost_sweep`,
    as does the W19 pooled ``symbol`` + ``cost_R_by_symbol_killzone`` pair.
    W20 (ADR-0015, spec B-7) ``p_fill``: limit-fill probability haircut on every row
    (``None``/``1.0`` = byte-identical).
    """
    from sbdrl.eval.metrics import expectancy_ci_by_day

    ret = pd.Series(ret_R).astype(float)
    if dates is not None:
        idx = pd.DatetimeIndex(pd.to_datetime(pd.Series(list(dates)), utc=True))
        assert len(idx) == len(ret), "dates must align with ret_R"
    else:
        idx = pd.DatetimeIndex(pd.to_datetime(pd.Series(ret.index), utc=True))
    rows = cost_sweep(
        ret,
        pos,
        grid=grid,
        dpos=dpos,
        killzone=killzone,
        cost_R_by_killzone=cost_R_by_killzone,
        cost_per_event=cost_per_event,
        symbol=symbol,
        cost_R_by_symbol_killzone=cost_R_by_symbol_killzone,
        p_fill=p_fill,
    )
    base = _base_cost_vector(
        ret, killzone, cost_R_by_killzone, cost_per_event, symbol, cost_R_by_symbol_killzone
    )
    for row in rows:
        if base is not None:
            strat = apply_cost_R(
                ret, pos, 0.0, dpos=dpos, cost_per_event=row["cost_R"] * base, p_fill=p_fill
            )
        else:
            strat = apply_cost_R(ret, pos, row["cost_R"], dpos=dpos, p_fill=p_fill)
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

    W19 (ADR-0014): a POOLED model ``{SYM: {kz: …}}`` (see :func:`is_pooled_cost_model`)
    is NOT flat — it returns ``{}`` here; use :func:`pooled_cost_R_map` for the pooled
    form. Single-symbol behaviour is unchanged.
    """
    if is_pooled_cost_model(cost_model):
        return {}
    out: dict[str, float] = {}
    if not isinstance(cost_model, Mapping):
        return out
    for kz, v in cost_model.items():
        c = v.get("cost_R") if isinstance(v, Mapping) else v
        if isinstance(c, (int, float)) and not isinstance(c, bool) and not pd.isna(c):
            out[str(kz)] = float(c)
    return out


# ---------------------------------------------------------------------------
# W19 pooled multi-symbol cost model (ADR-0014): cost keyed by (symbol, killzone)
# ---------------------------------------------------------------------------


def is_pooled_cost_model(cost_model: object) -> bool:
    """True when ``cost_model`` is a POOLED per-symbol model ``{SYM: {kz: cost_R | {cost_R…}}}``.

    Detection is structural (the writers — the pool job's
    ``features_label_summary_POOL.json`` and the eval job's ``metrics.json`` — always
    nest the per-symbol summaries' ``{kz: {r_size_pt, spread_pts, cost_R}}`` entries
    one level deeper):

    - flat forms are NOT pooled: ``{kz: c}`` (values not mappings) and the summary form
      ``{kz: {cost_R / r_size_pt / spread_pts: …}}`` (sub-keys are the entry keys);
    - pooled forms: all values are mappings, none carries an entry key (``cost_R`` /
      ``r_size_pt``), and either some sub-value is itself a mapping (raw nested entries)
      or all sub-values are numbers (``{SYM: {kz: c}}`` normalized).
    """
    if not isinstance(cost_model, Mapping) or not cost_model:
        return False
    vals = list(cost_model.values())
    if not all(isinstance(v, Mapping) for v in vals):
        return False
    if any(("cost_R" in v) or ("r_size_pt" in v) for v in vals):
        return False  # flat features-run summary form {kz: {cost_R, r_size_pt, …}}
    return any(isinstance(sv, Mapping) for v in vals for sv in v.values()) or all(
        all(isinstance(sv, (int, float)) and not isinstance(sv, bool) for sv in v.values())
        for v in vals
    )


def pooled_cost_R_map(cost_model: Mapping[str, object] | None) -> dict[str, dict[str, float]]:
    """Normalize a pooled cost model to ``{SYM: {killzone: cost_R}}``.

    Accepts both the raw nested form written by the pool job
    (``{SYM: {kz: {"r_size_pt": …, "spread_pts": …, "cost_R": c}}}`` — the per-symbol
    summaries' ``cost_model`` merged under each symbol) and the normalized
    ``{SYM: {kz: c}}``. Non-numeric / NaN entries are dropped; symbols with no numeric
    entry are omitted. Returns ``{}`` for non-pooled / invalid input.
    """
    out: dict[str, dict[str, float]] = {}
    if not isinstance(cost_model, Mapping):
        return out
    for sym, m in cost_model.items():
        if not isinstance(m, Mapping):
            continue
        inner: dict[str, float] = {}
        for kz, v in m.items():
            c = v.get("cost_R") if isinstance(v, Mapping) else v
            if isinstance(c, (int, float)) and not isinstance(c, bool) and not pd.isna(c):
                inner[str(kz)] = float(c)
        if inner:
            out[str(sym)] = inner
    return out


def symbol_killzone_cost_series(
    symbol: pd.Series,
    killzone: pd.Series,
    cost_R_by_symbol_killzone: Mapping[str, Mapping[str, float]],
    default: float = 0.0,
) -> pd.Series:
    """Per-event cost in R from a POOLED cost model: ``pool[symbol][killzone]`` per row.

    Aligned to ``symbol``'s index (``killzone`` is reindexed to it). Missing
    ``(symbol, killzone)`` pair -> ``default``. Entries may be raw
    ``{"cost_R": c}`` dicts or plain numbers. This is the W19 (ADR-0014) generalization
    of :func:`killzone_cost_series` — used when the OOS parquet carries a ``symbol``
    column (pooled runs) so each row is priced at its own symbol's realistic cost.
    """
    sym = pd.Series(symbol)
    kz = pd.Series(killzone).reindex(sym.index)
    sym = sym.reindex(kz.index)
    pool = pooled_cost_R_map(cost_R_by_symbol_killzone)
    out = np.empty(len(sym), dtype=float)
    for i, (s, k) in enumerate(zip(sym.tolist(), kz.tolist(), strict=True)):
        out[i] = float(pool.get(str(s), {}).get(str(k), default))
    return pd.Series(out, index=sym.index)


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
