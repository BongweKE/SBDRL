"""W20 (ADR-0015) killzone control — owner spec Part C-2 falsifiability test.

The spec's time-window edge claim is only meaningful if the killzone constraint adds
edge over the SAME confluence detected all day. This module splits a run's OOS events
into **inside-window** vs **outside-window** arms — masked by NY time of day
(03-04 / 10-11 / 14-15, IANA tz per ADR-0003, same hours as ``config.KILLZONES``) — and
computes gate-style metrics (the cost sweep with the run's per-killzone realistic cost
model + day-block bootstrap CIs, exactly like ``scripts/eval_gate.py --oos``) per arm.

Inputs (the Modal ``--job kz-control --run-id X --symbol Y`` job):
- ``runs/<run_id>/artifacts/oos_predictions.parquet`` — the run's frozen OOS events
  (``act``/``pos``/``ret_R``/``killzone``…), produced by a run trained on the **all-day**
  ``kzall`` label variant (``labels_<SYM>_kzall.parquet``, ``killzone=None``);
- the all-day label file ``labels_<SYM>_kzall.parquet`` — joined to the OOS events by
  ``event_time`` (the label index) so each event also carries its label/ret_R/killzone
  from the all-day set.

Outputs: gate-compatible arm parquets
``runs/<run_id>/artifacts/oos_predictions_kz_inside.parquet`` /
``oos_predictions_kz_outside.parquet`` (same schema + an ``in_sb_window`` column — gate
them via ``scripts/eval_gate.py runs/<run_id>/metrics.json --profile v2 --oos
<arm parquet>``), ``artifacts/kz_control_summary.json``, and a ``kz_control`` section
merged into the run's ``metrics.json`` (existing keys untouched).

Interpretation: if the inside arm's expectancy at the realistic cost clears its CI while
the outside arm does not (or the arms are indistinguishable), the time constraint is /
is not doing work — the falsifiability read the spec asks for. No standalone trading;
this is an eval on the frozen run only (ADR-0002).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from sbdrl.config import KILLZONES
from sbdrl.eval.costs import (
    DEFAULT_COST_GRID_R,
    cost_R_map,
    cost_sweep_with_ci,
    is_pooled_cost_model,
    pooled_cost_R_map,
)
from sbdrl.eval.metrics import trading_metrics_R

NY_TZ = "America/New_York"

ARMS = ("inside", "outside")


def in_sb_window_mask(index: pd.DatetimeIndex) -> pd.Series:
    """Boolean mask: event time inside ANY Silver Bullet window by NY time of day.

    Uses the same hour-based windows as ``config.KILLZONES`` (03-04, 10-11, 14-15 NY,
    ``start <= hour < end``), derived from the IANA tz (DST-safe, ADR-0003) — the spec's
    "mask by NY time of day: 03-04, 10-11, 14-15".
    """
    idx = pd.DatetimeIndex(index)
    if idx.tz is None:
        idx = idx.tz_localize("UTC")
    hour = idx.tz_convert(NY_TZ).hour.to_numpy()
    mask = np.zeros(len(idx), dtype=bool)
    for start, end in KILLZONES.values():
        mask |= (hour >= start) & (hour < end)
    return pd.Series(mask, index=index)


def _grid_from_metrics(metrics: dict) -> tuple[float, ...]:
    """The run's own cost_sweep grid when present (contains 1.0 = realistic-cost
    multiplier row), else the default grid."""
    sweep = metrics.get("cost_sweep")
    if isinstance(sweep, list) and sweep:
        grid = sorted(
            {
                float(e["cost_R"])
                for e in sweep
                if isinstance(e, dict)
                and isinstance(e.get("cost_R"), (int, float))
                and not isinstance(e.get("cost_R"), bool)
            }
        )
        if grid:
            return tuple(grid)
    return DEFAULT_COST_GRID_R


def run_kz_control(
    run_dir: Path,
    labels_path: Path,
    arms: tuple[str, ...] = ARMS,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict:
    """Split a run's OOS events into inside/outside SB-window arms and gate-style metrics.

    Reads ``run_dir/metrics.json`` + ``run_dir/artifacts/oos_predictions.parquet`` and
    the all-day label file ``labels_path`` (joined by ``event_time``). Writes the arm
    parquets + ``artifacts/kz_control_summary.json`` and merges a ``kz_control`` section
    into ``run_dir/metrics.json`` (existing keys untouched). Returns the summary.
    """
    run_dir = Path(run_dir)
    labels_path = Path(labels_path)
    bad = [a for a in arms if a not in ARMS]
    if bad:
        raise ValueError(f"unknown arms {bad!r}; choose from {list(ARMS)}")
    metrics_path = run_dir / "metrics.json"
    oos_path = run_dir / "artifacts" / "oos_predictions.parquet"
    if not oos_path.exists():
        raise FileNotFoundError(f"no oos_predictions.parquet under {run_dir}/artifacts")
    if not labels_path.exists():
        raise FileNotFoundError(
            f"missing all-day label file {labels_path} — run --job features --variants "
            f"--symbol <SYM> first (writes labels_<SYM>_kzall.parquet)"
        )
    metrics = json.loads(metrics_path.read_text())
    oos = pd.read_parquet(oos_path)
    labels = pd.read_parquet(labels_path)
    if not isinstance(labels.index, pd.DatetimeIndex):
        raise ValueError(f"{labels_path} index is not event_time (DatetimeIndex)")
    # join by event_time: bring over label-side columns the oos frame lacks
    lab_cols = [
        c
        for c in ("direction", "label", "ret_R", "killzone")
        if c in labels.columns and c not in oos.columns
    ]
    joined = oos.join(labels[lab_cols], how="left") if lab_cols else oos.copy()
    mask = in_sb_window_mask(pd.DatetimeIndex(joined.index))
    joined["in_sb_window"] = mask.to_numpy(dtype=bool)
    if "killzone" not in joined.columns:
        joined["killzone"] = np.where(joined["in_sb_window"], "SB_window", "")

    # cost model from the run's metrics (flat summary form or W19 pooled {SYM:{kz:…}})
    cm = metrics.get("cost_model")
    pool_map = pooled_cost_R_map(cm) if is_pooled_cost_model(cm) else None
    cmap = {} if pool_map else cost_R_map(cm)
    has_symbol = "symbol" in joined.columns
    use_pool = bool(pool_map) and has_symbol
    grid = _grid_from_metrics(metrics)

    artifacts = run_dir / "artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)
    arm_summaries: dict[str, dict] = {}
    for arm in arms:
        keep = mask if arm == "inside" else ~mask
        sub = joined[keep.to_numpy()]
        out = sub.copy()
        out.to_parquet(artifacts / f"oos_predictions_kz_{arm}.parquet")
        acted = sub[sub["act"].astype(bool)] if "act" in sub.columns else sub.iloc[0:0]
        rows: list[dict] = []
        if len(acted):
            rows = cost_sweep_with_ci(
                acted["ret_R"],
                acted["pos"],
                grid=grid,
                dpos=acted["pos"].abs(),  # event level: one round trip per acted event
                killzone=acted["killzone"] if "killzone" in acted.columns else None,
                cost_R_by_killzone=None if use_pool else (cmap or None),
                symbol=acted["symbol"] if (use_pool and "symbol" in acted.columns) else None,
                cost_R_by_symbol_killzone=pool_map if use_pool else None,
                n_boot=n_boot,
                seed=seed,
            )
        realistic = next((r for r in rows if abs(float(r["cost_R"]) - 1.0) < 1e-9), None)
        arm_summaries[arm] = {
            "n_events": int(len(sub)),
            "n_acted": int(len(acted)),
            "act_rate": float(len(acted) / len(sub)) if len(sub) else None,
            "parquet": f"artifacts/oos_predictions_kz_{arm}.parquet",
            "cost_sweep": rows,
            "realistic_cost_row": realistic,  # the cost_R == 1.0 multiplier row when present
            "oos_trading_gross": trading_metrics_R(
                pd.Series(acted["ret_R"].to_numpy(dtype=float), index=acted.index)
            )
            if len(acted)
            else None,
        }
    summary = {
        "run_id": run_dir.name,
        "labels_path": str(labels_path),
        "join": "oos_predictions.parquet joined to the all-day (kzall) label file by event_time",
        "window_mask": {
            "killzones_ny": {k: [int(a), int(b)] for k, (a, b) in KILLZONES.items()},
            "rule": "event_time NY time-of-day (IANA tz, ADR-0003) inside any SB window: "
            "03-04 / 10-11 / 14-15 NY (start <= hour < end)",
        },
        "arms_requested": list(arms),
        "arms": arm_summaries,
        "cost_model_kind": "pooled_by_symbol" if use_pool else ("per_killzone" if cmap else "flat"),
        "note": "W20 (ADR-0015, spec Part C-2): killzone control — the run's frozen OOS acts "
        "split into inside-window vs outside-window arms by NY time of day; gate-style metrics "
        "(cost sweep at the run's per-killzone realistic cost + day-block bootstrap CIs) "
        "per arm. If the inside arm clears while the outside arm does not, the time "
        "constraint adds genuine edge (falsifiability). Gate an arm via "
        "scripts/eval_gate.py runs/<run_id>/metrics.json --profile v2 --oos "
        "runs/<run_id>/artifacts/oos_predictions_kz_<arm>.parquet. Filter-only eval on a "
        "frozen run (ADR-0002); no standalone trading.",
    }
    (artifacts / "kz_control_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    metrics["kz_control"] = summary  # new section; every other existing key is untouched
    metrics_path.write_text(json.dumps(metrics, indent=2, default=str))
    return summary
