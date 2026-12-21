"""Historic advisor packaging (week-8, ADR-0010): turn a FINISHED run into per-bar advice.

The honest week-7 finding (docs/council/ROUND9_WEEK7.md) is that the Silver Bullet
confluence as operationalized on SPX CFD shows **no statistically solid ranking edge**
in any killzone (PR-AUC ~ base rate everywhere; the edge gate FAILs). The deliverable is
therefore a **packaged historic advisor**: given a finished run it emits, per killzone
bar/event, ``{timestamp, killzone, direction, p_raw, p_cal, conformal_set, acted, tier}``
with an explicit abstain tier — it acts rarely, and that is the design.

Two modes:

- **run mode** — :func:`load_run_advice` reads ``runs/<run_id>/{config.json,
  metrics.json, artifacts/oos_predictions.parquet}`` and re-emits the run's per-event
  advice with the SAME act rule (conformal singleton {win} AND ``p_cal >= p_thresh``,
  re-used verbatim from ``sbdrl.train.act_rule``). Every advice sheet carries a
  **provenance** block (PR-AUC, coverage, ECE, PBO, DSR, gate verdict) from
  ``metrics.json`` so the sheet is self-describing.
- **bar-level historic mode** — :func:`advise_bars` scores killzone bars of a features
  parquet with a saved model bundle (joblib in the models dir, ADR-0006) and emits
  advice per bar under the same act rule; bars outside killzones (or below threshold)
  abstain (tier C).

Tier semantics (identical in both modes):
- ``A`` — acted: conformal set is the singleton {win} AND ``p_cal >= p_thresh``.
- ``B`` — watch: ``p_cal >= p_thresh`` but the set is not the singleton {win}.
- ``C`` — abstain: ``p_cal < p_thresh`` (or outside killzones in bar mode).

Conformal-set honesty: ``train.py`` persists per-event ``act`` and ``conformal_covered``,
not the raw set matrix. In run mode the advisor therefore reports the set **exactly**
where it matters (acted events are the singleton ``[1]`` by the one act rule) and a
**sound superset** otherwise (with ``flat_mass=0`` the flat class carries no mass, so the
set is a subset of ``[-1, 1]``; with ``flat_mass>0`` all three classes are possible). In
bar mode, when the model bundle contains a fitted conformal advisor, the sets are exact.

Also here: :func:`render_run_model_card` renders ``docs/model-card-template.md`` with a
run's metrics + gate verdict (``sbdrl model-card --run-dir ...``).

W13 (ROUND13 killzone-filtered advisor): ``load_run_advice`` / ``advise_bars`` accept a
``killzones`` LIST filter (CLI ``--killzones SB_AM,SB_PM``) in addition to the single
``--killzone``. On ES futures the SB_London killzone is a **no-trade zone at realistic
cost** (1.2R spread cost; ROUND13 measured London at -1.040R net vs AM +0.268R / PM
+0.158R), so ES runs should advise ``--killzones SB_AM,SB_PM``
(:data:`ES_RECOMMENDED_KILLZONES`). With a filter active, the provenance block carries a
``filtered_expectancy`` section recomputed ON THE FILTERED event set (n_trades, act_rate,
expectancy_R + by-day bootstrap CI, cum_R, per-killzone breakdown — at the run's cost
and, when the run's metrics carry a ``cost_model``, at the realistic per-killzone cost), and
the headline provenance fields (n_trades / act_rate / expectancy_R / cum_R) are replaced
by the filtered values with the unfiltered ones kept under ``"unfiltered"``.
"""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from sbdrl.config import REPO_ROOT
from sbdrl.models.calibration import (
    CONFORMAL_CLASSES,
    MondrianConformalAdvisor,
    apply_calibrator,
    parse_p_thresh_kz,
    proba3,
)
from sbdrl.models.calibration import predict_set as conformal_predict_set
from sbdrl.train import (  # W39: meta_gate; W44: ev act rule helpers; W48: p_thresh_per_event
    WIN_CLASS_IDX,
    act_rule,
    act_rule_ev,
    ev_payoff_R,
    meta_gate,
    p_thresh_per_event,
)

# The one act rule's acted singleton is the "win" class (+1) in the conformal matrix.
WIN_LABEL = CONFORMAL_CLASSES[WIN_CLASS_IDX]

TIER_ACTED = "A"
TIER_WATCH = "B"
TIER_ABSTAIN = "C"

KILLZONE_COLS = ("SB_London", "SB_AM", "SB_PM")

# ROUND13 (W13): on ES futures the SB_London killzone is a NO-TRADE zone at realistic cost
# (1.2R spread cost vs R size ~1.25pt; ROUND13 evidence net of realistic per-killzone
# cost: AM +0.268R (n=84), PM +0.158R (n=38), London -1.040R (n=79, CI significantly
# negative)). For ES runs advise --killzones SB_AM,SB_PM.
ES_NO_TRADE_KILLZONES = ("SB_London",)
ES_RECOMMENDED_KILLZONES = ("SB_AM", "SB_PM")

# Week-8 honest finding, attached to every advice sheet + model card (ROUND9 week-7:
# no solid ranking edge on SPX CFD; the gate FAILs; the advisor abstains by design).
HONEST_FINDING = (
    "Honest finding (docs/council/ROUND9_WEEK7.md): the Silver Bullet confluence on SPX CFD "
    "1-min shows no statistically solid ranking edge in any killzone (PR-AUC ~ base rate; "
    "edge gate FAIL). This advisor therefore abstains by default and acts only on tier-A "
    "setups (conformal singleton {win} AND p_cal >= p_thresh) — rare by design."
)

# Advice record schema (run mode and bar mode share it):
#   timestamp (index), killzone, direction, p_raw, p_cal, conformal_set, acted, tier
ADVICE_COLUMNS = ("killzone", "direction", "p_raw", "p_cal", "conformal_set", "acted", "tier")


def tier_of(acted: bool, p_cal: float, p_thresh: float) -> str:
    """Tier from the one act rule's outcome: A=acted, B=watch (p_cal>=thresh, set not
    singleton {win}), C=abstain."""
    if acted:
        return TIER_ACTED
    return TIER_WATCH if (p_cal == p_cal and p_cal >= p_thresh) else TIER_ABSTAIN  # NaN -> C


def _superset_labels(flat_mass: float) -> list[int]:
    """Sound superset of the conformal set for a NON-acted event, given the run's
    ``flat_mass``: with flat_mass=0 the flat class carries zero probability mass, so the
    set is a subset of {loss, win} = [-1, 1]; with flat_mass>0 all three classes are
    possible. (Acted events are exactly [win] — the act rule requires singleton {win}.)"""
    labels = [-1, 1]
    if flat_mass > 0:
        labels = [-1, 0, 1]
    return labels


@lru_cache(maxsize=1)
def _gate_module():
    """Import scripts/eval_gate.py (pure stdlib) exactly like tests/test_eval_gate.py."""
    spec = importlib.util.spec_from_file_location(
        "sbdrl_eval_gate", REPO_ROOT / "scripts" / "eval_gate.py"
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load gate module from {REPO_ROOT / 'scripts' / 'eval_gate.py'}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["sbdrl_eval_gate"] = mod  # needed for @dataclass in exec_module
    spec.loader.exec_module(mod)
    return mod


def gate_verdict(metrics: dict) -> dict:
    """Run the ROUND5 edge gate (scripts/eval_gate.py::evaluate) on a metrics dict.

    Returns ``{"passed", "n_pass", "n_total", "failed_checks": [...]}`` — a missing key is
    an explicit FAIL inside the gate, never a pass.
    """
    checks = _gate_module().evaluate(metrics)
    failed = [c.name for c in checks if not c.ok]
    return {
        "passed": not failed,
        "n_pass": sum(1 for c in checks if c.ok),
        "n_total": len(checks),
        "failed_checks": failed,
    }


def summarize_provenance(metrics: dict, config: dict) -> dict:
    """Confidence-metrics summary carried by every advice sheet / model card.

    Pulls PR-AUC (+CI), Brier vs base rate, ECE, MCC, conformal coverage (pooled + per
    killzone), PBO, corrected DSR, the acted-rule trade stats, the tuned (alpha, p_thresh),
    and the edge-gate verdict from a run's ``metrics.json``/``config.json``.
    """
    oos = metrics.get("oos_classification") or {}
    overfit = metrics.get("overfit") or {}
    trading = metrics.get("oos_trading") or {}
    acted = metrics.get("acted_rule") or {}
    tuning = metrics.get("tuning") or {}
    return {
        "run_id": metrics.get("run_id") or config.get("run_id") or "",
        "exp": config.get("exp", ""),
        "git_sha": metrics.get("git_sha") or config.get("git_sha"),
        "dataset_revision": metrics.get("dataset_revision") or config.get("dataset_revision"),
        "n_events": metrics.get("n_events"),
        "n_folds": metrics.get("n_folds"),
        "base_rate_win": metrics.get("base_rate_win"),
        "pr_auc": oos.get("pr_auc"),
        "pr_auc_ci": oos.get("pr_auc_ci"),
        "brier": oos.get("brier"),
        "brier_base_rate": oos.get("brier_base_rate"),
        "ece": oos.get("ece"),
        "mcc": oos.get("mcc"),
        "conformal_coverage_oos": metrics.get("conformal_coverage_oos"),
        "conformal_coverage_oos_per_killzone": metrics.get(
            "conformal_coverage_oos_per_killzone", {}
        ),
        "pbo": overfit.get("pbo", metrics.get("pbo")),
        "dsr_corrected": overfit.get("dsr_corrected", metrics.get("dsr_corrected")),
        "n_trials": overfit.get("n_trials"),
        "n_trades": acted.get("n_trades", trading.get("n_trades")),
        "act_rate": acted.get("act_rate"),
        "expectancy_R": trading.get("expectancy_R"),
        "cum_R": trading.get("cum_R"),
        "tuned_alpha": config.get("tuned_alpha", tuning.get("alpha")),
        "tuned_p_thresh": config.get("tuned_p_thresh", tuning.get("p_thresh")),
        # W48: per-killzone act-threshold override ({} = pre-W48) — advisor applies
        # p_thresh_kz.get(killzone, tuned_p_thresh) per event
        "p_thresh_kz": config.get("p_thresh_kz") or tuning.get("p_thresh_kz") or {},
        "act_rule": metrics.get("act_rule"),
        "gate": gate_verdict(metrics),
        "honest_finding": HONEST_FINDING,
    }


@dataclass
class AdviceSheet:
    """Advice records + provenance. ``advice`` is indexed by ``timestamp`` (UTC) with
    columns ``killzone, direction, p_raw, p_cal, conformal_set, acted, tier``."""

    advice: pd.DataFrame
    provenance: dict
    mode: str  # "run" | "bars"

    def tier_counts(self) -> dict[str, int]:
        return self.advice["tier"].value_counts().to_dict()

    def to_parquet(self, path: str | Path) -> tuple[Path, Path]:
        """Write the advice parquet + a ``<stem>.provenance.json`` sidecar."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.advice.to_parquet(path)
        prov_path = path.with_suffix(".provenance.json")
        prov_path.write_text(json.dumps(self.provenance, indent=2, default=str))
        return path, prov_path


def _read_run_files(run_dir: Path) -> tuple[pd.DataFrame, dict, dict]:
    run_dir = Path(run_dir)
    oos_path = run_dir / "artifacts" / "oos_predictions.parquet"
    for p in (oos_path, run_dir / "metrics.json", run_dir / "config.json"):
        if not p.exists():
            raise FileNotFoundError(f"run dir {run_dir} is missing {p}")
    oos = pd.read_parquet(oos_path)
    metrics = json.loads((run_dir / "metrics.json").read_text())
    config = json.loads((run_dir / "config.json").read_text())
    return oos, metrics, config


def _resolve_killzones(
    killzone: str | None, killzones: list[str] | tuple[str, ...] | str | None
) -> list[str] | None:
    """Normalize the ``--killzone`` (single) + ``--killzones`` (comma list) CLI filters to
    a deduped list of killzone names; ``None`` = no filter (all killzones)."""
    ks: list[str] = []
    if killzone:
        ks.append(str(killzone).strip())
    if killzones:
        if isinstance(killzones, str):
            ks.extend(k.strip() for k in killzones.split(",") if k.strip())
        else:
            ks.extend(str(k).strip() for k in killzones if str(k).strip())
    out = list(dict.fromkeys(k for k in ks if k))
    return out or None


def _expectancy_block(
    acted_df: pd.DataFrame,
    cost: float = 0.0,
    cost_R_by_killzone: dict[str, float] | None = None,
) -> dict:
    """Expectancy block for an acted-event frame: n_trades, act_rate (of the parent set is
    the caller's job), expectancy_R + by-day block-bootstrap CI, cum_R, hit_rate — at the
    run's flat ``cost`` or at the realistic per-killzone cost (``cost_R_by_killzone``,
    multiplier 1.0, same semantics as the gate's cost_sweep[1.0] row)."""
    from sbdrl.eval.costs import apply_cost_R, killzone_cost_series
    from sbdrl.eval.metrics import expectancy_ci_by_day, trading_metrics_R

    if len(acted_df) == 0:
        return {
            "n_trades": 0,
            "expectancy_R": None,
            "expectancy_ci": None,
            "expectancy_ci_lower": None,
            "cum_R": 0.0,
            "hit_rate": None,
        }
    ret = acted_df["ret_R"].astype(float)
    pos = (
        acted_df["pos"].astype(float)
        if "pos" in acted_df.columns
        else pd.Series(1.0, index=acted_df.index)
    )
    if cost_R_by_killzone:
        cpe = killzone_cost_series(
            acted_df["killzone"].astype(str), cost_R_by_killzone, default=0.0
        )
        strat = apply_cost_R(ret, pos, 0.0, dpos=pos.abs(), cost_per_event=cpe)
        cost_label: object = {"per_killzone_multiplier": 1.0, **cost_R_by_killzone}
    else:
        strat = apply_cost_R(ret, pos, float(cost), dpos=pos.abs())
        cost_label = float(cost)
    lo, hi = expectancy_ci_by_day(pd.DatetimeIndex(pd.to_datetime(acted_df.index, utc=True)), strat)
    tm = trading_metrics_R(strat)
    return {
        "n_trades": int(tm["n_trades"]),
        "expectancy_R": tm["expectancy_R"],
        "expectancy_ci": [lo, hi],
        "expectancy_ci_lower": lo,
        "expectancy_ci_upper": hi,
        "cum_R": tm["cum_R"],
        "hit_rate": tm["hit_rate"],
        "cost_R": cost_label,
    }


def _filtered_provenance(
    oos: pd.DataFrame, df: pd.DataFrame, metrics: dict, config: dict, ks: list[str] | None
) -> dict:
    """W13: provenance expectancy recomputed ON THE FILTERED event set (``df`` = the
    killzone-filtered OOS frame). Returns a block with the filtered headline stats at the
    run's cost, the per-killzone breakdown, and — when the run's metrics carry a
    ``cost_model`` — the same at the realistic per-killzone cost (gate cost_sweep[1.0]
    semantics)."""
    from sbdrl.eval.costs import blended_cost_R, cost_R_map

    cost = float(config.get("cost", 0.0) or 0.0)
    acted_all = oos[oos["act"].astype(bool)]
    acted_f = df[df["act"].astype(bool)] if len(df) else df.iloc[0:0]
    cmap = cost_R_map(metrics.get("cost_model"))
    block: dict = {
        "killzones": ks,
        "n_events_oos_total": int(len(oos)),
        "n_events_oos_filtered": int(len(df)),
        "at_run_cost": _expectancy_block(acted_f, cost=cost),
        "per_killzone": {
            kz: _expectancy_block(acted_f[acted_f["killzone"].astype(str) == kz], cost=cost)
            for kz in sorted(df["killzone"].astype(str).unique())
        }
        if len(df)
        else {},
    }
    if cmap:
        block["at_realistic_cost_R"] = _expectancy_block(acted_f, cost_R_by_killzone=cmap)
        block["at_realistic_cost_R_per_killzone"] = {
            kz: _expectancy_block(
                acted_f[acted_f["killzone"].astype(str) == kz], cost_R_by_killzone=cmap
            )
            for kz in sorted(df["killzone"].astype(str).unique())
        }
        n_by_kz = {
            kz: float(v.get("n_trades", 0) or 0)
            for kz, v in block["at_realistic_cost_R_per_killzone"].items()
        }
        block["blended_cost_R"] = blended_cost_R(cmap, n_by_kz)
    block["unfiltered_at_run_cost"] = _expectancy_block(acted_all, cost=cost)
    return block


def load_run_advice(
    run_dir: str | Path,
    killzone: str | None = None,
    killzones: list[str] | tuple[str, ...] | str | None = None,
) -> AdviceSheet:
    """Run mode: re-emit a finished run's per-event advice from its artifacts.

    Reads ``artifacts/oos_predictions.parquet`` + ``metrics.json`` + ``config.json`` and
    emits one advice record per OOS event: ``{timestamp, killzone, direction, p_raw,
    p_cal, conformal_set, acted, tier}`` (+ ``size`` when the run was trained with a
    sizing mode — W15-a3/W40 size passthrough). ``acted``/``tier`` re-derive from the stored act
    flags + the run's tuned ``p_thresh`` with the SAME act rule semantics (tier A exactly
    where the run acted; W48: per-event ``p_thresh_kz.get(killzone, p_thresh)`` when the
    run was trained with ``--p-thresh-kz``). ``conformal_set`` is exact for acted events
    ([win]) and a sound
    superset otherwise (see module docstring). The provenance block carries the run's
    confidence metrics + edge-gate verdict. ``killzone`` (e.g. ``"SB_AM"``) / ``killzones``
    (e.g. ``["SB_AM", "SB_PM"]`` or ``"SB_AM,SB_PM"``) filter rows — W13: for ES runs use
    ``killzones=ES_RECOMMENDED_KILLZONES`` (London is no-trade on ES at 1.2R cost,
    ROUND13); with a filter active the provenance expectancy is recomputed on the
    filtered set (``provenance["filtered_expectancy"]``).
    """
    oos, metrics, config = _read_run_files(Path(run_dir))
    p_thresh = config.get("tuned_p_thresh") or (metrics.get("tuning") or {}).get("p_thresh")
    if p_thresh is None:
        p_thresh = 0.5
    p_thresh = float(p_thresh)
    # W48: per-killzone act-threshold override from the run's config/tuning ({} = pre-W48)
    p_thresh_kz = parse_p_thresh_kz(
        config.get("p_thresh_kz") or (metrics.get("tuning") or {}).get("p_thresh_kz") or {}
    )
    flat_mass = float(config.get("flat_mass", 0.0))
    ks = _resolve_killzones(killzone, killzones)

    df = oos
    if ks is not None:
        df = df[df["killzone"].astype(str).isin(ks)]
    acted = df["act"].to_numpy(dtype=bool)
    p_cal = df["proba_cal"].to_numpy(dtype=float)
    p_raw = df["proba_raw"].to_numpy(dtype=float)
    direction = np.where(acted, df["direction"].to_numpy(dtype=float), 0.0).astype(int)
    # W48: per-event threshold p_thresh_kz.get(killzone, p_thresh) (scalar when {})
    th_ev = p_thresh_per_event(p_thresh, p_thresh_kz, df["killzone"].astype(str).to_numpy())
    th_list = [th_ev] * len(df) if isinstance(th_ev, float) else list(th_ev)
    tiers = [
        tier_of(bool(a), float(p), float(th))
        for a, p, th in zip(acted, p_cal, th_list, strict=True)
    ]
    superset = _superset_labels(flat_mass)
    sets = [[WIN_LABEL] if a else list(superset) for a in acted]

    advice = pd.DataFrame(
        {
            "killzone": df["killzone"].astype(str).to_numpy(),
            "direction": direction,
            "p_raw": p_raw,
            "p_cal": p_cal,
            "conformal_set": sets,
            "acted": acted,
            "tier": tiers,
        },
        index=pd.DatetimeIndex(df.index, name="timestamp"),
    )
    # W40 size passthrough: when the run was trained with a sizing mode
    # (fixed/half_kelly W15-a3; kelly_p/conf_kelly W40) the oos parquet carries the causal
    # "size" column — pass it through to the advice sheet unchanged (the eval gate's
    # --oos sized recompute consumes the same column).
    has_size = "size" in df.columns
    if has_size:
        advice["size"] = df["size"].to_numpy(dtype=float)
    provenance = summarize_provenance(metrics, config)
    provenance["mode"] = "run"
    provenance["run_dir"] = str(run_dir)
    provenance["killzone_filter"] = killzone
    provenance["killzones_filter"] = ks
    provenance["p_thresh"] = p_thresh
    provenance["p_thresh_kz"] = p_thresh_kz  # W48: per-killzone act-threshold override
    provenance["flat_mass"] = flat_mass
    provenance["n_advice_rows"] = int(len(advice))
    # W40: sizing passthrough record (mode from metrics.json["sizing"] + the size column)
    provenance["sizing_mode"] = (metrics.get("sizing") or {}).get("mode")
    provenance["has_size_column"] = bool(has_size)
    if ks is not None:
        # W13: recompute the provenance expectancy on the FILTERED event set and make the
        # headline fields the filtered values (unfiltered kept under "unfiltered")
        fprov = _filtered_provenance(oos, df, metrics, config, ks)
        provenance["filtered_expectancy"] = fprov
        provenance["unfiltered"] = {
            "n_trades": provenance.get("n_trades"),
            "act_rate": provenance.get("act_rate"),
            "expectancy_R": provenance.get("expectancy_R"),
            "cum_R": provenance.get("cum_R"),
        }
        at_cost = fprov["at_run_cost"]
        provenance["n_trades"] = at_cost["n_trades"]
        provenance["act_rate"] = float(at_cost["n_trades"] / len(df)) if len(df) else 0.0
        provenance["expectancy_R"] = at_cost["expectancy_R"]
        provenance["cum_R"] = at_cost["cum_R"]
    return AdviceSheet(advice=advice, provenance=provenance, mode="run")


def _bar_killzones(feats: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Per-bar killzone name + in-killzone mask from the SB_* flags (or In_SB_Window)."""
    kz_cols = [c for c in KILLZONE_COLS if c in feats.columns]
    if not kz_cols:
        if "In_SB_Window" in feats.columns:
            in_sb = feats["In_SB_Window"].to_numpy(dtype=bool)
            return np.where(in_sb, "SB", ""), in_sb
        raise ValueError(
            "features parquet has no killzone flags (SB_London/SB_AM/SB_PM or In_SB_Window)"
        )
    M = feats[kz_cols].to_numpy(dtype=float)
    in_sb = M.sum(axis=1) > 0
    kz = np.array([""] * len(feats), dtype=object)
    kz[in_sb] = [kz_cols[i] for i in np.argmax(M[in_sb], axis=1)]
    return kz, in_sb


def advise_bars(
    features_path: str | Path,
    model_path: str | Path,
    labels_path: str | Path | None = None,
    killzone: str | None = None,
    killzones: list[str] | tuple[str, ...] | str | None = None,
    p_thresh: float | None = None,
    p_thresh_kz: dict | str | None = None,
    include_outside: bool = False,
) -> AdviceSheet:
    """Bar-level historic mode: score killzone bars of a features parquet with a saved
    model bundle (joblib in the models dir) and emit per-bar advice under the SAME act
    rule (conformal singleton {win} AND ``p_cal >= p_thresh``; W48: per-event
    ``p_thresh_kz.get(killzone, p_thresh)`` when the bundle/arg carries a per-killzone
    override).

    - ``model_path`` bundle keys: ``models`` (list of fold models) + ``feature_cols`` are
      required; ``calibrator``, ``conformal`` (pooled or Mondrian advisor), ``p_thresh`` and
      ``flat_mass`` are optional. Without a calibrator ``p_cal = p_raw``; without a
      conformal advisor no singleton can be certified, so every bar abstains (sound).
      W35: a fold model may be a ``PerKillzoneGBMs`` ensemble (bundle
      ``per_kz_models=True``) — then each bar is scored by its OWN killzone's GBM
      (``predict_proba_with_groups``); plain GBMs ignore the groups.
    - W39: when the bundle ships ``meta_model`` (+ ``meta_feature_cols``,
      ``meta_tau``, ``cost``), the meta-labeling gate is applied AFTER the act rule
      (combined with the per-kz p_thresh path): ``act = act_rule(...) & meta_gate(...)``.
    - ``direction`` per bar comes from ``labels_path`` (event direction) when given, else
      from the bar's own FVG flags (``fvg_bull``/``fvg_bear``), else 0 (flat).
    - Bars outside the killzones (or outside the ``killzone``/``killzones`` filter when
      given — W13: ES runs use ``killzones=("SB_AM", "SB_PM")``, London is no-trade on ES
      at 1.2R cost) are NOT scored: ``p_raw``/``p_cal`` are NaN, ``acted=False``, tier C.
      They only appear in the output when ``include_outside=True``.
    """
    import joblib

    feats = pd.read_parquet(features_path)
    bundle = joblib.load(model_path)
    models = bundle["models"]
    feature_cols = list(bundle["feature_cols"])
    calibrator = bundle.get("calibrator")
    conformal = bundle.get("conformal")
    flat_mass = float(bundle.get("flat_mass", 0.0))
    if p_thresh is None:
        p_thresh = float(bundle.get("p_thresh", 0.5))
    p_thresh = float(p_thresh)
    # W48: per-killzone act-threshold override — explicit arg wins, else the bundle key
    # (absent/{} in pre-W48 bundles = byte-identical); validated via parse_p_thresh_kz
    ptk = parse_p_thresh_kz(
        p_thresh_kz if p_thresh_kz is not None else (bundle.get("p_thresh_kz") or {})
    )

    kz, in_sb = _bar_killzones(feats)
    ks = _resolve_killzones(killzone, killzones)
    scored = in_sb if ks is None else (in_sb & np.isin(kz, ks))

    # direction per bar: labels (event direction) > FVG flags at the bar > 0 (flat)
    direction_source = "none"
    direction = np.zeros(len(feats), dtype=int)
    if labels_path is not None:
        lab = pd.read_parquet(labels_path)
        if "direction" in lab.columns:
            direction = lab["direction"].reindex(feats.index).fillna(0).to_numpy(dtype=int)
            direction_source = f"labels:{labels_path}"
    if direction_source == "none" and "fvg_bull" in feats.columns and "fvg_bear" in feats.columns:
        direction = np.where(
            feats["fvg_bull"].to_numpy() == 1, 1, np.where(feats["fvg_bear"].to_numpy() == 1, -1, 0)
        ).astype(int)
        direction_source = "fvg_flags"

    X = feats.reindex(columns=feature_cols).astype(float)

    def _fold_proba(m, X, kz):
        # W35: per-killzone GBM ensembles score each bar with its killzone's model;
        # plain fold GBMs ignore the groups (pooled proba)
        if hasattr(m, "predict_proba_with_groups"):
            return m.predict_proba_with_groups(X, kz)[:, 1]
        return m.predict_proba(X)[:, 1]

    proba = np.mean([_fold_proba(m, X, kz) for m in models], axis=0)
    p_raw = np.full(len(feats), np.nan)
    p_cal = np.full(len(feats), np.nan)
    p_raw[scored] = proba[scored]
    if calibrator is not None:
        if isinstance(calibrator, dict):  # W30: Mondrian per-killzone calibrators
            from sbdrl.models.calibration import apply_group_calibrators

            p_cal[scored] = apply_group_calibrators(calibrator, p_raw[scored], kz[scored])
        else:
            p_cal[scored] = apply_calibrator(calibrator, p_raw[scored])
    else:
        p_cal[scored] = p_raw[scored]

    ptg = bundle.get("p_thresh_per_group") or {}  # W35: per-killzone thresholds from the bundle
    ev_mode = bundle.get("act_rule_mode") == "ev"  # W44: EV act rule from the bundle
    ev_mult = bundle.get("ev_mult")
    if ev_mode and ev_mult is None:
        ev_mult = 1.0  # tuned value ships in the bundle; 1.0 fallback if absent
    if conformal is not None:
        groups = kz if isinstance(conformal, MondrianConformalAdvisor) else None
        sets = conformal_predict_set(conformal, proba3(np.nan_to_num(p_cal), flat_mass), groups)
        if ev_mode:
            # W44 EV act rule (same as train.py): act iff p_cal*b_e*ev_mult >
            # (1-p_cal)+cost_R; b_e from the entry-time dist_dol_* feature columns and
            # the bar direction, cost_R per killzone from the bundle's cost model
            from sbdrl.eval.costs import cost_R_map, is_pooled_cost_model

            ev_tp_r = float(bundle.get("ev_tp_r") or 2.0)
            b_cols = bundle.get("ev_payoff_cols") or ("dist_dol_buy_R", "dist_dol_sell_R")
            b_e = ev_payoff_R(
                direction,
                feats[b_cols[0]].to_numpy(dtype=float),
                feats[b_cols[1]].to_numpy(dtype=float),
                ev_tp_r,
            )
            ev_cm = bundle.get("ev_cost_model")
            if ev_cm is not None and is_pooled_cost_model(ev_cm):
                # pooled {SYM: {kz: …}} in bar mode (single-symbol features): per-kz
                # median across symbols (documented; bar mode is advisory)
                flat: dict[str, list[float]] = {}
                for _sym, m in ev_cm.items():
                    for k2, v in (m or {}).items():
                        val = v.get("cost_R") if isinstance(v, dict) else v
                        if val is not None:
                            flat.setdefault(str(k2), []).append(float(val))
                cmap = {k2: float(np.median(vs)) for k2, vs in flat.items()}
            elif ev_cm is not None:
                cmap = cost_R_map(ev_cm)
            else:
                cmap = {}
            from sbdrl.eval.costs import killzone_cost_series

            cost_arr = killzone_cost_series(
                pd.Series(kz), cmap, default=float(bundle.get("cost", 0.0))
            ).to_numpy()
            act = act_rule_ev(np.nan_to_num(p_cal), b_e, cost_arr, float(ev_mult)) & scored
        elif ptg or ptk:
            # W33 + W48 per-killzone thresholds; precedence: the static W48
            # p_thresh_kz override wins over the tuned W33 per-group value
            th_arr = np.array(
                [ptk.get(str(k), ptg.get(str(k), p_thresh)) for k in kz], dtype=float
            )
            act = act_rule(sets, np.nan_to_num(p_cal), th_arr) & scored
        else:
            act = act_rule(sets, np.nan_to_num(p_cal), p_thresh) & scored
        set_labels = [
            [int(c) for c, m in zip(CONFORMAL_CLASSES, row, strict=True) if m] for row in sets
        ]
    else:
        act = np.zeros(len(feats), dtype=bool)
        sets = np.ones((len(feats), len(CONFORMAL_CLASSES)), dtype="int8")  # W39: full set size
        set_labels = [list(_superset_labels(flat_mass)) for _ in range(len(feats))]
    act = act & scored  # outside killzones -> abstain, always
    # W39 (lit-review #81 item A — AFML meta-labeling act rule v2): when the bundle
    # ships a meta model, apply the meta gate AFTER the act rule — combined with the
    # per-kz p_thresh path too: act = act_rule(...) & meta_gate(...)
    meta_model = bundle.get("meta_model")
    meta_tau = float(bundle.get("meta_tau", 0.5))
    cost_b = float(bundle.get("cost", 0.0))
    if meta_model is not None:
        mg = meta_gate(meta_model, np.nan_to_num(p_cal), sets.sum(axis=1), cost_b, kz, meta_tau)
        act = act & mg

    # W48: tier thresholds use the same per-kz override (scalar p_thresh when {} =
    # byte-identical pre-W48 tiers)
    th_ev = p_thresh_per_event(p_thresh, ptk, kz) if ptk else p_thresh
    th_list = [th_ev] * len(feats) if isinstance(th_ev, float) else list(th_ev)
    tiers = [
        tier_of(bool(a), float(p), float(th))
        for a, p, th in zip(act, p_cal, th_list, strict=True)
    ]
    out_mask = scored | include_outside
    advice = pd.DataFrame(
        {
            "killzone": np.where(scored, kz, ""),
            # outside-killzone bars are not scored and never carry a direction
            "direction": np.where(scored, direction, 0),
            "p_raw": p_raw,
            "p_cal": p_cal,
            "conformal_set": set_labels,
            "acted": act,  # already False outside killzones (act &= scored)
            "tier": tiers,  # NaN p_cal -> tier C outside killzones
        },
        index=pd.DatetimeIndex(feats.index, name="timestamp"),
    )
    advice = advice[out_mask]

    provenance = {
        "mode": "bars",
        "features_path": str(features_path),
        "model_path": str(model_path),
        "labels_path": str(labels_path) if labels_path else None,
        "killzone_filter": killzone,
        "killzones_filter": ks,
        "include_outside": bool(include_outside),
        "n_bars": int(len(feats)),
        "n_scored_bars": int(scored.sum()),
        "n_advice_rows": int(len(advice)),
        "p_thresh": p_thresh,
        "flat_mass": flat_mass,
        "has_calibrator": calibrator is not None,
        "has_conformal": conformal is not None,
        # W39: meta-labeling gate (bundle meta_model applied after the act rule)
        "meta_gate": meta_model is not None,
        "meta_tau": meta_tau if meta_model is not None else None,
        "direction_source": direction_source,
        "act_rule": (
            "conformal singleton {win} AND p_cal >= p_thresh AND meta_p >= meta_tau "
            "(meta-labeling act rule v2, same as train.py)"
            if meta_model is not None
            else (
                "W44 EV: p_cal*b_e*ev_mult > (1-p_cal)+cost_R (same rule as train.py)"
                if ev_mode
                else "conformal singleton {win} AND p_cal >= p_thresh (same rule as train.py)"
            )
        ),
        # W44: EV act-rule provenance in bar mode
        "act_rule_mode": "ev" if ev_mode else "threshold",
        "ev_mult": float(ev_mult) if ev_mode else None,
        "ev_tp_r": float(bundle.get("ev_tp_r") or 2.0) if ev_mode else None,
        "gate": None,  # bar mode has no run metrics; use `sbdrl advise --run-dir` for those
        "honest_finding": HONEST_FINDING,
    }
    return AdviceSheet(advice=advice, provenance=provenance, mode="bars")


# ---- model card ---------------------------------------------------------------


def _fmt(v: Any) -> str:
    if v is None:
        return "n/a"
    if isinstance(v, float):
        return f"{v:.4f}" if v == v else "NaN"
    return str(v)


def _md_table(headers: list[str], rows: list[list[str]]) -> str:
    if not rows:
        return "_none_"
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def build_model_card_context(run_dir: str | Path, template_path: str | Path | None = None) -> dict:
    """Flat ``{{placeholder}}`` context for docs/model-card-template.md from a run dir."""
    _, metrics, config = _read_run_files(Path(run_dir))
    prov = summarize_provenance(metrics, config)
    gate = prov["gate"]
    per_kz = metrics.get("per_killzone") or {}
    kz_rows = [
        [
            name,
            _fmt(row.get("n")),
            _fmt(row.get("base_rate")),
            _fmt(row.get("pr_auc")),
            _fmt(row.get("pr_auc_ci_lower")),
            _fmt(row.get("brier")),
            _fmt(row.get("ece")),
            _fmt(row.get("mcc")),
        ]
        for name, row in sorted(per_kz.items())
    ]
    cov_kz = prov.get("conformal_coverage_oos_per_killzone") or {}
    kz_cov_rows = [[k, _fmt(v)] for k, v in sorted(cov_kz.items())]
    checks = _gate_module().evaluate(metrics)
    gate_rows = [["PASS" if c.ok else "FAIL", c.name, _fmt(c.value), c.detail] for c in checks]
    sweep = metrics.get("cost_sweep") or []
    sweep_rows = [
        [
            _fmt(e.get("cost_R")),
            _fmt(e.get("n_trades")),
            _fmt(e.get("cum_R")),
            _fmt(e.get("expectancy_R")),
            _fmt(e.get("expectancy_ci_lower")),
        ]
        for e in sweep
    ]
    return {
        "exp": str(prov.get("exp") or ""),
        "run_id": str(prov.get("run_id") or Path(run_dir).name),
        "git_sha": _fmt(prov.get("git_sha")),
        "dataset_revision": _fmt(prov.get("dataset_revision")),
        "generated_at_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "n_events": _fmt(prov.get("n_events")),
        "n_folds": _fmt(prov.get("n_folds")),
        "base_rate_win": _fmt(prov.get("base_rate_win")),
        "pr_auc": _fmt(prov.get("pr_auc")),
        "pr_auc_ci": _fmt(prov.get("pr_auc_ci")),
        "brier": _fmt(prov.get("brier")),
        "brier_base_rate": _fmt(prov.get("brier_base_rate")),
        "ece": _fmt(prov.get("ece")),
        "mcc": _fmt(prov.get("mcc")),
        "conformal_coverage_oos": _fmt(prov.get("conformal_coverage_oos")),
        "pbo": _fmt(prov.get("pbo")),
        "dsr_corrected": _fmt(prov.get("dsr_corrected")),
        "n_trials": _fmt(prov.get("n_trials")),
        "n_trades": _fmt(prov.get("n_trades")),
        "act_rate": _fmt(prov.get("act_rate")),
        "expectancy_R": _fmt(prov.get("expectancy_R")),
        "cum_R": _fmt(prov.get("cum_R")),
        "tuned_alpha": _fmt(prov.get("tuned_alpha")),
        "tuned_p_thresh": _fmt(prov.get("tuned_p_thresh")),
        "act_rule": str(prov.get("act_rule") or "conformal singleton {win} AND p_cal >= p_thresh"),
        "gate_verdict": "PASS" if gate["passed"] else "FAIL",
        "gate_pass": str(gate["n_pass"]),
        "gate_total": str(gate["n_total"]),
        "gate_failed_checks": ", ".join(gate["failed_checks"]) or "none",
        "per_killzone_table": _md_table(
            ["killzone", "n", "base_rate", "pr_auc", "pr_auc_ci_lower", "brier", "ece", "mcc"],
            kz_rows,
        ),
        "coverage_per_killzone_table": _md_table(["killzone", "oos_coverage"], kz_cov_rows),
        "gate_checks_table": _md_table(["result", "check", "value", "detail"], gate_rows),
        "cost_sweep_table": _md_table(
            ["cost_R", "n_trades", "cum_R", "expectancy_R", "expectancy_ci_lower"], sweep_rows
        ),
        "honest_finding": HONEST_FINDING,
        "advise_command": f"sbdrl advise --run-dir runs/{Path(run_dir).name}",
    }


_TOKEN = re.compile(r"\{\{\s*([A-Za-z0-9_]+)\s*\}\}")


def render_model_card(template: str, context: dict) -> str:
    """Render ``{{placeholder}}`` tokens in the model-card template (missing -> '')."""
    return _TOKEN.sub(lambda m: str(context.get(m.group(1), "")), template)


def render_run_model_card(run_dir: str | Path, template_path: str | Path | None = None) -> str:
    """Render docs/model-card-template.md with a run's metrics + gate verdict."""
    if template_path is None:
        template_path = REPO_ROOT / "docs" / "model-card-template.md"
    template = Path(template_path).read_text()
    return render_model_card(template, build_model_card_context(run_dir, template_path))
