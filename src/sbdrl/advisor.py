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
    proba3,
)
from sbdrl.models.calibration import predict_set as conformal_predict_set
from sbdrl.train import WIN_CLASS_IDX, act_rule

# The one act rule's acted singleton is the "win" class (+1) in the conformal matrix.
WIN_LABEL = CONFORMAL_CLASSES[WIN_CLASS_IDX]

TIER_ACTED = "A"
TIER_WATCH = "B"
TIER_ABSTAIN = "C"

KILLZONE_COLS = ("SB_London", "SB_AM", "SB_PM")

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


def load_run_advice(run_dir: str | Path, killzone: str | None = None) -> AdviceSheet:
    """Run mode: re-emit a finished run's per-event advice from its artifacts.

    Reads ``artifacts/oos_predictions.parquet`` + ``metrics.json`` + ``config.json`` and
    emits one advice record per OOS event: ``{timestamp, killzone, direction, p_raw,
    p_cal, conformal_set, acted, tier}``. ``acted``/``tier`` re-derive from the stored act
    flags + the run's tuned ``p_thresh`` with the SAME act rule semantics (tier A exactly
    where the run acted). ``conformal_set`` is exact for acted events ([win]) and a sound
    superset otherwise (see module docstring). The provenance block carries the run's
    confidence metrics + edge-gate verdict. ``killzone`` (e.g. ``"SB_AM"``) filters rows.
    """
    oos, metrics, config = _read_run_files(Path(run_dir))
    p_thresh = config.get("tuned_p_thresh") or (metrics.get("tuning") or {}).get("p_thresh")
    if p_thresh is None:
        p_thresh = 0.5
    p_thresh = float(p_thresh)
    flat_mass = float(config.get("flat_mass", 0.0))

    df = oos
    if killzone is not None:
        df = df[df["killzone"].astype(str) == killzone]
    acted = df["act"].to_numpy(dtype=bool)
    p_cal = df["proba_cal"].to_numpy(dtype=float)
    p_raw = df["proba_raw"].to_numpy(dtype=float)
    direction = np.where(acted, df["direction"].to_numpy(dtype=float), 0.0).astype(int)
    tiers = [tier_of(bool(a), float(p), p_thresh) for a, p in zip(acted, p_cal, strict=True)]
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
    provenance = summarize_provenance(metrics, config)
    provenance["mode"] = "run"
    provenance["run_dir"] = str(run_dir)
    provenance["killzone_filter"] = killzone
    provenance["p_thresh"] = p_thresh
    provenance["flat_mass"] = flat_mass
    provenance["n_advice_rows"] = int(len(advice))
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
    p_thresh: float | None = None,
    include_outside: bool = False,
) -> AdviceSheet:
    """Bar-level historic mode: score killzone bars of a features parquet with a saved
    model bundle (joblib in the models dir) and emit per-bar advice under the SAME act
    rule (conformal singleton {win} AND ``p_cal >= p_thresh``).

    - ``model_path`` bundle keys: ``models`` (list of fold models) + ``feature_cols`` are
      required; ``calibrator``, ``conformal`` (pooled or Mondrian advisor), ``p_thresh`` and
      ``flat_mass`` are optional. Without a calibrator ``p_cal = p_raw``; without a
      conformal advisor no singleton can be certified, so every bar abstains (sound).
    - ``direction`` per bar comes from ``labels_path`` (event direction) when given, else
      from the bar's own FVG flags (``fvg_bull``/``fvg_bear``), else 0 (flat).
    - Bars outside the killzones (or outside ``--killzone`` when given) are NOT scored:
      ``p_raw``/``p_cal`` are NaN, ``acted=False``, tier C. They only appear in the output
      when ``include_outside=True``.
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

    kz, in_sb = _bar_killzones(feats)
    scored = in_sb if killzone is None else (in_sb & (kz == killzone))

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
    proba = np.mean([m.predict_proba(X)[:, 1] for m in models], axis=0)
    p_raw = np.full(len(feats), np.nan)
    p_cal = np.full(len(feats), np.nan)
    p_raw[scored] = proba[scored]
    p_cal[scored] = (
        apply_calibrator(calibrator, p_raw[scored]) if calibrator is not None else p_raw[scored]
    )

    if conformal is not None:
        groups = kz if isinstance(conformal, MondrianConformalAdvisor) else None
        sets = conformal_predict_set(conformal, proba3(np.nan_to_num(p_cal), flat_mass), groups)
        act = act_rule(sets, np.nan_to_num(p_cal), p_thresh) & scored
        set_labels = [
            [int(c) for c, m in zip(CONFORMAL_CLASSES, row, strict=True) if m] for row in sets
        ]
    else:
        act = np.zeros(len(feats), dtype=bool)
        set_labels = [list(_superset_labels(flat_mass)) for _ in range(len(feats))]
    act = act & scored  # outside killzones -> abstain, always

    tiers = [tier_of(bool(a), float(p), p_thresh) for a, p in zip(act, p_cal, strict=True)]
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
        "include_outside": bool(include_outside),
        "n_bars": int(len(feats)),
        "n_scored_bars": int(scored.sum()),
        "n_advice_rows": int(len(advice)),
        "p_thresh": p_thresh,
        "flat_mass": flat_mass,
        "has_calibrator": calibrator is not None,
        "has_conformal": conformal is not None,
        "direction_source": direction_source,
        "act_rule": "conformal singleton {win} AND p_cal >= p_thresh (same rule as train.py)",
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
