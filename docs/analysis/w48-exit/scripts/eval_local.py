#!/usr/bin/env python3
"""W48-exit local eval driver — replicates modal_app.app.py::evaluate() on local paths.

The Modal workspace hit its spend limit after P1-P3 evals, so P4-P6 evals run
locally: same computation, same inputs (runs/<run_id>/metrics.json +
runs/<run_id>/artifacts/oos_predictions.parquet + runs/features_label_summary_POOL.json),
same outputs (metrics.json merged in place + artifacts/metrics_summary.json).
No repo code changes — this lives under docs/analysis/w48-exit/scripts/.

Layout expected (worktree root):
  runs/<run_id>/metrics.json            (train-written; eval keys merged in place)
  runs/<run_id>/artifacts/oos_predictions.parquet
  runs/features_label_summary_POOL.json (cost model source, --symbol POOL)
Also writes the W45-style flat aliases used by gates.sh / summarize.py:
  runs/<run_id>-metrics.json, runs/<run_id>-oos.parquet

Usage: PYTHONPATH=src .venv/bin/python docs/analysis/w48-exit/scripts/eval_local.py <run_id> [...]
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))

from sbdrl.eval.costs import (  # noqa: E402
    cost_R_map,
    cost_sweep_with_ci,
    is_pooled_cost_model,
    pooled_cost_R_map,
)
from sbdrl.eval.metrics import (  # noqa: E402
    classification_metrics_with_ci,
    dsr_per_group,
    pbo_from_returns,
)

MATRIX_SIZE = 95
SYMBOL = "POOL"


def evaluate(run_id: str) -> dict:
    run_dir = ROOT / "runs" / run_id
    metrics_path = run_dir / "metrics.json"
    metrics = json.loads(metrics_path.read_text())
    oos = pd.read_parquet(run_dir / "artifacts" / "oos_predictions.parquet")

    y = oos["y"].to_numpy()
    p = oos["proba_cal"].to_numpy()
    pooled = classification_metrics_with_ci(oos.index, y, p, pos_label=1)
    metrics["pooled_oos_pr_auc"] = pooled["pr_auc"]
    metrics["pooled_oos_pr_auc_ci"] = pooled["pr_auc_ci"]
    for kz in ("SB_London", "SB_AM", "SB_PM"):
        m = (oos["killzone"] == kz).to_numpy()
        if m.sum() > 30:
            kzm = classification_metrics_with_ci(oos.index[m], y[m], p[m], pos_label=1)
            entry = metrics.setdefault("per_killzone", {}).setdefault(kz, {})
            for k in (
                "pr_auc",
                "pr_auc_ci",
                "pr_auc_ci_lower",
                "pr_auc_ci_upper",
                "brier",
                "ece",
                "mcc",
            ):
                entry[k] = kzm[k]
    metrics["conformal_coverage_oos"] = float(np.nanmean(oos["conformal_covered"].to_numpy()))

    acted = oos[oos["act"]]
    fold_blocks = [grp["ret_R"].tolist() for _, grp in acted.groupby("fold")]
    pbo = pbo_from_returns(fold_blocks) if len(fold_blocks) >= 2 else None
    metrics["overfit"] = {
        "pbo": float(pbo.pbo) if pbo else None,
        "pbo_n_configs": pbo.n_configs if pbo else None,
        "pbo_n_test_blocks": pbo.n_test_blocks if pbo else None,
        "n_trials": int(MATRIX_SIZE),
    }

    groups: dict[str, np.ndarray] = {}
    if len(acted):
        groups["pooled"] = acted["ret_R"].to_numpy()
        for kz in ("SB_London", "SB_AM", "SB_PM"):
            r = acted.loc[acted["killzone"] == kz, "ret_R"].to_numpy()
            if len(r) >= 2:
                groups[f"kz_{kz}"] = r
    dsr = (
        dsr_per_group(groups, n_trials=max(int(MATRIX_SIZE), len(fold_blocks), 1))
        if groups
        else None
    )
    metrics["dsr_corrected"] = dsr["pooled"]["dsr"] if dsr else None
    metrics["dsr_corrected_detail"] = dsr
    metrics["dsr_naive_artifact"] = metrics.get("dsr")

    cost_model = None
    sp = ROOT / "runs" / f"features_label_summary_{SYMBOL}.json"
    if sp.exists():
        s = json.loads(sp.read_text())
        if s.get("cost_model"):
            cost_model = s["cost_model"]
    if cost_model is not None:
        if is_pooled_cost_model(cost_model):
            metrics["cost_model"] = cost_model
            metrics["cost_model_kind"] = "pooled_by_symbol"
            metrics["cost_model_pooled"] = pooled_cost_R_map(cost_model)
        else:
            metrics["cost_model"] = cost_R_map(cost_model)
    metrics["n_configs_effective"] = int(MATRIX_SIZE)

    if len(acted):
        metrics["cost_sweep"] = cost_sweep_with_ci(
            acted["ret_R"], acted["pos"], grid=(0.0, 0.02, 0.05, 0.1, 0.2), dpos=acted["pos"].abs()
        )
        if cost_model is not None and "killzone" in oos.columns:
            pool_map = pooled_cost_R_map(cost_model) if is_pooled_cost_model(cost_model) else None
            use_pool = pool_map is not None and "symbol" in oos.columns
            if use_pool:
                mult_rows = cost_sweep_with_ci(
                    acted["ret_R"],
                    acted["pos"],
                    grid=(0.5, 1.0, 2.0),
                    dpos=acted["pos"].abs(),
                    killzone=acted["killzone"],
                    symbol=acted["symbol"],
                    cost_R_by_symbol_killzone=pool_map,
                )
            else:
                mult_rows = cost_sweep_with_ci(
                    acted["ret_R"],
                    acted["pos"],
                    grid=(0.5, 1.0, 2.0),
                    dpos=acted["pos"].abs(),
                    killzone=acted["killzone"],
                    cost_R_by_killzone=cost_R_map(cost_model),
                )
            for row in mult_rows:
                row["cost_R_multiplier"] = True
            metrics["cost_sweep"] += mult_rows
        yrs = pd.Series(acted["ret_R"].to_numpy(), index=pd.to_datetime(acted.index).year)
        per_year = yrs.groupby(level=0).sum()
        metrics["per_year"] = {int(a): float(b) for a, b in per_year.items()}
        metrics["positive_year_fraction"] = float((per_year > 0).mean()) if len(per_year) else None
    metrics["n_acted_trades"] = int(len(acted))

    metrics_path.write_text(json.dumps(metrics, indent=2, default=str))
    summary_path = run_dir / "artifacts" / "metrics_summary.json"
    summary_path.write_text(json.dumps({"run_id": run_id, **metrics}, indent=2, default=str))
    return {
        "run_id": run_id,
        "status": "ok",
        "n_acted_trades": int(len(acted)),
        "pbo": metrics["overfit"]["pbo"],
        "dsr_corrected": metrics["dsr_corrected"],
    }


def main() -> None:
    for run_id in sys.argv[1:]:
        # stage flat volume pull into runs/<run_id>/ if not already there
        src = Path(f"/tmp/w48-vol/{run_id}")
        dst = ROOT / "runs" / run_id
        if not (dst / "metrics.json").exists() and src.exists():
            (dst / "artifacts").mkdir(parents=True, exist_ok=True)
            shutil.copy(src / "metrics.json", dst / "metrics.json")
            shutil.copy(src / "config.json", dst / "config.json")
            shutil.copy(src / "oos_predictions.parquet", dst / "artifacts" / "oos_predictions.parquet")
        # flat aliases used by gates.sh / summarize.py
        shutil.copy(dst / "metrics.json", ROOT / "runs" / f"{run_id}-metrics.json")
        shutil.copy(dst / "artifacts" / "oos_predictions.parquet", ROOT / "runs" / f"{run_id}-oos.parquet")
        print(json.dumps(evaluate(run_id), default=str))
        # refresh flat alias with the merged metrics
        shutil.copy(dst / "metrics.json", ROOT / "runs" / f"{run_id}-metrics.json")


if __name__ == "__main__":
    main()
