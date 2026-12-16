#!/usr/bin/env python3
"""ROUND5 edge gate (docs/council/ROUND5_COUNCIL.md P1; ADR-0007 amendment 2026-03-30).

Reads a run's ``metrics.json`` (path as CLI arg; default ``evals/baseline.json``)
and enforces the agreed edge gate on the pooled OOS set. Pure stdlib so CI can run
it without the ML stack.

Checks (missing key = explicit FAIL, never a pass):
  1.  overfit.pbo <= 0.10                       (CPCV -> PBO, eval/overfit.py)
  2.  overfit.dsr_corrected >= 0.95             (corrected DSR on pooled OOS, N = logged trials)
  3.  oos_classification.pr_auc >= 0.36         (pooled OOS PR-AUC)
  4.  per_killzone.<kz>.pr_auc_ci_lower > 0.325 for EVERY killzone (block-bootstrap, by day)
  5.  oos_classification.mcc >= 0.05
  6.  cost_sweep entry at cost_R=0.1: expectancy_R >= 0.05 AND expectancy_ci_lower > 0
  7.  n_trades >= 300                           (acted rule, at 0.1R cost if available)
  8.  positive_year_fraction >= 0.70            (positive expectancy in >=70% of calendar years)
  9.  oos_classification.ece <= 0.05
  10. oos_classification.brier <= 0.2195        (beat the base-rate constant predictor)
  11. conformal_coverage_oos in [0.85, 0.95]    (OOS conformal coverage at alpha=0.10)

Exit codes: 0 = all checks PASS, 1 = at least one FAIL (incl. missing keys), 2 = input unreadable.

Usage:
    python scripts/eval_gate.py [runs/<run_id>/metrics.json]     # default: evals/baseline.json

The metrics.json key contract is documented in docs/evaluation.md.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import math
import pathlib
import sys
from dataclasses import dataclass

# ---- ROUND5 edge-gate thresholds (docs/council/ROUND5_COUNCIL.md P1) ----------
PBO_MAX = 0.10
DSR_MIN = 0.95
PR_AUC_MIN = 0.36
PR_AUC_CI_LOWER_MIN = 0.325  # strictly greater than the base rate 0.3254... gate uses > 0.325
MCC_MIN = 0.05
GATE_COST_R = 0.1
EXPECTANCY_MIN_R = 0.05
N_TRADES_MIN = 300
POSITIVE_YEARS_MIN = 0.70
ECE_MAX = 0.05
BRIER_MAX = 0.2195  # = base_rate*(1-base_rate) at base 0.3254
COVERAGE_RANGE = (0.85, 0.95)


@dataclass
class Check:
    name: str
    ok: bool
    value: object
    detail: str


def _get(metrics: dict, path: str):
    """Walk a dotted path; return (value, found)."""
    cur: object = metrics
    for part in path.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return None, False
    return cur, True


def _is_num(v: object) -> bool:
    return (
        isinstance(v, (int, float))
        and not isinstance(v, bool)
        and not (isinstance(v, float) and math.isnan(v))
    )


def _unavailable_reason(metrics: dict, path: str) -> str | None:
    unavail = metrics.get("unavailable")
    if not isinstance(unavail, dict):
        return None
    for k, v in unavail.items():
        if k == path or ("*" in k and fnmatch.fnmatch(path, k)):
            return str(v)
    return None


def evaluate(metrics: dict) -> list[Check]:
    """Run all edge-gate checks against a parsed metrics.json dict."""
    checks: list[Check] = []

    def need(path: str):
        v, found = _get(metrics, path)
        if not found or v is None:
            reason = _unavailable_reason(metrics, path)
            detail = f"missing key '{path}'"
            if reason:
                detail += f" — {reason}"
            checks.append(Check(path, False, v if found else None, detail))
            return None
        return v

    def need_any(paths: list[str]):
        """Like need(), but tries aliases and reports a single FAIL if none resolve."""
        for p in paths:
            v, found = _get(metrics, p)
            if found and v is not None:
                return v
        reason = next(
            (_unavailable_reason(metrics, p) for p in paths if _unavailable_reason(metrics, p)),
            None,
        )
        detail = "missing key '" + "' / '".join(paths) + "'"
        if reason:
            detail += f" — {reason}"
        checks.append(Check(paths[0], False, None, detail))
        return None

    def add(name: str, ok: bool, value: object, detail: str) -> None:
        checks.append(Check(name, bool(ok), value, detail))

    # 1. PBO (CPCV)
    pbo = need_any(["overfit.pbo", "pbo"])
    if pbo is not None:
        add(
            f"pbo<={PBO_MAX:.2f}",
            _is_num(pbo) and float(pbo) <= PBO_MAX,
            pbo,
            f"PBO {pbo} must be <= {PBO_MAX}",
        )

    # 2. corrected DSR
    dsr = need_any(["overfit.dsr_corrected", "dsr_corrected"])
    if dsr is not None:
        add(
            f"dsr_corrected>={DSR_MIN:.2f}",
            _is_num(dsr) and float(dsr) >= DSR_MIN,
            dsr,
            f"corrected DSR {dsr} must be >= {DSR_MIN} (naive dsr is an artifact, not gated)",
        )

    # 3. pooled OOS PR-AUC
    pr = need("oos_classification.pr_auc")
    if pr is not None:
        add(
            f"pooled_oos_pr_auc>={PR_AUC_MIN:.2f}",
            _is_num(pr) and float(pr) >= PR_AUC_MIN,
            pr,
            f"pooled OOS PR-AUC {pr} must be >= {PR_AUC_MIN}",
        )

    # 4. per-killzone bootstrap CI lower bound > base-rate-ish 0.325, in EVERY killzone
    kz, kz_found = _get(metrics, "per_killzone")
    if not kz_found or not isinstance(kz, dict) or not kz:
        checks.append(
            Check("per_killzone", False, kz, "missing key 'per_killzone' — no per-killzone metrics")
        )
    else:
        for name in sorted(kz):
            lo = need(f"per_killzone.{name}.pr_auc_ci_lower")
            if lo is not None:
                add(
                    f"per_killzone.{name}.pr_auc_ci_lower>{PR_AUC_CI_LOWER_MIN}",
                    _is_num(lo) and float(lo) > PR_AUC_CI_LOWER_MIN,
                    lo,
                    f"{name} bootstrap CI lower {lo} must be > {PR_AUC_CI_LOWER_MIN}",
                )

    # 5. MCC (fixed label, F4)
    mcc = need("oos_classification.mcc")
    if mcc is not None:
        add(
            f"mcc>={MCC_MIN:.2f}",
            _is_num(mcc) and float(mcc) >= MCC_MIN,
            mcc,
            f"MCC {mcc} must be >= {MCC_MIN}",
        )

    # 6+7. acted-rule expectancy at 0.1R cost with CI>0, and n_trades
    sweep, sweep_found = _get(metrics, "cost_sweep")
    entry = None
    if sweep_found and isinstance(sweep, list):
        for e in sweep:
            if (
                isinstance(e, dict)
                and _is_num(e.get("cost_R"))
                and abs(float(e["cost_R"]) - GATE_COST_R) < 1e-9
            ):
                entry = e
                break
    if entry is None:
        checks.append(
            Check(
                f"cost_sweep[{GATE_COST_R}R]",
                False,
                None,
                f"missing key 'cost_sweep' entry with cost_R={GATE_COST_R}",
            )
        )
    else:
        exp = entry.get("expectancy_R")
        if not _is_num(exp):
            reason = _unavailable_reason(metrics, "cost_sweep.*.expectancy_R")
            checks.append(
                Check(
                    "cost_sweep@0.1R.expectancy_R",
                    False,
                    exp,
                    "missing key 'cost_sweep@0.1R.expectancy_R'"
                    + (f" — {reason}" if reason else ""),
                )
            )
        else:
            add(
                f"expectancy_R@{GATE_COST_R}R>= {EXPECTANCY_MIN_R}R",
                float(exp) >= EXPECTANCY_MIN_R,
                exp,
                f"acted-rule expectancy at {GATE_COST_R}R cost {exp} must be >= {EXPECTANCY_MIN_R}R",
            )
        lo = entry.get("expectancy_ci_lower")
        if lo is None and isinstance(entry.get("expectancy_ci"), list) and entry["expectancy_ci"]:
            lo = entry["expectancy_ci"][0]
        if lo is None:
            reason = _unavailable_reason(metrics, "cost_sweep.*.expectancy_ci_lower")
            checks.append(
                Check(
                    "cost_sweep@0.1R.expectancy_ci_lower>0",
                    False,
                    None,
                    "missing key 'cost_sweep@0.1R.expectancy_ci_lower'"
                    + (f" — {reason}" if reason else ""),
                )
            )
        else:
            add(
                "expectancy_ci_lower>0",
                _is_num(lo) and float(lo) > 0,
                lo,
                f"expectancy CI lower bound {lo} at {GATE_COST_R}R cost must be > 0",
            )
        nt = entry.get("n_trades")
        if nt is None:
            nt = need("oos_trading.n_trades")
        if nt is not None:
            add(
                f"n_trades>={N_TRADES_MIN}",
                _is_num(nt) and int(nt) >= N_TRADES_MIN,
                nt,
                f"n_trades {nt} must be >= {N_TRADES_MIN}",
            )

    # 8. positive in >= 70% of years
    pyf, pyf_found = _get(metrics, "positive_year_fraction")
    if not pyf_found or not _is_num(pyf):
        per_year, py_found = _get(metrics, "per_year")
        if py_found and isinstance(per_year, dict) and per_year:
            vals = []
            for _year, row in per_year.items():
                if isinstance(row, dict):
                    v = row.get("expectancy_R", row.get("cum_R"))
                    if _is_num(v):
                        vals.append(float(v) > 0)
            if vals:
                pyf = sum(vals) / len(vals)
        if pyf is None or not _is_num(pyf):
            reason = _unavailable_reason(metrics, "per_year") or _unavailable_reason(
                metrics, "positive_year_fraction"
            )
            checks.append(
                Check(
                    "positive_year_fraction",
                    False,
                    None,
                    "missing key 'per_year'/'positive_year_fraction'"
                    + (f" — {reason}" if reason else ""),
                )
            )
    if pyf is not None and _is_num(pyf):
        add(
            f"positive_year_fraction>={POSITIVE_YEARS_MIN}",
            float(pyf) >= POSITIVE_YEARS_MIN,
            pyf,
            f"positive-year fraction {pyf} must be >= {POSITIVE_YEARS_MIN}",
        )

    # 9. ECE
    ece = need("oos_classification.ece")
    if ece is not None:
        add(
            f"ece<={ECE_MAX}",
            _is_num(ece) and float(ece) <= ECE_MAX,
            ece,
            f"ECE {ece} must be <= {ECE_MAX}",
        )

    # 10. Brier vs base-rate constant
    brier = need("oos_classification.brier")
    if brier is not None:
        add(
            f"brier<={BRIER_MAX}",
            _is_num(brier) and float(brier) <= BRIER_MAX,
            brier,
            f"Brier {brier} must be <= {BRIER_MAX} (base-rate constant)",
        )

    # 11. OOS conformal coverage in [0.85, 0.95]
    cov = need("conformal_coverage_oos")
    if cov is None:
        folds, folds_found = _get(metrics, "folds")
        if folds_found and isinstance(folds, list):
            vals = [
                f.get("coverage")
                for f in folds
                if isinstance(f, dict) and _is_num(f.get("coverage"))
            ]
            if vals:
                cov = sum(vals) / len(vals)
                checks.append(
                    Check(
                        "conformal_coverage_oos (mean of folds)",
                        True,
                        cov,
                        "computed from folds[].coverage",
                    )
                )
    if cov is not None:
        lo_c, hi_c = COVERAGE_RANGE
        add(
            f"conformal_coverage_oos in [{lo_c},{hi_c}]",
            _is_num(cov) and lo_c <= float(cov) <= hi_c,
            cov,
            f"OOS conformal coverage {cov} must be in [{lo_c}, {hi_c}]",
        )

    return checks


def render(checks: list[Check], source: str) -> str:
    lines = [f"EVAL GATE (ROUND5 edge gate) — {source}"]
    n_fail = 0
    for c in checks:
        tag = "PASS" if c.ok else "FAIL"
        if not c.ok:
            n_fail += 1
        val = "" if c.value is None else f" value={c.value}"
        lines.append(f"[{tag}] {c.name}{val} :: {c.detail}")
    lines.append(
        f"RESULT: {'PASS' if n_fail == 0 else 'FAIL'} ({len(checks) - n_fail}/{len(checks)} checks passed)"
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "metrics_json",
        nargs="?",
        default="evals/baseline.json",
        help="path to a run's metrics.json (default: evals/baseline.json)",
    )
    args = ap.parse_args(argv)
    path = pathlib.Path(args.metrics_json)
    if not path.exists():
        print(f"EVAL GATE: input not found: {path}", file=sys.stderr)
        return 2
    try:
        metrics = json.loads(path.read_text())
    except (json.JSONDecodeError, OSError) as e:
        print(f"EVAL GATE: cannot parse {path}: {e}", file=sys.stderr)
        return 2
    if not isinstance(metrics, dict):
        print(f"EVAL GATE: {path} is not a JSON object", file=sys.stderr)
        return 2
    # accept either a bare metrics.json or evals/baseline.json wrapping it under "metrics"
    if (
        "metrics" in metrics
        and isinstance(metrics["metrics"], dict)
        and "oos_classification" not in metrics
    ):
        wrapped = dict(metrics["metrics"])
        wrapped.setdefault("unavailable", metrics.get("unavailable", {}))
        metrics = wrapped
    checks = evaluate(metrics)
    print(render(checks, str(path)))
    return 0 if all(c.ok for c in checks) else 1


if __name__ == "__main__":
    sys.exit(main())
