#!/usr/bin/env python3
"""Edge gate — profile v1 (ROUND5) and profile v2 (ROUND11_next-phase §5, W11-gate).

Reads a run's ``metrics.json`` (path as CLI arg; default ``evals/baseline.json``)
and enforces the agreed edge gate on the pooled OOS set. Pure stdlib so CI can run
it without the ML stack.

``--profile v1`` (DEFAULT, unchanged ROUND5 gate, kept for comparability;
docs/council/ROUND5_COUNCIL.md P1; ADR-0007 amendment 2026-03-30). Checks
(missing key = explicit FAIL, never a pass):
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

``--profile v2`` (ROUND11_next-phase §5 Tier-1 "edge found", pre-registered) differs:
  - pooled PR-AUC **CI lower > pooled base rate** (not the fixed 0.36 / 0.325);
  - per-killzone CI lower > max(0.325, kz base) in **>= 2 of 3** killzones (not every kz);
  - expectancy gated at the **per-killzone realistic cost**: the cost_sweep row with
    cost_R == 1.0 (multiplier 1.0 on ``cost_model`` — from metrics.json["cost_model"],
    written by the features run and merged by the eval job, or a --costs file; ES:
    AM 0.112R / PM 0.125R / London 1.2R, see sbdrl.eval.costs.ES_COST_MODEL_R);
  - DSR >= 0.90 (was 0.95) **with n_trials (N=M) logged** (``n_configs_effective`` /
    ``overfit.n_trials``); missing N = FAIL;
  - Brier < brier_base_rate (dynamic, not the fixed 0.2195);
  - coverage pooled AND per-killzone in [0.85, 0.95];
  - positive_year_fraction >= 0.60 (was 0.70); breakeven_cost_R >= 0.20R;
  - constant_model_folds < 50% of folds; PBO <= 0.10 primary (matrix bar 0.35 in matrix mode).

``--profile v3`` (W40, docs/research/trading-metrics-spec-2026-12-19.md) = **v2 + ADDITIVE
gating on the extended trading metrics** read from ``metrics["trading_metrics_ext"]``
(emitted by the ``--oos`` recompute path below and by the eval job; in v2 the same block
is reported, non-gating). v1 and v2 checks are UNCHANGED — v3 only appends:
  - trading_ext.profit_factor >= 1.5        (gross win / gross loss)
  - trading_ext.calmar >= 0.3                 (annualized R return / |maxDD_R|)
  - trading_ext.sortino_annualized > 0      (strictly; event-based annualization)
  - trading_ext.kelly_f > 0                  (strictly; raw f* = p - (1-p)/b)
  Missing key / NaN = explicit FAIL, like every gate check.

``--profile v4`` (W42, ADR-0016) = **the v2 checks with a THREE-VALUED per-killzone
expectancy verdict** (eval-threshold change, ADR mandatory per AGENTS.md §4):
``per_kz_expectancy.<kz>@1.0R`` emits PASS / FAIL / **INSUFFICIENT** — INSUFFICIENT
when the killzone's acted ``n_kz`` on the filtered OOS set
(``cost_sweep[1.0].per_killzone.<kz>.n_trades``) is below ``V4_MIN_N_KZ`` (40) AND
both ``expectancy_R`` and ``expectancy_ci_lower`` are present (missing values stay
an explicit FAIL, never a pass). INSUFFICIENT is printed but NOT gating (exit code
unaffected). The summary ``per_kz_expectancy>=2/3`` in v4 is
``#PASS / (#PASS + #FAIL) >= 2/3`` with ``#PASS >= 1`` — INSUFFICIENT killzones are
excluded from BOTH terms, so with 2 killzones and PM INSUFFICIENT, AM PASS gives
1/1 = 100% >= 2/3 -> PASS: a low-n killzone is "not gating", NOT "passing". The
RESULT line counts only PASS/FAIL checks and reports INSUFFICIENT separately.
Motivation: the champion's PM cell (n=30) has a day-block bootstrap CI half-width of
~0.6-0.8R — 2-10x its +0.069R point estimate (Bailey-Lopez de Prado MinTRL power
wall, docs/research/council-critique-2026-12-19.md §1) — a FAIL there is statistically
meaningless. v1/v2/v3 stay byte-identical; v4 is reported alongside v2 and promotion
still requires v2 (evals/baseline.json policy, docs/evaluation.md).

``--profile v5`` (W44, ADR-0017) = **the v4 check set re-run on the SIZED rows**: when the
``--oos`` recompute found a causal ``size`` column, the trading blocks gated by v5 are read
from the sized recompute (``cost_sweep_sized`` / ``oos_trading_sized`` /
``trading_metrics_ext_sized`` / ``per_year_sized`` / ``positive_year_fraction_sized`` /
``acted_rule_sized`` — i.e. everything computed on ``ret_R*size``), the v3-style W40 trading
extension gates are appended on the SIZED ext block, and the unit rows stay under the
``*_unit`` keys for reporting. When the oos parquet has NO ``size`` column (or no sized
recompute is present), size is treated as 1 and v5 gates the UNIT rows — identical to v4 +
the unit trading ext. v1/v2/v3/v4 stay byte-identical; promotion still requires v2; v5 is
reported alongside v4 (ADR-0017).

``--matrix FILE`` (several metrics.json paths — a JSON list, or ``{"runs": [...],
"alpha": 0.05, "n_trials": M}``) prints per-run verdicts, a Holm step-down
(:func:`holm_adjust`) family-wise verdict across the matrix, a matrix PBO note
(per-run PBO vs the 0.35 matrix bar) and the DSR N=M check (v2).

``--exclude-killzones SB_London`` (comma list, default empty) + ``--oos
runs/<run_id>/artifacts/oos_predictions.parquet`` (W13 killzone-filtered
advisor gate, ROUND13): the cost sweep / expectancy / n_trades / positive-year
checks are computed on the FILTERED event set (killzones not in the exclude
list). With ``--oos`` the gate recomputes them from the parquet itself
(cost_sweep rows at the same grid + per-killzone CI at the realistic-cost row,
per_killzone classification, per_year/positive_year_fraction, acted_rule, and the W40
``trading_metrics_ext`` block — this
path lazily imports pandas/numpy and the repo's ``src/``, the default path stays
pure stdlib); without ``--oos`` it filters the ``per_killzone`` dict and each
``cost_sweep`` row's ``per_killzone`` breakdown, re-aggregating the pooled
n_trades/cum_R/expectancy_R/hit_rate from the remaining killzones (pooled CIs
and per_year are NOT recomputable from rows alone — a note says so). v2
additionally reports per-killzone expectancy at the realistic cost
(``exp >= 0.05R AND ci_lower > 0`` per killzone) with the summary check
``per_kz_expectancy>=2/3`` (>= 2/3 of the killzones present after filtering).

W19 pooled multi-symbol runs (ADR-0014): when the ``--oos`` parquet has a ``symbol``
column AND the metrics carry a POOLED cost model (``metrics["cost_model"]`` =
``{SYM: {kz: cost_R}}`` from ``features_label_summary_POOL.json``, or a
``cost_model_pool`` key / --costs file), each row is priced at
``cost_model_pool[symbol][killzone]`` (per-row base cost; grid values stay
multipliers, so the ``cost_R == 1.0`` row is the realistic pooled cost). Single-symbol
behaviour is unchanged.

W20 (ADR-0015, spec Part B-7): ``--fill-prob P`` (default 1.0 = off, byte-identical)
applies the limit-fill probability EV haircut on the ``--oos`` recompute path: every
acted retrace/limit entry's net is scaled by ``P`` (``sbdrl.eval.costs`` ``p_fill`` —
a limit order that fills with probability ``P`` realizes ``P`` x net). Use it to test
touch-sensitive fills (candle3-low+1tick entries) at ``P < 1``, e.g. ``--fill-prob 0.8``.

Exit codes: 0 = all checks PASS, 1 = at least one FAIL (incl. missing keys), 2 = input unreadable.

Usage:
    python scripts/eval_gate.py [runs/<run_id>/metrics.json] [--profile v1|v2|v3|v4|v5] [--costs costs.json]
    python scripts/eval_gate.py runs/<run_id>/metrics.json --profile v2 --costs evals/es_costs.json \
        --exclude-killzones SB_London --oos runs/<run_id>/artifacts/oos_predictions.parquet
    python scripts/eval_gate.py --matrix matrix.json --profile v2   # per-run + Holm family-wise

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

# ---- gate v2 thresholds (ROUND11_next-phase §5 Tier-1, pre-registered; W11-gate) ----
# v1 (ROUND5) thresholds above stay the DEFAULT (--profile v1) for comparability.
V2_DSR_MIN = 0.90  # was 0.95 in v1; attainable only with N=M logged (see _logged_n_trials)
V2_KZ_CLEAR_MIN = 2  # >= 2 of 3 killzones ...
V2_KZ_CLEAR_FRACTION = 2.0 / 3.0  # ... and >= 2/3 of the killzones present
V2_GATE_COST_MULT = (
    1.0  # cost_sweep row cost_R == 1.0 == realistic per-kz cost (multiplier on cost_model)
)
V2_BREAKEVEN_MIN_R = 0.20
V2_POSITIVE_YEARS_MIN = 0.60  # was 0.70 in v1
V2_CONSTANT_FOLD_MAX = 0.50  # constant_model_folds < 50% of folds
V2_PER_KZ_PASS_FRACTION = 2.0 / 3.0  # W13: per-kz expectancy summary 'per_kz_expectancy>=2/3'
# ---- gate v3 thresholds (W40 trading metrics — ADDITIVE on v2; v1/v2 unchanged) ----
# Spec: docs/research/trading-metrics-spec-2026-12-19.md §5. Read from
# metrics["trading_metrics_ext"] (emitted by the --oos recompute path / eval job).
V3_PROFIT_FACTOR_MIN = 1.5
V3_CALMAR_MIN = 0.3
V3_SORTINO_ANN_MIN = 0.0  # check is STRICTLY greater than 0
V3_KELLY_MIN = 0.0  # check is STRICTLY greater than 0
# ---- gate v4 threshold (W42, ADR-0016) — three-valued per-kz verdict on top of v2 ----
# V4_MIN_N_KZ: pre-registered floor below which a per-killzone expectancy verdict is
# INSUFFICIENT (reported, not gating). Rationale (ADR-0016): the champion PM cell
# (n=30 acted) shows a day-block bootstrap CI half-width of ~0.6-0.8R — 2-10x its point
# estimate (Bailey-Lopez de Prado MinTRL power wall,
# docs/research/council-critique-2026-12-19.md §1) — so below ~40 day-blocks the CI
# cannot resolve the point estimate in EITHER direction and a FAIL there is as
# unreliable as a PASS. 40 sits just above the repo's existing per-kz classification-CI
# floor (n>30 in _recompute_from_oos) so the trading verdict abstains on comparable
# samples, and far below the champion AM (n=247), which is known to resolve
# (ci_lo +0.014). The exact value is a pre-registered judgment call — hence the ADR,
# and v1/v2/v3 untouched.
V4_MIN_N_KZ = 40
# stdlib mirror of sbdrl.eval.costs.DEFAULT_COST_GRID_R (the gate stays pure stdlib;
# only the --oos recompute path imports the ML stack, lazily)
DEFAULT_SWEEP_GRID_R = (0.0, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0)
PBO_MAX_MATRIX = 0.35  # matrix bar (primary stays PBO_MAX = 0.10)
HOLM_ALPHA_DEFAULT = 0.05
_Z975 = 1.959963984540054  # two-sided 95% normal quantile (CI -> p derivation in run_p_value)


@dataclass
class Check:
    name: str
    ok: bool
    value: object
    detail: str
    verdict: str | None = None  # v4 (ADR-0016): "INSUFFICIENT" = reported, NOT gating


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


def _evaluate_v1(metrics: dict) -> list[Check]:
    """Run all ROUND5 edge-gate (profile v1) checks against a parsed metrics.json dict."""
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


# ---- gate v2 helpers (ROUND11_next-phase §5; W11-gate) --------------------------


def evaluate(metrics: dict, profile: str = "v1", cost_model: dict | None = None) -> list[Check]:
    """Run the edge-gate checks against a parsed metrics.json dict.

    ``profile="v1"`` (default) = ROUND5 gate, unchanged. ``profile="v2"`` =
    ROUND11_next-phase §5 Tier-1 (per-killzone realistic costs, >=2/3 killzones,
    DSR >= 0.90 with N=M logged); ``profile="v3"`` = v2 PLUS the additive W40
    trading-metric checks on ``metrics["trading_metrics_ext"]``
    (:func:`_evaluate_v3_trading_ext`); ``profile="v4"`` (W42, ADR-0016) = v2 with a
    THREE-VALUED per-killzone expectancy verdict (PASS/FAIL/INSUFFICIENT,
    ``V4_MIN_N_KZ``) — v1/v2/v3 checks are not modified; ``profile="v5"`` (W44,
    ADR-0017) = the v4 check set + the v3 trading-ext gates, both re-run on the
    SIZED view of the metrics (:func:`_sized_view` — ``cost_sweep_sized`` /
    ``oos_trading_sized`` / ``trading_metrics_ext_sized`` / ``per_year_sized``
    / ``positive_year_fraction_sized`` / ``acted_rule_sized``, i.e. everything
    computed on ``ret_R*size``; size absent -> unit, size=1). v1/v2/v3/v4 are
    not modified.
    ``cost_model`` is the per-killzone ``{kz: cost_R}``
    map (see :func:`cost_model_from_metrics`) used to interpret the cost_sweep
    multiplier row cost_R == 1.0 as the realistic per-killzone cost.
    """
    if profile == "v2":
        return _evaluate_v2(metrics, cost_model)
    if profile == "v3":
        return _evaluate_v2(metrics, cost_model) + _evaluate_v3_trading_ext(metrics)
    if profile == "v4":
        return _evaluate_v2(metrics, cost_model, three_valued=True)
    if profile == "v5":
        view, _mode = _sized_view(metrics)
        return _evaluate_v2(view, cost_model, three_valued=True) + _evaluate_v3_trading_ext(view)
    if profile != "v1":
        raise ValueError(f"unknown profile {profile!r} (expected 'v1', 'v2', 'v3', 'v4' or 'v5')")
    return _evaluate_v1(metrics)


def _sized_view(metrics: dict) -> tuple[dict, str]:
    """W44 (ADR-0017) — the v5 SIZED view of a parsed metrics dict.

    When the ``--oos`` recompute found a causal ``size`` column it emitted the sized
    trading blocks under ``cost_sweep_sized`` / ``oos_trading_sized`` /
    ``trading_metrics_ext_sized`` / ``per_year_sized`` / ``positive_year_fraction_sized``
    / ``acted_rule_sized`` (all computed on ``ret_R*size``); v5 gates THOSE rows, so this
    returns a shallow copy of ``metrics`` with the trading keys re-pointed at the sized
    blocks and the unit rows kept under ``*_unit`` keys. The pooled breakeven is re-pointed
    at the sized sweep's own ``breakeven_cost_R`` (the top-level key would stay unit).

    When no sized recompute is present (no ``size`` column in the oos parquet — the unit
    champion — or no ``--oos`` at all), size is treated as 1: the view is the metrics
    unchanged (mode ``"unit"``) and v5 gates the unit rows, exactly v4 + the unit trading
    ext. Returns ``(view, mode)`` with mode ``"sized"`` / ``"unit"``.
    """
    sw = metrics.get("cost_sweep_sized")
    if not (isinstance(sw, list) and sw):
        return dict(metrics), "unit"
    view = dict(metrics)
    view["cost_sweep_unit"] = metrics.get("cost_sweep")
    view["oos_trading_unit"] = metrics.get("oos_trading")
    view["trading_metrics_ext_unit"] = metrics.get("trading_metrics_ext")
    view["per_year_unit"] = metrics.get("per_year")
    view["acted_rule_unit"] = metrics.get("acted_rule")
    view["cost_sweep"] = sw
    if metrics.get("oos_trading_sized") is not None:
        view["oos_trading"] = metrics["oos_trading_sized"]
    if metrics.get("trading_metrics_ext_sized") is not None:
        view["trading_metrics_ext"] = metrics["trading_metrics_ext_sized"]
    if metrics.get("per_year_sized") is not None:
        view["per_year"] = metrics["per_year_sized"]
    if metrics.get("positive_year_fraction_sized") is not None:
        view["positive_year_fraction"] = metrics["positive_year_fraction_sized"]
    if metrics.get("acted_rule_sized") is not None:
        view["acted_rule"] = metrics["acted_rule_sized"]
        if _is_num(view["acted_rule"].get("n_trades")):
            view["n_acted_trades"] = int(view["acted_rule"]["n_trades"])
    be = next(
        (
            float(r["breakeven_cost_R"])
            for r in sw
            if isinstance(r, dict) and _is_num(r.get("breakeven_cost_R"))
        ),
        None,
    )
    if be is not None:
        view["breakeven_cost_R"] = be  # sized sweep's own breakeven multiplier
    view["sizing_mode"] = "sized"
    return view, "sized"


def _cost_R_map(cost_model: object) -> dict[str, float]:
    """Normalize a per-killzone cost model to ``{killzone: cost_R}`` (stdlib mirror of
    ``sbdrl.eval.costs.cost_R_map`` — the gate stays pure stdlib for CI).

    Accepts the features-run summary form ``{kz: {"r_size_pt":…, "spread_pts":…,
    "cost_R": c}}`` (``metrics.json["cost_model"]``, written by the features run via
    ``pipeline.py`` and merged into metrics by the eval job) and plain ``{kz: c}``
    maps (e.g. ``{"SB_AM": 0.112, …}`` or a --costs JSON file).
    """
    out: dict[str, float] = {}
    if not isinstance(cost_model, dict):
        return out
    for kz, v in cost_model.items():
        c = v.get("cost_R") if isinstance(v, dict) else v
        if _is_num(c):
            out[str(kz)] = float(c)
    return out


def _is_pooled_cost_model(cost_model: object) -> bool:
    """True for a W19 POOLED per-symbol cost model ``{SYM: {kz: cost_R | {cost_R…}}}``
    (stdlib mirror of ``sbdrl.eval.costs.is_pooled_cost_model`` — ADR-0014).

    Structural detection: all values are dicts, none carries a flat entry key
    (``cost_R`` / ``r_size_pt``), and either some sub-value is itself a dict (raw nested
    entries, as written by the pool job) or all sub-values are numbers (normalized
    ``{SYM: {kz: c}}``).
    """
    if not isinstance(cost_model, dict) or not cost_model:
        return False
    vals = list(cost_model.values())
    if not all(isinstance(v, dict) for v in vals):
        return False
    if any(("cost_R" in v) or ("r_size_pt" in v) for v in vals):
        return False  # flat features-run summary form {kz: {cost_R, r_size_pt, …}}
    return any(isinstance(sv, dict) for v in vals for sv in v.values()) or all(
        all(_is_num(sv) for sv in v.values()) for v in vals
    )


def _pooled_cost_R_map(cost_model: object) -> dict[str, dict[str, float]]:
    """Normalize a pooled cost model to ``{SYM: {killzone: cost_R}}`` (stdlib mirror of
    ``sbdrl.eval.costs.pooled_cost_R_map`` — ADR-0014). Accepts the raw nested form
    ``{SYM: {kz: {"r_size_pt":…, "cost_R": c}}}`` and the normalized ``{SYM: {kz: c}}``."""
    out: dict[str, dict[str, float]] = {}
    if not isinstance(cost_model, dict):
        return out
    for sym, m in cost_model.items():
        if not isinstance(m, dict):
            continue
        inner: dict[str, float] = {}
        for kz, v in m.items():
            c = v.get("cost_R") if isinstance(v, dict) else v
            if _is_num(c):
                inner[str(kz)] = float(c)
        if inner:
            out[str(sym)] = inner
    return out


def cost_model_from_metrics(metrics: dict, costs_path: str | None = None) -> dict:
    """Cost model: ``metrics["cost_model"]`` (preferred) else a --costs file.

    The costs file may be a plain ``{kz: cost_R}`` map, a features-run label summary with a
    ``"cost_model"`` key, or ``{"cost_R_by_killzone": {…}}``. Returns {} when absent —
    the v2 gate treats that as an explicit FAIL (never a pass).

    W19 (ADR-0014): when the model is POOLED (``{SYM: {kz: …}}`` — written by the pool job
    into ``features_label_summary_POOL.json`` and copied into ``metrics["cost_model"]`` by
    the eval job with ``--symbol POOL``, or via a ``cost_model_pool`` key / a --costs file
    carrying one), the POOLED nested map ``{SYM: {kz: cost_R}}`` is returned instead of a
    flat one; callers that need the flat form must check :func:`_is_pooled_cost_model`
    first (single-symbol behaviour is unchanged).
    """
    for key in ("cost_model_pool", "cost_model", "cost_R_by_killzone", "costs"):
        v, found = _get(metrics, key)
        if found:
            if key == "cost_model_pool" or _is_pooled_cost_model(v):
                m = _pooled_cost_R_map(v)
                if m:
                    return m
            m = _cost_R_map(v)
            if m:
                return m
    if costs_path:
        raw = json.loads(pathlib.Path(costs_path).read_text())
        if isinstance(raw, dict):
            for key in ("cost_model_pool", "cost_model", "cost_R_by_killzone", "costs"):
                if isinstance(raw.get(key), dict):
                    if key == "cost_model_pool" or _is_pooled_cost_model(raw[key]):
                        m = _pooled_cost_R_map(raw[key])
                        if m:
                            return m
                    m = _cost_R_map(raw[key])
                    if m:
                        return m
            if _is_pooled_cost_model(raw):
                m = _pooled_cost_R_map(raw)
                if m:
                    return m
            m = _cost_R_map(raw)
            if m:
                return m
    return {}


# ---- W13 killzone filter (--exclude-killzones / --oos, ROUND13) -----------------


def parse_killzone_list(raw: str | list | None) -> list[str]:
    """Parse a comma-separated killzone list (``"SB_AM,SB_PM"``) into a clean list."""
    if raw is None:
        return []
    if isinstance(raw, (list, tuple)):
        return [str(k).strip() for k in raw if str(k).strip()]
    return [k.strip() for k in str(raw).split(",") if k.strip()]


def _filter_metrics_rows(metrics: dict, exclude: list[str]) -> tuple[dict, list[str]]:
    """Killzone filter WITHOUT --oos: filter the ``per_killzone`` dict and each
    ``cost_sweep`` row's ``per_killzone`` breakdown, re-aggregating the pooled row
    fields (n_trades / cum_R / expectancy_R / hit_rate, n_trades-weighted) from the
    remaining killzones. Pooled CIs and per_year cannot be recomputed from rows
    alone — the notes say so (rerun with --oos for an exact filtered recompute).
    """
    import copy

    m = copy.deepcopy(metrics)
    excl = set(exclude)
    notes: list[str] = []
    if not excl:
        return m, notes
    notes.append(
        f"killzone filter (--exclude-killzones {sorted(excl)}), row-based: per_killzone dict and "
        "cost_sweep[].per_killzone filtered; pooled row n_trades/cum_R/expectancy_R/hit_rate "
        "re-aggregated from the remaining killzones; pooled expectancy_ci and per_year NOT "
        "recomputable from rows alone (rerun with --oos <oos_predictions.parquet> for the exact "
        "filtered event set)"
    )
    pk = m.get("per_killzone")
    if isinstance(pk, dict):
        for k in sorted(excl):
            pk.pop(k, None)
    # per-killzone OOS conformal coverage is also a per-kz dict — filter it too
    pcov = m.get("conformal_coverage_oos_per_killzone")
    if isinstance(pcov, dict):
        for k in sorted(excl):
            pcov.pop(k, None)
    sweep = m.get("cost_sweep")
    if isinstance(sweep, list):
        for row in sweep:
            if not isinstance(row, dict):
                continue
            row_pk = row.get("per_killzone")
            if not isinstance(row_pk, dict) or not row_pk:
                if "per_killzone" not in row:
                    notes.append(
                        f"cost_sweep row cost_R={row.get('cost_R')} has no per-killzone breakdown "
                        "— left unfiltered"
                    )
                continue
            remaining = {k: v for k, v in row_pk.items() if k not in excl}
            for k in sorted(excl):
                row_pk.pop(k, None)
            if not remaining:
                row["n_trades"] = 0
                row["cum_R"] = 0.0
                row["expectancy_R"] = None
                row["hit_rate"] = None
                continue
            n_tot = sum(float(v.get("n_trades", 0) or 0) for v in remaining.values())
            if n_tot > 0:
                row["n_trades"] = int(round(n_tot))
                row["cum_R"] = float(
                    sum(float(v.get("cum_R", 0.0) or 0.0) for v in remaining.values())
                )
                row["expectancy_R"] = float(
                    sum(
                        float(v.get("expectancy_R", 0.0) or 0.0) * float(v.get("n_trades", 0) or 0)
                        for v in remaining.values()
                    )
                    / n_tot
                )
                row["hit_rate"] = float(
                    sum(
                        float(v.get("hit_rate", 0.0) or 0.0) * float(v.get("n_trades", 0) or 0)
                        for v in remaining.values()
                    )
                    / n_tot
                )
    m["killzone_filter"] = {
        "excluded": sorted(excl),
        "source": "metrics-rows",
        "note": "row-based filter; pooled CIs / per_year not recomputed — use --oos for exact",
    }
    return m, notes


def _recompute_from_oos(
    metrics: dict,
    oos_path: str,
    exclude: list[str],
    costs_path: str | None,
    fill_prob: float = 1.0,
) -> tuple[dict, list[str]]:
    """Killzone filter WITH --oos: recompute cost_sweep / per_killzone classification /
    per_year / positive_year_fraction / acted_rule on the filtered event set straight
    from ``oos_predictions.parquet`` (killzones in ``exclude`` dropped).

    Uses the SAME implementations as the eval job (``sbdrl.eval.costs.cost_sweep_with_ci``
    with ``cost_R_by_killzone`` multiplier semantics, ``sbdrl.eval.metrics``), so the
    recomputed rows are bit-comparable with the unfiltered run. This path lazily adds
    the repo's ``src/`` to ``sys.path`` and imports pandas/numpy — the default gate
    path stays pure stdlib.

    W20 (ADR-0015, spec B-7) ``fill_prob``: limit-fill probability EV haircut on the
    acted retrace/limit entries (``p_fill`` passthrough to the cost sweep / per-kz CI;
    ``1.0`` = off = byte-identical). Also scales ``oos_trading``/``per_year`` gross series.

    W40: also emits ``m["trading_metrics_ext"]`` — the extended trading metrics
    (``sbdrl.eval.metrics.trading_metrics_ext``) on the acted gross series with the event
    timestamps (trades/year annualization). Reported in v2 (non-gating), gated in v3.
    """
    import copy

    root = pathlib.Path(__file__).resolve().parents[1]
    src = str(root / "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    try:
        import numpy as np  # noqa: F401
        import pandas as pd

        from sbdrl.eval.costs import (
            apply_cost_R,
            cost_sweep_with_ci,
            killzone_cost_series,
            symbol_killzone_cost_series,
        )
        from sbdrl.eval.metrics import (
            classification_metrics_with_ci,
            expectancy_ci_by_day,
            trading_metrics_ext,
            trading_metrics_R,
        )
    except ImportError as e:  # pragma: no cover - environment dependent
        raise RuntimeError(
            f"--oos recompute needs pandas/numpy and the sbdrl package (repo src/ is added to "
            f"sys.path automatically): {e!r} — run with the project venv, e.g. "
            "PYTHONPATH=src .venv/bin/python scripts/eval_gate.py ... --oos ..."
        ) from e

    m = copy.deepcopy(metrics)
    excl = set(exclude)
    notes: list[str] = []
    oos = pd.read_parquet(oos_path)
    # W19 pooled runs (ADR-0014): event_time repeats across symbols -> duplicate index
    # breaks .reindex(sub.index) below. Move event_time to a column and use a unique
    # RangeIndex; day-block bootstrap reads the event_time column instead.
    if oos.index.duplicated().any():
        oos = oos.reset_index()  # event_time (or unnamed) becomes a column
        if "event_time" not in oos.columns:
            oos = oos.rename(columns={oos.columns[0]: "event_time"})
    if "killzone" not in oos.columns:
        raise ValueError(f"{oos_path} has no 'killzone' column — cannot killzone-filter")
    if not (0.0 < float(fill_prob) <= 1.0):
        raise ValueError(f"--fill-prob must be in (0, 1], got {fill_prob!r}")
    p_fill = None if float(fill_prob) == 1.0 else float(fill_prob)  # None = off (byte-identical)
    kz_all = oos["killzone"].astype(str)
    kept = oos[~kz_all.isin(excl)]
    notes.append(
        f"killzone filter (--exclude-killzones {sorted(excl)}), recomputed from "
        f"{oos_path}: {len(kept)}/{len(oos)} OOS events kept"
    )
    if p_fill is not None:
        notes.append(
            f"W20 fill-prob haircut (--fill-prob {p_fill}): acted retrace/limit entries' net "
            "scaled by p_fill (limit-fill probability EV haircut, spec B-7 / ADR-0015)"
        )
    # W19 (ADR-0014): pooled runs carry a 'symbol' column and a POOLED cost model
    # {SYM: {kz: cost_R}} — each row is then priced at pool[symbol][killzone].
    has_symbol = "symbol" in oos.columns
    cm_all = cost_model_from_metrics(metrics, costs_path)
    pool_map = _pooled_cost_R_map(cm_all) if _is_pooled_cost_model(cm_all) else {}
    cmap = {} if pool_map else _cost_R_map(cm_all)
    use_pool = bool(pool_map) and has_symbol
    if pool_map and not has_symbol:
        notes.append(
            "pooled cost model present but the oos parquet has no 'symbol' column — "
            "cannot price per (symbol, killzone); falling back to flat sweep rows"
        )
    if use_pool:
        notes.append(
            f"pooled multi-symbol cost model (ADR-0014): per-row cost = "
            f"cost_model_pool[symbol][killzone] over symbols {sorted(pool_map)}"
        )
    # grid = the run's own sweep grid when present, else the default (contains 1.0)
    sweep = metrics.get("cost_sweep")
    grid = (
        tuple(
            sorted(
                {
                    float(e["cost_R"])
                    for e in sweep
                    if isinstance(e, dict) and _is_num(e.get("cost_R"))
                }
            )
        )
        if isinstance(sweep, list) and sweep
        else DEFAULT_SWEEP_GRID_R
    )
    acted = kept[kept["act"].astype(bool)] if "act" in kept.columns else kept.iloc[0:0]
    rows = cost_sweep_with_ci(
        acted["ret_R"],
        acted["pos"],
        dates=(
            pd.DatetimeIndex(pd.to_datetime(acted["event_time"]))
            if "event_time" in acted.columns
            else None
        ),
        grid=grid,
        dpos=acted["pos"].abs()
        if len(acted)
        else None,  # event level: one round trip per acted event
        killzone=acted["killzone"] if len(acted) else None,
        cost_R_by_killzone=None if use_pool else (cmap if (cmap and len(acted)) else None),
        # W19 pooled (ADR-0014): per-row base cost = pool[symbol][killzone]
        symbol=acted["symbol"] if (use_pool and len(acted)) else None,
        cost_R_by_symbol_killzone=pool_map if use_pool else None,
        p_fill=p_fill,  # W20 (ADR-0015): limit-fill EV haircut (None = off)
    )
    # per-killzone bootstrap CI at the realistic-cost row (cost_R == 1.0 multiplier)
    if (cmap or use_pool) and 1.0 in grid and len(acted):
        if use_pool:
            base = symbol_killzone_cost_series(
                acted["symbol"], acted["killzone"], pool_map, default=1.0
            )
        else:
            base = killzone_cost_series(acted["killzone"], cmap, default=1.0)
        for row in rows:
            if abs(float(row["cost_R"]) - 1.0) > 1e-9:
                continue
            pk = row.get("per_killzone")
            if not isinstance(pk, dict):
                continue
            for kz_name in list(pk):
                sub = acted[acted["killzone"].astype(str) == kz_name]
                if len(sub) == 0:
                    continue
                strat = apply_cost_R(
                    sub["ret_R"],
                    sub["pos"],
                    0.0,
                    dpos=sub["pos"].abs(),
                    cost_per_event=base.reindex(sub.index),
                    p_fill=p_fill,  # W20 (ADR-0015)
                )
                sub_dates = pd.DatetimeIndex(
                    pd.to_datetime(sub["event_time"])
                    if "event_time" in sub.columns
                    else sub.index
                )
                # W33: align the strategy series to the event-time axis BEFORE the
                # day-block bootstrap — a RangeIndex (post reset_index) as dates makes
                # every trade its own block and the CI degenerates to the point estimate.
                strat = strat.set_axis(sub_dates)
                lo, hi = expectancy_ci_by_day(sub_dates, strat)
                pk[kz_name]["expectancy_ci"] = [lo, hi]
                pk[kz_name]["expectancy_ci_lower"] = lo
                pk[kz_name]["expectancy_ci_upper"] = hi
    m["cost_sweep"] = rows
    if p_fill is not None:
        m["fill_prob"] = p_fill
    # W15-a3 (ADR-0011): when the oos parquet carries a "size" column (written causal —
    # equity path up to t-1), also recompute the SIZED advisory series with pos*size.
    # The gated cost_sweep rows above stay UNIT-size (gate thresholds unchanged); the
    # sized numbers live under separate keys so the gate contract is not moved mid-wave.
    has_size = "size" in oos.columns
    if has_size and len(acted):
        sz = acted["size"].astype(float).fillna(0.0)
        pos_eff = acted["pos"].astype(float) * sz  # pos * size
        ret_eff = acted["ret_R"].astype(float) * sz  # sized P&L (zeroed where not acted)
        rows_sized = cost_sweep_with_ci(
            ret_eff,
            pos_eff,
            grid=grid,
            dpos=pos_eff.abs() if len(acted) else None,  # event level: |pos*size|
            killzone=acted["killzone"] if len(acted) else None,
            cost_R_by_killzone=None if use_pool else (cmap if (cmap and len(acted)) else None),
            symbol=acted["symbol"] if (use_pool and len(acted)) else None,
            cost_R_by_symbol_killzone=pool_map if use_pool else None,
            p_fill=p_fill,  # W20 (ADR-0015)
            # W44 (ADR-0017): same W33 day-block fix as the unit call — without dates the
            # RangeIndex (pooled reset_index) collapses every trade into one 1970 'day'
            # and the sized pooled CI degenerates to the point estimate.
            dates=(
                pd.DatetimeIndex(pd.to_datetime(acted["event_time"]))
                if "event_time" in acted.columns
                else None
            ),
        )
        if (
            cmap or use_pool
        ) and 1.0 in grid:  # per-kz bootstrap CI at the realistic-cost row, sized
            if use_pool:
                base = symbol_killzone_cost_series(
                    acted["symbol"], acted["killzone"], pool_map, default=1.0
                )
            else:
                base = killzone_cost_series(acted["killzone"], cmap, default=1.0)
            for row in rows_sized:
                if abs(float(row["cost_R"]) - 1.0) > 1e-9:
                    continue
                pk = row.get("per_killzone")
                if not isinstance(pk, dict):
                    continue
                for kz_name in list(pk):
                    sub = acted[acted["killzone"].astype(str) == kz_name]
                    if len(sub) == 0:
                        continue
                    strat = apply_cost_R(
                        ret_eff.reindex(sub.index),
                        pos_eff.reindex(sub.index),
                        0.0,
                        dpos=pos_eff.reindex(sub.index).abs(),
                        cost_per_event=base.reindex(sub.index),
                        p_fill=p_fill,  # W20 (ADR-0015)
                    )
                    sub_dates = pd.DatetimeIndex(
                        pd.to_datetime(sub["event_time"])
                        if "event_time" in sub.columns
                        else sub.index
                    )
                    # W33: same index-alignment fix as the unit-size path above.
                    strat = strat.set_axis(sub_dates)
                    lo, hi = expectancy_ci_by_day(sub_dates, strat)
                    pk[kz_name]["expectancy_ci"] = [lo, hi]
                    pk[kz_name]["expectancy_ci_lower"] = lo
                    pk[kz_name]["expectancy_ci_upper"] = hi
        m["cost_sweep_sized"] = rows_sized
        m["oos_trading_sized"] = trading_metrics_R(
            pd.Series(ret_eff.to_numpy(dtype=float), index=acted.index)
        )
        # W44 (ADR-0017): the sized view that profile v5 gates needs the sized per-year,
        # positive-year fraction, extended trading metrics and acted-rule stats too.
        # The sized per-year uses the event_time axis when present (pooled parquets are
        # reset_index'd above, so a RangeIndex would collapse every year to 1970); the
        # UNIT per_year path below is left byte-identical.
        if "event_time" in acted.columns:
            ev_times_sz = pd.DatetimeIndex(pd.to_datetime(acted["event_time"]))
        else:
            ev_times_sz = pd.DatetimeIndex(pd.to_datetime(acted.index))
        ret_gross_sized = ret_eff.to_numpy(dtype=float)
        if p_fill is not None:  # W20: same fill-prob scaling as the unit gross series
            ret_gross_sized = ret_gross_sized * p_fill
        yrs_sz = pd.Series(ret_gross_sized, index=ev_times_sz.year)
        per_year_sized = yrs_sz.groupby(level=0).sum()
        m["per_year_sized"] = {int(a): float(b) for a, b in per_year_sized.items()}
        m["positive_year_fraction_sized"] = (
            float((per_year_sized > 0).mean()) if len(per_year_sized) else None
        )
        m["trading_metrics_ext_sized"] = trading_metrics_ext(
            pd.Series(ret_gross_sized, index=ev_times_sz), event_times=ev_times_sz
        )
        m["acted_rule_sized"] = {
            "n_trades": int(len(acted)),
            "act_rate": float(len(acted) / len(kept)),
            "n_events_oos": int(len(kept)),
            "n_trades_sized": int((sz > 0).sum()),  # acted rows with nonzero size
            "size_mean": float(sz.mean()) if len(sz) else 0.0,
            "size_max": float(sz.max()) if len(sz) else 0.0,
        }
        notes.append(
            "oos parquet carries a 'size' column: sized advisory recompute (pos*size) under "
            "'cost_sweep_sized' / 'oos_trading_sized'; gated rows stay unit-size (unchanged). "
            "W44 (ADR-0017): v5-sized keys also emitted — 'trading_metrics_ext_sized' / "
            "'per_year_sized' / 'positive_year_fraction_sized' / 'acted_rule_sized' (unit rows "
            "kept under '*_unit'); --profile v5 gates the sized rows"
        )
    # per-killzone classification metrics on the filtered event set
    per_kz: dict = {}
    if len(kept):
        y = kept["y"].to_numpy()
        p = kept["proba_cal"].to_numpy()
        kz_kept = kept["killzone"].astype(str)
        for kz_name in sorted(kz_kept.unique()):
            mk = (kz_kept == kz_name).to_numpy()
            if int(mk.sum()) <= 30:
                continue
            cm = classification_metrics_with_ci(
                pd.DatetimeIndex(kept.index)[mk], y[mk], p[mk], pos_label=1
            )
            per_kz[kz_name] = {"n": int(mk.sum()), **cm}
    m["per_killzone"] = per_kz
    # per-year positivity + acted-rule stats on the filtered set (same gross-ret_R
    # convention as the Modal eval job)
    if len(acted):
        ret_gross = acted["ret_R"].to_numpy(dtype=float)
        if p_fill is not None:  # W20: scale the gross series by the fill probability
            ret_gross = ret_gross * p_fill
        yrs = pd.Series(ret_gross, index=pd.to_datetime(acted.index).year)
        per_year = yrs.groupby(level=0).sum()
        m["per_year"] = {int(a): float(b) for a, b in per_year.items()}
        m["positive_year_fraction"] = float((per_year > 0).mean()) if len(per_year) else None
        strat0 = pd.Series(ret_gross, index=acted.index)
        m["oos_trading"] = trading_metrics_R(strat0)
        # W40: extended trading metrics (Sharpe/Sortino per-trade + annualized, Calmar/MAR,
        # profit factor, Kelly, CPC, ulcer, streaks, time-in-market) on the same acted gross
        # series, with the event timestamps for the trades/year annualization. Reported in
        # v2 (non-gating); GATED in profile v3 (see _evaluate_v3_trading_ext).
        if "event_time" in acted.columns:
            ev_times = pd.DatetimeIndex(pd.to_datetime(acted["event_time"]))
        else:
            ev_times = pd.DatetimeIndex(pd.to_datetime(acted.index))
        m["trading_metrics_ext"] = trading_metrics_ext(
            pd.Series(ret_gross, index=ev_times), event_times=ev_times
        )
        m["acted_rule"] = {
            "n_trades": int(len(acted)),
            "act_rate": float(len(acted) / len(kept)),
            "n_events_oos": int(len(kept)),
        }
        m["n_acted_trades"] = int(len(acted))
    if has_size and len(acted):
        # W44 (ADR-0017): keep the unit trading blocks under '*_unit' so the v5 sized
        # view (:func:`_sized_view`) can report unit alongside sized. New keys only —
        # the v1-v4 check paths and notes are unchanged.
        m["cost_sweep_unit"] = m.get("cost_sweep")
        m["oos_trading_unit"] = m.get("oos_trading")
        m["trading_metrics_ext_unit"] = m.get("trading_metrics_ext")
        m["per_year_unit"] = m.get("per_year")
        m["positive_year_fraction_unit"] = m.get("positive_year_fraction")
        m["acted_rule_unit"] = m.get("acted_rule")
    m["killzone_filter"] = {
        "excluded": sorted(excl),
        "source": f"oos:{oos_path}",
        "n_events_oos_total": int(len(oos)),
        "n_events_oos_kept": int(len(kept)),
        "n_acted_kept": int(len(acted)),
        "size_column": bool(has_size),  # W15-a3: sized advisory keys present iff True
        # W19 (ADR-0014): pooled runs price each row at cost_model_pool[symbol][killzone]
        "pooled_cost_model": bool(use_pool),
        "symbols_present": sorted(set(oos["symbol"].astype(str))) if has_symbol else [],
    }
    notes.append(
        "recomputed on the filtered event set: cost_sweep (same grid, per-kz multiplier costs + "
        "per-kz bootstrap CI at the cost_R==1.0 row), per_killzone classification, per_year / "
        "positive_year_fraction, acted_rule / oos_trading, trading_metrics_ext (W40: reported in "
        "v2, gated in v3 — spec docs/research/trading-metrics-spec-2026-12-19.md)"
    )
    return m, notes


def apply_killzone_filter(
    metrics: dict,
    exclude: str | list | None,
    oos_path: str | None = None,
    costs_path: str | None = None,
    fill_prob: float = 1.0,
) -> tuple[dict, list[str]]:
    """W13 entry point: apply ``--exclude-killzones`` to a parsed metrics dict.

    With ``oos_path`` the filtered event set is recomputed exactly from
    ``oos_predictions.parquet`` (:func:`_recompute_from_oos`); otherwise the
    per_killzone/cost_sweep per-kz rows are filtered and re-aggregated
    (:func:`_filter_metrics_rows`). Returns ``(metrics, notes)``.

    W20 (ADR-0015) ``fill_prob``: limit-fill probability EV haircut on the ``--oos``
    recompute path (1.0 = off = byte-identical).
    """
    excl = parse_killzone_list(exclude)
    if oos_path:
        return _recompute_from_oos(metrics, oos_path, excl, costs_path, fill_prob=fill_prob)
    return _filter_metrics_rows(metrics, excl)


def _logged_n_trials(metrics: dict) -> int | None:
    """N = number of searched configs logged in metrics (DSR's ``n_trials``; N=M in matrix mode).

    Priority: ``n_configs_effective`` (new key the eval job writes = matrix size M),
    ``overfit.n_trials`` (documented contract), top-level ``n_trials``, else
    ``dsr_corrected_detail.pooled.n_trials`` (where the eval job logs it today).
    """
    for path in (
        "n_configs_effective",
        "overfit.n_trials",
        "n_trials",
        "dsr_corrected_detail.pooled.n_trials",
    ):
        v, found = _get(metrics, path)
        if found and _is_num(v) and int(v) >= 1:
            return int(v)
    return None


def holm_adjust(results: list, alpha: float = HOLM_ALPHA_DEFAULT) -> list[dict]:
    """Holm step-down adjustment across the experiment matrix (ROUND11_next-phase §4.2).

    ``results``: list of dicts with ``name`` + ``p_value`` (bare floats accepted, named
    ``h0, h1, …``). Returns a NEW list in the ORIGINAL order; each entry gains ``rank``
    (1 = smallest p), ``p_adj`` (Holm-adjusted p, enforced monotone non-decreasing) and
    ``reject`` (``p_adj <= alpha``). Controls the family-wise error rate at ``alpha``
    across the m hypotheses — with M=24 configs and no control, P(>=1 spurious 95%
    pass) = 1 - 0.95^24 ~= 71%.
    """
    entries: list[dict] = []
    for i, r in enumerate(results):
        if isinstance(r, dict):
            name = str(r.get("name", f"h{i}"))
            p = r.get("p_value", 1.0)
        else:
            name, p = f"h{i}", r
        p = float(p) if _is_num(p) else 1.0
        entries.append({"name": name, "p_value": min(max(p, 0.0), 1.0)})
    m = len(entries)
    order = sorted(range(m), key=lambda i: (entries[i]["p_value"], i))
    adj = [1.0] * m
    running = 0.0
    for rank, i in enumerate(order, start=1):
        running = max(running, (m - rank + 1) * entries[i]["p_value"])
        adj[i] = min(1.0, running)
    rank_of = [0] * m
    for rank, i in enumerate(order, start=1):
        rank_of[i] = rank
    return [
        {**e, "rank": rank_of[i], "p_adj": adj[i], "reject": bool(adj[i] <= alpha)}
        for i, e in enumerate(entries)
    ]


def run_p_value(metrics: dict, profile: str = "v2") -> tuple[float, str]:
    """One-sided p-value for "acted expectancy > 0 at the gated cost" (matrix Holm input).

    Priority: explicit ``holm_p_value`` / ``overfit.holm_p_value`` / ``p_value`` in
    metrics.json; else derived from the gated cost_sweep row's bootstrap CI
    (normal approx: SE = (hi-lo)/(2*z_0.975), p = 1 - Phi(exp/SE)). v2/v3/v4 gate at the
    per-killzone realistic-cost row (cost_R == 1.0 multiplier), v1 at the 0.1R row.
    v5 (W44, ADR-0017) reads the SIZED gated row (the sized view's cost_sweep[1.0]).
    No CI -> p = 1.0 (never a pass).
    """
    for path in ("holm_p_value", "overfit.holm_p_value", "p_value"):
        v, found = _get(metrics, path)
        if found and _is_num(v):
            return float(v), path
    if profile == "v5":  # W44 (ADR-0017): p-value on the sized gated row
        metrics, _mode = _sized_view(metrics)
    want = V2_GATE_COST_MULT if profile in ("v2", "v3", "v4", "v5") else GATE_COST_R
    sweep, found = _get(metrics, "cost_sweep")
    if found and isinstance(sweep, list):
        for e in sweep:
            if (
                isinstance(e, dict)
                and _is_num(e.get("cost_R"))
                and abs(float(e["cost_R"]) - want) < 1e-9
            ):
                exp = e.get("expectancy_R")
                ci = e.get("expectancy_ci")
                if (
                    _is_num(exp)
                    and isinstance(ci, list)
                    and len(ci) == 2
                    and _is_num(ci[0])
                    and _is_num(ci[1])
                ):
                    se = (float(ci[1]) - float(ci[0])) / (2.0 * _Z975)
                    if se > 0:
                        z = float(exp) / se
                        p = 0.5 * math.erfc(z / math.sqrt(2.0))  # 1 - Phi(z), one-sided
                        return min(max(p, 0.0), 1.0), f"cost_sweep[{want}R].expectancy_ci"
                return 1.0, f"cost_sweep[{want}R] (no expectancy_ci)"
    return 1.0, "no gated cost_sweep row"


def _evaluate_v2(
    metrics: dict, cost_model: dict | None = None, three_valued: bool = False
) -> list[Check]:
    """Gate v2 — ROUND11_next-phase §5 Tier-1 ("edge found"), pre-registered thresholds.

    See the module docstring for the differences vs v1. Missing key = explicit FAIL.
    ``three_valued=True`` (profile v4, ADR-0016) switches ONLY the W13 per-killzone
    expectancy block (3b) to the three-valued PASS/FAIL/INSUFFICIENT verdict; every
    other check — names, details, thresholds — is byte-identical to v2.
    """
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

    def add(name: str, ok: bool, value: object, detail: str, verdict: str | None = None) -> None:
        checks.append(Check(name, bool(ok), value, detail, verdict=verdict))

    # 0. per-killzone cost model (input for the realistic-cost gate row). W19 (ADR-0014):
    # pooled runs carry a per-SYMBOL model {SYM: {kz: cost_R}} (metrics['cost_model'] =
    # the pool job's merged features_label_summary_POOL.json cost_model, copied by the
    # eval job with --symbol POOL) — the --oos recompute then prices each row at
    # pool[symbol][killzone]; here the coverage check unions the per-symbol killzones.
    pool_map: dict[str, dict[str, float]] = {}
    cmap: dict[str, float] = {}
    src = cost_model if cost_model else cost_model_from_metrics(metrics)
    if src:
        if _is_pooled_cost_model(src):
            pool_map = _pooled_cost_R_map(src)
        else:
            cmap = _cost_R_map(src)
    if not cmap and not pool_map:
        checks.append(
            Check(
                "cost_model",
                False,
                None,
                "missing per-killzone cost model: expected metrics['cost_model'] (features-run "
                "cost_model merged by the eval job; POOLED runs: {SYM: {kz: cost_R}} per ADR-0014, "
                "or a 'cost_model_pool' key) or a --costs JSON file — v2 gates expectancy "
                "at the per-killzone realistic cost (ES: AM 0.112R / PM 0.125R / London 1.2R)",
            )
        )
    else:
        kz_all, kz_found = _get(metrics, "per_killzone")
        covered = set(cmap) if cmap else {kz for m in pool_map.values() for kz in m}
        missing = sorted(k for k in kz_all if k not in covered) if isinstance(kz_all, dict) else []
        add(
            "cost_model_covers_killzones",
            not missing,
            cmap or pool_map,
            (
                f"per-killzone realistic cost_R: {cmap}"
                if cmap
                else f"pooled per-symbol realistic cost_R (ADR-0014): {pool_map}"
            )
            + (f"; MISSING killzones {missing}" if missing else ""),
        )

    # 1. pooled PR-AUC CI lower > pooled base rate (v2 replaces the fixed 0.36 / 0.325)
    base = need("oos_classification.base_rate")
    ci = None
    for p in ("pooled_oos_pr_auc_ci", "oos_classification.pr_auc_ci"):
        v, f = _get(metrics, p)
        if f and isinstance(v, list) and v and _is_num(v[0]):
            ci = v
            break
    if ci is None:
        checks.append(
            Check(
                "pooled_pr_auc_ci",
                False,
                None,
                "missing key 'pooled_oos_pr_auc_ci' / 'oos_classification.pr_auc_ci'",
            )
        )
    elif base is not None and _is_num(base):
        lo = float(ci[0])
        add(
            f"pooled_pr_auc_ci_lower>base({float(base):.4f})",
            lo > float(base),
            lo,
            f"pooled OOS PR-AUC CI lower {lo:.4f} must be > pooled base rate {float(base):.4f} (v2 #1)",
        )

    # 2. per-killzone CI lower > max(0.325, kz base) in >= max(2, 2/3 of kz) killzones
    kz, kz_found = _get(metrics, "per_killzone")
    if not kz_found or not isinstance(kz, dict) or not kz:
        checks.append(
            Check("per_killzone", False, kz, "missing key 'per_killzone' — no per-killzone metrics")
        )
    else:
        n_clear = 0
        parts = []
        for name in sorted(kz):
            lo = need(f"per_killzone.{name}.pr_auc_ci_lower")
            kb, kf = _get(metrics, f"per_killzone.{name}.base_rate")
            thr = max(PR_AUC_CI_LOWER_MIN, float(kb)) if kf and _is_num(kb) else PR_AUC_CI_LOWER_MIN
            clear = bool(_is_num(lo) and float(lo) > thr)
            n_clear += int(clear)
            parts.append(f"{name}: lo={lo} vs >{thr:.3f} {'CLEAR' if clear else 'miss'}")
        need_k = max(V2_KZ_CLEAR_MIN, math.ceil(V2_KZ_CLEAR_FRACTION * len(kz)))
        add(
            f"per_kz_ci_lower>max(0.325,base) in >={need_k}/{len(kz)} kz",
            n_clear >= need_k,
            n_clear,
            "; ".join(parts),
        )

    # 3+4. expectancy at the per-killzone realistic cost (cost_sweep multiplier row 1.0) + n_trades
    sweep, sweep_found = _get(metrics, "cost_sweep")
    row = None
    if sweep_found and isinstance(sweep, list):
        for e in sweep:
            if (
                isinstance(e, dict)
                and _is_num(e.get("cost_R"))
                and abs(float(e["cost_R"]) - V2_GATE_COST_MULT) < 1e-9
            ):
                row = e
                break
    if row is None:
        checks.append(
            Check(
                f"cost_sweep[{V2_GATE_COST_MULT}R per-kz]",
                False,
                None,
                f"missing cost_sweep entry with cost_R={V2_GATE_COST_MULT} — v2 gates at the "
                "per-killzone realistic cost (multiplier 1.0 on cost_model); rerun the eval with "
                "cost_R_by_killzone=cost_model over a grid containing 1.0 (DEFAULT_COST_GRID_R does)",
            )
        )
    else:
        per_kz_note = ""
        if isinstance(row.get("per_killzone"), dict):
            per_kz_note = "; per-kz expectancy at realistic cost: " + ", ".join(
                f"{k}={v.get('expectancy_R')}" for k, v in sorted(row["per_killzone"].items())
            )
        exp = row.get("expectancy_R")
        if not _is_num(exp):
            reason = _unavailable_reason(metrics, "cost_sweep.*.expectancy_R")
            checks.append(
                Check(
                    "cost_sweep@1.0R.expectancy_R",
                    False,
                    exp,
                    "missing key 'cost_sweep[1.0].expectancy_R'"
                    + (f" — {reason}" if reason else ""),
                )
            )
        else:
            add(
                f"expectancy_R@{V2_GATE_COST_MULT}R(per-kz)>={EXPECTANCY_MIN_R}R",
                float(exp) >= EXPECTANCY_MIN_R,
                exp,
                f"acted expectancy at per-kz realistic cost {exp} must be >= {EXPECTANCY_MIN_R}R"
                + per_kz_note,
            )
        lo = row.get("expectancy_ci_lower")
        if lo is None and isinstance(row.get("expectancy_ci"), list) and row["expectancy_ci"]:
            lo = row["expectancy_ci"][0]
        if lo is None:
            reason = _unavailable_reason(metrics, "cost_sweep.*.expectancy_ci_lower")
            checks.append(
                Check(
                    "cost_sweep@1.0R.expectancy_ci_lower>0",
                    False,
                    None,
                    "missing key 'cost_sweep[1.0].expectancy_ci_lower'"
                    + (f" — {reason}" if reason else ""),
                )
            )
        else:
            add(
                "expectancy_ci_lower>0 @per-kz cost",
                _is_num(lo) and float(lo) > 0,
                lo,
                f"expectancy CI lower {lo} at per-kz realistic cost must be > 0",
            )
        nt = row.get("n_trades")
        if nt is None:
            nt = need("oos_trading.n_trades")
        if nt is not None:
            add(
                f"n_trades>={N_TRADES_MIN}",
                _is_num(nt) and int(nt) >= N_TRADES_MIN,
                nt,
                f"n_trades {nt} at realistic cost must be >= {N_TRADES_MIN}",
            )

        # 3b. W13: per-killzone expectancy at the realistic cost — exp >= 0.05R AND
        # ci_lower > 0 per killzone (on the post---exclude-killzones set), with the
        # summary check per_kz_expectancy>=2/3 (>= 2/3 of the killzones present).
        pk = row.get("per_killzone") if isinstance(row.get("per_killzone"), dict) else None
        if not pk:
            checks.append(
                Check(
                    "per_kz_expectancy>=2/3",
                    False,
                    None,
                    "missing per-killzone breakdown on the cost_sweep[1.0] realistic-cost row — "
                    "rerun the eval job with killzone=... (per-kz breakdown in the sweep) or the "
                    "gate with --oos <oos_predictions.parquet> [--exclude-killzones ...]",
                )
            )
        else:
            n_pass = 0
            n_fail = 0
            n_insuff = 0
            insuff_names: list[str] = []
            parts = []
            for name in sorted(pk):
                e = pk[name] if isinstance(pk[name], dict) else {}
                exp_k = e.get("expectancy_R")
                lo_k = e.get("expectancy_ci_lower")
                if lo_k is None and isinstance(e.get("expectancy_ci"), list) and e["expectancy_ci"]:
                    lo_k = e["expectancy_ci"][0]
                ok = (
                    _is_num(exp_k)
                    and float(exp_k) >= EXPECTANCY_MIN_R
                    and _is_num(lo_k)
                    and float(lo_k) > 0
                )
                n_kz = e.get("n_trades")
                # v4 (ADR-0016): three-valued verdict — a killzone with too few acted
                # trades on the filtered OOS set (n_kz < V4_MIN_N_KZ) cannot FAIL the
                # gate; it is INSUFFICIENT (reported, not gating). Missing exp/CI values
                # stay an explicit FAIL, never a pass / never INSUFFICIENT.
                verdict = None
                if (
                    three_valued
                    and _is_num(n_kz)
                    and _is_num(exp_k)
                    and _is_num(lo_k)
                    and int(n_kz) < V4_MIN_N_KZ
                ):
                    verdict = "INSUFFICIENT"
                    n_insuff += 1
                    insuff_names.append(name)
                elif ok:
                    n_pass += 1
                else:
                    n_fail += 1
                if three_valued:
                    parts.append(
                        f"{name}: exp={exp_k} ci_lo={lo_k} n={n_kz} "
                        + (verdict or ("PASS" if ok else "fail"))
                        + ("" if _is_num(lo_k) else " (missing per-kz CI — rerun with --oos)")
                    )
                else:
                    parts.append(
                        f"{name}: exp={exp_k} ci_lo={lo_k} {'PASS' if ok else 'fail'}"
                        + ("" if _is_num(lo_k) else " (missing per-kz CI — rerun with --oos)")
                    )
                detail = (
                    f"{name} at the realistic per-kz cost: expectancy_R {exp_k} must be >= "
                    f"{EXPECTANCY_MIN_R}R and CI lower {lo_k} must be > 0"
                )
                if verdict == "INSUFFICIENT":
                    detail += (
                        f"; verdict=INSUFFICIENT (n_kz={int(n_kz)} < MIN_N_KZ={V4_MIN_N_KZ} on the "
                        "filtered OOS set — too few trades to gate; reported, NOT gating; ADR-0016)"
                    )
                add(
                    f"per_kz_expectancy.{name}@1.0R(exp>={EXPECTANCY_MIN_R}R,ci>0)",
                    ok if verdict is None else True,  # INSUFFICIENT is not gating
                    exp_k,
                    detail,
                    verdict=verdict,
                )
            if three_valued:
                # v4 summary (ADR-0016): #PASS/(#PASS+#FAIL) >= 2/3 AND #PASS >= 1 —
                # INSUFFICIENT killzones are excluded from BOTH terms, so a low-n
                # killzone is "not gating", not "passing" (e.g. 2 kz, PM INSUFFICIENT,
                # AM PASS -> 1/1 = 100% >= 2/3 -> PASS).
                n_gating = n_pass + n_fail
                need_k = max(1, math.ceil(V2_PER_KZ_PASS_FRACTION * n_gating))
                add(
                    "per_kz_expectancy>=2/3",
                    n_pass >= need_k,
                    n_pass,
                    f"per-killzone expectancy at realistic cost (exp>={EXPECTANCY_MIN_R}R AND "
                    f"ci_lower>0), v4 three-valued (ADR-0016): {n_pass} PASS / {n_fail} FAIL / "
                    f"{n_insuff} INSUFFICIENT — INSUFFICIENT excluded from the ratio: "
                    f"{n_pass}/{n_gating} = {(n_pass / n_gating if n_gating else 0.0):.3f} of the "
                    f"gating killzones pass, need >= {need_k} (>= 2/3 of the {n_gating} gating "
                    "killzones, and >= 1 PASS)"
                    + (f"; INSUFFICIENT (not gating): {', '.join(insuff_names)}" if insuff_names else "")
                    + "; " + "; ".join(parts),
                )
            else:
                need_k = max(1, math.ceil(V2_PER_KZ_PASS_FRACTION * len(pk)))
                add(
                    "per_kz_expectancy>=2/3",
                    n_pass >= need_k,
                    n_pass,
                    f"per-killzone expectancy at realistic cost (exp>={EXPECTANCY_MIN_R}R AND "
                    f"ci_lower>0): {n_pass}/{len(pk)} killzones pass, need >= {need_k} "
                    f"(>= 2/3 of the {len(pk)} present after --exclude-killzones); " + "; ".join(parts),
                )

    # 5. PBO (primary bar; the matrix bar PBO_MAX_MATRIX applies in --matrix mode)
    pbo = need_any(["overfit.pbo", "pbo"])
    if pbo is not None:
        add(
            f"pbo<={PBO_MAX:.2f}",
            _is_num(pbo) and float(pbo) <= PBO_MAX,
            pbo,
            f"PBO {pbo} must be <= {PBO_MAX} (primary; matrix bar {PBO_MAX_MATRIX} in --matrix mode)",
        )

    # 6. corrected DSR >= 0.90 with n_trials (N=M) logged
    dsr = need_any(["overfit.dsr_corrected", "dsr_corrected"])
    n_trials = _logged_n_trials(metrics)
    if dsr is not None:
        add(
            f"dsr_corrected>={V2_DSR_MIN:.2f} & N logged",
            _is_num(dsr) and float(dsr) >= V2_DSR_MIN and n_trials is not None,
            dsr,
            f"corrected DSR {dsr} must be >= {V2_DSR_MIN} with n_trials (N=M) logged; logged N={n_trials}",
        )
    if n_trials is None:
        checks.append(
            Check(
                "dsr_n_trials_logged",
                False,
                None,
                "missing n_trials: expected 'n_configs_effective' (eval job writes the matrix "
                "size M) / 'overfit.n_trials' — v2 requires DSR computed with N=M and logged",
            )
        )

    # 7. MCC (fixed label, F4)
    mcc = need("oos_classification.mcc")
    if mcc is not None:
        add(
            f"mcc>={MCC_MIN:.2f}",
            _is_num(mcc) and float(mcc) >= MCC_MIN,
            mcc,
            f"MCC {mcc} must be >= {MCC_MIN}",
        )

    # 8. ECE
    ece = need("oos_classification.ece")
    if ece is not None:
        add(
            f"ece<={ECE_MAX}",
            _is_num(ece) and float(ece) <= ECE_MAX,
            ece,
            f"ECE {ece} must be <= {ECE_MAX}",
        )

    # 9. Brier < brier_base_rate (dynamic base-rate constant, not the fixed 0.2195)
    brier = need("oos_classification.brier")
    bref, bf = _get(metrics, "oos_classification.brier_base_rate")
    if not (bf and _is_num(bref)):
        b, bfound = _get(metrics, "oos_classification.base_rate")
        bref = float(b) * (1.0 - float(b)) if bfound and _is_num(b) else BRIER_MAX
    if brier is not None:
        add(
            "brier<brier_base_rate",
            _is_num(brier) and float(brier) < float(bref),
            brier,
            f"Brier {brier} must be < base-rate constant {float(bref):.4f}",
        )

    # 10. OOS conformal coverage pooled AND per-killzone in [0.85, 0.95]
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
    pcov, pf = _get(metrics, "conformal_coverage_oos_per_killzone")
    if not pf or not isinstance(pcov, dict) or not pcov:
        checks.append(
            Check(
                "conformal_coverage_oos_per_killzone",
                False,
                pcov,
                "missing key 'conformal_coverage_oos_per_killzone' — v2 #9 requires per-killzone "
                "coverage in the band too",
            )
        )
    else:
        lo_c, hi_c = COVERAGE_RANGE
        for name, v in sorted(pcov.items()):
            add(
                f"coverage_per_kz.{name} in [{lo_c},{hi_c}]",
                _is_num(v) and lo_c <= float(v) <= hi_c,
                v,
                f"per-killzone OOS coverage {name} {v} must be in [{lo_c}, {hi_c}]",
            )

    # 11. positive in >= 60% of years (v2; v1 used 0.70)
    pyf, pyf_found = _get(metrics, "positive_year_fraction")
    if not pyf_found or not _is_num(pyf):
        per_year, py_found = _get(metrics, "per_year")
        if py_found and isinstance(per_year, dict) and per_year:
            vals = []
            for _year, rw in per_year.items():
                if isinstance(rw, dict):
                    v = rw.get("expectancy_R", rw.get("cum_R"))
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
            f"positive_year_fraction>={V2_POSITIVE_YEARS_MIN}",
            float(pyf) >= V2_POSITIVE_YEARS_MIN,
            pyf,
            f"positive-year fraction {pyf} must be >= {V2_POSITIVE_YEARS_MIN}",
        )

    # 12. breakeven_cost_R >= 0.20R (top-level, else the cost_sweep[0] row)
    be, bef = _get(metrics, "breakeven_cost_R")
    if not (bef and _is_num(be)):
        be = None
        sweep2, sf = _get(metrics, "cost_sweep")
        if sf and isinstance(sweep2, list):
            for e in sweep2:
                if (
                    isinstance(e, dict)
                    and _is_num(e.get("cost_R"))
                    and abs(float(e["cost_R"])) < 1e-9
                    and _is_num(e.get("breakeven_cost_R"))
                ):
                    be = e["breakeven_cost_R"]
                    break
            if be is None:
                for e in sweep2:
                    if isinstance(e, dict) and _is_num(e.get("breakeven_cost_R")):
                        be = e["breakeven_cost_R"]
                        break
    if be is None:
        checks.append(
            Check(
                "breakeven_cost_R",
                False,
                None,
                "missing key 'breakeven_cost_R' / 'cost_sweep[0].breakeven_cost_R'",
            )
        )
    else:
        add(
            f"breakeven_cost_R>={V2_BREAKEVEN_MIN_R}R",
            float(be) >= V2_BREAKEVEN_MIN_R,
            be,
            f"breakeven cost {be}R must be >= {V2_BREAKEVEN_MIN_R}R (realistic cost ~0.11-0.13R RTH, "
            "~1.2R at 03:00 on ES)",
        )

    # 13. constant_model_folds < 50% of folds (anti-starvation, ROUND11 §5 #12)
    ncf, f1 = _get(metrics, "n_constant_folds")
    nf, f2 = _get(metrics, "n_folds")
    if not (f2 and _is_num(nf)):
        folds, ff = _get(metrics, "folds")
        nf = len(folds) if ff and isinstance(folds, list) else None
    if not (f1 and _is_num(ncf)) or nf is None or float(nf) <= 0:
        checks.append(
            Check(
                "constant_model_folds",
                False,
                None,
                "missing key 'n_constant_folds' / 'n_folds' (or 'folds')",
            )
        )
    else:
        frac = float(ncf) / float(nf)
        add(
            f"constant_model_folds<{V2_CONSTANT_FOLD_MAX:.0%}",
            frac < V2_CONSTANT_FOLD_MAX,
            frac,
            f"constant-model folds {int(ncf)}/{int(nf)} = {frac:.2f} must be < {V2_CONSTANT_FOLD_MAX:.0%}",
        )

    return checks


def _evaluate_v3_trading_ext(metrics: dict) -> list[Check]:
    """Gate v3 — W40 ADDITIVE trading-metric checks on ``metrics["trading_metrics_ext"]``.

    v3 = v2 + these four gating checks (spec
    docs/research/trading-metrics-spec-2026-12-19.md §5). The ext block is emitted by
    the ``--oos`` recompute path (:func:`_recompute_from_oos`) and by the eval job; in
    profile v2 the same block is reported but NOT gated. Missing key / NaN = FAIL.
    """
    checks: list[Check] = []
    ext, found = _get(metrics, "trading_metrics_ext")
    if not found or not isinstance(ext, dict) or not ext:
        reason = _unavailable_reason(metrics, "trading_metrics_ext")
        detail = (
            "missing key 'trading_metrics_ext' — v3 gates the extended trading metrics "
            "(emitted by the --oos recompute path / the eval job; "
            "docs/research/trading-metrics-spec-2026-12-19.md)"
        )
        if reason:
            detail += f" — {reason}"
        checks.append(Check("trading_metrics_ext", False, ext if found else None, detail))
        return checks

    def need(key: str) -> float | None:
        v = ext.get(key)
        if not _is_num(v):
            checks.append(
                Check(
                    f"trading_metrics_ext.{key}",
                    False,
                    v,
                    f"missing/non-numeric key 'trading_metrics_ext.{key}'",
                )
            )
            return None
        return float(v)

    pf = need("profit_factor")
    if pf is not None:
        checks.append(
            Check(
                f"trading_ext.profit_factor>={V3_PROFIT_FACTOR_MIN}",
                pf >= V3_PROFIT_FACTOR_MIN,
                pf,
                f"profit factor {pf} must be >= {V3_PROFIT_FACTOR_MIN} (gross win / gross loss)",
            )
        )
    cm = need("calmar")
    if cm is not None:
        checks.append(
            Check(
                f"trading_ext.calmar>={V3_CALMAR_MIN}",
                cm >= V3_CALMAR_MIN,
                cm,
                f"Calmar {cm} must be >= {V3_CALMAR_MIN} (annualized R return / |max_drawdown_R|)",
            )
        )
    so = need("sortino_annualized")
    if so is not None:
        checks.append(
            Check(
                "trading_ext.sortino_annualized>0",
                so > V3_SORTINO_ANN_MIN,
                so,
                f"annualized Sortino {so} must be > {V3_SORTINO_ANN_MIN} (event-based "
                "annualization: per-trade Sortino * sqrt(trades_per_year))",
            )
        )
    kf = need("kelly_f")
    if kf is not None:
        checks.append(
            Check(
                "trading_ext.kelly_f>0",
                kf > V3_KELLY_MIN,
                kf,
                f"Kelly f* {kf} must be > {V3_KELLY_MIN} (raw p - (1-p)/b, unclipped)",
            )
        )
    return checks


def _load_metrics_file(path: pathlib.Path) -> dict:
    """Load a metrics JSON file, unwrapping the evals/baseline.json form
    (metrics under "metrics" + "unavailable" reasons)."""
    metrics = json.loads(path.read_text())
    if not isinstance(metrics, dict):
        raise ValueError(f"{path} is not a JSON object")
    if (
        "metrics" in metrics
        and isinstance(metrics["metrics"], dict)
        and "oos_classification" not in metrics
    ):
        wrapped = dict(metrics["metrics"])
        wrapped.setdefault("unavailable", metrics.get("unavailable", {}))
        metrics = wrapped
    return metrics


def load_matrix(matrix_path: str) -> tuple[list[tuple[str, str]], float, int | None]:
    """Parse a --matrix file: a JSON list of metrics.json paths (or ``{"path","name"}``
    objects), or an object ``{"runs": [...], "alpha": 0.05, "n_trials": M}``.

    Returns ``(runs, alpha, n_trials)`` where runs = [(path, name), ...]; ``n_trials``
    overrides M = len(runs) when given (M is the matrix size used for the N=M DSR check).
    """
    raw = json.loads(pathlib.Path(matrix_path).read_text())
    alpha = HOLM_ALPHA_DEFAULT
    n_trials = None
    items: list = []
    if isinstance(raw, list):
        items = raw
    elif isinstance(raw, dict):
        items = raw.get("runs") or raw.get("metrics_paths") or []
        if raw.get("alpha") is not None:
            alpha = float(raw["alpha"])
        if raw.get("n_trials") is not None:
            n_trials = int(raw["n_trials"])
    else:
        raise ValueError("matrix file must be a JSON list or an object with a 'runs' list")
    runs: list[tuple[str, str]] = []
    for it in items:
        if isinstance(it, str):
            runs.append((it, pathlib.Path(it).stem))
        elif isinstance(it, dict) and it.get("path"):
            p = str(it["path"])
            runs.append((p, str(it.get("name") or pathlib.Path(p).stem)))
    return runs, alpha, n_trials


def evaluate_matrix(
    matrix_path: str,
    profile: str = "v2",
    alpha: float | None = None,
    costs_path: str | None = None,
    exclude_killzones: str | list | None = None,
    oos_path: str | None = None,
    fill_prob: float = 1.0,
) -> tuple[str, int]:
    """Matrix mode: per-run verdicts + Holm-adjusted family-wise verdict + matrix PBO note.

    For each run in the matrix file the profile gate is evaluated; each run also gets a
    one-sided p-value (:func:`run_p_value`) which :func:`holm_adjust` corrects across
    the whole matrix (family alpha, default 0.05). The family-wise verdict is PASS iff
    at least one run that passes its own gate is Holm-rejected (an edge claim with
    family-wise error control), the matrix PBO note is within its bar, and (v2) every
    run logged n_trials == M.

    Returns ``(report_text, exit_code)``: 0 = family-wise PASS, 1 = FAIL, 2 = unreadable matrix.
    """
    try:
        runs, alpha_f, n_trials_override = load_matrix(matrix_path)
    except (json.JSONDecodeError, OSError, ValueError) as e:
        return f"EVAL GATE MATRIX: cannot parse {matrix_path}: {e}", 2
    if alpha is not None:
        alpha_f = alpha
    if not runs:
        return "EVAL GATE MATRIX: no runs listed in the matrix file", 2
    m_matrix = n_trials_override if n_trials_override is not None else len(runs)
    lines = [
        f"EVAL GATE MATRIX (profile {profile}) — {len(runs)} runs, "
        f"family alpha={alpha_f:.3f}, M={m_matrix}"
    ]
    results: list[dict] = []
    run_rows: list[tuple[str, bool, list[Check], float, str, int | None, float | None]] = []
    for path, name in runs:
        p = pathlib.Path(path)
        if not p.exists():
            lines.append(f"[FAIL] {name}: input not found: {path}")
            results.append({"name": name, "p_value": 1.0})
            run_rows.append((name, False, [], 1.0, "missing input", None, None))
            continue
        try:
            metrics = _load_metrics_file(p)
        except (json.JSONDecodeError, OSError, ValueError) as e:
            lines.append(f"[FAIL] {name}: cannot parse {path}: {e}")
            results.append({"name": name, "p_value": 1.0})
            run_rows.append((name, False, [], 1.0, f"unreadable: {e}", None, None))
            continue
        kz_note = ""
        excl = parse_killzone_list(exclude_killzones)
        if excl or oos_path:
            try:
                metrics, kz_notes = apply_killzone_filter(
                    metrics, excl, oos_path=oos_path, costs_path=costs_path, fill_prob=fill_prob
                )
                kz_note = f"; killzone filter: {kz_notes[0] if kz_notes else ''}"
                if fill_prob != 1.0:
                    kz_note += f"; fill-prob {fill_prob}"
            except (RuntimeError, OSError, ValueError, KeyError) as e:
                lines.append(f"[FAIL] {name}: killzone filter failed: {e}")
                results.append({"name": name, "p_value": 1.0})
                run_rows.append((name, False, [], 1.0, f"killzone filter failed: {e}", None, None))
                continue
        cmap = cost_model_from_metrics(metrics, costs_path)
        checks = evaluate(metrics, profile=profile, cost_model=cmap)
        passed = all(c.ok for c in checks)
        p_val, p_src = run_p_value(metrics, profile)
        n_tr = _logged_n_trials(metrics)
        pbo_v, pbo_f = _get(metrics, "overfit.pbo")
        if not pbo_f:
            pbo_v, pbo_f = _get(metrics, "pbo")
        pbo_val = float(pbo_v) if pbo_f and _is_num(pbo_v) else None
        results.append({"name": name, "p_value": p_val})
        run_rows.append((name, passed, checks, p_val, p_src, n_tr, pbo_val))
        fails = [c.name for c in checks if not c.ok]
        insuff = [c.name for c in checks if c.verdict == "INSUFFICIENT"]
        lines.append(
            f"[{'PASS' if passed else 'FAIL'}] {name}: {len(checks) - len(fails)}/{len(checks)} checks"
            + (f"; failing: {', '.join(fails)}" if fails else "")
            + (f"; INSUFFICIENT (not gating): {', '.join(insuff)}" if insuff else "")
            + f"; p={p_val:.4g} (from {p_src}); logged N={n_tr}; pbo={pbo_val}{kz_note}"
        )
    holm = holm_adjust(results, alpha=alpha_f)
    lines.append("")
    lines.append(f"Holm step-down across the matrix (alpha={alpha_f:.3f}, m={len(holm)}):")
    for h in sorted(holm, key=lambda h: h["rank"]):
        lines.append(
            f"  rank {h['rank']}: {h['name']} p={h['p_value']:.4g} -> p_adj={h['p_adj']:.4g} "
            f"{'REJECT' if h['reject'] else 'accept'}"
        )
    n_reject = sum(1 for h in holm if h["reject"])
    passing_names = {name for name, passed, *_ in run_rows if passed}
    fw_pass = any(h["reject"] and h["name"] in passing_names for h in holm)
    lines.append(
        f"FAMILY-WISE (Holm): {n_reject}/{len(holm)} hypotheses rejected at alpha={alpha_f:.3f}; "
        f"runs passing their own {profile} gate: {sorted(passing_names) or 'none'} -> "
        f"{'PASS' if fw_pass else 'FAIL'} (edge claimed only if a gate-passing run is Holm-rejected)"
    )
    # matrix PBO note (per-run PBO vs the matrix bar; definitive matrix PBO = one
    # pbo_from_returns call over all M configs' block series)
    pbos = [(name, pb) for name, _, _, _, _, _, pb in run_rows if pb is not None]
    if pbos:
        pbo_max = max(pb for _, pb in pbos)
        bar = PBO_MAX if profile == "v1" else PBO_MAX_MATRIX
        pbo_note_ok = pbo_max <= bar
        lines.append(
            f"MATRIX PBO NOTE: per-run PBO {', '.join(f'{n}={pb:.3f}' for n, pb in pbos)}; "
            f"max={pbo_max:.3f} vs matrix bar {bar:.2f} -> {'OK' if pbo_note_ok else 'FAIL'} "
            f"(definitive matrix PBO = one pbo_from_returns call over all M={m_matrix} configs' "
            "block series, with n_trials=M logged)"
        )
    else:
        pbo_note_ok = False
        lines.append("MATRIX PBO NOTE: no run logged overfit.pbo — cannot assess; FAIL")
    # DSR N=M check (v2/v3/v4/v5 only)
    n_ok = True
    if profile in ("v2", "v3", "v4", "v5"):
        bad = [(name, n) for name, _, _, _, _, n, _ in run_rows if n != m_matrix]
        n_ok = not bad
        lines.append(
            f"DSR N=M CHECK: M={m_matrix}; logged n_trials: "
            + ", ".join(f"{name}={n}" for name, _, _, _, _, n, _ in run_rows)
            + f" -> {'OK' if n_ok else 'FAIL ' + str(bad)}"
        )
    else:
        lines.append(
            "DSR N note (v1): logged n_trials per run "
            + str([(name, n) for name, _, _, _, _, n, _ in run_rows])
            + "; N=M enforced only in profile v2/v3/v4/v5"
        )
    verdict = fw_pass and pbo_note_ok and (n_ok if profile in ("v2", "v3", "v4", "v5") else True)
    lines.append(
        f"RESULT: {'PASS' if verdict else 'FAIL'} (family-wise Holm {'PASS' if fw_pass else 'FAIL'}, "
        f"matrix PBO note {'OK' if pbo_note_ok else 'FAIL'}"
        + (f", N=M {'OK' if n_ok else 'FAIL'}" if profile in ("v2", "v4", "v5") else "")
        + ")"
    )
    return "\n".join(lines), (0 if verdict else 1)


def render(
    checks: list[Check], source: str, profile: str = "v1", notes: list[str] | None = None
) -> str:
    titles = {
        "v1": "EVAL GATE (ROUND5 edge gate)",
        "v2": "EVAL GATE v2 (ROUND11_next-phase §5 Tier-1)",
        "v3": "EVAL GATE v3 (v2 + W40 trading metrics — additive, v1/v2 unchanged)",
        "v4": "EVAL GATE v4 (v2 + three-valued per-kz expectancy verdict — ADR-0016)",
        "v5": "EVAL GATE v5 (v4 checks + trading ext on SIZED returns ret_R*size — ADR-0017)",
    }
    title = titles.get(profile, f"EVAL GATE ({profile})")
    lines = [f"{title}, profile {profile} — {source}"]
    for note in notes or []:
        lines.append(f"[note] {note}")
    n_fail = 0
    n_insuff = 0
    for c in checks:
        if c.verdict == "INSUFFICIENT":
            tag = "INSUFFICIENT"  # v4 (ADR-0016): reported, not gating
            n_insuff += 1
        else:
            tag = "PASS" if c.ok else "FAIL"
            if not c.ok:
                n_fail += 1
        val = "" if c.value is None else f" value={c.value}"
        lines.append(f"[{tag}] {c.name}{val} :: {c.detail}")
    n_gating = len(checks) - n_insuff  # v4: RESULT counts only PASS/FAIL checks
    result = (
        f"RESULT: {'PASS' if n_fail == 0 else 'FAIL'} "
        f"({n_gating - n_fail}/{n_gating} checks passed)"
    )
    if n_insuff:
        # v5 inherits v4's three-valued block (ADR-0016); v5 itself is ADR-0017
        adr = "ADR-0017" if profile == "v5" else "ADR-0016"
        result += f"; {n_insuff} INSUFFICIENT reported separately (not gating, {adr})"
    lines.append(result)
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "metrics_json",
        nargs="?",
        default="evals/baseline.json",
        help="path to a run's metrics.json (default: evals/baseline.json; unused with --matrix)",
    )
    ap.add_argument(
        "--profile",
        choices=["v1", "v2", "v3", "v4", "v5"],
        default="v1",
        help="v1 = ROUND5 gate (default, unchanged, for comparability); v2 = ROUND11_next-phase §5 "
        "(per-killzone realistic costs, >=2/3 killzones, DSR>=0.90 with N=M logged); v3 = v2 + "
        "ADDITIVE W40 trading-metric gates on metrics['trading_metrics_ext'] "
        "(profit_factor>=1.5, calmar>=0.3, sortino_annualized>0, kelly_f>0); v4 = v2 with a "
        "THREE-VALUED per-kz expectancy verdict (PASS/FAIL/INSUFFICIENT when n_kz < "
        f"{V4_MIN_N_KZ}, INSUFFICIENT not gating; ADR-0016); v5 = v4 checks + trading ext "
        "re-run on the SIZED rows (cost_sweep_sized / trading_metrics_ext_sized / "
        "per_year_sized on ret_R*size; size absent -> unit) — ADR-0017 — v1/v2/v3/v4 unchanged",
    )
    ap.add_argument(
        "--costs",
        default=None,
        help="per-killzone cost model JSON for v2: plain {kz: cost_R}, a features-run summary "
        "with a 'cost_model' key, or {'cost_R_by_killzone': {...}}; supplements "
        "metrics['cost_model']",
    )
    ap.add_argument(
        "--matrix",
        default=None,
        help="matrix JSON: a list of metrics.json paths (or {'path','name'} objects) or "
        "{'runs': [...], 'alpha': 0.05, 'n_trials': M} — per-run verdicts + Holm family-wise "
        "verdict + matrix PBO note",
    )
    ap.add_argument(
        "--alpha",
        type=float,
        default=None,
        help="family-wise alpha for Holm in --matrix mode (default 0.05)",
    )
    ap.add_argument(
        "--exclude-killzones",
        default="",
        help="W13 (ROUND13): comma-separated killzones to EXCLUDE from the gate — cost "
        "sweep / expectancy / n_trades / positive-year are computed on the filtered event "
        "set (e.g. --exclude-killzones SB_London for the AM/PM-only ES advisor; London is "
        "no-trade on ES at 1.2R realistic cost). Default empty = all killzones",
    )
    ap.add_argument(
        "--oos",
        default=None,
        help="W13: path to runs/<run_id>/artifacts/oos_predictions.parquet — with "
        "--exclude-killzones, recompute cost_sweep (same grid + per-kz CI at the "
        "realistic-cost row), per_killzone, per_year/positive_year_fraction and acted_rule "
        "on the filtered event set from this parquet (lazily imports pandas/numpy + repo "
        "src/; the default path stays pure stdlib). Without --oos the per_killzone dict and "
        "cost_sweep[].per_killzone rows are filtered and re-aggregated instead",
    )
    ap.add_argument(
        "--fill-prob",
        type=float,
        default=1.0,
        help="W20 (ADR-0015, spec B-7): limit-fill probability P in (0, 1] applied on the "
        "--oos recompute path as an EV haircut on the acted retrace/limit entries "
        "(net x P — sbdrl.eval.costs p_fill). Default 1.0 = off = byte-identical.",
    )
    args = ap.parse_args(argv)
    if not (0.0 < args.fill_prob <= 1.0):
        print(f"EVAL GATE: --fill-prob must be in (0, 1], got {args.fill_prob!r}", file=sys.stderr)
        return 2
    if args.matrix:
        text, rc = evaluate_matrix(
            args.matrix,
            profile=args.profile,
            alpha=args.alpha,
            costs_path=args.costs,
            exclude_killzones=args.exclude_killzones,
            oos_path=args.oos,
            fill_prob=args.fill_prob,
        )
        print(text)
        return rc
    path = pathlib.Path(args.metrics_json)
    if not path.exists():
        print(f"EVAL GATE: input not found: {path}", file=sys.stderr)
        return 2
    try:
        metrics = _load_metrics_file(path)
    except (json.JSONDecodeError, OSError, ValueError) as e:
        print(f"EVAL GATE: cannot parse {path}: {e}", file=sys.stderr)
        return 2
    kz_notes: list[str] = []
    exclude = parse_killzone_list(args.exclude_killzones)
    if exclude or args.oos:
        try:
            metrics, kz_notes = apply_killzone_filter(
                metrics, exclude, oos_path=args.oos, costs_path=args.costs, fill_prob=args.fill_prob
            )
        except (RuntimeError, OSError, ValueError, KeyError) as e:
            print(f"EVAL GATE: killzone filter failed: {e}", file=sys.stderr)
            return 2
    cmap = cost_model_from_metrics(metrics, args.costs)
    if args.profile == "v5":  # W44 (ADR-0017): say which rows v5 gates
        _view, mode = _sized_view(metrics)
        if mode == "sized":
            kz_notes.append(
                "profile v5 (ADR-0017): trading blocks gated on SIZED returns ret_R*size — "
                "cost_sweep_sized / oos_trading_sized / trading_metrics_ext_sized / "
                "per_year_sized / positive_year_fraction_sized (unit rows under '*_unit')"
            )
        else:
            kz_notes.append(
                "profile v5 (ADR-0017): no sized recompute present (oos parquet has no 'size' "
                "column) — size treated as 1; v5 gates the UNIT trading rows (== v4 + unit ext)"
            )
    checks = evaluate(metrics, profile=args.profile, cost_model=cmap)
    print(render(checks, str(path), profile=args.profile, notes=kz_notes))
    return 0 if all(c.ok for c in checks) else 1


if __name__ == "__main__":
    sys.exit(main())
