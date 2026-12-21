"""W44 part B — news-conditioning arms on the champion OOS parquet (gate re-runs only).

Builds row-filtered copies of the champion OOS parquet (identical schema: UTC
``event_time`` index + the 12 original columns) and runs the UNCHANGED gate

    scripts/eval_gate.py <champion metrics.json> --profile v2|v4 \
        --exclude-killzones SB_London --oos <arm.parquet>

per arm. Arms (PM = killzone SB_PM only; AM/London rows untouched):

- E1  drop PM rows with a HIGH-IMPACT calendar event within +/-30 min
      (exact mask from news_events.parquet; cross-checked against the shipped
      news_ columns: hi2h & since<=30 / to_next<=30 — all empty for PM);
- E2  drop ALL ``news_fomc_day==1`` PM rows (shipped feature, static FOMC
      calendar 2021-2023);
- E3  keep ONLY fomc-day PM rows (inverse of E2);
- E4  drop PM rows with ANY calendar event within +/-60 min (exact mask);
- E5  (diagnostic-only) drop PM rows on EXTENDED official FOMC statement days
      2017-2026 (the shipped news_fomc_day misses 2017-2020 and 2024-2026).

Writes the arm parquets under --arm-dir and a machine-readable summary JSON
(gate RESULT lines + structured checks via import of scripts/eval_gate.py).

Usage:
    .venv/bin/python docs/analysis/w44-fomc/scripts/w44_fomc_arms.py \
        --repo . --python <venv-python> --oos <champion-oos.parquet> \
        --news-join <oos_news_join.parquet> --events <news_events.parquet> \
        --metrics <champion-metrics.json> --arm-dir <dir> --out-json <arms.json>
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HIGH_IMPACT = {"NFP", "CPI", "PPI", "FOMC", "GDP", "PCE", "RETAIL SALES", "ISM"}

# Official FOMC statement dates 2017-2026 (federalreserve.gov calendars; NY local
# dates, 14:00 ET) — diagnostic-only extended calendar, same list as w44_fomc_diag.py.
FOMC_DATES_EXT: frozenset[str] = frozenset(
    {
        "2017-02-01",
        "2017-03-15",
        "2017-05-03",
        "2017-06-14",
        "2017-07-26",
        "2017-09-20",
        "2017-11-01",
        "2017-12-13",
        "2018-01-31",
        "2018-03-21",
        "2018-05-02",
        "2018-06-13",
        "2018-08-01",
        "2018-09-26",
        "2018-11-08",
        "2018-12-19",
        "2019-01-30",
        "2019-03-20",
        "2019-05-01",
        "2019-06-19",
        "2019-07-31",
        "2019-09-18",
        "2019-10-30",
        "2019-12-11",
        "2020-01-29",
        "2020-04-29",
        "2020-06-10",
        "2020-07-29",
        "2020-09-16",
        "2020-11-05",
        "2020-12-16",
        "2021-01-27",
        "2021-03-17",
        "2021-04-28",
        "2021-06-16",
        "2021-07-28",
        "2021-09-22",
        "2021-11-03",
        "2021-12-15",
        "2022-01-26",
        "2022-03-16",
        "2022-05-04",
        "2022-06-15",
        "2022-07-27",
        "2022-09-21",
        "2022-11-02",
        "2022-12-14",
        "2023-02-01",
        "2023-03-22",
        "2023-05-03",
        "2023-06-14",
        "2023-07-26",
        "2023-09-20",
        "2023-11-01",
        "2023-12-13",
        "2024-01-31",
        "2024-03-20",
        "2024-05-01",
        "2024-06-12",
        "2024-07-31",
        "2024-09-18",
        "2024-11-07",
        "2024-12-18",
        "2025-01-29",
        "2025-03-19",
        "2025-05-07",
        "2025-06-18",
        "2025-07-30",
        "2025-09-17",
        "2025-10-29",
        "2025-12-10",
        "2026-01-28",
        "2026-03-18",
        "2026-04-29",
        "2026-06-17",
        "2026-07-29",
        "2026-09-16",
        "2026-10-28",
        "2026-12-09",
    }
)


def load_gate_module(repo: Path):
    spec = importlib.util.spec_from_file_location("eval_gate", repo / "scripts" / "eval_gate.py")
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(repo / "src"))
    sys.modules["eval_gate"] = mod  # dataclass processing needs the module registered
    spec.loader.exec_module(mod)
    return mod


def raw_event_masks(df: pd.DataFrame, ev: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Exact +/-30min high-impact and +/-60min any-event masks from the calendar."""
    ev_times = pd.DatetimeIndex(pd.to_datetime(ev.index, utc=True)).to_numpy()
    ev_hi = ev["news"].astype(str).str.upper().isin(HIGH_IMPACT).to_numpy()
    t = df["event_time"].to_numpy()
    j = np.searchsorted(ev_times, t)
    hi30 = np.zeros(len(df), bool)
    any60 = np.zeros(len(df), bool)
    for i, ti in enumerate(t):
        for k in (j[i] - 1, j[i]):
            if 0 <= k < len(ev_times):
                dt = abs((ev_times[k] - ti) / np.timedelta64(1, "m"))
                if dt <= 60:
                    any60[i] = True
                    if ev_hi[k] and dt <= 30:
                        hi30[i] = True
    return hi30, any60


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--python", required=True, help="venv python with pandas/numpy")
    ap.add_argument("--oos", required=True)
    ap.add_argument("--news-join", required=True)
    ap.add_argument("--events", required=True)
    ap.add_argument("--metrics", required=True)
    ap.add_argument("--arm-dir", required=True)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    repo = Path(args.repo).resolve()
    arm_dir = Path(args.arm_dir)
    arm_dir.mkdir(parents=True, exist_ok=True)

    oos = pd.read_parquet(args.oos)  # keep original index (event_time) + 12 cols
    oos_flat = oos.reset_index()
    if "event_time" not in oos_flat.columns:
        oos_flat = oos_flat.rename(columns={oos_flat.columns[0]: "event_time"})
    oos_flat["event_time"] = pd.to_datetime(oos_flat["event_time"], utc=True)
    news = pd.read_parquet(args.news_join)
    news["event_time"] = pd.to_datetime(news["event_time"], utc=True)
    df = oos_flat.merge(news, on=["event_time", "symbol"], how="left", validate="1:1")
    ev = pd.read_parquet(args.events)

    hi30, any60 = raw_event_masks(df, ev)
    ny = df["event_time"].dt.tz_convert("America/New_York")
    fomc_ext = ny.dt.strftime("%Y-%m-%d").isin(FOMC_DATES_EXT).to_numpy()
    pm = (df["killzone"].astype(str) == "SB_PM").to_numpy()
    # shipped-feature cross-check masks (what the model actually saw)
    hi30_feat = (
        (df["news_high_impact_within_2h"] == 1) & (df["news_minutes_since_last_event"] <= 30)
    ) | (df["news_minutes_to_next_event"] <= 30)
    any60_feat = (df["news_minutes_since_last_event"] <= 60) | (
        df["news_minutes_to_next_event"] <= 60
    )

    drop = {
        "E1_pm_hi_ev_pm30": pm & hi30,
        "E1_pm_hi_ev_pm30_feat": pm & hi30_feat.to_numpy(),
        "E2_pm_fomc_day": pm & (df["news_fomc_day"] == 1).to_numpy(),
        "E3_pm_not_fomc_day": pm & (df["news_fomc_day"] == 0).to_numpy(),
        "E4_pm_any_ev_pm60": pm & any60,
        "E4_pm_any_ev_pm60_feat": pm & any60_feat.to_numpy(),
        "E5_pm_fomc_day_ext": pm & fomc_ext,
    }
    arms = {}
    for name, mask in drop.items():
        keep = ~np.asarray(mask)
        arm = oos.iloc[np.flatnonzero(keep)]
        path = arm_dir / f"{name}.parquet"
        arm.to_parquet(path)
        arms[name] = {
            "parquet": str(path),
            "n_dropped_rows": int(np.asarray(mask).sum()),
            "n_dropped_acted": int((np.asarray(mask) & df["act"].to_numpy()).sum()),
            "n_kept": int(keep.sum()),
            "n_acted_kept": int((keep & df["act"].to_numpy()).sum()),
        }
    baseline_path = arm_dir / "BASE.parquet"
    oos.to_parquet(baseline_path)
    arms["BASE"] = {
        "parquet": str(baseline_path),
        "n_dropped_rows": 0,
        "n_dropped_acted": 0,
        "n_kept": int(len(oos)),
        "n_acted_kept": int(oos["act"].sum()),
    }

    metrics_text = Path(args.metrics).read_text()
    gate = load_gate_module(repo)

    results: dict = {"arms": arms, "gate_runs": {}}
    for name in ("BASE", *drop.keys()):
        results["gate_runs"][name] = {}
        for profile in ("v2", "v4"):
            cmd = [
                args.python,
                str(repo / "scripts" / "eval_gate.py"),
                args.metrics,
                "--profile",
                profile,
                "--exclude-killzones",
                "SB_London",
                "--oos",
                arms[name]["parquet"],
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, cwd=repo)
            out = proc.stdout + proc.stderr
            result_line = next((ln for ln in out.splitlines() if ln.startswith("RESULT:")), "")
            # structured recompute through the gate's own functions
            m2, _notes = gate.apply_killzone_filter(
                json.loads(metrics_text), ["SB_London"], oos_path=arms[name]["parquet"]
            )
            checks = gate.evaluate(m2, profile=profile)
            row10 = next(r for r in m2["cost_sweep"] if abs(float(r["cost_R"]) - 1.0) < 1e-9)
            pk = row10.get("per_killzone", {})
            results["gate_runs"][name][profile] = {
                "exit_code": proc.returncode,
                "result_line": result_line,
                "n_pass": sum(1 for c in checks if c.ok and c.verdict != "INSUFFICIENT"),
                "n_fail": sum(1 for c in checks if not c.ok),
                "n_insufficient": sum(1 for c in checks if c.verdict == "INSUFFICIENT"),
                "fails": [c.name for c in checks if not c.ok],
                "insufficient": [c.name for c in checks if c.verdict == "INSUFFICIENT"],
                "n_trades": m2.get("acted_rule", {}).get("n_trades"),
                "pooled_expectancy_R": row10.get("expectancy_R"),
                "pooled_ci_lo": row10.get("expectancy_ci_lower"),
                "per_kz_1R": {
                    k: {
                        "n_trades": v.get("n_trades"),
                        "expectancy_R": v.get("expectancy_R"),
                        "ci_lo": v.get("expectancy_ci_lower"),
                    }
                    for k, v in pk.items()
                },
            }
            print(f"{name} {profile}: exit={proc.returncode} {result_line}")
            print(
                f"   n_trades={results['gate_runs'][name][profile]['n_trades']} "
                f"pooled expR={row10.get('expectancy_R'):+.4f} ci_lo={row10.get('expectancy_ci_lower'):+.4f} "
                f"per_kz={ {k: (v.get('n_trades'), round(v.get('expectancy_R', float('nan')), 3), round(v.get('expectancy_ci_lower', float('nan')), 3)) for k, v in pk.items()} }"
            )

    Path(args.out_json).write_text(json.dumps(results, indent=2, default=str))
    print(f"\nwrote {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
