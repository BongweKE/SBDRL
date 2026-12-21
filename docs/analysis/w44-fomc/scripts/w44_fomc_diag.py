"""W44 part B — FOMC/news conditioning diagnostics on the champion OOS parquet.

Reads the champion OOS parquet (index = event_time UTC, cols y/proba_*/act/.../
killzone/symbol), joins the 19 ``news_`` columns from the pool features parquet
(extracted at the OOS event keys on Modal; see w44-fomc.md §0) plus the raw
``news_events.parquet`` calendar, and computes:

- PM acted-trade expectancy R by ``news_fomc_day`` / ``news_high_impact_within_2h`` /
  ``news_minutes_to_next_event`` / ``news_minutes_since_last_event`` buckets
  (<30 / 30-120 / >120 min, 10080 = no event in horizon), with day-block bootstrap
  CIs (``sbdrl.eval.metrics.expectancy_ci_by_day``, same seed/alpha as the gate);
  AM as control;
- PM per-day-of-week and per-month expectancy;
- a diagnostic-only EXTENDED FOMC calendar (official federalreserve.gov statement
  dates 2017-2026 — the shipped ``news_fomc_day`` static calendar covers 2021-2023
  only, see src/sbdrl/features/news.py FOMC_ANNOUNCE_DATES_NY) as a sensitivity.

Net per acted event = ret_R - cost_model_pool[symbol][killzone].cost_R * |pos|
(exactly what scripts/eval_gate.py --oos recomputes at the cost_R==1.0 multiplier
row of the pooled cost sweep).

Usage:
    .venv/bin/python docs/analysis/w44-fomc/scripts/w44_fomc_diag.py \
        --oos <champion-oos.parquet> --news-join <oos_news_join.parquet> \
        --events <news_events.parquet> --metrics <champion-metrics.json> \
        --out-json <diag.json>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO / "src"))

from sbdrl.eval.metrics import expectancy_ci_by_day  # noqa: E402

# Official FOMC statement dates (America/New_York local dates, 14:00 ET release),
# federalreserve.gov FOMC calendars 2017-2026 (scheduled meetings only; the 2020
# emergency March 3/15/23 sessions are excluded — no scheduled statement day-2).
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

HIGH_IMPACT = {"NFP", "CPI", "PPI", "FOMC", "GDP", "PCE", "RETAIL SALES", "ISM"}
HORIZON = 10080.0  # NEWS_HORIZON_MIN cap


def min_bucket(m: pd.Series) -> pd.Series:
    """<30 / 30-120 / >120(=incl. horizon cap 'none') minutes buckets."""
    return pd.cut(m.astype(float), [0, 30, 120, HORIZON], labels=["<=30", "30-120", ">120/none"])


def net_series(df: pd.DataFrame, pool: dict) -> pd.Series:
    """Net R per acted event at the pooled realistic cost (gate 1.0R multiplier)."""
    cost = pd.Series(
        [pool[s][k]["cost_R"] for s, k in zip(df["symbol"], df["killzone"], strict=True)],
        index=df.index,
    )
    return df["ret_R"].astype(float) - cost * df["pos"].abs().astype(float)


def bucket_table(sub: pd.DataFrame, key: pd.Series, pool: dict) -> list[dict]:
    """Expectancy + day-bootstrap CI of acted PM/AM trades per bucket of ``key``."""
    out = []
    acted = sub[sub["act"].astype(bool)]
    for b in key.cat.categories if hasattr(key, "cat") else sorted(key.unique()):
        m = (key == b).to_numpy()
        a = acted[acted.index.isin(sub.index[m])]
        row = {"bucket": str(b), "n_events": int(m.sum()), "n_acted": int(len(a))}
        if len(a) >= 2:
            strat = net_series(a, pool).set_axis(pd.DatetimeIndex(a["event_time"]))
            lo, hi = expectancy_ci_by_day(pd.DatetimeIndex(a["event_time"]), strat)
            row.update(
                {
                    "expectancy_R": float(strat.mean()),
                    "cum_R": float(strat.sum()),
                    "ci_lo": float(lo),
                    "ci_hi": float(hi),
                    "hit_rate": float((a["y"] == 1).mean()),
                }
            )
        out.append(row)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--oos", required=True)
    ap.add_argument("--news-join", required=True)
    ap.add_argument("--events", required=True)
    ap.add_argument("--metrics", required=True)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    oos = pd.read_parquet(args.oos).reset_index()
    if "event_time" not in oos.columns:
        oos = oos.rename(columns={oos.columns[0]: "event_time"})
    oos["event_time"] = pd.to_datetime(oos["event_time"], utc=True)
    news = pd.read_parquet(args.news_join)
    news["event_time"] = pd.to_datetime(news["event_time"], utc=True)
    df = oos.merge(news, on=["event_time", "symbol"], how="left", validate="1:1")
    assert df["news_fomc_day"].notna().all(), "news join incomplete"

    metrics = json.loads(Path(args.metrics).read_text())
    pool = metrics["cost_model"]  # pooled {SYM: {kz: {cost_R,...}}}

    df["ny"] = df["event_time"].dt.tz_convert("America/New_York")
    df["dow"] = df["ny"].dt.day_name()
    df["month"] = df["ny"].dt.month
    df["year"] = df["ny"].dt.year
    df["fomc_day_ext"] = df["ny"].dt.strftime("%Y-%m-%d").isin(FOMC_DATES_EXT).astype(int)

    # exact +/-window masks from the raw calendar (all events are 08:30 NY NFP/CPI/PPI)
    ev = pd.read_parquet(args.events)
    ev.index = pd.DatetimeIndex(pd.to_datetime(ev.index, utc=True))
    ev_times = ev.index.to_numpy()
    ev_hi = ev["news"].astype(str).str.upper().isin(HIGH_IMPACT).to_numpy()
    t = df["event_time"].to_numpy()
    j = np.searchsorted(ev_times, t)
    near_hi_30 = np.zeros(len(df), bool)
    near_any_60 = np.zeros(len(df), bool)
    for i, ti in enumerate(t):
        for k in (j[i] - 1, j[i]):
            if 0 <= k < len(ev_times):
                dt = abs((ev_times[k] - ti) / np.timedelta64(1, "m"))
                if dt <= 60:
                    near_any_60[i] = True
                    if ev_hi[k] and dt <= 30:
                        near_hi_30[i] = True
    df["ev_hi_pm30"] = near_hi_30
    df["ev_any_pm60"] = near_any_60

    res: dict = {
        "n_oos": int(len(df)),
        "news_cols": [c for c in news.columns if c.startswith("news_")],
    }
    for kz in ("SB_PM", "SB_AM"):
        sub = df[df["killzone"] == kz]
        res[f"{kz}_n_events"] = int(len(sub))
        res[f"{kz}_n_acted"] = int(sub["act"].sum())
        res[f"{kz}_buckets"] = {
            "fomc_day": bucket_table(sub, sub["news_fomc_day"], pool),
            "fomc_day_ext": bucket_table(sub, sub["fomc_day_ext"], pool),
            "hi2h": bucket_table(sub, sub["news_high_impact_within_2h"], pool),
            "min_to_next": bucket_table(sub, min_bucket(sub["news_minutes_to_next_event"]), pool),
            "min_since": bucket_table(sub, min_bucket(sub["news_minutes_since_last_event"]), pool),
            "ev_hi_pm30_raw": bucket_table(
                sub, pd.Series(sub["ev_hi_pm30"], index=sub.index), pool
            ),
            "ev_any_pm60_raw": bucket_table(
                sub, pd.Series(sub["ev_any_pm60"], index=sub.index), pool
            ),
        }
        if kz == "SB_PM":
            res["pm_by_dow"] = bucket_table_plain(sub, "dow", pool)
            res["pm_by_month"] = bucket_table_plain(sub, "month", pool)
            res["pm_by_year"] = bucket_table_plain(sub, "year", pool)
            res["pm_fomc_day_by_year"] = (
                sub.groupby("year")["news_fomc_day"].agg(["sum", "count"]).to_dict("index")
            )
            res["pm_acted_fomc_rows"] = (
                sub[sub["act"] & (sub["news_fomc_day"] == 1)][
                    ["event_time", "symbol", "y", "ret_R", "pos", "dow", "year"]
                ]
                .astype(str)
                .to_dict("records")
            )

    Path(args.out_json).write_text(json.dumps(res, indent=2, default=str))
    # ---- printed tables ----
    print(f"OOS rows {len(df)}  news_ cols joined: {len(res['news_cols'])}")
    for kz in ("SB_PM", "SB_AM"):
        print(f"\n=== {kz}: {res[kz + '_n_events']} events, {res[kz + '_n_acted']} acted ===")
        for bname, rows in res[f"{kz}_buckets"].items():
            print(f"-- {bname}")
            for r in rows:
                ci = f" ci=[{r['ci_lo']:+.3f},{r['ci_hi']:+.3f}]" if "ci_lo" in r else ""
                exp = f" expR={r['expectancy_R']:+.3f}" if "expectancy_R" in r else ""
                print(
                    f"   {r['bucket']:>12}: n_ev={r['n_events']:>4} n_act={r['n_acted']:>3}"
                    f"{exp}{ci}"
                )
    print("\n=== PM by dow ===")
    for r in res["pm_by_dow"]:
        print(
            f"  {r['bucket']:>9}: n_ev={r['n_events']:>3} n_act={r['n_acted']:>3} expR={r.get('expectancy_R', float('nan')):+.3f} ci=[{r.get('ci_lo', float('nan')):+.3f},{r.get('ci_hi', float('nan')):+.3f}]"
        )
    print("\n=== PM by month ===")
    for r in res["pm_by_month"]:
        print(
            f"  {r['bucket']:>9}: n_ev={r['n_events']:>3} n_act={r['n_acted']:>3} expR={r.get('expectancy_R', float('nan')):+.3f} ci=[{r.get('ci_lo', float('nan')):+.3f},{r.get('ci_hi', float('nan')):+.3f}]"
        )
    print("\n=== PM by year ===")
    for r in res["pm_by_year"]:
        print(
            f"  {r['bucket']:>9}: n_ev={r['n_events']:>3} n_act={r['n_acted']:>3} expR={r.get('expectancy_R', float('nan')):+.3f} ci=[{r.get('ci_lo', float('nan')):+.3f},{r.get('ci_hi', float('nan')):+.3f}]"
        )
    return 0


def bucket_table_plain(sub: pd.DataFrame, col: str, pool: dict) -> list[dict]:
    out = []
    acted = sub[sub["act"].astype(bool)]
    for b in sorted(sub[col].unique()):
        m = sub[col] == b
        a = acted[acted.index.isin(sub.index[m.to_numpy()])]
        row = {"bucket": str(b), "n_events": int(m.sum()), "n_acted": int(len(a))}
        if len(a) >= 2:
            strat = net_series(a, pool).set_axis(pd.DatetimeIndex(a["event_time"]))
            lo, hi = expectancy_ci_by_day(pd.DatetimeIndex(a["event_time"]), strat)
            row.update(
                {
                    "expectancy_R": float(strat.mean()),
                    "cum_R": float(strat.sum()),
                    "ci_lo": float(lo),
                    "ci_hi": float(hi),
                }
            )
        out.append(row)
    return out


if __name__ == "__main__":
    raise SystemExit(main())
