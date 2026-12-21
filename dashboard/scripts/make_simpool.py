#!/usr/bin/env python3
"""W47 in-pool OOS showcase simulation: the champion 5sym pool model on its own
out-of-sample event set, simulated as a $10,000 compounding account.

What it does
------------
1. Loads the champion OOS parquet (pool-w37-5sym-shrink-mon-s15-375a56f-20261218-212115;
   the local copy is the W46 P6 control `pool-w46-p6-ctrl-a5ab2e3-20261221-171124-oos.parquet`,
   which reproduces the champion metrics — verify with:
     python scripts/eval_gate.py <metrics.json> --profile v4 \
         --exclude-killzones SB_London --oos <oos.parquet>   # -> 19/20 (only n_trades<300 fails)
   ) and the run metrics.json (for the pooled per-(symbol,killzone) cost model and the
   acted rule).
2. Reconstructs the acted set exactly as the gate does: killzones except SB_London
   (W13 no-trade), acted = the parquet's `act`/`act_primary` flag, i.e. the tuned rule
   "conformal singleton {win} AND p_cal >= p_thresh" (p_thresh=0.5, pooled Mondrian).
   Per trade: ret_R (gross, R units), cost_R = cost_model_pool[symbol][killzone],
   event_time (UTC), killzone, symbol, p_cal = proba_cal. The parquet carries no
   MAE/MFE columns (flagged in the output as mae_mfe_available=false).
3. Simulates equity0 = $10,000, fixed-fraction risk f in {0.005, 0.01} per acted trade,
   compounded in event-time order:
       pnl_$ = f * equity * (ret_R - cost_R)      (cost_R is in R units)
   and emits: per-trade ledger, daily (NY-date) equity curve, breakdown tables
   (year / calendar month / week-of-month / day-of-week / month-of-year / killzone /
   symbol / p_cal bucket), setups-per-month calendar, and risk metrics per f
   (final equity, CAGR, maxDD, daily Sharpe/Sortino, profit factor, Kelly f*).
4. Writes dashboard/public/data/simpool.json (schema: dashboard/lib/simpool.ts).

Run (from the repo root, with the main checkout's venv):

    .venv/bin/python dashboard/scripts/make_simpool.py

Env overrides: SBDRL_POOL_OOS, SBDRL_POOL_METRICS, SBDRL_SIMPOOL_OUT.
"""
from __future__ import annotations

import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
OOS_PATH = Path(os.environ.get("SBDRL_POOL_OOS", "/home/pro-g/w46-alpha-wt/runs/pool-w46-p6-ctrl-a5ab2e3-20261221-171124-oos.parquet"))
METRICS_PATH = Path(os.environ.get("SBDRL_POOL_METRICS", "/home/pro-g/w46-alpha-wt/runs/pool-w46-p6-ctrl-a5ab2e3-20261221-171124-metrics.json"))
OUT_JSON = Path(os.environ.get("SBDRL_SIMPOOL_OUT", str(REPO / "dashboard" / "public" / "data" / "simpool.json")))

CHAMPION_RUN = "pool-w37-5sym-shrink-mon-s15-375a56f-20261218-212115"
CHAMPION_EXP = "pool-w37-5sym-shrink-mon-s15"
PARQUET_PROVENANCE = f"{OOS_PATH.name} (W46 P6 control copy of the champion OOS parquet — gate v4 --exclude-killzones SB_London reproduces 19/20 on it)"
EXCLUDED_KILLZONES = ["SB_London"]  # W13: London no-trade; matches the gate command
ACCOUNT_START = 10000.0
RISKS = [0.005, 0.01]
NY_TZ = "America/New_York"
PCAL_EDGES = [0.5, 0.6, 0.7, 0.8, 0.9, 1.01]


def r6(x):
    if isinstance(x, float):
        return round(x, 6)
    if isinstance(x, dict):
        return {k: r6(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [r6(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return round(float(x), 6)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return x


def load_events() -> pd.DataFrame:
    df = pd.read_parquet(OOS_PATH)
    df.index = pd.to_datetime(df.index, utc=True)
    df = df.rename_axis("event_time").reset_index()
    df["event_time"] = pd.to_datetime(df["event_time"], utc=True)
    df["killzone"] = df["killzone"].astype(str)
    df["symbol"] = df["symbol"].astype(str)
    df["p_cal"] = df["proba_cal"].astype(float)
    df["acted"] = df["act_primary"].astype(bool) if "act_primary" in df else df["act"].astype(bool)
    return df.sort_values("event_time").reset_index(drop=True)


def simulate(trades: pd.DataFrame, risk_frac: float) -> dict:
    """Compound ACCOUNT_START at risk_frac per acted trade; pnl = f*equity*(ret_R-cost_R)."""
    equity = ACCOUNT_START
    rows = []
    eq_path = [equity]
    times = [trades["event_time"].iloc[0]]
    for _, t in trades.iterrows():
        net_R = float(t["ret_R"]) - float(t["cost_R"])
        pnl = risk_frac * equity * net_R
        equity += pnl
        rows.append({"pnl": pnl, "equity_after": equity, "net_R": net_R})
        eq_path.append(equity)
        times.append(t["event_time"])
    out = pd.DataFrame(rows, index=trades.index)
    eq = np.asarray(eq_path)
    # daily equity curve on NY dates: apply each day's trades in time order, then
    # forward-fill over calendar days from first to last trade date
    ny = pd.DatetimeIndex(trades["event_time"].dt.tz_convert(NY_TZ))
    df_day = pd.DataFrame({"date": ny.date, "pnl": out["pnl"].to_numpy()})
    daily_pnl = df_day.groupby("date")["pnl"].sum().sort_index()
    all_days = pd.date_range(daily_pnl.index.min(), daily_pnl.index.max(), freq="D")
    daily_pnl = daily_pnl.reindex(all_days.date, fill_value=0.0)
    daily_eq = ACCOUNT_START + daily_pnl.cumsum()
    equity_curve = [{"d": str(d), "equity": round(float(v), 2)} for d, v in daily_eq.items()]
    # risk metrics
    peak = np.maximum.accumulate(eq)
    max_dd_usd = float(np.min(eq - peak))
    span_days = max((times[-1] - times[0]).total_seconds() / 86400.0, 1.0)
    cagr = float((eq[-1] / ACCOUNT_START) ** (365.25 / span_days) - 1.0) if eq[-1] > 0 else None
    rets_daily = daily_eq.pct_change().dropna().to_numpy(dtype=float)
    sharpe = float(np.mean(rets_daily) / np.std(rets_daily, ddof=1) * np.sqrt(252)) if len(rets_daily) > 1 and np.std(rets_daily, ddof=1) > 0 else None
    downside = np.minimum(rets_daily, 0.0)
    dd = float(np.sqrt(np.mean(downside**2)))
    sortino = float(np.mean(rets_daily) / dd * np.sqrt(252)) if dd > 0 else None
    net_R = out["net_R"].to_numpy(dtype=float)
    wins = net_R[net_R > 0]
    losses = net_R[net_R < 0]
    profit_factor = float(wins.sum() / abs(losses.sum())) if len(losses) and losses.sum() != 0 else (None if not len(wins) else None)
    win_rate = float((net_R > 0).mean()) if len(net_R) else None
    kelly = None
    if len(wins) and len(losses) and win_rate is not None:
        b = float(wins.mean() / abs(losses.mean()))
        kelly = float(win_rate - (1.0 - win_rate) / b) if b > 0 else None
    return {
        "risk_fraction": risk_frac,
        "final_equity": float(eq[-1]),
        "total_return_pct": float((eq[-1] / ACCOUNT_START - 1.0) * 100.0),
        "cagr": cagr,
        "max_dd_usd": max_dd_usd,
        "max_dd_pct": float(abs(max_dd_usd) / ACCOUNT_START * 100.0),
        "max_dd_pct_peak": float(abs(max_dd_usd) / float(peak[np.argmin(eq - peak)]) * 100.0),
        "sharpe_daily": sharpe,
        "sortino_daily": sortino,
        "profit_factor": profit_factor,
        "kelly_f": kelly,
        "n_trades": int(len(trades)),
        "win_rate": win_rate,
        "expectancy_R_net": float(net_R.mean()) if len(net_R) else None,
        "total_R_net": float(net_R.sum()) if len(net_R) else 0.0,
        "span_days": span_days,
        "equity_curve": equity_curve,
        "_pnl": out["pnl"],
        "_net_R": out["net_R"],
    }


def breakdown(trades: pd.DataFrame, key: pd.Series, keys_order=None) -> list:
    rows = []
    groups = trades.groupby(key) if keys_order is None else [(k, trades[key == k]) for k in keys_order]
    for k, g in groups:
        net = g["_net_R"].to_numpy(dtype=float)
        gross = g["ret_R"].to_numpy(dtype=float)
        rows.append({
            "key": str(k),
            "n": int(len(g)),
            "win_rate": float((net > 0).mean()) if len(net) else None,
            "expectancy_R_net": float(net.mean()) if len(net) else None,
            "expectancy_R_gross": float(gross.mean()) if len(gross) else None,
            "pnl_005": float(g["_pnl_005"].sum()),
            "pnl_01": float(g["_pnl_01"].sum()),
        })
    return rows


def main() -> int:
    gen = datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")
    metrics = json.loads(METRICS_PATH.read_text())
    cost_pool = metrics["cost_model_pooled"]  # {symbol: {killzone: cost_R}}

    df = load_events()
    kept = df[~df["killzone"].isin(EXCLUDED_KILLZONES)].copy()
    for sym_kz, grp in kept.groupby(["symbol", "killzone"]):
        kept.loc[grp.index, "cost_R"] = float(cost_pool[sym_kz[0]][sym_kz[1]])
    acted = kept[kept["acted"]].copy()
    if len(acted) == 0:
        print("no acted trades — aborting", file=sys.stderr)
        return 2

    # simulate both risk fractions on the same time-ordered acted set
    sims = {f: simulate(acted, f) for f in RISKS}
    for f in RISKS:
        acted[f"_pnl_{f}"] = sims[f]["_pnl"].to_numpy()
        acted["_net_R"] = sims[RISKS[0]]["_net_R"].to_numpy()  # net_R is risk-independent
    acted["_pnl_005"] = acted["_pnl_0.005"]
    acted["_pnl_01"] = acted["_pnl_0.01"]

    ny = pd.DatetimeIndex(acted["event_time"].dt.tz_convert(NY_TZ))
    pcal_labels = [f"{PCAL_EDGES[i]:.2f}-{PCAL_EDGES[i+1]:.2f}" if PCAL_EDGES[i+1] <= 1.0 else f"{PCAL_EDGES[i]:.2f}+" for i in range(len(PCAL_EDGES) - 1)]
    pcal_cat = pd.cut(acted["p_cal"], bins=PCAL_EDGES, labels=pcal_labels, right=False)

    breakdowns = {
        "by_year": breakdown(acted, pd.Series(ny.year, index=acted.index)),
        "by_month": breakdown(acted, pd.Series([f"{d.year:04d}-{d.month:02d}" for d in ny], index=acted.index)),
        "by_week_of_month": breakdown(acted, pd.Series((ny.day - 1) // 7 + 1, index=acted.index), [1, 2, 3, 4, 5]),
        "by_dow": breakdown(acted, pd.Series(ny.day_of_week, index=acted.index), list(range(7))),
        "by_month_of_year": breakdown(acted, pd.Series(ny.month, index=acted.index), list(range(1, 13))),
        "by_kz": breakdown(acted, acted["killzone"]),
        "by_symbol": breakdown(acted, acted["symbol"]),
        "by_pcal": breakdown(acted, pcal_cat.astype(str)),
    }

    cal = kept.copy()
    cal["ny"] = pd.DatetimeIndex(cal["event_time"].dt.tz_convert(NY_TZ))
    events_per_year_month = []
    for (y, m), g in cal.groupby([cal["ny"].dt.year, cal["ny"].dt.month]):
        events_per_year_month.append({
            "year": int(y), "month": int(m), "n": int(len(g)),
            "n_am": int((g["killzone"] == "SB_AM").sum()),
            "n_pm": int((g["killzone"] == "SB_PM").sum()),
            "n_acted": int(g["acted"].sum()),
        })
    events_per_year_month.sort(key=lambda r: (r["year"], r["month"]))

    ledger = []
    for i, t in acted.iterrows():
        ledger.append({
            "event_time": t["event_time"].isoformat(),
            "symbol": t["symbol"], "killzone": t["killzone"],
            "p_cal": round(float(t["p_cal"]), 6),
            "direction": int(t["pos"]),
            "ret_R": round(float(t["ret_R"]), 6),
            "cost_R": round(float(t["cost_R"]), 6),
            "net_R": round(float(t["_net_R"]), 6),
            "pnl_005": round(float(t["_pnl_005"]), 4),
            "pnl_01": round(float(t["_pnl_01"]), 4),
            "equity_after_005": 0.0,  # replaced below
            "equity_after_01": 0.0,
        })
    # equity-after per trade for both risks, in time order
    eq005 = ACCOUNT_START + sims[0.005]["_pnl"].cumsum()
    eq01 = ACCOUNT_START + sims[0.01]["_pnl"].cumsum()
    for j, row in enumerate(ledger):
        row["equity_after_005"] = round(float(eq005.iloc[j]), 4)
        row["equity_after_01"] = round(float(eq01.iloc[j]), 4)

    net_all = acted["_net_R"].to_numpy(dtype=float)
    gate_note = {
        "profile": "v4",
        "command": "python scripts/eval_gate.py <champion metrics.json> --profile v4 --exclude-killzones SB_London --oos <champion oos.parquet>",
        "result": "FAIL (19/20 checks passed); 1 INSUFFICIENT (SB_PM n=33<40, not gating, ADR-0016)",
        "only_failing_check": "n_trades>=300 (287 acted excl-London at the realistic per-kz cost)",
        "n_trades_excl_london": int(len(acted)),
        "expectancy_R_net_excl_london": float(net_all.mean()),
        "per_kz": {kz: {"n_events": int((kept["killzone"] == kz).sum()), "n_acted": int(((kept["killzone"] == kz) & kept["acted"]).sum())} for kz in sorted(kept["killzone"].unique())},
    }

    payload = {
        "generated_at": gen,
        "run_tag": "w47-simpool",
        "title": "In-pool OOS showcase sim — champion 5sym pool model, 2017-06..2026-10, excl-London",
        "model": {
            "run_id": CHAMPION_RUN,
            "exp": CHAMPION_EXP,
            "repo": "h0d4r1/sbdrl-models",
            "n_fold_models": metrics.get("n_folds"),
            "n_features": metrics.get("n_features"),
            "p_thresh": metrics.get("tuning", {}).get("p_thresh"),
            "act_rule": "conformal singleton {win} AND p_cal >= p_thresh (pooled Mondrian; act flag from the OOS parquet)",
            "oos_parquet": PARQUET_PROVENANCE,
        },
        "oos": {
            "n_events": int(len(df)),
            "span": {"start": df["event_time"].min().isoformat(), "end": df["event_time"].max().isoformat()},
            "n_events_excl_london": int(len(kept)),
            "acted_excl_london": int(len(acted)),
            "mae_mfe_available": False,
            "mae_mfe_note": "champion OOS parquet carries no MAE/MFE columns — per-trade excursion stats not available",
        },
        "excluded_killzones": EXCLUDED_KILLZONES,
        "killzones": ["SB_AM", "SB_PM"],
        "cost_model_kind": metrics.get("cost_model_kind"),
        "cost_model_pool": cost_pool,
        "gate": gate_note,
        "sim": {
            "account_start": ACCOUNT_START,
            "risk_fractions": RISKS,
            "by_risk": {str(f): {k: v for k, v in sims[f].items() if not k.startswith("_")} for f in RISKS},
            "method": "pnl_$ = f * equity * (ret_R - cost_R[symbol][killzone]); compounded in event-time order; cost_R in R units; no leverage",
        },
        "breakdowns": breakdowns,
        "setups_calendar": {"events_per_year_month": events_per_year_month},
        "trades": ledger,
        "notes": (
            "In-pool OOS simulation of the champion pool-w37-5sym-shrink-mon-s15 model on its own OOS events "
            "(2017-06..2026-10), SB_London excluded (W13 no-trade) — the same set the v4 gate scores 19/20 on. "
            "$10,000 account, fixed-fraction 0.5%/1.0% risk per acted trade, compounded, realistic per-(symbol,killzone) "
            "cost in R units. Breakdown pnl fields are realized $ PnL of the compounding account attributed to each group. "
            "Research showcase, not investment advice."
        ),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(r6(payload), indent=1) + "\n")
    for f in RISKS:
        b = sims[f]
        print(f"[f={f}] n={b['n_trades']} final=${b['final_equity']:.2f} CAGR={b['cagr'] and round(b['cagr']*100,2)}% "
              f"maxDD=${b['max_dd_usd']:.2f} sharpe={b['sharpe_daily'] and round(b['sharpe_daily'],3)} "
              f"sortino={b['sortino_daily'] and round(b['sortino_daily'],3)} PF={b['profit_factor'] and round(b['profit_factor'],3)} "
              f"kelly={b['kelly_f'] and round(b['kelly_f'],4)} win={b['win_rate'] and round(b['win_rate'],4)} expR={b['expectancy_R_net']:.4f}")
    print(f"[json] -> {OUT_JSON} ({OUT_JSON.stat().st_size} bytes, {len(ledger)} trades)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
