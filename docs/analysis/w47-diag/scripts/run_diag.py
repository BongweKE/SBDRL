#!/usr/bin/env python3
"""W47 free diagnostics on the frozen champion OOS parquet (read-only analysis).

Inputs (all read-only):
  - champion OOS parquet + metrics.json (pool-w46-p6-ctrl == pool-w37 champion metrics)
  - labels pool parquet (entry/exit geometry: ret_R, mfe_R, mae_R, bars_held, ...)
  - per-symbol 1-minute bars (raw/data/<class>/1m/<SYM>.parquet on sbdrl-data)

Outputs (written under docs/analysis/w47-diag/):
  - results.json  (every diagnostic table, machine-readable)
  - tables.md     (the same tables as markdown)

Diagnostics:
  D1 acted-trade expectancy by p_cal decile and by killzone x p_cal bin
  D2 per-dow / per-month / per-year acted expectancy, AM and PM separately
  D3 MFE/MAE path: cum_R vs exit bar 1..60, optimal TP multiple in R, per killzone
  D4 time-in-trade distribution and expectancy vs holding minutes
  D5 symbol-level acted expectancy (drop-a-symbol evidence)
  D6 cost sensitivity: expectancy vs cost_R multiplier 0.5x..2x

CIs are day-block bootstrap percentile CIs (same convention as
sbdrl.eval.metrics.block_bootstrap_stat_ci: resample whole UTC days, seed 42).

No training, no writes to any run artifact. Pure pandas/numpy.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

VERTICAL_BARS = 60  # BarrierConfig.vertical_bars (label horizon)
N_BOOT = 2000
SEED = 42
ALPHA = 0.05
COST_GRID = [0.0, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0]
PCAL_BINS = [0.0, 0.30, 0.50, 0.70, 1.01]  # W46 alpha_kz floor 0.30 is the first cut
TP_GRID_R = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0]


# --------------------------------------------------------------------------- helpers
def load_cost_model(metrics_path: Path) -> dict[str, dict[str, float]]:
    """Pooled per-symbol per-killzone realistic cost (R) from metrics.json['cost_model']."""
    raw = json.loads(metrics_path.read_text())["cost_model"]
    out: dict[str, dict[str, float]] = {}
    for sym, kzs in raw.items():
        out[sym] = {kz: float(v["cost_R"] if isinstance(v, dict) else v) for kz, v in kzs.items()}
    return out


def block_bootstrap_ci(
    dates: pd.DatetimeIndex, values: np.ndarray, n_boot: int = N_BOOT, seed: int = SEED
) -> tuple[float, float]:
    """Day-block bootstrap percentile CI of the mean (mirrors metrics.block_bootstrap_stat_ci)."""
    v = np.asarray(values, dtype=float)
    if len(v) < 2:
        return float("nan"), float("nan")
    d = pd.DatetimeIndex(pd.to_datetime(list(dates), utc=True)).tz_localize(None).normalize()
    days = d.unique()
    groups = [np.where(d == day)[0] for day in days]
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(int(n_boot)):
        chosen = rng.integers(0, len(days), size=len(days))
        idx = np.concatenate([groups[c] for c in chosen])
        stats.append(float(np.mean(v[idx])))
    lo, hi = np.percentile(stats, [100.0 * ALPHA / 2.0, 100.0 * (1.0 - ALPHA / 2.0)])
    return float(lo), float(hi)


def expectancy_rows(df: pd.DataFrame, group_cols: list[str], mult: float = 1.0) -> list[dict]:
    """Per-group acted-trade expectancy table with day-block bootstrap CI.

    df must carry: act, ret_R (gross label ret_R), base_cost, event_time index.
    net_R = ret_R - mult * base_cost on acted rows, 0 otherwise.
    """
    rows: list[dict] = []
    net = df["ret_R"] - mult * df["base_cost"]
    work = df.assign(net_R=np.where(df["act"], net, 0.0))
    grouped = work.groupby(group_cols, observed=True) if group_cols else [("", work)]
    for key, g in grouped:
        ga = g[g["act"]]
        row: dict = {}
        if group_cols:
            row.update(dict(zip(group_cols, key if isinstance(key, tuple) else (key,), strict=False)))
        row["n_events"] = int(len(g))
        row["n_acted"] = int(len(ga))
        row["act_rate"] = float(len(ga) / len(g)) if len(g) else float("nan")
        if len(ga):
            row["exp_gross_R"] = float(ga["ret_R"].mean())
            row["exp_net_R"] = float(ga["net_R"].mean())
            row["cum_net_R"] = float(ga["net_R"].sum())
            lo, hi = block_bootstrap_ci(ga.index, ga["net_R"].to_numpy())
            row["ci_lo"] = lo
            row["ci_hi"] = hi
            row["hit_rate"] = float((ga["ret_R"] > 0).mean())
        else:
            row.update(
                exp_gross_R=float("nan"), exp_net_R=float("nan"), cum_net_R=0.0,
                ci_lo=float("nan"), ci_hi=float("nan"), hit_rate=float("nan"),
            )
        rows.append(row)
    return rows


def md_table(rows: list[dict], cols: list[tuple[str, str]], floatfmt: str = "{:.4f}") -> str:
    """Render a list-of-dict table as markdown. cols = [(key, header), ...]."""
    header = "| " + " | ".join(h for _, h in cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    lines = [header, sep]
    for r in rows:
        cells = []
        for k, _ in cols:
            v = r.get(k, "")
            if isinstance(v, float):
                cells.append("nan" if np.isnan(v) else floatfmt.format(v))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


# --------------------------------------------------------------------------- D3 path
def load_bars(bars_dir: Path, symbols: list[str]) -> dict[str, pd.DataFrame]:
    out = {}
    for s in symbols:
        df = pd.read_parquet(bars_dir / f"bars_{s}.parquet", columns=["ts", "high", "low", "close"])
        df = df.sort_values("ts").reset_index(drop=True)
        assert df["ts"].is_monotonic_increasing
        out[s] = df
    return out


def reconstruct_paths(ev: pd.DataFrame, bars: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Reconstruct the per-bar R path of every event from 1-min bars + label geometry.

    The label risk is recovered exactly from mfe_R/mae_R over the scanned window
    (bars i+1 .. i+bars_held): for dir=+1, mfe_R=(max(high)-entry)/risk etc.
    Returns per-event arrays ret_close[1..60] and tp/sl scan results per TP multiple.
    """
    recs = []
    for t, r in ev.iterrows():
        sym = r["symbol"]
        b = bars[sym]
        ts_idx = pd.DatetimeIndex(b["ts"])
        i = int(ts_idx.searchsorted(t))
        ok = i < len(ts_idx) and ts_idx[i] == t
        rec = {"event_time": t, "symbol": sym, "ok": bool(ok)}  # (event_time, symbol) is unique
        if not ok:
            recs.append(rec)
            continue
        entry = float(r["entry_price"])
        d = int(r["direction_lab"]) if "direction_lab" in r else int(r["direction"])
        held = int(r["bars_held"])
        j_end = min(i + held, len(b) - 1)
        high_w = b["high"].to_numpy()[i + 1 : j_end + 1]
        low_w = b["low"].to_numpy()[i + 1 : j_end + 1]
        # labeler formulas (labels.py): mfe = max(0, max_j (high[j]-entry)/risk*d),
        # mae = min(0, min_j (low[j]-entry)/risk*d) — direction-asymmetric, replicate exactly.
        risk = 0.0
        approx = False
        if d == 1:
            if r["mfe_R"] > 1e-12:
                risk = (float(high_w.max()) - entry) / r["mfe_R"]
            elif r["mae_R"] < -1e-12:
                risk = (entry - float(low_w.min())) / (-r["mae_R"])
        else:
            if r["mfe_R"] > 1e-12:
                risk = (entry - float(high_w.min())) / r["mfe_R"]
            elif r["mae_R"] < -1e-12:
                risk = (entry - float(low_w.max())) / r["mae_R"]
        if risk <= 0:
            # both mfe_R and mae_R are 0 (window straddles entry / short SL via highs):
            # fall back to ret_R (vertical exits) or the barrier-hit interval midpoint.
            approx = True
            if int(r["label"]) == 0 and abs(r["ret_R"]) > 1e-12:
                c = b["close"].to_numpy()[min(i + held, len(b) - 1)]
                risk = abs(c - entry) / abs(r["ret_R"])
            elif int(r["label"]) == -1 and len(high_w):
                lo = float(high_w[:-1].max()) - entry if len(high_w) > 1 else 0.0
                hi = float(high_w[-1]) - entry
                risk = max((lo + hi) / 2.0, 1e-12)
            elif int(r["label"]) == 1 and len(low_w) and r["ret_R"] > 1e-12:
                lo = (entry - float(low_w[:-1].min())) / r["ret_R"] if len(low_w) > 1 else 0.0
                hi = (entry - float(low_w[-1])) / r["ret_R"]
                risk = max((lo + hi) / 2.0, 1e-12)
            else:
                risk = 1.0  # flat path; ret path is all zeros anyway
        rec["risk"] = risk
        rec["risk_ok"] = bool(risk > 0)
        rec["risk_approx"] = bool(approx)
        if risk <= 0:
            recs.append(rec)
            continue
        # validate reconstruction against the label's clipped mfe/mae
        mfe_calc = max(0.0, float(((high_w - entry) / risk * d).max()))
        mae_calc = min(0.0, float(((low_w - entry) / risk * d).min()))
        rec["mfe_diff"] = abs(mfe_calc - r["mfe_R"])
        rec["mae_diff"] = abs(mae_calc - r["mae_R"])
        # full-window path (close-based ret in R at each bar k=1..VERTICAL)
        k_max = min(VERTICAL_BARS, len(b) - 1 - i)
        close_w = b["close"].to_numpy()[i + 1 : i + 1 + k_max]
        high_f = b["high"].to_numpy()[i + 1 : i + 1 + k_max]
        low_f = b["low"].to_numpy()[i + 1 : i + 1 + k_max]
        ret_close = d * (close_w - entry) / risk
        rec["k_max"] = k_max
        rec["ret_close"] = ret_close
        rec["high_f"] = high_f
        rec["low_f"] = low_f
        recs.append(rec)
    return pd.DataFrame(recs).set_index(["event_time", "symbol"])


def tp_scan(rec: dict, tp_m: float) -> tuple[float, int]:
    """Triple-barrier scan with SL at -1R (entry -/+ risk) and TP at tp_m R.

    Returns (ret_R, bars_held). First barrier hit wins; else close at vertical bar.
    """
    entry, d, risk = float(rec["entry_price"]), int(rec["direction_lab"]), float(rec["risk"])
    tp = entry + tp_m * risk if d == 1 else entry - tp_m * risk
    sl = entry - risk if d == 1 else entry + risk
    high_f, low_f = rec["high_f"], rec["low_f"]
    k_max = int(rec["k_max"])
    for k in range(k_max):
        hit_tp = high_f[k] >= tp if d == 1 else low_f[k] <= tp
        hit_sl = low_f[k] <= sl if d == 1 else high_f[k] >= sl
        if hit_sl and not hit_tp:
            return -1.0, k + 1
        if hit_tp and not hit_sl:
            return tp_m, k + 1
        if hit_tp and hit_sl:  # both touched same bar: conservative SL
            return -1.0, k + 1
    close_ret = d * (rec["ret_close"][k_max - 1])
    return float(close_ret), k_max


# --------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--oos", type=Path, required=True)
    ap.add_argument("--metrics", type=Path, required=True)
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--bars-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    oos = pd.read_parquet(args.oos)
    lab = pd.read_parquet(args.labels).reset_index()
    cost_model = load_cost_model(args.metrics)
    oos = oos.reset_index().merge(lab, on=["event_time", "symbol"], how="left", suffixes=("", "_lab"))
    assert len(oos) == len(pd.read_parquet(args.oos)), "join must be 1:1 on (event_time, symbol)"
    oos = oos.set_index("event_time").sort_index()
    oos["base_cost"] = [cost_model[s][k] for s, k in zip(oos["symbol"], oos["killzone"], strict=True)]
    oos["ny"] = oos.index.tz_convert("America/New_York")
    oos["dow"] = oos["ny"].dt.day_of_week  # Mon=0
    oos["month"] = oos["ny"].dt.month
    oos["year"] = oos["ny"].dt.year

    results: dict = {
        "meta": {
            "oos": str(args.oos),
            "metrics": str(args.metrics),
            "labels": str(args.labels),
            "n_events": int(len(oos)),
            "n_acted": int(oos["act"].sum()),
            "n_acted_excl_london": int(oos.loc[oos["killzone"] != "SB_London", "act"].sum()),
            "cost_model_R": cost_model,
            "bootstrap": {"n_boot": N_BOOT, "seed": SEED, "alpha": ALPHA, "by": "utc_day_block"},
            "vertical_bars": VERTICAL_BARS,
        }
    }
    tables_md: list[str] = []

    # ------------------------------------------------------------------ D1
    views = {
        "excl_london": oos[oos["killzone"] != "SB_London"],
        "all_kz": oos,
    }
    primary = views["excl_london"]
    d1: dict = {}
    for vname, v in views.items():
        # p_cal deciles over the view's events
        qs = np.quantile(v["proba_cal"], np.linspace(0, 1, 11))
        qs[0], qs[-1] = -np.inf, np.inf
        v_dec = v.assign(pcal_decile=pd.cut(v["proba_cal"], bins=qs, include_lowest=True))
        rows = []
        for key, g in v_dec.groupby("pcal_decile", observed=True):
            ga = g[g["act"]]
            row = {
                "pcal_decile": str(key),
                "pcal_lo": float(key.left) if np.isfinite(key.left) else 0.0,
                "pcal_hi": float(key.right) if np.isfinite(key.right) else 1.0,
                "n_events": int(len(g)),
                "n_acted": int(len(ga)),
            }
            if len(ga):
                net = ga["ret_R"] - ga["base_cost"]
                lo, hi = block_bootstrap_ci(ga.index, net.to_numpy())
                row.update(
                    exp_gross_R=float(ga["ret_R"].mean()),
                    exp_net_R=float(net.mean()),
                    cum_net_R=float(net.sum()),
                    ci_lo=lo,
                    ci_hi=hi,
                    hit_rate=float((ga["ret_R"] > 0).mean()),
                )
            rows.append(row)
        d1[f"pcal_deciles__{vname}"] = rows
        # killzone x p_cal bin
        v_bin = v.assign(pcal_bin=pd.cut(v["proba_cal"], bins=PCAL_BINS, include_lowest=True))
        d1[f"kz_x_pcal__{vname}"] = expectancy_rows(v_bin, ["killzone", "pcal_bin"])
        # killzone x p_cal decile (sparse, JSON only)
        v_kd = v.assign(pcal_decile=pd.cut(v["proba_cal"], bins=qs, include_lowest=True))
        d1[f"kz_x_pcal_decile__{vname}"] = expectancy_rows(v_kd, ["killzone", "pcal_decile"])
    # edge concentration: share of cum net R from top decile (primary view)
    v = primary
    qs = np.quantile(v["proba_cal"], np.linspace(0, 1, 11))
    qs[0], qs[-1] = -np.inf, np.inf
    v_dec = v.assign(pcal_decile=pd.cut(v["proba_cal"], bins=qs, include_lowest=True))
    top = v_dec[v_dec["pcal_decile"] == v_dec["pcal_decile"].cat.categories[-1]]
    tot = (v.loc[v["act"], "ret_R"] - v.loc[v["act"], "base_cost"]).sum()
    top_net = (top.loc[top["act"], "ret_R"] - top.loc[top["act"], "base_cost"]).sum()
    d1["edge_concentration__excl_london"] = {
        "top_decile_n_acted": int(top["act"].sum()),
        "top_decile_cum_net_R": float(top_net),
        "total_cum_net_R": float(tot),
        "top_decile_share": float(top_net / tot) if tot else float("nan"),
    }
    results["D1_pcal"] = d1
    tables_md.append("## D1a acted expectancy by p_cal decile (excl-London view)")
    tables_md.append(md_table(d1["pcal_deciles__excl_london"], [
        ("pcal_decile", "p_cal decile"), ("n_events", "n_ev"), ("n_acted", "n_act"),
        ("exp_gross_R", "exp_gross_R"), ("exp_net_R", "exp_net_R@1.0"),
        ("ci_lo", "ci_lo"), ("ci_hi", "ci_hi"), ("cum_net_R", "cum_net_R"), ("hit_rate", "hit"),
    ]))
    tables_md.append("## D1b killzone x p_cal bin (excl-London view)")
    tables_md.append(md_table(d1["kz_x_pcal__excl_london"], [
        ("killzone", "kz"), ("pcal_bin", "p_cal bin"), ("n_events", "n_ev"), ("n_acted", "n_act"),
        ("exp_gross_R", "exp_gross_R"), ("exp_net_R", "exp_net_R@1.0"),
        ("ci_lo", "ci_lo"), ("ci_hi", "ci_hi"), ("cum_net_R", "cum_net_R"),
    ]))
    tables_md.append("## D1c killzone x p_cal bin (all killzones incl. London)")
    tables_md.append(md_table(d1["kz_x_pcal__all_kz"], [
        ("killzone", "kz"), ("pcal_bin", "p_cal bin"), ("n_events", "n_ev"), ("n_acted", "n_act"),
        ("exp_gross_R", "exp_gross_R"), ("exp_net_R", "exp_net_R@1.0"),
        ("ci_lo", "ci_lo"), ("ci_hi", "ci_hi"), ("cum_net_R", "cum_net_R"),
    ]))

    # ------------------------------------------------------------------ D2
    d2: dict = {}
    for vname, v in views.items():
        d2[f"by_dow__{vname}"] = expectancy_rows(v, ["dow", "killzone"])
        d2[f"by_month__{vname}"] = expectancy_rows(v, ["month", "killzone"])
        d2[f"by_year__{vname}"] = expectancy_rows(v, ["year", "killzone"])
    results["D2_calendar"] = d2
    for dim, title in [("by_dow", "dow (NY, Mon=0)"), ("by_month", "month"), ("by_year", "year")]:
        tables_md.append(f"## D2 {title} acted expectancy, AM vs PM (excl-London)")
        rows = [r for r in d2[f"{dim}__excl_london"] if r["killzone"] in ("SB_AM", "SB_PM")]
        key = dim.replace("by_", "")
        tables_md.append(md_table(rows, [
            (key, title.split(" ")[0]), ("killzone", "kz"), ("n_acted", "n_act"),
            ("exp_gross_R", "exp_gross_R"), ("exp_net_R", "exp_net_R@1.0"),
            ("ci_lo", "ci_lo"), ("ci_hi", "ci_hi"), ("cum_net_R", "cum_net_R"),
        ]))

    # ------------------------------------------------------------------ D3
    bars = load_bars(args.bars_dir, sorted(oos["symbol"].unique()))
    paths = reconstruct_paths(oos, bars)
    oos = (
        oos.reset_index()
        .merge(
            paths.reset_index()[
                ["event_time", "symbol", "ok", "risk", "risk_ok", "risk_approx", "mfe_diff", "mae_diff", "k_max"]
            ],
            on=["event_time", "symbol"],
            how="left",
        )
        .set_index("event_time")
        .sort_index()
    )
    # rebuild views on the joined frame (carries risk_ok / k_max)
    views = {"excl_london": oos[oos["killzone"] != "SB_London"], "all_kz": oos}
    d3: dict = {
        "path_sanity": {
            "n_events": int(len(paths)),
            "n_ts_match": int(paths["ok"].sum()),
            "n_risk_ok": int(paths["risk_ok"].sum()),
            "n_risk_approx": int(paths["risk_approx"].sum()),
            "max_mfe_diff": float(paths["mfe_diff"].max()),
            "max_mae_diff": float(paths["mae_diff"].max()),
            "n_mfe_mae_mismatch": int(((paths["mfe_diff"] > 1e-6) | (paths["mae_diff"] > 1e-6)).sum()),
        }
    }
    # per-event arrays for scans: MultiIndex (event_time, symbol)
    arr = paths.sort_index()
    # cum_R vs exit bar (close-based, no barrier): mean over acted at each bar k
    for vname, v in views.items():
        va = v[v["act"] & v["risk_ok"]]
        curve = []
        for k in range(1, VERTICAL_BARS + 1):
            rets = []
            for t, r in va.iterrows():
                p = arr.loc[(t, r["symbol"])]
                if k <= int(p["k_max"]):
                    rets.append(float(p["ret_close"][k - 1]) - r["base_cost"])
            curve.append({"exit_bar": k, "n": len(rets), "mean_net_R": float(np.mean(rets)) if rets else float("nan")})
        d3[f"cum_net_R_vs_exit_bar__{vname}"] = curve
        # actual exit bar (bars_held) distribution + expectancy per bin
        held_bins = [0, 2, 5, 10, 15, 30, 45, 60, 10_000]
        vh = va.assign(held_bin=pd.cut(va["bars_held"], bins=held_bins, include_lowest=True))
        d3[f"bars_held_dist__{vname}"] = expectancy_rows(vh, ["killzone", "held_bin"])
        # MFE/MAE summary per kz
        mrows = []
        for kz, g in va.groupby("killzone"):
            mrows.append({
                "killzone": kz, "n_acted": int(len(g)),
                "mfe_R_mean": float(g["mfe_R"].mean()), "mae_R_mean": float(g["mae_R"].mean()),
                "pct_mfe_ge_1R": float((g["mfe_R"] >= 1).mean()),
                "pct_mfe_ge_2R": float((g["mfe_R"] >= 2).mean()),
                "pct_mfe_ge_3R": float((g["mfe_R"] >= 3).mean()),
                "pct_mae_le_-1R": float((g["mae_R"] <= -1).mean()),
                "tp_source": g["tp_source"].value_counts().to_dict(),
                "sl_source": g["sl_source"].value_counts().to_dict(),
            })
        d3[f"mfe_mae_by_kz__{vname}"] = mrows
        # optimal TP multiple: scan TP=mR vs SL=-1R per acted event
        tp_rows = []
        for m in TP_GRID_R:
            per_kz = {}
            for kz, g in va.groupby("killzone"):
                rets, helds = [], []
                for t, r in g.iterrows():
                    p = arr.loc[(t, r["symbol"])]
                    rec = {"entry_price": r["entry_price"], "direction_lab": r["direction_lab"],
                           "risk": p["risk"], "k_max": p["k_max"], "ret_close": p["ret_close"],
                           "high_f": p["high_f"], "low_f": p["low_f"]}
                    ret, held = tp_scan(rec, m)
                    rets.append(ret - r["base_cost"])
                    helds.append(held)
                lo, hi = block_bootstrap_ci(g.index, np.array(rets))
                per_kz[kz] = {"exp_net_R": float(np.mean(rets)), "ci_lo": lo, "ci_hi": hi,
                              "pct_tp": float(np.mean([1.0 if x > 0 else 0.0 for x in rets])),
                              "mean_bars_held": float(np.mean(helds))}
            all_rets = []
            for t, r in va.iterrows():
                p = arr.loc[(t, r["symbol"])]
                rec = {"entry_price": r["entry_price"], "direction_lab": r["direction_lab"],
                       "risk": p["risk"], "k_max": p["k_max"], "ret_close": p["ret_close"],
                       "high_f": p["high_f"], "low_f": p["low_f"]}
                ret, _ = tp_scan(rec, m)
                all_rets.append(ret - r["base_cost"])
            lo, hi = block_bootstrap_ci(va.index, np.array(all_rets))
            tp_rows.append({"tp_R": m, "pooled": {"exp_net_R": float(np.mean(all_rets)),
                                                   "ci_lo": lo, "ci_hi": hi},
                            "per_kz": per_kz})
        d3[f"tp_multiple_scan__{vname}"] = tp_rows
    results["D3_path"] = d3
    tables_md.append("## D3a path reconstruction sanity")
    tables_md.append(md_table([d3["path_sanity"]], [(k, k) for k in d3["path_sanity"]]))
    tables_md.append("## D3b cum net R vs close-exit bar 1..60 (acted, excl-London)")
    curve = d3["cum_net_R_vs_exit_bar__excl_london"]
    tables_md.append(md_table([{**c, "exit_bar": int(c["exit_bar"])} for c in curve],
                             [("exit_bar", "exit_bar"), ("n", "n"), ("mean_net_R", "mean_net_R")]))
    tables_md.append("## D3c actual exit bar (bars_held) dist + expectancy, excl-London")
    tables_md.append(md_table(d3["bars_held_dist__excl_london"], [
        ("killzone", "kz"), ("held_bin", "bars_held bin"), ("n_acted", "n_act"),
        ("exp_gross_R", "exp_gross_R"), ("exp_net_R", "exp_net_R@1.0"), ("ci_lo", "ci_lo"),
    ]))
    tables_md.append("## D3d MFE/MAE by killzone (acted, excl-London)")
    mrows = [{k: (v if not isinstance(v, dict) else json.dumps(v)) for k, v in r.items()}
             for r in d3["mfe_mae_by_kz__excl_london"]]
    tables_md.append(md_table(mrows, [
        ("killzone", "kz"), ("n_acted", "n_act"), ("mfe_R_mean", "mfe_R"), ("mae_R_mean", "mae_R"),
        ("pct_mfe_ge_1R", "P(mfe>=1R)"), ("pct_mfe_ge_2R", "P(mfe>=2R)"),
        ("pct_mfe_ge_3R", "P(mfe>=3R)"), ("pct_mae_le_-1R", "P(mae<=-1R)"),
        ("tp_source", "tp_source"), ("sl_source", "sl_source"),
    ]))
    tables_md.append("## D3e optimal TP multiple scan (SL=-1R fixed; acted, excl-London)")
    tp_rows = []
    for r in d3["tp_multiple_scan__excl_london"]:
        row = {"tp_R": r["tp_R"], "exp_net_pooled": r["pooled"]["exp_net_R"],
               "ci_lo": r["pooled"]["ci_lo"], "ci_hi": r["pooled"]["ci_hi"]}
        for kz, v in r["per_kz"].items():
            row[f"exp_{kz}"] = v["exp_net_R"]
            row[f"bars_{kz}"] = v["mean_bars_held"]
        tp_rows.append(row)
    cols = [("tp_R", "TP_R"), ("exp_net_pooled", "exp_net_pooled"), ("ci_lo", "ci_lo"),
            ("ci_hi", "ci_hi"), ("exp_SB_AM", "exp_AM"), ("bars_SB_AM", "bars_AM"),
            ("exp_SB_PM", "exp_PM"), ("bars_SB_PM", "bars_PM")]
    tables_md.append(md_table(tp_rows, cols))

    # ------------------------------------------------------------------ D4
    d4: dict = {}
    for vname, v in views.items():
        va = v[v["act"]].copy()
        va["wall_min"] = (va["exit_time"] - va.index).dt.total_seconds() / 60.0
        hb = [0, 5, 15, 30, 45, 60, 10_000]
        va["hold_bin"] = pd.cut(va["wall_min"], bins=hb, include_lowest=True)
        rows = expectancy_rows(va, ["killzone", "hold_bin"])
        for r in rows:
            sub = va[(va["killzone"] == r["killzone"]) & (va["hold_bin"] == r["hold_bin"])]
            r["mean_wall_min"] = float(sub["wall_min"].mean()) if len(sub) else float("nan")
            r["mean_bars_held"] = float(sub["bars_held"].mean()) if len(sub) else float("nan")
        d4[f"time_in_trade__{vname}"] = rows
        d4[f"bars_held_overall__{vname}"] = {
            "n_acted": int(len(va)),
            "mean_bars": float(va["bars_held"].mean()),
            "median_bars": float(va["bars_held"].median()),
            "mean_wall_min": float(va["wall_min"].mean()),
            "median_wall_min": float(va["wall_min"].median()),
            "pct_held_le_15": float((va["bars_held"] <= 15).mean()),
            "pct_held_le_30": float((va["bars_held"] <= 30).mean()),
        }
    results["D4_time_in_trade"] = d4
    tables_md.append("## D4a time-in-trade: expectancy vs holding minutes (acted, excl-London)")
    tables_md.append(md_table(d4["time_in_trade__excl_london"], [
        ("killzone", "kz"), ("hold_bin", "wall_min bin"), ("n_acted", "n_act"),
        ("mean_wall_min", "mean_min"), ("mean_bars_held", "mean_bars"),
        ("exp_gross_R", "exp_gross_R"), ("exp_net_R", "exp_net_R@1.0"), ("ci_lo", "ci_lo"),
    ]))
    tables_md.append("## D4b holding-time summary")
    tables_md.append(md_table([d4["bars_held_overall__excl_london"]],
                             [(k, k) for k in d4["bars_held_overall__excl_london"]]))

    # ------------------------------------------------------------------ D5
    d5: dict = {}
    for vname, v in views.items():
        rows = []
        for sym, g in v.groupby("symbol"):
            r = expectancy_rows(g, [])[0]
            r["symbol"] = sym
            r["base_cost_mean"] = float(g["base_cost"].mean())
            rows.append(r)
        d5[f"by_symbol__{vname}"] = rows
        d5[f"by_symbol_kz__{vname}"] = expectancy_rows(v, ["symbol", "killzone"])
    results["D5_symbol"] = d5
    tables_md.append("## D5a acted expectancy by symbol (excl-London)")
    tables_md.append(md_table(d5["by_symbol__excl_london"], [
        ("symbol", "sym"), ("n_acted", "n_act"), ("base_cost_mean", "cost_R_mean"),
        ("exp_gross_R", "exp_gross_R"), ("exp_net_R", "exp_net_R@1.0"),
        ("ci_lo", "ci_lo"), ("ci_hi", "ci_hi"), ("cum_net_R", "cum_net_R"),
    ]))
    tables_md.append("## D5b acted expectancy by symbol x killzone (excl-London)")
    tables_md.append(md_table(d5["by_symbol_kz__excl_london"], [
        ("symbol", "sym"), ("killzone", "kz"), ("n_acted", "n_act"),
        ("exp_gross_R", "exp_gross_R"), ("exp_net_R", "exp_net_R@1.0"),
        ("ci_lo", "ci_lo"), ("cum_net_R", "cum_net_R"),
    ]))

    # ------------------------------------------------------------------ D6
    d6: dict = {}
    for vname, v in views.items():
        va = v[v["act"]]
        gross = va["ret_R"].sum()
        cost_sum = va["base_cost"].sum()
        sweep = []
        for m in COST_GRID:
            net = va["ret_R"] - m * va["base_cost"]
            lo, hi = block_bootstrap_ci(va.index, net.to_numpy())
            row = {"mult": m, "exp_net_R": float(net.mean()), "cum_net_R": float(net.sum()),
                   "ci_lo": lo, "ci_hi": hi, "n_acted": int(len(va))}
            for kz, g in va.groupby("killzone"):
                gn = g["ret_R"] - m * g["base_cost"]
                row[f"exp_{kz}"] = float(gn.mean())
            sweep.append(row)
        d6[f"cost_sweep__{vname}"] = {
            "sweep": sweep,
            "breakeven_mult": float(gross / cost_sum) if cost_sum > 0 else float("nan"),
            "breakeven_cost_R_flat_equiv": float(gross / len(va)) if len(va) else float("nan"),
        }
    results["D6_cost_sensitivity"] = d6
    tables_md.append("## D6 cost sensitivity: expectancy vs cost multiplier (acted, excl-London)")
    tables_md.append(md_table(d6["cost_sweep__excl_london"]["sweep"], [
        ("mult", "cost_mult"), ("n_acted", "n_act"), ("exp_net_R", "exp_net_R"),
        ("ci_lo", "ci_lo"), ("ci_hi", "ci_hi"), ("cum_net_R", "cum_net_R"),
        ("exp_SB_AM", "exp_AM"), ("exp_SB_PM", "exp_PM"),
    ]))

    # ------------------------------------------------------------------ write
    results_path = args.out / "results.json"
    results_path.write_text(json.dumps(results, indent=2, default=str))
    (args.out / "tables.md").write_text("\n\n".join(tables_md) + "\n")
    print(f"wrote {results_path} and {args.out / 'tables.md'}")
    print("sanity:", results["D3_path"]["path_sanity"])
    print("D1 top-decile concentration:", results["D1_pcal"]["edge_concentration__excl_london"])
    print("D6 breakeven (excl-London):", results["D6_cost_sensitivity"]["cost_sweep__excl_london"]["breakeven_mult"])


if __name__ == "__main__":
    main()
