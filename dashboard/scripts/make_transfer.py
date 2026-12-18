#!/usr/bin/env python3
"""Zero-shot transfer test: promoted SBDRL model on US30USD + GC, with a $10k
compounding simulation and seasonality breakdowns.

What it does
------------
1. Ensures the inputs exist locally (re-downloads from the Modal volumes / HF Hub if
   missing — see ensure_data()):
   - sbdrl-data  processed/features_{US30USD,GC}.parquet            (full 1m history)
   - sbdrl-data  processed/labels_{US30USD,GC}_w45_slsweep_tpdol.parquet
   - sbdrl-models pool-w30-3sym-m12-vf8-s20-mon-auto-ma20/model.pkl
     (identical to the public HF repo h0d4r1/sbdrl-models model.pkl — md5 verified)
   - sbdrl-runs  <promoted run>/{config.json,metrics.json,artifacts/oos_predictions.parquet}
     (used ONLY to refit the calibration/conformal on the *pool* OOS events —
      the transfer symbols are never touched by it)
2. Rebuilds the advisor half of the promoted bundle (the published model.pkl is slim:
   only {models, feature_cols}) by refitting Mondrian isotonic calibrators +
   Mondrian conformal on the promoted run's pooled OOS events (ES/NQ/NAS100USD only),
   with the run's tuned (alpha=0.2, p_thresh=0.5, alpha_margin=0.12, flat_mass=0.0).
3. Scores each transfer symbol over its FULL history with
   sbdrl.advisor.advise_bars(features, bundle, labels, killzones=["SB_AM","SB_PM"])
   (zero-shot: the promoted model was trained on the ES+NAS100USD+NQ pool only),
   joins the labels on event time to get ret_R per event.
4. Simulates a $10,000 account compounding at 1% and 0.5% risk per acted trade
   (pnl = equity * risk_frac * ret_R), plus a net-of-0.1R-per-trade variant.
5. Writes dashboard/public/data/transfer.json + 5 charts into
   dashboard/public/assets/transfer-*.png.

Run (from this worktree, using the main checkout's venv which has sbdrl + modal):

    cd /tmp/dash-transfer
    /home/pro-g/ProG/SBDRL/.venv/bin/python dashboard/scripts/make_transfer.py

Env overrides: SBDRL_TRANSFER_DATA_DIR (default /tmp/sbdrl-transfer-data),
MODAL_BIN (default /home/pro-g/ProG/SBDRL/.venv/bin/modal).
Manual data pull (what ensure_data() automates):

    modal volume get sbdrl-data processed/features_US30USD.parquet $DATA/features_US30USD.parquet --force
    modal volume get sbdrl-data processed/labels_US30USD_w45_slsweep_tpdol.parquet $DATA/labels_US30USD_w45_slsweep_tpdol.parquet --force
    modal volume get sbdrl-data processed/features_GC.parquet $DATA/features_GC.parquet --force
    modal volume get sbdrl-data processed/labels_GC_w45_slsweep_tpdol.parquet $DATA/labels_GC_w45_slsweep_tpdol.parquet --force
    modal volume get sbdrl-models pool-w30-3sym-m12-vf8-s20-mon-auto-ma20/model.pkl $DATA/model_modal.pkl --force
    modal volume get sbdrl-runs pool-w30-3sym-m12-vf8-s20-mon-auto-ma20-9bf6dd1-20261218-062000/artifacts/oos_predictions.parquet $DATA/oos_predictions.parquet --force
    modal volume get sbdrl-runs pool-w30-3sym-m12-vf8-s20-mon-auto-ma20-9bf6dd1-20261218-062000/config.json $DATA/run_config.json --force
    modal volume get sbdrl-runs pool-w30-3sym-m12-vf8-s20-mon-auto-ma20-9bf6dd1-20261218-062000/metrics.json $DATA/run_metrics.json --force
    python -c "from huggingface_hub import hf_hub_download as h; print(h('h0d4r1/sbdrl-models','model.pkl'))"
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
OUT_JSON = REPO / "dashboard" / "public" / "data" / "transfer.json"
ASSETS = REPO / "dashboard" / "public" / "assets"

DATA = Path(os.environ.get("SBDRL_TRANSFER_DATA_DIR", "/tmp/sbdrl-transfer-data"))
MODAL_BIN = os.environ.get("MODAL_BIN", "/home/pro-g/ProG/SBDRL/.venv/bin/modal")

PROMOTED_EXP = "pool-w30-3sym-m12-vf8-s20-mon-auto-ma20"
PROMOTED_RUN = f"{PROMOTED_EXP}-9bf6dd1-20261218-062000"
HF_MODEL_REPO = "h0d4r1/sbdrl-models"
LABEL_SUFFIX = "w45_slsweep_tpdol"
SYMBOLS = ["US30USD", "GC"]
KILLZONES = ["SB_AM", "SB_PM"]  # W13: London is no-trade on ES; AM/PM only
ACCOUNT_START = 10000.0
RISKS = [0.01, 0.005]
NET_COST_R = 0.1  # simple cost variant: 0.1R per trade

ACCENT = "#2563eb"
NEG = "#dc2626"
GREY = "#9ca3af"
DARK = "#111827"
LIGHT_GRID = "#e5e7eb"

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#d1d5db",
    "axes.labelcolor": DARK,
    "axes.titlesize": 11,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "xtick.color": "#6b7280",
    "ytick.color": "#6b7280",
    "font.family": "DejaVu Sans",
    "axes.grid": False,
})

# ---------------------------------------------------------------- data ------
REMOTE = {
    "features_US30USD.parquet": ("sbdrl-data", f"processed/features_US30USD.parquet"),
    f"labels_US30USD_{LABEL_SUFFIX}.parquet": ("sbdrl-data", f"processed/labels_US30USD_{LABEL_SUFFIX}.parquet"),
    "features_GC.parquet": ("sbdrl-data", "processed/features_GC.parquet"),
    f"labels_GC_{LABEL_SUFFIX}.parquet": ("sbdrl-data", f"processed/labels_GC_{LABEL_SUFFIX}.parquet"),
    "oos_predictions.parquet": ("sbdrl-runs", f"{PROMOTED_RUN}/artifacts/oos_predictions.parquet"),
    "run_config.json": ("sbdrl-runs", f"{PROMOTED_RUN}/config.json"),
    "run_metrics.json": ("sbdrl-runs", f"{PROMOTED_RUN}/metrics.json"),
    "model_modal.pkl": ("sbdrl-models", f"{PROMOTED_EXP}/model.pkl"),
}


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_data() -> dict:
    """Download any missing input into DATA (modal volume get / HF hub). Returns provenance."""
    DATA.mkdir(parents=True, exist_ok=True)
    prov = {"data_dir": str(DATA)}
    for local, (vol, remote) in REMOTE.items():
        dst = DATA / local
        if not dst.exists():
            print(f"[data] modal volume get {vol} {remote} -> {dst}")
            subprocess.run(
                [MODAL_BIN, "volume", "get", vol, remote, str(dst), "--force"],
                check=True, cwd=str(REPO),
            )
    # model.pkl from the public HF repo; verify against the modal volume copy
    model_hf = DATA / "model.pkl"
    if not model_hf.exists():
        from huggingface_hub import hf_hub_download

        src = hf_hub_download(HF_MODEL_REPO, "model.pkl")
        subprocess.run(["cp", src, str(model_hf)], check=True)
    prov["model_md5_hf"] = _md5(model_hf)
    if (DATA / "model_modal.pkl").exists():
        prov["model_md5_modal"] = _md5(DATA / "model_modal.pkl")
        prov["model_md5_match"] = prov["model_md5_hf"] == prov["model_md5_modal"]
    prov["model_repo"] = HF_MODEL_REPO
    prov["promoted_run"] = PROMOTED_RUN
    return prov


def build_advisor_bundle() -> Path:
    """Published model.pkl is slim ({models, feature_cols}); add the advisor half
    (Mondrian calibrators + Mondrian conformal + tuned p_thresh/flat_mass) refit on the
    promoted run's POOLED OOS events (ES/NQ/NAS100USD — never US30USD/GC)."""
    import joblib

    from sbdrl.models.calibration import (
        MondrianConformalAdvisor,
        apply_group_calibrators,
        fit_group_calibrators,
        proba3,
    )

    out = DATA / "model_advisor.pkl"
    if out.exists():
        return out
    slim = joblib.load(DATA / "model.pkl")
    cfg = json.loads((DATA / "run_config.json").read_text())
    oos = pd.read_parquet(DATA / "oos_predictions.parquet")

    alpha = float(cfg.get("tuned_alpha", 0.2))
    p_thresh = float(cfg.get("tuned_p_thresh", 0.5))
    flat_mass = float(cfg.get("flat_mass", 0.0))
    alpha_margin = float(cfg.get("alpha_margin", 0.0))
    min_group_n = int(cfg.get("min_group_cal", 10))

    # train.py convention: calibrator target is binary (label==1); the conformal
    # advisor gets y3 = where(y==1, 1, -1) so the flat class never enters a score
    y_bin = (oos["y"].to_numpy(dtype=float) == 1).astype(int)
    y3 = np.where(y_bin == 1, 1, -1)
    p_raw = oos["proba_raw"].to_numpy(dtype=float)
    kz = oos["killzone"].astype(str).to_numpy()
    cal = fit_group_calibrators(y_bin, p_raw, kz, method="isotonic", min_group_n=min_group_n)
    p_cal = apply_group_calibrators(cal, p_raw, kz)
    conformal = MondrianConformalAdvisor(alpha=alpha, flat_mass=flat_mass, alpha_margin=alpha_margin)
    conformal.fit(proba3(p_cal, flat_mass), y3, kz)

    bundle = {
        **slim,
        "calibrator": cal,
        "conformal": conformal,
        "p_thresh": p_thresh,
        "flat_mass": flat_mass,
        "run_id": PROMOTED_RUN,
    }
    joblib.dump(bundle, out)
    print(f"[bundle] advisor bundle -> {out} (alpha={alpha}, p_thresh={p_thresh}, "
          f"alpha_margin={alpha_margin}, flat_mass={flat_mass}, min_group_n={min_group_n})")
    return out


# ---------------------------------------------------------------- scoring ---
def score_symbol(symbol: str, bundle_path: Path) -> pd.DataFrame:
    """advise_bars over the FULL history, killzones AM/PM; join labels on event time."""
    from sbdrl.advisor import advise_bars

    feats = DATA / f"features_{symbol}.parquet"
    labels = DATA / f"labels_{symbol}_{LABEL_SUFFIX}.parquet"
    cache = DATA / f"events_{symbol}.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    sheet = advise_bars(
        features_path=feats,
        model_path=bundle_path,
        labels_path=labels,
        killzones=KILLZONES,
    )
    adv = sheet.advice
    lab = pd.read_parquet(labels)
    ev = lab.join(
        adv[["p_raw", "p_cal", "acted", "tier"]],
        how="left",
    )
    ev["acted"] = ev["acted"].fillna(False).astype(bool)
    ev["n_scored_bars"] = len(adv)
    ev.to_parquet(cache)
    print(f"[{symbol}] scored_bars={len(adv)} events={len(ev)} "
          f"acted={int(ev['acted'].sum())} prov={sheet.provenance.get('direction_source')}")
    return ev


# ---------------------------------------------------------------- sim --------
def simulate(trades: pd.DataFrame, risk_frac: float, cost_R: float = 0.0):
    """Compound ACCOUNT_START at risk_frac per acted trade; ret_R in R units."""
    equity = ACCOUNT_START
    eq_path = [equity]
    r_path = [0.0]
    cum_r = 0.0
    for ret in trades["ret_R"].to_numpy(dtype=float):
        pnl = equity * risk_frac * (ret - cost_R)
        equity += pnl
        cum_r += ret - cost_R
        eq_path.append(equity)
        r_path.append(cum_r)
    eq = np.asarray(eq_path)
    r = np.asarray(r_path)
    max_dd_usd = float(np.min(eq - np.maximum.accumulate(eq)))
    max_dd_R = float(np.min(r - np.maximum.accumulate(r)))
    rets = trades["ret_R"].to_numpy(dtype=float) - cost_R
    sharpe = float(np.mean(rets) / np.std(rets, ddof=1)) if len(rets) > 1 and np.std(rets) > 0 else None
    return {
        "final_equity": float(eq[-1]),
        "total_R": float(r[-1]),
        "max_dd_usd": max_dd_usd,
        "max_dd_R": max_dd_R,
        "sharpe_per_trade": sharpe,
        "equity_path": eq,
        "times": trades.index,
    }


def _agg(grouped, with_expectancy: bool = False):
    out = []
    for key, g in grouped:
        tr = g[g["acted"]]
        rets = tr["ret_R"].to_numpy(dtype=float)
        row = {
            "trades": int(len(tr)),
            "pnl": round(float(rets.sum()), 4) if len(rets) else 0.0,
            "win_rate": round(float((rets > 0).mean()), 4) if len(rets) else None,
        }
        if with_expectancy:
            row["expectancy_R"] = round(float(rets.mean()), 4) if len(rets) else None
        out.append((key, row))
    return out


def breakdowns(ev: pd.DataFrame) -> dict:
    idx = ev.index
    acted = ev[ev["acted"]]
    per_year = [
        {"year": int(y), **row}
        for y, row in _agg(acted.groupby(acted.index.year), with_expectancy=True)
    ]
    per_month = [
        {"month": int(m), **row}
        for m, row in _agg(acted.groupby(acted.index.month))
    ]
    per_week = [
        {"iso_week": int(w), **row}
        for w, row in _agg(acted.groupby(acted.index.isocalendar().week.astype(int)))
    ]
    dow_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    by_dow = []
    for d in range(7):
        g = ev[idx.day_of_week == d]
        tr = g[g["acted"]]
        rets = tr["ret_R"].to_numpy(dtype=float)
        by_dow.append({
            "dow": dow_names[d],
            "events": int(len(g)),
            "acted": int(len(tr)),
            "win_rate": round(float((rets > 0).mean()), 4) if len(rets) else None,
            "pnl": round(float(rets.sum()), 4) if len(rets) else 0.0,
        })
    wom = (idx.day - 1) // 7 + 1
    by_wom = []
    for w in range(1, 6):
        g = ev[wom == w]
        tr = g[g["acted"]]
        rets = tr["ret_R"].to_numpy(dtype=float)
        by_wom.append({
            "week_of_month": int(w),
            "events": int(len(g)),
            "acted": int(len(tr)),
            "win_rate": round(float((rets > 0).mean()), 4) if len(rets) else None,
            "pnl": round(float(rets.sum()), 4) if len(rets) else 0.0,
        })
    by_kz = []
    for k in ["SB_AM", "SB_PM", "SB_London"]:
        g = ev[ev["killzone"].astype(str) == k]
        tr = g[g["acted"]]
        rets = tr["ret_R"].to_numpy(dtype=float)
        by_kz.append({
            "killzone": k,
            "events": int(len(g)),
            "acted": int(len(tr)),
            "win_rate": round(float((rets > 0).mean()), 4) if len(rets) else None,
            "expectancy_R": round(float(rets.mean()), 4) if len(rets) else None,
            "pnl": round(float(rets.sum()), 4) if len(rets) else 0.0,
        })
    by_month_of_year = [
        {"month": int(m), **row}
        for m, row in _agg(ev.groupby(idx.month))
    ]
    return {
        "per_year": per_year,
        "per_month": per_month,
        "per_week": per_week,
        "by_dow": by_dow,
        "by_week_of_month": by_wom,
        "by_killzone": by_kz,
        "by_month_of_year": by_month_of_year,
    }


def pooled_seasonality(per_symbol: dict) -> dict:
    """Pool the per-symbol event frames' seasonality across symbols."""
    frames = [df for df in per_symbol.values() if isinstance(df, pd.DataFrame)]
    ev = pd.concat(frames)
    idx = ev.index
    dow_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    by_dow = []
    for d in range(7):
        g = ev[idx.day_of_week == d]
        tr = g[g["acted"]]
        rets = tr["ret_R"].to_numpy(dtype=float)
        by_dow.append({
            "dow": dow_names[d], "events": int(len(g)), "acted": int(len(tr)),
            "win_rate": round(float((rets > 0).mean()), 4) if len(rets) else None,
            "pnl": round(float(rets.sum()), 4) if len(rets) else 0.0,
        })
    wom = (idx.day - 1) // 7 + 1
    by_wom = []
    for w in range(1, 6):
        g = ev[wom == w]
        tr = g[g["acted"]]
        rets = tr["ret_R"].to_numpy(dtype=float)
        by_wom.append({
            "week_of_month": int(w), "events": int(len(g)), "acted": int(len(tr)),
            "win_rate": round(float((rets > 0).mean()), 4) if len(rets) else None,
            "pnl": round(float(rets.sum()), 4) if len(rets) else 0.0,
        })
    by_kz = []
    for k in ["SB_AM", "SB_PM", "SB_London"]:
        g = ev[ev["killzone"].astype(str) == k]
        tr = g[g["acted"]]
        rets = tr["ret_R"].to_numpy(dtype=float)
        by_kz.append({
            "killzone": k, "events": int(len(g)), "acted": int(len(tr)),
            "win_rate": round(float((rets > 0).mean()), 4) if len(rets) else None,
            "expectancy_R": round(float(rets.mean()), 4) if len(rets) else None,
            "pnl": round(float(rets.sum()), 4) if len(rets) else 0.0,
        })
    by_moy = []
    for m in range(1, 13):
        g = ev[idx.month == m]
        tr = g[g["acted"]]
        rets = tr["ret_R"].to_numpy(dtype=float)
        by_moy.append({
            "month": int(m), "events": int(len(g)), "acted": int(len(tr)),
            "win_rate": round(float((rets > 0).mean()), 4) if len(rets) else None,
            "pnl": round(float(rets.sum()), 4) if len(rets) else 0.0,
        })
    return {
        "by_dow": by_dow,
        "by_week_of_month": by_wom,
        "by_killzone": by_kz,
        "by_month_of_year": by_moy,
    }


# ---------------------------------------------------------------- charts -----
def _caption(fig, text: str) -> None:
    fig.text(0.99, 0.01, text, ha="right", va="bottom", fontsize=6.5, color=GREY)


def _despine(ax, ygrid: bool = False) -> None:
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if ygrid:
        ax.grid(axis="y", color=LIGHT_GRID, linewidth=0.6)
        ax.set_axisbelow(True)


def _bar_colors(vals):
    return [ACCENT if v >= 0 else NEG for v in vals]


def chart_equity(paths: dict, out: Path, gen: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.333), dpi=150)
    for sym, col in zip(SYMBOLS, [ACCENT, DARK]):
        p = paths[sym]
        ax.plot(p["times"], p["equity_path"][1:], color=col, lw=1.4, label=f"{sym} (1% risk)")
    ax.axhline(ACCOUNT_START, color=GREY, lw=0.8, ls="--")
    ax.set_title("Zero-shot transfer: $10,000 account compounding at 1% risk per acted trade")
    ax.set_ylabel("equity ($)")
    ax.legend(frameon=False, fontsize=8)
    _despine(ax, ygrid=True)
    _caption(fig, f"source: modal sbdrl-data (US30USD, GC full history) + h0d4r1/sbdrl-models model.pkl · {gen}")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out)
    plt.close(fig)


def chart_yearly(per_symbol_bd: dict, out: Path, gen: str) -> None:
    years = sorted({r["year"] for bd in per_symbol_bd.values() for r in bd["per_year"]})
    x = np.arange(len(years))
    w = 0.38
    fig, ax = plt.subplots(figsize=(8, 4.333), dpi=150)
    for i, sym in enumerate(SYMBOLS):
        vals = []
        for y in years:
            rows = [r for r in per_symbol_bd[sym]["per_year"] if r["year"] == y]
            vals.append(rows[0]["pnl"] if rows else 0.0)
        ax.bar(x + (i - 0.5) * w, vals, width=w, color=ACCENT if i == 0 else DARK,
               label=sym, alpha=0.9)
        for xi, v in zip(x, vals):
            if v != 0:
                ax.text(xi + (i - 0.5) * w, v, f"{v:.1f}", ha="center",
                        va="bottom" if v >= 0 else "top", fontsize=6.5,
                        color=ACCENT if v >= 0 and i == 0 else (NEG if v < 0 else DARK))
    ax.axhline(0, color="#6b7280", lw=0.8)
    ax.set_xticks(x, [str(y) for y in years])
    ax.set_title("Per-year PnL of acted trades (R), zero-shot transfer")
    ax.set_ylabel("pnl (R)")
    ax.legend(frameon=False, fontsize=8)
    _despine(ax, ygrid=True)
    _caption(fig, f"source: modal sbdrl-data + promoted pool-w30-3sym model, AM/PM killzones · {gen}")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out)
    plt.close(fig)


def chart_heatmap_grid(grid: np.ndarray, out: Path, gen: str) -> None:
    dow = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    fig, ax = plt.subplots(figsize=(8, 4.333), dpi=150)
    vmax = float(np.max(np.abs(grid))) or 1.0
    im = ax.imshow(grid, cmap="RdBu", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(range(7), dow)
    ax.set_yticks(range(12), [f"{m:02d}" for m in range(1, 13)])
    ax.set_title("Acted-trade PnL heatmap: month × day-of-week (R, pooled US30USD + GC)")
    for i in range(12):
        for j in range(7):
            v = grid[i, j]
            ax.text(j, i, f"{v:.1f}" if v != 0 else "·", ha="center", va="center",
                    fontsize=6, color="white" if abs(v) > 0.6 * vmax else DARK)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlabel("day of week")
    ax.set_ylabel("month")
    _caption(fig, f"source: modal sbdrl-data + promoted model, acted AM/PM events only · {gen}")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out)
    plt.close(fig)


def chart_seasonality(pooled: dict, out: Path, gen: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(8, 4.333), dpi=150)
    ax = axes[0]
    dows = [r["dow"] for r in pooled["by_dow"]]
    pnl = [r["pnl"] for r in pooled["by_dow"]]
    ax.bar(dows, pnl, color=_bar_colors(pnl))
    ax.axhline(0, color="#6b7280", lw=0.8)
    ax.set_title("By day-of-week (pooled)")
    ax.set_ylabel("acted pnl (R)")
    for i, r in enumerate(pooled["by_dow"]):
        ax.text(i, r["pnl"], f"n={r['acted']}", ha="center",
                va="bottom" if r["pnl"] >= 0 else "top", fontsize=6.5, color="#6b7280")
    _despine(ax, ygrid=True)
    ax = axes[1]
    kz = [r["killzone"] for r in pooled["by_killzone"]]
    pnl = [r["pnl"] for r in pooled["by_killzone"]]
    ax.bar(kz, pnl, color=_bar_colors(pnl))
    ax.axhline(0, color="#6b7280", lw=0.8)
    ax.set_title("By killzone (pooled)")
    for i, r in enumerate(pooled["by_killzone"]):
        ax.text(i, r["pnl"], f"n={r['acted']}", ha="center",
                va="bottom" if r["pnl"] >= 0 else "top", fontsize=6.5, color="#6b7280")
    _despine(ax, ygrid=True)
    fig.suptitle("Seasonality of setups — all SB events tracked, acted PnL in R", fontsize=11)
    _caption(fig, f"source: modal sbdrl-data + promoted model (zero-shot US30USD, GC) · {gen}")
    fig.tight_layout(rect=(0, 0.03, 1, 0.96))
    fig.savefig(out)
    plt.close(fig)


def chart_perkz(per_symbol_bd: dict, out: Path, gen: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(8, 4.333), dpi=150, sharey=True)
    for ax, sym in zip(axes, SYMBOLS):
        kzs = [r["killzone"] for r in per_symbol_bd[sym]["by_killzone"]]
        exp = [r["expectancy_R"] or 0.0 for r in per_symbol_bd[sym]["by_killzone"]]
        n = [r["acted"] for r in per_symbol_bd[sym]["by_killzone"]]
        ax.bar(kzs, exp, color=_bar_colors(exp))
        ax.axhline(0, color="#6b7280", lw=0.8)
        for i, (e, nn) in enumerate(zip(exp, n)):
            ax.text(i, e, f"{e:+.2f}R\nn={nn}", ha="center",
                    va="bottom" if e >= 0 else "top", fontsize=6.5, color="#6b7280")
        ax.set_title(f"{sym}: expectancy per killzone (R)")
        _despine(ax, ygrid=True)
    axes[0].set_ylabel("expectancy (R / acted trade)")
    fig.suptitle("Per-killzone transfer performance (AM/PM scored; London no-trade)", fontsize=11)
    _caption(fig, f"source: modal sbdrl-data + promoted pool-w30-3sym model · {gen}")
    fig.tight_layout(rect=(0, 0.03, 1, 0.96))
    fig.savefig(out)
    plt.close(fig)


# ---------------------------------------------------------------- main ------
def r4(x):
    if isinstance(x, float):
        return round(x, 4)
    if isinstance(x, dict):
        return {k: r4(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [r4(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return round(float(x), 4)
    return x


def main() -> None:
    gen = datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")
    prov = ensure_data()
    bundle_path = build_advisor_bundle()

    events: dict[str, pd.DataFrame] = {}
    paths: dict[str, dict] = {}
    breakdown: dict[str, dict] = {}
    sym_out: dict[str, dict] = {}

    for sym in SYMBOLS:
        ev = score_symbol(sym, bundle_path)
        events[sym] = ev
        trades = ev[ev["acted"]].sort_index()
        sim01 = simulate(trades, 0.01)
        sim05 = simulate(trades, 0.005)
        sim01n = simulate(trades, 0.01, cost_R=NET_COST_R)
        sim05n = simulate(trades, 0.005, cost_R=NET_COST_R)
        paths[sym] = sim01
        rets = trades["ret_R"].to_numpy(dtype=float)
        bd = breakdowns(ev)
        breakdown[sym] = bd
        sym_out[sym] = {
            "n_events": int(len(ev)),
            "n_scored_bars": int(ev["n_scored_bars"].iloc[0]),
            "n_trades": int(len(trades)),
            "act_rate": round(float(len(trades) / len(ev)), 4) if len(ev) else None,
            "win_rate": round(float((rets > 0).mean()), 4) if len(rets) else None,
            "total_R": round(float(rets.sum()), 4) if len(rets) else 0.0,
            "expectancy_R": round(float(rets.mean()), 4) if len(rets) else None,
            "breakeven_cost_R": round(float(rets.mean()), 4) if len(rets) else None,
            "max_dd_R": sim01["max_dd_R"],
            "max_dd_usd_1pct": sim01["max_dd_usd"],
            "sharpe_per_trade": sim01["sharpe_per_trade"],
            "final_equity_1pct": sim01["final_equity"],
            "final_equity_05pct": sim05["final_equity"],
            "total_R_net_01R": sim01n["total_R"],
            "final_equity_1pct_net_01R": sim01n["final_equity"],
            "final_equity_05pct_net_01R": sim05n["final_equity"],
            "per_year": bd["per_year"],
            "per_month": bd["per_month"],
            "per_week": bd["per_week"],
            "by_dow": bd["by_dow"],
            "by_week_of_month": bd["by_week_of_month"],
            "by_killzone": bd["by_killzone"],
        }
        print(f"[{sym}] trades={len(trades)} total_R={rets.sum():.2f} "
              f"final_1pct=${sim01['final_equity']:.2f} final_05pct=${sim05['final_equity']:.2f} "
              f"net01_final_1pct=${sim01n['final_equity']:.2f}")

    pooled = pooled_seasonality(events)

    # month x dow heatmap grid (pooled acted pnl, R)
    all_ev = pd.concat(events.values())
    acted_all = all_ev[all_ev["acted"]]
    grid = np.zeros((12, 7))
    for (m, d), g in acted_all.groupby([acted_all.index.month, acted_all.index.day_of_week]):
        grid[m - 1, d] = g["ret_R"].sum()

    note = (
        "Zero-shot transfer test: promoted model "
        f"{PROMOTED_RUN} (trained on the ES+NAS100USD+NQ pool only; US30USD and GC "
        "never seen in training) scored over each symbol's FULL 1m history with "
        "sbdrl.advisor.advise_bars, killzones=['SB_AM','SB_PM'] (London no-trade, W13). "
        "Acted = the run's act rule (Mondrian conformal singleton {win} AND p_cal >= "
        "tuned p_thresh=0.5); calibrator/conformal refit on the promoted run's pooled "
        "OOS events (pool symbols only). Simulation: $10,000 account, pnl per acted "
        "trade = equity * risk_frac * ret_R, compounded in time order. Gross of costs; "
        "*_net_01R variants subtract 0.1R per trade. Breakdown pnl fields are in R "
        "(sum of ret_R over acted trades); win_rate over acted trades. Seasonality "
        "tracks ALL SB events (acted or not). Model file: h0d4r1/sbdrl-models "
        "model.pkl (md5-verified identical to the sbdrl-models volume copy)."
    )
    payload = {
        "generated_at": gen,
        "note": note,
        "sim": {
            "account_start": ACCOUNT_START,
            "risks": RISKS,
            "net_cost_R_variant": NET_COST_R,
            "killzones": KILLZONES,
            "model_run": PROMOTED_RUN,
            "model_repo": HF_MODEL_REPO,
            "model_md5": prov.get("model_md5_hf"),
            "symbols": sym_out,
        },
        "seasonality": pooled,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(r4(payload), indent=1) + "\n")
    print(f"[json] -> {OUT_JSON}")

    ASSETS.mkdir(parents=True, exist_ok=True)
    chart_equity(paths, ASSETS / "transfer-equity.png", gen)
    chart_yearly(breakdown, ASSETS / "transfer-yearly.png", gen)
    chart_heatmap_grid(grid, ASSETS / "transfer-dow-month-heatmap.png", gen)
    chart_seasonality(pooled, ASSETS / "transfer-seasonality.png", gen)
    chart_perkz(breakdown, ASSETS / "transfer-perkz.png", gen)
    print(f"[charts] -> {ASSETS}/transfer-*.png")


if __name__ == "__main__":
    sys.exit(main())
