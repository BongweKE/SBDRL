#!/usr/bin/env python3
"""EDA charts of the RECENT 1m/5m data into dashboard/public/assets/.

Style: minimalist — white background, no gridlines (chart 1/4) or very light
y-grid (charts 2/3), single accent color #2563eb, default sans font
(DejaVu Sans; Inter not installed on this host), 150 dpi, ~1200x600 px,
small grey caption bottom-right with data source + fetched-at timestamp.

Charts:
  eda-es-1m-7d.png        ES=F 1m last 7d: candles aggregated 1m->30m for
                         legibility (raw bar count in caption) + volume panel,
                         Silver Bullet windows (10-11, 14-15 America/New_York)
                         shaded.
  eda-session-stats.png  avg true range per 1m bar and avg volume per 1m bar
                         by session (Asia 16:01-02:59 / London 03:00-09:29 /
                         NY 09:30-16:00, all America/New_York) over the 7d.
  eda-killzone-events.png  per-day count of SB-window "events" for ES=F:
                         a 1m bar inside a Silver Bullet window whose true
                         range is in the top quartile of that day's bars
                         (definition in caption; stacked by window).
  eda-5m-60d-trend.png   ES=F 5m close over 60d with 20/50 EMA (on 5m bars).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import mplfinance as mpf
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "dashboard" / "data" / "recent"
ASSETS = REPO / "dashboard" / "public" / "assets"
SUMMARY = REPO / "dashboard" / "public" / "data" / "recent.json"

ACCENT = "#2563eb"
GREY = "#9ca3af"
DARK = "#111827"
LIGHT_GRID = "#e5e7eb"
SHADE = "#2563eb"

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
    "svg.fonttype": "none",
})


def caption(fig, fetched_at: str, text: str) -> None:
    fig.text(0.99, 0.01,
             f"{text} · source: Yahoo Finance via yfinance · fetched {fetched_at}",
             ha="right", va="bottom", fontsize=6.5, color=GREY)


def despine(ax, ygrid: bool = False) -> None:
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if ygrid:
        ax.grid(axis="y", color=LIGHT_GRID, linewidth=0.6)
        ax.set_axisbelow(True)


def sb_windows(idx: pd.DatetimeIndex) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Silver Bullet windows (10-11, 14-15 NY) for each day in idx."""
    days = sorted({d.date() for d in idx})
    tz = idx.tz
    out = []
    for d in days:
        for h0, h1 in ((10, 11), (14, 15)):
            out.append((pd.Timestamp(d, tzinfo=tz).replace(hour=h0, minute=0),
                        pd.Timestamp(d, tzinfo=tz).replace(hour=h1, minute=0)))
    return out


def chart_es_1m_7d(es: pd.DataFrame, fetched_at: str) -> None:
    # aggregate 1m -> 30m for a legible 7d candle chart (raw count in caption)
    r = es.resample("30min").agg(
        {"Open": "first", "High": "max", "Low": "min", "Close": "last",
         "Volume": "sum"}).dropna()
    raw_n = len(es)

    style = mpf.make_mpf_style(
        base_mpf_style="default",
        marketcolors=mpf.make_marketcolors(
            up="#2563eb", down="#9ca3af", edge="inherit", wick="inherit",
            volume="inherit", ohlc="inherit"),
        gridstyle="", facecolor="white", edgecolor="#d1d5db",
        figcolor="white",
        rc={"axes.labelcolor": DARK, "xtick.color": "#6b7280",
            "ytick.color": "#6b7280", "font.size": 8,
            "axes.grid": False, "font.family": "DejaVu Sans"},
    )
    fig, axlist = mpf.plot(
        r, type="candle", volume=True, style=style,
        returnfig=True, figsize=(8, 4), tight_layout=False,
        datetime_format="%b %d", xrotation=0,
    )
    price_ax, vol_ax = axlist[0], axlist[1]
    # shade Silver Bullet windows (x is integer bar position in mplfinance)
    for w0, w1 in sb_windows(r.index):
        i0 = int(r.index.searchsorted(w0))
        i1 = int(r.index.searchsorted(w1))
        if i1 <= i0:
            continue
        for ax in (price_ax, vol_ax):
            ax.axvspan(i0 - 0.5, i1 - 0.5, color=SHADE, alpha=0.10,
                       linewidth=0, zorder=0)
    price_ax.set_ylabel("ES=F price (30m candles)", fontsize=8)
    vol_ax.set_ylabel("volume", fontsize=8)
    for ax in (price_ax, vol_ax):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.suptitle("ES=F 1m, last 7d — Silver Bullet windows (10-11, 14-15 NY) shaded",
                 fontsize=10, color=DARK, x=0.02, ha="left")
    fig.subplots_adjust(left=0.07, right=0.98, top=0.90, bottom=0.14, hspace=0.08)
    caption(fig, fetched_at,
            f"candles aggregated 1m→30m from {raw_n:,} raw 1m bars for legibility")
    fig.savefig(ASSETS / "eda-es-1m-7d.png", dpi=150)
    plt.close(fig)
    print("wrote eda-es-1m-7d.png", flush=True)


def session_of(ts: pd.Timestamp) -> str:
    t = ts.hour + ts.minute / 60.0
    if 9.5 <= t < 16.0:
        return "NY"
    if 3.0 <= t < 9.5:
        return "London"
    return "Asia"


def chart_session_stats(es: pd.DataFrame, fetched_at: str) -> None:
    df = es.copy()
    prev_close = df["Close"].shift(1)
    df["TR"] = pd.concat([
        df["High"] - df["Low"],
        (df["High"] - prev_close).abs(),
        (df["Low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    df["session"] = [session_of(ts) for ts in df.index]
    g = df.groupby("session").agg(atr=("TR", "mean"), vol=("Volume", "mean"))
    g = g.reindex(["Asia", "London", "NY"])

    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    for ax, col, label, fmt in (
        (axes[0], "atr", "avg true range per 1m bar (points)", "{:.2f}"),
        (axes[1], "vol", "avg volume per 1m bar (contracts)", "{:,.0f}"),
    ):
        bars = ax.bar(g.index, g[col], color=ACCENT, width=0.55,
                      alpha=1.0, zorder=3)
        bars[2].set_color(DARK)  # highlight NY session
        for b, v in zip(bars, g[col]):
            ax.text(b.get_x() + b.get_width() / 2, v, fmt.format(v),
                    ha="center", va="bottom", fontsize=8, color=DARK)
        ax.set_ylabel(label, fontsize=9)
        ax.set_ylim(0, g[col].max() * 1.18)
        despine(ax, ygrid=True)
    fig.suptitle("ES=F 1m, last 7d — session statistics", fontsize=10,
                 color=DARK, x=0.02, ha="left")
    fig.text(0.02, 0.895,
             "sessions in America/New_York: Asia 16:01-02:59 · London 03:00-09:29 · NY 09:30-16:00",
             fontsize=7.5, color="#6b7280", ha="left")
    fig.subplots_adjust(left=0.08, right=0.98, top=0.82, bottom=0.16, wspace=0.3)
    caption(fig, fetched_at, f"n={len(es):,} 1m bars")
    fig.savefig(ASSETS / "eda-session-stats.png", dpi=150)
    plt.close(fig)
    print("wrote eda-session-stats.png", flush=True)


def chart_killzone_events(es: pd.DataFrame, fetched_at: str) -> None:
    df = es.copy()
    prev_close = df["Close"].shift(1)
    df["TR"] = pd.concat([
        df["High"] - df["Low"],
        (df["High"] - prev_close).abs(),
        (df["Low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    df["date"] = df.index.date
    df["tod"] = df.index.hour + df.index.minute / 60.0

    days = sorted(df["date"].unique())
    rows = []
    for d in days:
        day = df[df["date"] == d]
        if len(day) < 30:
            q75 = np.nan
        else:
            q75 = day["TR"].quantile(0.75)
        c_am = int(((day["tod"] >= 10) & (day["tod"] < 11) & (day["TR"] >= q75)).sum())
        c_pm = int(((day["tod"] >= 14) & (day["tod"] < 15) & (day["TR"] >= q75)).sum())
        rows.append({"date": pd.Timestamp(d), "SB 10-11": c_am, "SB 14-15": c_pm})
    k = pd.DataFrame(rows).set_index("date")

    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(k))
    b1 = ax.bar(x, k["SB 10-11"], width=0.6, color=ACCENT, label="SB 10:00-11:00 NY", zorder=3)
    b2 = ax.bar(x, k["SB 14-15"], bottom=k["SB 10-11"], width=0.6, color=GREY,
                label="SB 14:00-15:00 NY", zorder=3)
    for xi, (a, b) in enumerate(zip(k["SB 10-11"], k["SB 14-15"])):
        if a + b > 0:
            ax.text(xi, a + b, str(a + b), ha="center", va="bottom",
                    fontsize=8, color=DARK)
    ax.set_xticks(x)
    ax.set_xticklabels([d.strftime("%b %d") for d in k.index])
    ax.set_ylabel("SB-window events (count of 1m bars)", fontsize=9)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    despine(ax, ygrid=True)
    ax.set_title("ES=F 1m last 7d — Silver Bullet window events per day\n"
                 "(event = 1m bar inside the window with true range ≥ that day's 75th pct)",
                 fontsize=9.5, color=DARK, loc="left")
    fig.subplots_adjust(left=0.09, right=0.98, top=0.84, bottom=0.14)
    caption(fig, fetched_at, f"n={len(es):,} 1m bars")
    fig.savefig(ASSETS / "eda-killzone-events.png", dpi=150)
    plt.close(fig)
    print("wrote eda-killzone-events.png", flush=True)


def chart_5m_60d_trend(es5: pd.DataFrame, fetched_at: str) -> None:
    df = es5.copy()
    df["ema20"] = df["Close"].ewm(span=20, adjust=False).mean()
    df["ema50"] = df["Close"].ewm(span=50, adjust=False).mean()

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(df.index, df["Close"], color=ACCENT, linewidth=0.9,
            label="ES=F close (5m)", zorder=3)
    ax.plot(df.index, df["ema20"], color=DARK, linewidth=1.1,
            label="EMA 20 (5m)", zorder=4)
    ax.plot(df.index, df["ema50"], color=GREY, linewidth=1.1,
            label="EMA 50 (5m)", zorder=4)
    ax.set_ylabel("ES=F price", fontsize=9)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=0))
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    despine(ax, ygrid=True)
    ax.set_title("ES=F 5m close, last 60d, with 20/50 EMA", fontsize=10,
                 color=DARK, loc="left")
    fig.subplots_adjust(left=0.08, right=0.98, top=0.90, bottom=0.14)
    caption(fig, fetched_at, f"n={len(df):,} 5m bars")
    fig.savefig(ASSETS / "eda-5m-60d-trend.png", dpi=150)
    plt.close(fig)
    print("wrote eda-5m-60d-trend.png", flush=True)


def main() -> int:
    ASSETS.mkdir(parents=True, exist_ok=True)
    fetched_at = json.loads(SUMMARY.read_text())["fetched_at"]
    es = pd.read_parquet(DATA / "ES_1m.parquet", engine="pyarrow")
    es5 = pd.read_parquet(DATA / "ES_5m.parquet", engine="pyarrow")
    chart_es_1m_7d(es, fetched_at)
    chart_session_stats(es, fetched_at)
    chart_killzone_events(es, fetched_at)
    chart_5m_60d_trend(es5, fetched_at)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
