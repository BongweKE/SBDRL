"""sbdrl CLI: ingest, eda, features, label, train, eval.

Run locally for dev (CPU) and on Modal for heavy runs — see docs/sops.md and
modal_app/app.py. Examples:
  sbdrl ingest --years 2021 2022 2023
  sbdrl eda --symbol SPXUSD
  sbdrl features --symbol SPXUSD --out data/processed/features.parquet
"""

from __future__ import annotations

import pandas as pd
import typer
from rich import print as rprint

from sbdrl.config import Config

app = typer.Typer(help="SBDRL — Silver Bullet ML advisor toolkit", no_args_is_help=True)


@app.command()
def ingest(years: list[int] = typer.Option(None, help="Years to ingest (default all)")):
    """Download + parse HF 1-min data into a cached UTC parquet."""
    from sbdrl.data.loaders import ingest_symbol, load_cached

    cfg = Config()
    yrs = tuple(years) if years else cfg.data.years
    cached = load_cached(cfg.data.symbol, yrs, cfg.paths)
    if cached is not None:
        rprint(f"[green]cached[/green] {len(cached):,} bars -> data/processed/")
        return
    df = ingest_symbol(cfg.data, cfg.paths, years=yrs)
    rprint(f"[green]ingested[/green] {len(df):,} bars")


@app.command()
def eda(symbol: str = typer.Option("SPXUSD"), out: str = typer.Option("runs/eda")):
    """Exploratory data analysis: session/killzone distribution, gaps, tz validation, plots."""
    from pathlib import Path

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from sbdrl.data.loaders import ingest_symbol, load_cached
    from sbdrl.data.sessions import (
        add_killzone_flags,
        add_session_flags,
        add_time_features,
        to_new_york,
    )

    cfg = Config()
    df = load_cached(symbol, paths=cfg.paths) or ingest_symbol(cfg.data, cfg.paths)
    df = add_time_features(add_session_flags(add_killzone_flags(df)))

    outdir = Path(out)
    outdir.mkdir(parents=True, exist_ok=True)
    ny_hour = to_new_york(df.index).hour
    fig, axes = plt.subplots(3, 1, figsize=(12, 10))
    df.groupby(ny_hour)["In_SB_Window"].sum().plot.bar(ax=axes[0], title="Killzone bars by NY hour")
    df["ret_1"].groupby(ny_hour).std().plot(
        ax=axes[1], title="Volatility (std of 1m ret) by NY hour"
    )
    df["Volume"].groupby(ny_hour).mean().plot(ax=axes[2], title="Avg volume by NY hour")
    fig.tight_layout()
    fig.savefig(outdir / "eda_by_hour.png", dpi=120)
    summary = {
        "rows": int(len(df)),
        "start": str(df.index.min()),
        "end": str(df.index.max()),
        "killzone_counts": df[["SB_London", "SB_AM", "SB_PM"]].sum().to_dict(),
        "session_counts": {c: int(df[c].sum()) for c in df.columns if c.startswith("Session_")},
    }
    import json

    (outdir / "eda_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    rprint(f"[green]EDA written to {outdir}/[/green]")
    rprint(summary)


@app.command()
def features(
    symbol: str = typer.Option("SPXUSD"), out: str = typer.Option("data/processed/features.parquet")
):
    """Build the full feature set (ICT + microstructure + HTF + fracdiff) and cache to parquet."""
    from sbdrl.data.loaders import ingest_symbol, load_cached
    from sbdrl.data.news import add_news_flags, load_news_events
    from sbdrl.data.sessions import add_killzone_flags, add_session_flags, add_time_features
    from sbdrl.features.ict import (
        detect_fvg,
        detect_liquidity_sweeps,
        detect_mss,
        detect_order_blocks,
        detect_swings,
        liquidity_pool_levels,
    )
    from sbdrl.features.microstructure import add_microstructure_features
    from sbdrl.features.temporal import add_fracdiff_returns, add_htf_context

    cfg = Config()
    df = load_cached(symbol, paths=cfg.paths) or ingest_symbol(cfg.data, cfg.paths)
    df = add_time_features(add_session_flags(add_killzone_flags(df)))
    df = add_microstructure_features(df, atr_window=cfg.features.atr_window)
    events = load_news_events(cfg.data, cfg.paths)
    df = add_news_flags(df, events, cfg.features.news_before_min, cfg.features.news_after_min)
    fvg = detect_fvg(df)
    swings = detect_swings(df, cfg.features.swing_n)
    df = pd.concat([df, fvg], axis=1)
    df["ATR"] = df["ATR"]  # ensure present
    mss = detect_mss(df, swings, df["ATR"])
    pool_high, pool_low = liquidity_pool_levels(df)
    sweeps = detect_liquidity_sweeps(df, pool_high, pool_low)
    ob = detect_order_blocks(df, df["ATR"])
    df = pd.concat([df, mss, sweeps, ob], axis=1)
    df = add_htf_context(df, cfg.features.htf_timeframes)
    df = add_fracdiff_returns(df, cfg.features.fracdiff_window)
    df.to_parquet(out)
    rprint(f"[green]features -> {out}[/green] shape={df.shape}")


@app.command()
def label(
    symbol: str = typer.Option("SPXUSD"),
    features: str = typer.Option("data/processed/features.parquet"),
):
    """Find confluence events + triple-barrier labels."""
    import pandas as pd

    from sbdrl.labels import find_confluence_events, triple_barrier_label

    df = pd.read_parquet(features)
    events = find_confluence_events(df)
    labels = triple_barrier_label(df, events, df["ATR"])
    labels.to_parquet("data/processed/labels.parquet")
    rprint(f"[green]events={len(events)} labels -> data/processed/labels.parquet[/green]")
    rprint(labels["label"].value_counts().to_dict())


@app.command()
def train(exp: str = typer.Option("gbm-baseline")):
    """Train the GBM advisor under anchored walk-forward (heavy: run on Modal)."""
    rprint(
        "[yellow]train: implement per docs/research-plan.md; run via modal_app (GPU optional)[/yellow]"
    )


@app.command()
def eval(exp: str = typer.Option("gbm-baseline")):
    """Evaluate a run: classification + trading metrics + PBO/DSR (run on Modal)."""
    rprint("[yellow]eval: see sbdrl.eval; run via modal_app[/yellow]")


if __name__ == "__main__":
    app()
