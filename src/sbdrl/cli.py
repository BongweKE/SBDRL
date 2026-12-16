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
    window: int = typer.Option(0, help="Confluence window in bars (0 = config default)"),
    variants: bool = typer.Option(
        False,
        "--variants",
        help="Also write the event-scarcity label variants in one run (ROUND7 week-6 + "
        "ROUND8 week-7): labels_w45/w60.parquet (confluence windows 45/60), "
        "labels_v30/v20.parquet (barrier horizon 30/20, same window-30 events), "
        "labels_w45_v30.parquet (window 45 x horizon 30 combo) and labels_SB_{London,AM,PM}"
        ".parquet (per-killzone events at window 45). Lists come from Config.variants; "
        "default off",
    ),
):
    """Build features + windowed confluence labels on the cached data; cache to parquet + summary."""
    from dataclasses import replace

    from sbdrl.pipeline import run_features_and_labels

    cfg = Config()
    if variants:
        # event-scarcity levers (ROUND6 item 4 / ROUND7 week-6 / ROUND8 week-7): label ALL
        # configured variants in one run — labels_w45/w60.parquet, labels_v30/v20.parquet,
        # the w45_v30 combo and the per-killzone labels_SB_*.parquet (env SBDRL_VARIANTS
        # can narrow this to "windows"/"verticals"; see config.apply_env_overrides)
        cfg = replace(
            cfg,
            variants=replace(
                cfg.variants, enable_window_variants=True, enable_vertical_variants=True
            ),
        )
    summary = run_features_and_labels(
        cfg,
        cfg.paths,
        out_features=cfg.paths.processed / "features.parquet",
        out_labels=cfg.paths.processed / "labels.parquet",
        summary_path=cfg.paths.runs / "label_summary.json",
        window=window
        if window > 0
        else None,  # None -> cfg.confluence.window (single source of truth)
    )
    rprint(f"[green]features+labels built[/green] {summary}")


@app.command()
def label(
    features: str = typer.Option("data/processed/features.parquet"),
    window: int = typer.Option(0, help="Confluence window in bars (0 = config default)"),
):
    """Find windowed confluence events + triple-barrier labels from a features parquet."""
    from sbdrl.labels import find_confluence_events, triple_barrier_label

    cfg = Config()
    df = pd.read_parquet(features)
    events = find_confluence_events(df, cfg=cfg.confluence, window=window if window > 0 else None)
    labels = triple_barrier_label(df, events, df["ATR"], cfg=cfg.barrier)
    labels.to_parquet("data/processed/labels.parquet")
    rprint(f"[green]events={len(events)} labels -> data/processed/labels.parquet[/green]")
    rprint(labels["label"].value_counts().to_dict())


@app.command()
def train(exp: str = typer.Option("gbm-baseline")):
    """Train the GBM advisor under walk-forward on cached features+labels (CPU)."""
    from sbdrl.train import train_advisor

    cfg = Config()
    result = train_advisor(
        features_path=cfg.paths.processed / "features.parquet",
        labels_path=cfg.paths.processed / "labels.parquet",
        cfg=cfg,
        paths=cfg.paths,
        exp=exp,
    )
    rprint(f"[green]trained[/green] run_id={result['run_id']}")
    rprint(result["metrics"]["oos_classification"])
    rprint(result["metrics"]["oos_trading"])


@app.command()
def eval(exp: str = typer.Option("gbm-baseline")):
    """Evaluate a run: classification + trading metrics + PBO/DSR (run on Modal)."""
    rprint("[yellow]eval: see sbdrl.eval; run via modal_app[/yellow]")


if __name__ == "__main__":
    app()
