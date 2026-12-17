"""sbdrl CLI: ingest, eda, features, label, train, eval, advise, model-card.

Run locally for dev (CPU) and on Modal for heavy runs — see docs/sops.md and
modal_app/app.py. Examples:
  sbdrl ingest --years 2021 2022 2023
  sbdrl eda --symbol SPXUSD
  sbdrl features --symbol SPXUSD --out data/processed/features.parquet
  sbdrl advise --run-dir runs/<run_id> --out advice.parquet --killzone SB_AM
  sbdrl model-card --run-dir runs/<run_id>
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
        help="Also write the full label-variant matrix in ONE run (ROUND7 week-6 + "
        "ROUND8 week-7 + W9-B ROUND11 items 1-2). Files are labels_<symbol>_<suffix>.parquet "
        "with a decodable suffix (labels.variant_spec); value lists come from "
        "Config.variants: confluence windows 45/60/90 (labels_w*.parquet), barrier "
        "horizons 30/20 (labels_v*.parquet), the w45_v30 combo, per-killzone "
        "labels_SB_{London,AM,PM}.parquet (window 45), the barrier cross tp_r {1.0,1.5,3.0} x "
        "sl_mode {sweep_extreme} x tp_mode {dol, dol_r} (labels_tp10/tp15/tp30/slsweep/tpdol/"
        "tpdolr/...parquet; dol_r = DoL capped at tp_r*R, W15-a1), "
        "label modes sign_ret_R/mfe_sign (labels_labret/labmfe.parquet), entry at the FVG-bar "
        "close (labels_entrybar.parquet) and min_separation 5 (labels_sep5.parquet). The "
        "default labels.parquet (w30 x v60, retrace entry, TP 2R / SL 1xATR, hit label) is "
        "always written unchanged. Env SBDRL_VARIANTS can narrow the axes "
        "(windows|verticals|barrier|entry|separation, comma-separated); default off",
    ),
):
    """Build features + windowed confluence labels on the cached data; cache to parquet + summary."""
    from dataclasses import replace

    from sbdrl.pipeline import run_features_and_labels

    cfg = Config()
    if variants:
        # label-variant matrix (ROUND6 item 4 / ROUND7 week-6 / ROUND8 week-7 / W9-B): label
        # ALL configured variant axes in one run — windows 45/60/90, verticals 30/20, the
        # w45_v30 combo, per-killzone labels_SB_*.parquet, the barrier cross
        # (tp_r x sl_mode x tp_mode), label modes, entry modes and min_separation variants
        # (env SBDRL_VARIANTS can narrow the axes; see config.apply_env_overrides)
        cfg = replace(
            cfg,
            variants=replace(
                cfg.variants,
                enable_window_variants=True,
                enable_vertical_variants=True,
                enable_barrier_variants=True,
                enable_entry_variants=True,
                enable_separation_variants=True,
                enable_filter_variants=True,  # W16 (ADR-0013): mindol cells (mdol* suffixes)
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
def train(
    exp: str = typer.Option("gbm-baseline"),
    min_act_rate: float = typer.Option(
        0.10,
        "--min-act-rate",
        help="W13: act-rate feasibility floor for the pooled act-rule tuning — the tuned "
        "(alpha, p_thresh) must act on >= this fraction of pooled val events; raise it "
        "(e.g. 0.30) to target the edge gate's n_trades >= 300 floor. Recorded in "
        "config.json + metrics.json[tuning]",
    ),
):
    """Train the GBM advisor under walk-forward on cached features+labels (CPU)."""
    from sbdrl.train import train_advisor

    cfg = Config()
    result = train_advisor(
        features_path=cfg.paths.processed / "features.parquet",
        labels_path=cfg.paths.processed / "labels.parquet",
        cfg=cfg,
        paths=cfg.paths,
        exp=exp,
        min_act_rate=min_act_rate,
    )
    rprint(f"[green]trained[/green] run_id={result['run_id']}")
    rprint(result["metrics"]["oos_classification"])
    rprint(result["metrics"]["oos_trading"])


@app.command()
def eval(exp: str = typer.Option("gbm-baseline")):
    """Evaluate a run: classification + trading metrics + PBO/DSR (run on Modal)."""
    rprint("[yellow]eval: see sbdrl.eval; run via modal_app[/yellow]")


@app.command("advise")
def advise(
    run_dir: str | None = typer.Option(
        None, "--run-dir", help="Finished run dir runs/<run_id> (run mode: per-event advice)"
    ),
    out: str = typer.Option("advice.parquet", help="Output advice parquet (+ .provenance.json)"),
    killzone: str | None = typer.Option(
        None, "--killzone", help="Filter to one killzone, e.g. SB_AM"
    ),
    killzones: str | None = typer.Option(
        None,
        "--killzones",
        help="W13 (ROUND13): comma-separated killzone filter, e.g. SB_AM,SB_PM. For ES runs "
        "use --killzones SB_AM,SB_PM — London is a NO-TRADE zone on ES at realistic cost "
        "(1.2R spread cost; ROUND13: London -1.040R net vs AM +0.268R / PM +0.158R). With a "
        "filter active the provenance expectancy is recomputed on the filtered event set",
    ),
    features: str | None = typer.Option(
        None, "--features", help="Bar-level historic mode: features parquet to score"
    ),
    model: str | None = typer.Option(
        None, "--model", help="Bar mode: joblib model bundle in the models dir"
    ),
    labels: str | None = typer.Option(
        None, "--labels", help="Bar mode: labels parquet (event direction per bar)"
    ),
    include_outside: bool = typer.Option(
        False,
        "--include-outside",
        help="Bar mode: also emit outside-killzone bars as tier-C abstains",
    ),
):
    """Emit the packaged historic advisor's per-bar advice for a finished run.

    Run mode (--run-dir): re-emits the run's OOS per-event advice
    {timestamp, killzone, direction, p_raw, p_cal, conformal_set, acted, tier} with tiers
    A (acted: conformal singleton {win} AND p_cal >= p_thresh) / B (watch) / C (abstain),
    plus a provenance sidecar (PR-AUC, coverage, ECE, PBO, DSR, edge-gate verdict).
    Bar mode (--features + --model): score killzone bars of a features parquet with a saved
    model bundle under the SAME act rule; outside killzones -> abstain. See docs/advisor.md.
    --killzone/--killzones filter the advice rows (W13: for ES runs --killzones SB_AM,SB_PM;
    London is no-trade on ES at 1.2R cost, ROUND13) and the provenance expectancy is
    recomputed on the filtered set.
    """
    from pathlib import Path

    from sbdrl.advisor import advise_bars, load_run_advice

    if run_dir:
        sheet = load_run_advice(Path(run_dir), killzone=killzone, killzones=killzones)
    elif features:
        if not model:
            raise typer.BadParameter("--model is required together with --features (bar mode)")
        sheet = advise_bars(
            features,
            model,
            labels_path=labels,
            killzone=killzone,
            killzones=killzones,
            include_outside=include_outside,
        )
    else:
        raise typer.BadParameter("give --run-dir (run mode) or --features + --model (bar mode)")
    advice_path, prov_path = sheet.to_parquet(out)
    rprint(f"[green]advice written[/green] {advice_path} (+ {prov_path.name})")
    rprint(f"  mode={sheet.mode} rows={len(sheet.advice):,} tiers={sheet.tier_counts()}")
    prov = sheet.provenance
    gate = prov.get("gate")
    if gate:
        tag = "PASS" if gate["passed"] else "FAIL"
        color = "green" if gate["passed"] else "red"
        rprint(
            f"  gate=[{color}]{tag}[/] "
            f"({gate['n_pass']}/{gate['n_total']} checks) "
            f"pr_auc={prov.get('pr_auc')} ece={prov.get('ece')} cov={prov.get('conformal_coverage_oos')} "
            f"pbo={prov.get('pbo')} dsr={prov.get('dsr_corrected')}"
        )
    rprint(f"  [dim]{prov.get('honest_finding')}[/dim]")


@app.command("model-card")
def model_card(
    run_dir: str = typer.Option(..., "--run-dir", help="Finished run dir runs/<run_id>"),
    out: str | None = typer.Option(
        None, "--out", help="Write the rendered card here (default: <run_dir>/model_card.md)"
    ),
    template: str = typer.Option(
        "docs/model-card-template.md", help="Model card template with {{placeholders}}"
    ),
):
    """Render docs/model-card-template.md with a run's metrics + edge-gate verdict."""
    from pathlib import Path

    from sbdrl.advisor import render_run_model_card

    text = render_run_model_card(Path(run_dir), Path(template))
    dest = Path(out) if out else Path(run_dir) / "model_card.md"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(text)
    rprint(f"[green]model card written[/green] {dest}")
    rprint(text)


if __name__ == "__main__":
    app()
