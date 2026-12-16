"""End-to-end feature + label build, shared by the CLI (`sbdrl features|label`) and Modal jobs.

Reads the cached UTC parquet from data/processed (or ingests from HF), computes the full feature
matrix, then finds windowed confluence events and triple-barrier labels. Writes:
  - <processed>/features.parquet   (full feature matrix)
  - <processed>/labels.parquet       (event_time, direction, label, ret_R, mfe_R, mae_R, ...)
  - <runs_dir>/label_summary.json   (event counts per killzone, label distribution)
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from sbdrl.config import Config, Paths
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
from sbdrl.labels import find_confluence_events, triple_barrier_label


def load_ohlcv(cfg: Config, paths: Paths, symbol: str | None = None, years=None) -> pd.DataFrame:
    symbol = symbol or cfg.data.symbol
    years = years or cfg.data.years
    df = load_cached(symbol, years, paths)
    if df is None:
        df = ingest_symbol(cfg.data, paths, years=years)
    return df


def build_features(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    df = add_time_features(add_session_flags(add_killzone_flags(df)))
    df = add_microstructure_features(df, atr_window=cfg.features.atr_window)
    events = load_news_events(cfg.data, cfg.paths)
    df = add_news_flags(df, events, cfg.features.news_before_min, cfg.features.news_after_min)
    df = pd.concat([df, detect_fvg(df)], axis=1)
    swings = detect_swings(df, cfg.features.swing_n)
    df = pd.concat([df, detect_mss(df, swings, df["ATR"])], axis=1)
    pool_high, pool_low = liquidity_pool_levels(df)
    df = pd.concat([df, detect_liquidity_sweeps(df, pool_high, pool_low)], axis=1)
    df = pd.concat([df, detect_order_blocks(df, df["ATR"])], axis=1)
    df = add_htf_context(df, cfg.features.htf_timeframes)
    df = add_fracdiff_returns(df, cfg.features.fracdiff_window)
    return df


def build_labels(
    features: pd.DataFrame, cfg: Config, paths: Paths, window: int = 30
) -> tuple[pd.DataFrame, dict]:
    events = find_confluence_events(features, window=window)
    labels = triple_barrier_label(features, events, features["ATR"])
    # per-killzone event counts
    kz = {
        c: int(features[c].sum()) for c in ["SB_London", "SB_AM", "SB_PM"] if c in features.columns
    }
    # events per killzone: map each event time to which killzone flag was on
    ev_kz = {"SB_London": 0, "SB_AM": 0, "SB_PM": 0}
    if len(events):
        for col in ev_kz:
            if col in features.columns:
                ev_kz[col] = int(features.loc[events.index, col].sum())
    summary = {
        "n_events": int(len(events)),
        "direction_counts": events["direction"].value_counts().to_dict() if len(events) else {},
        "events_per_killzone": ev_kz,
        "killzone_bar_counts": kz,
        "label_distribution": labels["label"].value_counts().to_dict() if len(labels) else {},
        "mean_ret_R": float(labels["ret_R"].mean()) if len(labels) else None,
        "confluence_window": window,
    }
    return labels, summary


def run_features_and_labels(
    cfg: Config,
    paths: Paths,
    out_features: Path,
    out_labels: Path,
    summary_path: Path,
    window: int = 30,
) -> dict:
    paths.ensure()
    df = load_ohlcv(cfg, paths)
    feats = build_features(df, cfg)
    feats.to_parquet(out_features)
    labels, summary = build_labels(feats, cfg, paths, window=window)
    labels.to_parquet(out_labels)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2, default=str))
    summary["feature_shape"] = list(feats.shape)
    summary["features_path"] = str(out_features)
    summary["labels_path"] = str(out_labels)
    return summary
