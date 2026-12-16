"""End-to-end feature + label build, shared by the CLI (`sbdrl features|label`) and Modal jobs.

Reads the cached UTC parquet from data/processed (or ingests from HF), computes the full feature
matrix, then finds confluence events (strict causal order sweep < MSS < FVG inside the
killzone — ADR-0009) and triple-barrier labels. Writes:
  - <processed>/features.parquet   (full feature matrix)
  - <processed>/labels.parquet       (event_time, direction, label, ret_R, mfe_R, mae_R, ...)
  - <runs_dir>/label_summary.json   (event counts per killzone, label distribution)

All knobs (confluence window/entry mode, barrier SL/TP modes, swing_n, volume gate, fracdiff d)
live in `sbdrl.config` — the old 30-vs-60 `window` drift between pipeline.py and cli.py is
gone: both default to `Config().confluence.window` (ROUND5 P0-5).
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
    draw_on_liquidity_levels,
    liquidity_pool_levels,
)
from sbdrl.features.ict_ext import add_dol_map, add_week5_layer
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


def build_features(
    df: pd.DataFrame, cfg: Config, news_events: pd.DataFrame | None = None
) -> pd.DataFrame:
    """Full feature matrix on closed bars only (no lookahead — see ADR-0009 / tests).

    ``news_events=None`` loads news.csv from HF; pass an empty frame to skip (tests,
    offline runs). News flags are currently constant-0 on all confluence events (all
    events stamped 08:30 NY, never overlapping a killzone) — documented in docs/features.md,
    scheduling fix is a later task (ROUND5 P0-6).
    """
    df = add_time_features(add_session_flags(add_killzone_flags(df)))
    df = add_microstructure_features(
        df, atr_window=cfg.features.atr_window, enable_volume=cfg.features.enable_volume_features
    )
    if news_events is None:
        try:
            news_events = load_news_events(cfg.data, cfg.paths)
        except Exception:
            news_events = pd.DataFrame(columns=["news"])
    df = add_news_flags(df, news_events, cfg.features.news_before_min, cfg.features.news_after_min)
    df = pd.concat([df, detect_fvg(df)], axis=1)
    swings = detect_swings(df, cfg.features.swing_n)  # causal: pivots shifted by swing_n
    df = pd.concat(
        [df, swings], axis=1
    )  # swing_high/swing_low (in train.DROP_COLS) feed DoL/MSS layer
    df = pd.concat([df, detect_mss(df, swings, df["ATR"])], axis=1)
    pool_high, pool_low = liquidity_pool_levels(df)
    df = pd.concat([df, detect_liquidity_sweeps(df, pool_high, pool_low)], axis=1)
    df = pd.concat([df, detect_order_blocks(df, df["ATR"])], axis=1)
    df = add_htf_context(df, cfg.features.htf_timeframes)
    # Enriched DoL map (prev-day/week/session H/L + equal-H/L clusters + HTF FVG levels)
    # replaces the plain draw_on_liquidity_levels: same dol_buy/dol_sell names (still in
    # train.DROP_COLS) plus the week-5 scale-free distance features (ROUND6 item 3.1).
    df = pd.concat([df, add_dol_map(df, df["ATR"], cfg.features)], axis=1)
    # Week-5 ICT feature layer: FVG metrics, MSS displacement, sweep quality, premium/
    # discount, HTF alignment / bars-since-killzone-open / ATR percentile (ROUND6 item 3).
    df = pd.concat([df, add_week5_layer(df, cfg.features, pool_high, pool_low)], axis=1)
    df = add_fracdiff_returns(df, cfg.features.fracdiff_window, d=cfg.features.fracdiff_d)
    return df


def build_labels(
    features: pd.DataFrame, cfg: Config, paths: Paths | None = None, window: int | None = None
) -> tuple[pd.DataFrame, dict]:
    """``window=None`` -> ``cfg.confluence.window``. Returns (labels, summary)."""
    events = find_confluence_events(features, cfg=cfg.confluence, window=window)
    # DoL for tp_mode="dol": use the enriched map already in the feature matrix when
    # present (same names), else compute the base one.
    if {"dol_buy", "dol_sell"} <= set(features.columns):
        dol = features[["dol_buy", "dol_sell"]]
    else:
        dol = draw_on_liquidity_levels(features)
    labels = triple_barrier_label(features, events, features["ATR"], cfg=cfg.barrier, dol=dol)
    # per-killzone event counts
    kz = {
        c: int(features[c].sum()) for c in ["SB_London", "SB_AM", "SB_PM"] if c in features.columns
    }
    ev_kz = {"SB_London": 0, "SB_AM": 0, "SB_PM": 0}
    if len(events) and "killzone" in events.columns:
        ev_kz.update({k: int((events["killzone"] == k).sum()) for k in ev_kz})
    elif len(events):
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
        "confluence_window": cfg.confluence.window if window is None else window,
        "entry_mode": cfg.confluence.entry_mode,
        "sl_mode": cfg.barrier.sl_mode,
        "tp_mode": cfg.barrier.tp_mode,
        "vertical_bars": cfg.barrier.vertical_bars,
    }
    # Event-scarcity variants (ROUND6 diagnosis item 4): when enabled, also count events
    # per extra confluence window (labels for the variants are written by
    # run_features_and_labels as labels_w<w>.parquet).
    if window is None and cfg.confluence.enable_window_variants:
        variants: dict[str, dict] = {}
        for w in cfg.confluence.window_variants:
            ev_w = find_confluence_events(features, cfg=cfg.confluence, window=int(w))
            variants[str(int(w))] = {
                "n_events": int(len(ev_w)),
                "direction_counts": (
                    ev_w["direction"].value_counts().to_dict() if len(ev_w) else {}
                ),
            }
        summary["window_variants"] = variants
    return labels, summary


def run_features_and_labels(
    cfg: Config,
    paths: Paths,
    out_features: Path,
    out_labels: Path,
    summary_path: Path,
    window: int | None = None,
) -> dict:
    """``window=None`` -> ``cfg.confluence.window`` (single source of truth, config.py)."""
    paths.ensure()
    df = load_ohlcv(cfg, paths)
    feats = build_features(df, cfg)
    feats.to_parquet(out_features)
    labels, summary = build_labels(feats, cfg, paths, window=window)
    labels.to_parquet(out_labels)
    # optional event-scarcity variants: extra confluence windows -> labels_w<w>.parquet
    if window is None and cfg.confluence.enable_window_variants:
        dol = (
            feats[["dol_buy", "dol_sell"]]
            if {"dol_buy", "dol_sell"} <= set(feats.columns)
            else None
        )
        for w in cfg.confluence.window_variants:
            ev_w = find_confluence_events(feats, cfg=cfg.confluence, window=int(w))
            lab_w = triple_barrier_label(feats, ev_w, feats["ATR"], cfg=cfg.barrier, dol=dol)
            lab_w.to_parquet(out_labels.parent / f"labels_w{int(w)}.parquet")
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2, default=str))
    summary["feature_shape"] = list(feats.shape)
    summary["features_path"] = str(out_features)
    summary["labels_path"] = str(out_labels)
    return summary
