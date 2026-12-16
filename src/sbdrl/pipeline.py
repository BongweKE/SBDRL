"""End-to-end feature + label build, shared by the CLI (`sbdrl features|label`) and Modal jobs.

Reads the cached UTC parquet from data/processed (or ingests from HF), computes the full feature
matrix, then finds confluence events (strict causal order sweep < MSS < FVG inside the
killzone — ADR-0009) and triple-barrier labels. Writes:
  - <processed>/features.parquet   (full feature matrix)
  - <processed>/labels.parquet       (event_time, direction, label, ret_R, mfe_R, mae_R, ...)
  - <runs_dir>/label_summary.json   (event counts per killzone, label distribution)

Event-scarcity variants (ROUND7 week-6 + ROUND8 week-7, VariantsConfig — off by default):
the same run also writes labels_w<w>.parquet (extra confluence windows: w45, w60),
labels_v<v>.parquet (extra barrier horizons: v30/v20 — same events, shorter horizon),
labels_w<w>_v<v>.parquet (window x horizon combos, e.g. w45_v30) and
labels_SB_<killzone>.parquet (per-killzone events at the killzone window, default w45),
with per-variant counts in the summary under "window_variants" / "vertical_variants" /
"combo_variants" / "killzone_variants" plus a flat "label_files" {file: n_events} map.

All knobs (confluence window/entry mode, barrier SL/TP modes, swing_n, volume gate, fracdiff d)
live in `sbdrl.config` — the old 30-vs-60 `window` drift between pipeline.py and cli.py is
gone: both default to `Config().confluence.window` (ROUND5 P0-5).
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from sbdrl.config import Config, Paths, apply_env_overrides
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
from sbdrl.labels import (
    find_confluence_events,
    label_variant_sets,
    triple_barrier_label,
    variant_suffix_meta,
)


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


def _label_summary(
    features: pd.DataFrame,
    events: pd.DataFrame,
    labels: pd.DataFrame,
    cfg: Config,
    window: int,
    vertical_bars: int,
) -> dict:
    """Per-set summary: event counts (per killzone), label distribution, config echo."""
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
    return {
        "n_events": int(len(events)),
        "direction_counts": events["direction"].value_counts().to_dict() if len(events) else {},
        "events_per_killzone": ev_kz,
        "killzone_bar_counts": kz,
        "label_distribution": labels["label"].value_counts().to_dict() if len(labels) else {},
        "mean_ret_R": float(labels["ret_R"].mean()) if len(labels) else None,
        "confluence_window": int(window),
        "entry_mode": cfg.confluence.entry_mode,
        "sl_mode": cfg.barrier.sl_mode,
        "tp_mode": cfg.barrier.tp_mode,
        "vertical_bars": int(vertical_bars),
    }


def build_labels(
    features: pd.DataFrame, cfg: Config, paths: Paths | None = None, window: int | None = None
) -> tuple[pd.DataFrame, dict]:
    """``window=None`` -> ``cfg.confluence.window``. Returns (labels, summary) for the
    DEFAULT (single-window, default-horizon) label set. The event-scarcity variant sets
    are emitted by ``run_features_and_labels`` via ``labels.label_variant_sets``."""
    base_window = cfg.confluence.window if window is None else int(window)
    events = find_confluence_events(features, cfg=cfg.confluence, window=base_window)
    # DoL for tp_mode="dol": use the enriched map already in the feature matrix when
    # present (same names), else compute the base one.
    if {"dol_buy", "dol_sell"} <= set(features.columns):
        dol = features[["dol_buy", "dol_sell"]]
    else:
        dol = draw_on_liquidity_levels(features)
    labels = triple_barrier_label(features, events, features["ATR"], cfg=cfg.barrier, dol=dol)
    summary = _label_summary(features, events, labels, cfg, base_window, cfg.barrier.vertical_bars)
    return labels, summary


def run_features_and_labels(
    cfg: Config,
    paths: Paths,
    out_features: Path,
    out_labels: Path,
    summary_path: Path,
    window: int | None = None,
) -> dict:
    """``window=None`` -> ``cfg.confluence.window`` (single source of truth, config.py).

    Always writes ``labels.parquet`` (default window x default vertical barrier), plus —
    when the variant flags are on (ROUND7 week-6 + ROUND8 week-7, ``VariantsConfig``; env
    ``SBDRL_VARIANTS`` via ``apply_env_overrides``) — ``labels_w<w>.parquet`` per extra
    confluence window, ``labels_v<v>.parquet`` per extra barrier horizon,
    ``labels_w<w>_v<v>.parquet`` per window x horizon combo and ``labels_SB_<kz>.parquet``
    per killzone, all in ONE features run. Per-variant event/label counts land in the
    summary under ``window_variants`` / ``vertical_variants`` / ``combo_variants`` /
    ``killzone_variants`` plus a flat ``label_files`` {file: n_events} map.
    """
    paths.ensure()
    cfg = apply_env_overrides(cfg)
    df = load_ohlcv(cfg, paths)
    feats = build_features(df, cfg)
    feats.to_parquet(out_features)
    base_window = cfg.confluence.window if window is None else int(window)
    dol = feats[["dol_buy", "dol_sell"]] if {"dol_buy", "dol_sell"} <= set(feats.columns) else None
    sets = label_variant_sets(feats, cfg, window=base_window, dol=dol)
    out_labels.parent.mkdir(parents=True, exist_ok=True)
    events, labels = sets[""]
    labels.to_parquet(out_labels)
    summary = _label_summary(feats, events, labels, cfg, base_window, cfg.barrier.vertical_bars)
    summary["label_files"] = {out_labels.name: int(len(labels))}
    window_variants: dict[str, dict] = {}
    vertical_variants: dict[str, dict] = {}
    combo_variants: dict[str, dict] = {}
    killzone_variants: dict[str, dict] = {}
    for suffix, (ev, lab) in sets.items():
        if suffix == "":
            continue
        v_window, v_vertical, v_kz = variant_suffix_meta(suffix, cfg, base_window)
        prefix = out_labels.stem  # "labels" (SPX) or "labels_NSXUSD" etc.
        out_path = out_labels.parent / f"{prefix}_{suffix}.parquet"
        lab.to_parquet(out_path)
        entry = _label_summary(feats, ev, lab, cfg, v_window, v_vertical)
        entry["file"] = out_path.name
        if v_kz is not None:
            entry["killzone"] = v_kz
            killzone_variants[v_kz] = entry
        elif "_v" in suffix:
            combo_variants[suffix] = entry
        elif suffix.startswith("w"):
            window_variants[suffix[1:]] = entry
        else:
            vertical_variants[suffix[1:]] = entry
        summary["label_files"][out_path.name] = int(len(lab))
    if window_variants:
        summary["window_variants"] = window_variants
    if vertical_variants:
        summary["vertical_variants"] = vertical_variants
    if combo_variants:
        summary["combo_variants"] = combo_variants
    if killzone_variants:
        summary["killzone_variants"] = killzone_variants
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2, default=str))
    summary["feature_shape"] = list(feats.shape)
    summary["features_path"] = str(out_features)
    summary["labels_path"] = str(out_labels)
    return summary
