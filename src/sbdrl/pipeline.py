"""End-to-end feature + label build, shared by the CLI (`sbdrl features|label`) and Modal jobs.

Reads the cached UTC parquet from data/processed (or ingests from HF), computes the full feature
matrix, then finds confluence events (strict causal order sweep < MSS < FVG inside the
killzone — ADR-0009) and triple-barrier labels. Writes:
  - <processed>/features.parquet   (full feature matrix)
  - <processed>/labels.parquet       (event_time, direction, label, ret_R, mfe_R, mae_R, ...)
  - <runs_dir>/label_summary.json   (event counts per killzone, label distribution)

Variant matrix (ROUND7 week-6 + ROUND8 week-7; extended W9-B for the ROUND11 diagnosis
items 1-2 label/target matrix, VariantsConfig — off by default): with the enable flags on,
the same run also writes labels_w<w>.parquet (confluence windows 45/60/90),
labels_v<v>.parquet (barrier horizons 30/20 — same events, shorter horizon),
labels_w<w>_v<v>.parquet (window x horizon combos, e.g. w45_v30),
labels_SB_<killzone>.parquet (per-killzone events at the killzone window, default w45),
the barrier cross labels_tp15/tp30/slsweep/tpdol/...parquet (tp_r x sl_mode x tp_mode),
label-mode sets labels_labret/labmfe.parquet, entry sets labels_entrybar.parquet and
separation sets labels_sep5.parquet — files are labels_<symbol>_<suffix>.parquet with a
decodable suffix (labels.variant_spec). W11 (fix/w11-combos, ROUND12): the default
``VariantsConfig.extra_combos`` add the two winning axes combined — window x barrier
cells at w45/w60 (labels_w45_slsweep_tpdol/w45_slsweep/w45_tpdol/w60_slsweep_tpdol.parquet)
and sep5 at w45/w60 (labels_w45_sep5/w60_sep5.parquet); a combo is emitted only when every
axis it overrides has its enable lever on, so the default all-flags-off run still writes
only the byte-compatible labels_<symbol>.parquet. Per-variant counts land in the summary
under "window_variants" / "vertical_variants" / "combo_variants" (any cell overriding >= 2
axes, e.g. w45_v30 and the W11 w45_slsweep_tpdol / w45_sep5 cells) / "killzone_variants" /
"barrier_variants" / "label_mode_variants" / "entry_variants" / "separation_variants"
plus a flat "label_files" {file: n_events} map, "label_mode_counts" {mode: distribution},
a "variants_config" echo (incl. extra_combos)
and a per-killzone "cost_model" (R size, spread, cost_R — ROUND11 diagnosis item 2).

All knobs (confluence window/entry mode, barrier SL/TP modes, swing_n, volume gate, fracdiff d)
live in `sbdrl.config` — the old 30-vs-60 `window` drift between pipeline.py and cli.py is
gone: both default to `Config().confluence.window` (ROUND5 P0-5).
"""

from __future__ import annotations

import json
from dataclasses import asdict, replace
from pathlib import Path

import pandas as pd

from sbdrl.config import Config, Paths, apply_env_overrides
from sbdrl.data.loaders import ingest_symbol, load_cached
from sbdrl.data.news import (
    add_news_flags,
    load_cached_news2_events,
    load_cached_news_events,
    load_cached_news_headlines,
    load_news_events,
)
from sbdrl.data.sessions import add_killzone_flags, add_session_flags, add_time_features
from sbdrl.eval.costs import cost_model_per_killzone
from sbdrl.features.hmm import add_hmm_features
from sbdrl.features.htf import add_htf_ref_features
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
from sbdrl.features.news import add_news_features
from sbdrl.features.news2 import add_news2_features
from sbdrl.features.ote import add_ote_session_features
from sbdrl.features.temporal import add_fracdiff_returns, add_htf_context, add_overnight_features
from sbdrl.labels import (
    VariantSpec,
    find_confluence_events,
    label_variant_sets,
    triple_barrier_label,
    variant_spec,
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

    ``news_events=None`` loads the calendar events: first the processed parquet written by
    ``--job ingest-news`` (``load_cached_news_events``), else news.csv straight from HF; pass an
    empty frame to skip (tests, offline runs). Headline flow (``news_headlines.parquet``) is
    read from the processed cache when present, else the headline features are well-defined
    zeros. The W40 ``news_`` group (features/news.py, FEATURE_GROUPS["news_"]) is strictly
    causal except the two schedule features (public event schedule only) — ablate the whole
    group train-side with ``--extra-drop-cols news_``.
    """
    df = add_time_features(add_session_flags(add_killzone_flags(df)))
    df = add_microstructure_features(
        df, atr_window=cfg.features.atr_window, enable_volume=cfg.features.enable_volume_features
    )
    if news_events is None:
        try:
            news_events = load_cached_news_events(cfg.paths)
            if news_events is None:
                news_events = load_news_events(cfg.data, cfg.paths)
        except Exception:
            news_events = pd.DataFrame(columns=["news"])
    df = add_news_flags(df, news_events, cfg.features.news_before_min, cfg.features.news_after_min)
    # W40: killzone-aware causal news feature group ('news_' prefix — see features/news.py)
    try:
        headlines = load_cached_news_headlines(cfg.paths)
    except Exception:
        headlines = None
    df = add_news_features(df, news_events, headlines=headlines)
    # W46: extended ForexFactory calendar group ('news2_' prefix — features/news2.py,
    # data/news.py ingest-news2 -> processed/news2_events.parquet; None/missing -> zeros).
    # Ablate train-side with --extra-drop-cols news2_ (FEATURE_GROUPS["news2_"]).
    try:
        news2_events = load_cached_news2_events(cfg.paths)
    except Exception:
        news2_events = None
    df = add_news2_features(df, news2_events)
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
    # W15-a4 (f): overnight range/gap vs the previous (completed) session, in ATR units
    df = add_overnight_features(df)
    # W16 idea 2 (ADR-0013): HTF/session reference features (last-3-sessions OHLC, weekly/
    # monthly opens, prev-3-weeks H/L — all ATR-scaled, 'htf_'-prefixed, completed periods
    # only). Behind FeatureConfig.enable_htf_ref_features (default ON); the off arm is the
    # train-side `--extra-drop-cols htf_` prefix drop, not a second features run.
    if cfg.features.enable_htf_ref_features:
        df = pd.concat([df, add_htf_ref_features(df, df["ATR"])], axis=1)
    # Enriched DoL map (prev-day/week/session H/L + equal-H/L clusters + HTF FVG levels)
    # replaces the plain draw_on_liquidity_levels: same dol_buy/dol_sell names (still in
    # train.DROP_COLS) plus the week-5 scale-free distance features (ROUND6 item 3.1).
    df = pd.concat([df, add_dol_map(df, df["ATR"], cfg.features)], axis=1)
    # Week-5 ICT feature layer: FVG metrics, MSS displacement, sweep quality, premium/
    # discount, HTF alignment / bars-since-killzone-open / ATR percentile (ROUND6 item 3).
    df = pd.concat([df, add_week5_layer(df, cfg.features, pool_high, pool_low)], axis=1)
    # W41: ICT OTE / session / dealing-range feature groups (features/ote.py; groups
    # "ote_" and "sess_" in FEATURE_GROUPS, ablatable via --extra-drop-cols ote_ / sess_).
    # Needs the fvg_*/swing_*/dol_* columns above, so it is concatenated after them; all
    # causal (closed bars <= t only) — see docs/features.md §9 and the W41 research note.
    df = pd.concat([df, add_ote_session_features(df, df["ATR"], cfg.features.fvg_max_age)], axis=1)
    # W46 (lit-dl-drl DO-NEXT: regime as input, never a hard filter): the ``hmm_``
    # regime group (features/hmm.py + models/hmm.py) — causal rolling 60d 1h fit, bars
    # < t only, zero-NaN. OFF by default (byte-identical features); ON bakes the group
    # into the features parquet. The train-side arm is Modal ``--job train
    # --hmm-regimes K``, which computes the same group from the parquet's Close column.
    if cfg.features.enable_hmm_features:
        df = pd.concat(
            [
                df,
                add_hmm_features(
                    df,
                    n_states=cfg.features.hmm_states,
                    window_days=cfg.features.hmm_window_days,
                    refit_every_days=cfg.features.hmm_refit_every_days,
                    min_history_days=cfg.features.hmm_min_history_days,
                ),
            ],
            axis=1,
        )
    df = add_fracdiff_returns(df, cfg.features.fracdiff_window, d=cfg.features.fracdiff_d)
    return df


def _label_summary(
    features: pd.DataFrame,
    events: pd.DataFrame,
    labels: pd.DataFrame,
    cfg: Config,
    spec: VariantSpec,
) -> dict:
    """Per-set summary: event counts (per killzone), label distribution, variant-spec echo."""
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
    b, c = cfg.barrier, cfg.confluence
    return {
        "n_events": int(len(events)),
        "direction_counts": events["direction"].value_counts().to_dict() if len(events) else {},
        "events_per_killzone": ev_kz,
        "killzone_bar_counts": kz,
        "label_distribution": labels["label"].value_counts().to_dict() if len(labels) else {},
        "mean_ret_R": float(labels["ret_R"].mean()) if len(labels) else None,
        "confluence_window": int(spec.window),
        "vertical_bars": int(spec.vertical_bars),
        "entry_mode": spec.entry_mode if spec.entry_mode is not None else c.entry_mode,
        "min_separation": (
            spec.min_separation if spec.min_separation is not None else c.min_separation
        ),
        "min_move_atr": float(c.min_move_atr),
        "min_dol_r": float(spec.min_dol_r if spec.min_dol_r is not None else c.min_dol_r),
        # W20 (ADR-0015) spec axes echo
        "all_day": bool(spec.all_day),
        "min_dol_range_pts": float(
            spec.min_dol_range_pts if spec.min_dol_range_pts is not None else c.min_dol_range_pts
        ),
        "dol_range_pool": spec.dol_range_pool
        if spec.dol_range_pool is not None
        else c.dol_range_pool,
        "fvg_invalidate": spec.fvg_invalidate
        if spec.fvg_invalidate is not None
        else c.fvg_invalidate,
        "tp_r": float(spec.tp_r if spec.tp_r is not None else b.tp_r),
        "sl_mode": spec.sl_mode if spec.sl_mode is not None else b.sl_mode,
        "tp_mode": spec.tp_mode if spec.tp_mode is not None else b.tp_mode,
        "label_mode": spec.label_mode if spec.label_mode is not None else b.label_mode,
        "killzone": spec.killzone,
    }


def _spec_axis_families(spec: VariantSpec, cfg: Config, base_window: int) -> set[str]:
    """Which variant axis families a decoded :class:`VariantSpec` overrides
    (window / vertical / barrier / label_mode / entry / separation). Cells overriding
    >= 2 families are compound cells and land in the summary's ``combo_variants``
    (legacy ``w45_v30`` and the W11 ``extra_combos`` cells like ``w45_slsweep_tpdol``).
    """
    fams: set[str] = set()
    if spec.window != base_window:
        fams.add("window")
    if spec.vertical_bars != cfg.barrier.vertical_bars:
        fams.add("vertical")
    if spec.tp_r is not None or spec.sl_mode is not None or spec.tp_mode is not None:
        fams.add("barrier")
    if spec.label_mode is not None:
        fams.add("label_mode")
    if spec.entry_mode is not None:
        fams.add("entry")
    if spec.min_separation is not None:
        fams.add("separation")
    if spec.min_dol_r is not None:
        fams.add("filter")  # W16 (ADR-0013) mindol
    if spec.all_day:
        fams.add("window")  # W20 (ADR-0015) kzall: time axis
    if spec.min_dol_range_pts is not None or spec.dol_range_pool is not None:
        fams.add("filter")  # W20 (ADR-0015) dolrange
    if spec.fvg_invalidate is not None:
        fams.add("entry")  # W20 (ADR-0015) FVG invalidation rides the entry lever
    return fams


def build_labels(
    features: pd.DataFrame, cfg: Config, paths: Paths | None = None, window: int | None = None
) -> tuple[pd.DataFrame, dict]:
    """``window=None`` -> ``cfg.confluence.window``. Returns (labels, summary) for the
    DEFAULT (single-window, default-horizon) label set. The variant matrix is emitted by
    ``run_features_and_labels`` via ``labels.label_variant_sets``."""
    base_window = cfg.confluence.window if window is None else int(window)
    events = find_confluence_events(features, cfg=cfg.confluence, window=base_window)
    # DoL for tp_mode="dol": use the enriched map already in the feature matrix when
    # present (same names), else compute the base one.
    if {"dol_buy", "dol_sell"} <= set(features.columns):
        dol = features[["dol_buy", "dol_sell"]]
    else:
        dol = draw_on_liquidity_levels(features)
    labels = triple_barrier_label(features, events, features["ATR"], cfg=cfg.barrier, dol=dol)
    spec = VariantSpec(window=base_window, vertical_bars=cfg.barrier.vertical_bars)
    summary = _label_summary(features, events, labels, cfg, spec)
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
    when the variant flags are on (ROUND7 week-6 + ROUND8 week-7 + W9-B + W11
    ``extra_combos``, ``VariantsConfig``; env ``SBDRL_VARIANTS`` via
    ``apply_env_overrides``) — ``labels_w<w>.parquet`` per extra confluence window,
    ``labels_v<v>.parquet`` per extra barrier horizon, ``labels_w<w>_v<v>.parquet`` per
    window x horizon combo, ``labels_SB_<kz>.parquet`` per killzone, the W9-B barrier /
    label-mode / entry / separation cells, and the ``extra_combos`` compound cells (W11:
    w45/w60 x barrier cross + sep5 at w45/w60, emitted when every axis a combo overrides
    is enabled), all in ONE features run. Per-variant event/label counts land in the
    summary under ``window_variants`` / ``vertical_variants`` / ``combo_variants`` /
    ``killzone_variants`` / ``barrier_variants`` / ``label_mode_variants`` /
    ``entry_variants`` / ``separation_variants`` plus a flat ``label_files``
    {file: n_events} map.
    """
    paths.ensure()
    cfg = apply_env_overrides(cfg)
    # W40: make cfg.paths the actual run paths (Modal: /data/...) so build_features reads the
    # ingest-news processed parquets (news_events.parquet / news_headlines.parquet) from the
    # same volume the ingest job wrote.
    cfg = replace(cfg, paths=paths)
    df = load_ohlcv(cfg, paths)
    feats = build_features(df, cfg)
    feats.to_parquet(out_features)
    base_window = cfg.confluence.window if window is None else int(window)
    dol = feats[["dol_buy", "dol_sell"]] if {"dol_buy", "dol_sell"} <= set(feats.columns) else None
    sets = label_variant_sets(feats, cfg, window=base_window, dol=dol)
    out_labels.parent.mkdir(parents=True, exist_ok=True)
    events, labels = sets[""]
    labels.to_parquet(out_labels)
    default_spec = VariantSpec(window=base_window, vertical_bars=cfg.barrier.vertical_bars)
    summary = _label_summary(feats, events, labels, cfg, default_spec)
    summary["label_files"] = {out_labels.name: int(len(labels))}
    # W9-B: per-killzone cost model (ROUND11 diagnosis item 2) from the default events
    summary["cost_model"] = cost_model_per_killzone(labels, feats["ATR"], cfg.cost)
    summary["variants_config"] = {
        "windows": list(cfg.variants.windows),
        "verticals": list(cfg.variants.verticals),
        "combos": [list(c) for c in cfg.variants.combos],
        "killzone_window": cfg.variants.killzone_window,
        "tp_rs": list(cfg.variants.tp_rs),
        "sl_modes": list(cfg.variants.sl_modes),
        "tp_modes": list(cfg.variants.tp_modes),
        "label_modes": list(cfg.variants.label_modes),
        "entry_modes": list(cfg.variants.entry_modes),
        "min_separations": list(cfg.variants.min_separations),
        # W20 (ADR-0015)
        "fvg_invalidations": list(cfg.variants.fvg_invalidations),
        "dol_range_pts": list(cfg.variants.dol_range_pts),
        "dol_range_pools": list(cfg.variants.dol_range_pools),
        "extra_combos": [asdict(c) for c in cfg.variants.extra_combos],
        "enable_window_variants": cfg.variants.enable_window_variants,
        "enable_vertical_variants": cfg.variants.enable_vertical_variants,
        "enable_barrier_variants": cfg.variants.enable_barrier_variants,
        "enable_entry_variants": cfg.variants.enable_entry_variants,
        "enable_separation_variants": cfg.variants.enable_separation_variants,
        "enable_filter_variants": cfg.variants.enable_filter_variants,  # W16 mindol
    }
    window_variants: dict[str, dict] = {}
    vertical_variants: dict[str, dict] = {}
    combo_variants: dict[str, dict] = {}
    killzone_variants: dict[str, dict] = {}
    barrier_variants: dict[str, dict] = {}
    label_mode_variants: dict[str, dict] = {}
    entry_variants: dict[str, dict] = {}
    separation_variants: dict[str, dict] = {}
    label_mode_counts: dict[str, dict] = {cfg.barrier.label_mode: summary["label_distribution"]}
    for suffix, (ev, lab) in sets.items():
        if suffix == "":
            continue
        spec = variant_spec(suffix, cfg, base_window)
        prefix = out_labels.stem  # "labels" (SPX) or "labels_NSXUSD" etc.
        out_path = out_labels.parent / f"{prefix}_{suffix}.parquet"
        lab.to_parquet(out_path)
        entry = _label_summary(feats, ev, lab, cfg, spec)
        entry["file"] = out_path.name
        entry["suffix"] = suffix
        if spec.killzone is not None:
            killzone_variants[spec.killzone] = entry
        elif spec.all_day:  # W20 (ADR-0015): the all-day (killzone=None) "kzall" set
            killzone_variants["kzall"] = entry
        elif len(_spec_axis_families(spec, cfg, base_window)) >= 2:
            # compound cell overriding >= 2 axes: legacy w45_v30 and the W11 extra_combos
            # (w45_slsweep_tpdol, w45_slsweep, w45_tpdol, w60_slsweep_tpdol, w45_sep5,
            # w60_sep5)
            combo_variants[suffix] = entry
        elif spec.entry_mode is not None or spec.fvg_invalidate is not None:
            entry_variants[suffix] = entry  # W20: etick*/ote*/fvgbody ride the entry lever
        elif spec.min_separation is not None:
            separation_variants[suffix] = entry
        elif spec.label_mode is not None:
            label_mode_variants[suffix] = entry
            label_mode_counts[spec.label_mode] = entry["label_distribution"]
        elif spec.tp_r is not None or spec.sl_mode is not None or spec.tp_mode is not None:
            barrier_variants[suffix] = entry
        elif spec.window != base_window:
            window_variants[str(spec.window)] = entry
        else:
            vertical_variants[str(spec.vertical_bars)] = entry
        summary["label_files"][out_path.name] = int(len(lab))
    if window_variants:
        summary["window_variants"] = window_variants
    if vertical_variants:
        summary["vertical_variants"] = vertical_variants
    if combo_variants:
        summary["combo_variants"] = combo_variants
    if killzone_variants:
        summary["killzone_variants"] = killzone_variants
    if barrier_variants:
        summary["barrier_variants"] = barrier_variants
    if label_mode_variants:
        summary["label_mode_variants"] = label_mode_variants
        summary["label_mode_counts"] = label_mode_counts
    if entry_variants:
        summary["entry_variants"] = entry_variants
    if separation_variants:
        summary["separation_variants"] = separation_variants
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2, default=str))
    summary["feature_shape"] = list(feats.shape)
    summary["features_path"] = str(out_features)
    summary["labels_path"] = str(out_labels)
    return summary
