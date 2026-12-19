"""Feature engineering: ICT/SMC detectors, microstructure, temporal, fracdiff, week-5 ICT layer."""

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
from sbdrl.features.ict_ext import (
    add_dol_map,
    add_fvg_metrics,
    add_htf_alignment,
    add_mss_features,
    add_premium_discount,
    add_sweep_features,
    add_week5_layer,
)
from sbdrl.features.microstructure import add_microstructure_features, session_segments
from sbdrl.features.news import NEWS_FEATURE_COLUMNS, add_news_features
from sbdrl.features.ote import (
    OTE_FEATURE_COLUMNS,
    SESS_FEATURE_COLUMNS,
    add_ote_session_features,
)
from sbdrl.features.temporal import add_fracdiff_returns, add_htf_context, add_overnight_features

# Feature groups by train-side drop prefix: ``--extra-drop-cols <prefix>`` ablates a whole
# group via select_feature_cols (prefix match). W40: the causal news group (all ``news_``).
# W41: the ICT OTE / session / dealing-range groups (features/ote.py) — ``ote_`` (entry-
# relative distances: FVG CE, nearest DoL, impulse-leg fib position + 62/70.5/79% band
# flags) and ``sess_`` (previous day / NY / London / Asia session and current-week-open
# reference distances, ATR-normalized) — see docs/features.md §9 and
# docs/research/ote-session-features-2026-12-19.md.
FEATURE_GROUPS: dict[str, tuple[str, ...]] = {
    "news_": tuple(NEWS_FEATURE_COLUMNS),
    "ote_": tuple(OTE_FEATURE_COLUMNS),
    "sess_": tuple(SESS_FEATURE_COLUMNS),
}

__all__ = [
    "detect_fvg",
    "detect_swings",
    "detect_mss",
    "detect_liquidity_sweeps",
    "detect_order_blocks",
    "liquidity_pool_levels",
    "draw_on_liquidity_levels",
    "add_dol_map",
    "add_fvg_metrics",
    "add_htf_alignment",
    "add_mss_features",
    "add_premium_discount",
    "add_sweep_features",
    "add_week5_layer",
    "add_htf_ref_features",
    "add_microstructure_features",
    "session_segments",
    "add_htf_context",
    "add_overnight_features",
    "add_fracdiff_returns",
    "add_news_features",
    "add_ote_session_features",
    "NEWS_FEATURE_COLUMNS",
    "OTE_FEATURE_COLUMNS",
    "SESS_FEATURE_COLUMNS",
    "FEATURE_GROUPS",
]
