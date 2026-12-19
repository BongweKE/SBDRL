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
from sbdrl.features.temporal import add_fracdiff_returns, add_htf_context, add_overnight_features

# Feature groups by train-side drop prefix: ``--extra-drop-cols <prefix>`` ablates a whole
# group via select_feature_cols (prefix match). W40: the causal news group (all ``news_``).
FEATURE_GROUPS: dict[str, tuple[str, ...]] = {
    "news_": tuple(NEWS_FEATURE_COLUMNS),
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
    "NEWS_FEATURE_COLUMNS",
    "FEATURE_GROUPS",
]
