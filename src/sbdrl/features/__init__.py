"""Feature engineering: ICT/SMC detectors, microstructure, temporal, fracdiff, week-5 ICT layer."""

from sbdrl.features.dl_ssl import DL_FEATURE_COLUMNS, join_dl_sidecar, load_sidecar
from sbdrl.features.hmm import HMM_FEATURE_COLUMNS, add_hmm_features, hmm_feature_columns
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
from sbdrl.features.news2 import (
    NEWS2_FEATURE_COLUMNS,
    add_news2_features,
    add_news2_features_to_pool,
)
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
# W45: the frozen-SSL-encoder embedding group (features/dl_ssl.py) — ``dl_`` = dl_emb_0..63,
# joined from the dl_emb_<tag>.parquet sidecar by the Modal ssl-join glue onto the pool
# parquet (features_pool_..._dlv3.parquet); ablate with --extra-drop-cols dl_ (X2 control).
# See docs/features.md §10 and docs/research/w45-ssl-2026-12-19.md.
# W46: the extended ForexFactory calendar group (features/news2.py, data/news.py
# ingest-news2) — ``news2_`` = schedule + surprise + FOMC features on the intraday-timestamped
# USD high/medium calendar 2007->2028 (news.csv only covered 08:30 NFP/CPI/PPI 2021-23);
# ablate with --extra-drop-cols news2_ INDEPENDENTLY of news_ (docs/research/w46-news2-2026-12-19.md).
FEATURE_GROUPS: dict[str, tuple[str, ...]] = {
    "news_": tuple(NEWS_FEATURE_COLUMNS),
    "news2_": tuple(NEWS2_FEATURE_COLUMNS),
    "ote_": tuple(OTE_FEATURE_COLUMNS),
    "sess_": tuple(SESS_FEATURE_COLUMNS),
    # W46 (lit-dl-drl DO-NEXT: regime as input, never a hard filter): the HMM regime
    # group (features/hmm.py + models/hmm.py) — ``hmm_state0..2`` filtered posteriors,
    # ``hmm_regime`` (argmax), ``hmm_vol_state`` (highest-variance state). Causal rolling
    # 60d 1h fit (bars < t only); see docs/features.md §11 and
    # docs/research/w46-hmm-seedbag-2026-12-19.md.
    "hmm_": tuple(HMM_FEATURE_COLUMNS),
    "dl_": tuple(DL_FEATURE_COLUMNS),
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
    "add_news2_features",
    "add_news2_features_to_pool",
    "add_ote_session_features",
    "add_hmm_features",
    "NEWS_FEATURE_COLUMNS",
    "NEWS2_FEATURE_COLUMNS",
    "OTE_FEATURE_COLUMNS",
    "SESS_FEATURE_COLUMNS",
    "HMM_FEATURE_COLUMNS",
    "hmm_feature_columns",
    "DL_FEATURE_COLUMNS",
    "join_dl_sidecar",
    "load_sidecar",
    "FEATURE_GROUPS",
]
