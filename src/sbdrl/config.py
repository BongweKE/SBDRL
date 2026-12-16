"""Central configuration: data source, killzones, sessions, paths.

All paths are relative to the repo root. All timestamps are stored in UTC
internally; New York (America/New_York) is used only to derive killzones and
sessions, via the IANA tz database so DST is handled correctly (never fixed
UTC offsets). See ADR-0003 (timezones) and docs/data.md.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]  # .../SBDRL (src/sbdrl/config.py -> parents[2])

# ---- Data source (Hugging Face, public, apache-2.0) ------------------------
HF_REPO_ID = "h0d4r1/SPX"  # https://huggingface.co/datasets/h0d4r1/SPX
HF_REPO_TYPE = "dataset"
HF_BASE_URL = f"https://huggingface.co/datasets/{HF_REPO_ID}/resolve/main/"
# Pinned dataset revision (commit sha). Every run artifact (runs/<run_id>/config.json)
# must record this revision + a data hash so evals are reproducible (ROUND5 P0/P1).
# Matches evals/baseline.json. Accept override via CLI/env (SBDRL_DATASET_REVISION).
HF_DATASET_REVISION = "283f84cfd31abd344a9899ec5efdba2f3660f902"
# Yearly 1-minute bars, MetaTrader export, headerless: Date,Time,Open,High,Low,Close,Volume
HF_YEARS = [y for y in range(2010, 2024) if y != 2013]  # 2013 is absent in the dataset
HF_NEWS_FILE = "news.csv"  # Date,Time,News  (NFP/CPI/PPI ... events)

SYMBOL = "SPXUSD"  # S&P 500 CFD, 1-minute bars

# Timezone of the CSV "Time" column in the MT4 export. This is an ASSUMPTION that
# must be validated in EDA (docs/research-plan.md, step 1): we expect volatility
# to peak during the NY session once converted. Default matches the prior
# working assumption that bar hour == New York hour.
SOURCE_TZ = "America/New_York"

# ---- Silver Bullet killzones (New York local time) -------------------------
# ICT Silver Bullet: three 60-minute windows per day (EST/NY local).
KILLZONES: dict[str, tuple[int, int]] = {
    "SB_London": (3, 4),  # 03:00-04:00 NY  (London open)
    "SB_AM": (10, 11),  # 10:00-11:00 NY  (NY AM — PRIMARY)
    "SB_PM": (14, 15),  # 14:00-15:00 NY  (NY PM)
}
PRIMARY_KILLZONE = "SB_AM"

# ---- Trading sessions (New York local time, inclusive start, exclusive end) -
SESSIONS: dict[str, tuple[int, int]] = {
    "Asian": (20, 24),  # 20:00-24:00 NY (wraps past midnight)
    "London": (3, 11),
    "NY": (10, 17),
}

# ---- News event flag window -------------------------------------------------
NEWS_BEFORE_MIN = 15
NEWS_AFTER_MIN = 30
HIGH_IMPACT_NEWS = {"NFP", "CPI", "PPI", "FOMC", "GDP", "PCE", "Retail Sales", "ISM"}

# ---- Paths ------------------------------------------------------------------
DATA_DIR = REPO_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
RUNS_DIR = REPO_ROOT / "runs"
MODELS_DIR = REPO_ROOT / "models"

# ---- Run / experiment tracking ---------------------------------------------
# run_id format: <experiment>-<git_sha_short>-<yyyymmdd-hhmmss>
RUN_ID_FORMAT = "{exp}-{sha}-{ts}"

# ---- Modal (see docs/sops.md, modal_app/app.py) -----------------------------
MODAL_APP_NAME = "sbdrl"
MODAL_VOLUME_DATA = "sbdrl-data"  # cached datasets  -> mounted at /data
MODAL_VOLUME_RUNS = "sbdrl-runs"  # run artifacts    -> mounted at /runs
MODAL_VOLUME_MODELS = "sbdrl-models"  # model weights    -> mounted at /models
MODAL_GPU_DEFAULT = "L40S"  # best $/hr for training (A100/H100 when needed)
MODAL_TIMEOUT_S = 4 * 3600


@dataclass(frozen=True)
class Paths:
    repo_root: Path = REPO_ROOT
    data: Path = DATA_DIR
    raw: Path = RAW_DIR
    processed: Path = PROCESSED_DIR
    runs: Path = RUNS_DIR
    models: Path = MODELS_DIR

    def ensure(self) -> None:
        for p in (self.data, self.raw, self.processed, self.runs, self.models):
            p.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class DataConfig:
    hf_repo_id: str = HF_REPO_ID
    hf_base_url: str = HF_BASE_URL
    hf_revision: str = HF_DATASET_REVISION  # pinned dataset revision (run artifacts record this)
    years: tuple[int, ...] = tuple(HF_YEARS)
    news_file: str = HF_NEWS_FILE
    symbol: str = SYMBOL
    source_tz: str = SOURCE_TZ
    cache: bool = True
    # Source layout inside the HF repo: "mt4_csv" (default — yearly
    # DAT_MT_<symbol>_M1_<YYYY>.csv files, CSV Time in source_tz) or "parquet"
    # (single file per symbol with ts already in UTC, e.g.
    # syncster-data/historical-market-data data/futures/1m/ES.parquet — ROUND11 W9).
    # source_file is the parquet path inside the repo ("" -> "<symbol>.parquet").
    source_format: str = "mt4_csv"
    source_file: str = ""


@dataclass(frozen=True)
class FeatureConfig:
    atr_window: int = 14
    swing_n: int = 5  # pivot lookback for liquidity pools (pivots are causal, see features/ict.py)
    htf_timeframes: tuple[str, ...] = ("15min", "1h", "4h", "1D")
    fracdiff_window: int = 250
    fracdiff_d: float = (
        0.4  # pinned FFD order d (no full-sample ADF grid search -> no cross-time leak)
    )
    news_before_min: int = NEWS_BEFORE_MIN
    news_after_min: int = NEWS_AFTER_MIN
    # Volume block (illiq_amihud, ofi, vwap_dev) gate. "auto" (default, ROUND11 W9):
    # ON iff the ingested frame actually carries nonzero volume — ES/NQ futures yes,
    # SPX CFD (Volume=0 on every bar of h0d4r1/SPX) no, where the block would be NaN
    # everywhere -> dead features (ROUND5 P0-6). Explicit True/False overrides "auto".
    # Resolved against the data frame in features/microstructure.py.
    enable_volume_features: bool | str = "auto"
    # ---- week-5 ICT feature layer (ROUND6 diagnosis item 3; features/ict_ext.py) ----
    # All causal (closed bars <= t only); see docs/features.md §7.
    dol_equal_lookback: int = 50  # bars of confirmed swing H/L scanned for equal clusters
    dol_equal_tol_atr: float = 0.1  # equal-high/low tolerance = 0.1 * ATR
    htf_fvg_timeframes: tuple[str, ...] = ("4h", "1D")  # HTF FVG levels as DoL candidates
    htf_fvg_lookback: int = 2  # last N closed HTF bars whose FVG zones count as DoL
    fvg_max_age: int = 200  # FVG age cap in bars (older -> NaN age)
    mss_disp_k: float = 1.0  # displacement-bar threshold for n_disp_bars_since_mss (body > k*ATR)
    sweep_window: int = 30  # bars for both_sides_swept (default = confluence window)
    pd_roll_window: int = 20  # rolling dealing-range window for pd_pos_roll
    atr_pctile_days: int = 20  # ATR percentile lookback in sessions (completed days only)
    htf_slope_bars: tuple[tuple[str, int], ...] = (
        ("15min", 4),
        ("1h", 12),
        ("4h", 6),
    )  # (timeframe, HTF bars back) for slope_<tf>_atr


@dataclass(frozen=True)
class BarrierConfig:
    """Triple-barrier label configuration (default = classic triple barrier)."""

    tp_r: float = 2.0  # take-profit at entry + tp_r * risk (tp_mode="2R")
    sl_atr_mult: float = (
        1.0  # stop-loss at entry - sl_atr_mult * ATR (per direction, sl_mode="atr")
    )
    vertical_bars: int = 60  # vertical barrier (max holding period in bars) = label horizon
    # Label variants (ROUND5 P0-5; keep triple-barrier as default):
    sl_mode: str = "atr"  # "atr" (default) | "sweep_extreme" (SL beyond the swept extreme)
    tp_mode: str = "2R"  # "2R" (default) | "dol" (TP at the opposing draw-on-liquidity)


@dataclass(frozen=True)
class ConfluenceConfig:
    """Silver Bullet confluence event spec (ROUND5 P0-5, ADR-0009).

    Canonical ICT sequence, strictly ordered and time-boxed inside the killzone:
    idx_sweep < idx_mss < idx_fvg, all within ``window`` bars and inside the killzone.
    """

    window: int = (
        30  # bars; ICT setups complete in minutes -> 15-30 (was 30-vs-60 drift cli/pipeline)
    )
    min_separation: int = 10  # min bars between kept events (first of a cluster is kept)
    entry_mode: str = "fvg_retrace"  # "fvg_retrace" (ICT entry on retrace into the FVG) | "fvg_bar"
    retrace_bars: int = 10  # max bars after the FVG bar to wait for the retrace entry
    require_killzone_members: bool = True  # sweep & MSS bars must also be inside the killzone
    # Event-scarcity window variants (ROUND6 item 4 / ROUND7 week-6): LEGACY alias kept for
    # backward compatibility — the source of truth is now ``VariantsConfig`` below. When
    # ``enable_window_variants`` is on, the pipeline also labels ``window_variants``
    # (e.g. 45) alongside ``window``. Default OFF = only ``window`` is used.
    # The train-window lever belongs to train.py (other agent).
    window_variants: tuple[int, ...] = (45,)
    enable_window_variants: bool = False


@dataclass(frozen=True)
class VariantsConfig:
    """Event-scarcity label variants (ROUND7 week-6, branch fix/w6-events; extended
    ROUND8 week-7, branch fix/w7-events).

    A features run ALWAYS writes the default label set ``labels.parquet`` at
    (``ConfluenceConfig.window`` = 30, ``BarrierConfig.vertical_bars`` = 60). When the
    enable flags are on, the SAME run additionally emits:
      - ``labels_w<w>.parquet`` per extra confluence window ``w`` in ``windows``
        (labeled at the default vertical barrier) — week-7: windows (30, 45, 60) →
        ``labels_w45.parquet`` + ``labels_w60.parquet``;
      - ``labels_v<v>.parquet`` per extra vertical barrier ``v`` in ``verticals``
        (the DEFAULT-window events relabeled at horizon ``v`` — same events, different
        barrier horizon) — ``labels_v30/v20.parquet``;
      - ``labels_w<w>_v<v>.parquet`` per (window, vertical) pair in ``combos`` — week-7:
        ``labels_w45_v30.parquet`` (window-45 events at horizon 30 — the densest combo),
        emitted when BOTH enable flags are on and both values are in ``windows`` /
        ``verticals``;
      - ``labels_SB_<killzone>.parquet`` per killzone (``SB_London/SB_AM/SB_PM``) — the
        events at ``killzone_window`` (default 45) filtered to that killzone, labeled at
        the default vertical barrier, so per-killzone models can be trained from one
        features run (ROUND8 week-7).
    Per-variant event/label counts land in the summary under ``window_variants`` /
    ``vertical_variants`` / ``combo_variants`` / ``killzone_variants`` plus a flat
    ``label_files`` {file: n_events} map. Defaults keep current behaviour: only window 30
    + vertical 60 are written. Flip per run via ``sbdrl features --variants``, Modal
    ``--job features --variants``, or env ``SBDRL_VARIANTS`` (see apply_env_overrides).
    """

    windows: tuple[int, ...] = (30, 45, 60)  # confluence windows to label (30 = default)
    verticals: tuple[int, ...] = (60, 30, 20)  # barrier horizons to label (60 = default)
    combos: tuple[tuple[int, int], ...] = ((45, 30),)  # (window, vertical) cross combos
    killzone_window: int = 45  # confluence window for the per-killzone label files
    enable_window_variants: bool = False  # write labels_w<w>.parquet for w != default window
    enable_vertical_variants: bool = False  # write labels_v<v>.parquet for v != default vertical


@dataclass(frozen=True)
class WalkForwardConfig:
    train_size_days: int = 365
    test_size_days: int = 90
    step_days: int = 30
    # Embargo between train_end and test_start. Must cover the label vertical horizon,
    # else train events near the boundary have outcomes computed from test bars.
    # Default = BarrierConfig.vertical_bars (60 bars = 60 one-minute bars).
    embargo_bars: int = BarrierConfig.vertical_bars


@dataclass
class Config:
    paths: Paths = field(default_factory=Paths)
    data: DataConfig = field(default_factory=DataConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    barrier: BarrierConfig = field(default_factory=BarrierConfig)
    confluence: ConfluenceConfig = field(default_factory=ConfluenceConfig)
    variants: VariantsConfig = field(default_factory=VariantsConfig)
    walkforward: WalkForwardConfig = field(default_factory=WalkForwardConfig)
    killzones: dict[str, tuple[int, int]] = field(default_factory=lambda: dict(KILLZONES))
    primary_killzone: str = PRIMARY_KILLZONE


def apply_env_overrides(cfg: Config) -> Config:
    """Per-run overrides from the environment — lets the coordinator flip the label
    variants per Modal run without a code change.

    ``SBDRL_VARIANTS``: unset/``0``/``off`` -> config flags unchanged; ``1``/``all``/``true``
    -> window AND vertical variants; ``windows`` -> only confluence-window variants;
    ``verticals`` -> only barrier-horizon variants. Applied in
    ``pipeline.run_features_and_labels`` so CLI, Modal and env all funnel through one
    place (the Modal container reads it like any other env var).
    """
    raw = os.environ.get("SBDRL_VARIANTS", "").strip().lower()
    if raw in ("", "0", "false", "off", "none"):
        return cfg
    win = raw in ("1", "all", "true", "windows")
    vert = raw in ("1", "all", "true", "verticals")
    if not (win or vert):
        return cfg
    return replace(
        cfg,
        variants=replace(
            cfg.variants,
            enable_window_variants=cfg.variants.enable_window_variants or win,
            enable_vertical_variants=cfg.variants.enable_vertical_variants or vert,
        ),
    )
