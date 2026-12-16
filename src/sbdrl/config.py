"""Central configuration: data source, killzones, sessions, paths.

All paths are relative to the repo root. All timestamps are stored in UTC
internally; New York (America/New_York) is used only to derive killzones and
sessions, via the IANA tz database so DST is handled correctly (never fixed
UTC offsets). See ADR-0003 (timezones) and docs/data.md.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]  # .../SBDRL (src/sbdrl/config.py -> parents[2])

# ---- Data source (Hugging Face, public, apache-2.0) ------------------------
HF_REPO_ID = "h0d4r1/SPX"  # https://huggingface.co/datasets/h0d4r1/SPX
HF_REPO_TYPE = "dataset"
HF_BASE_URL = f"https://huggingface.co/datasets/{HF_REPO_ID}/resolve/main/"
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
    years: tuple[int, ...] = tuple(HF_YEARS)
    news_file: str = HF_NEWS_FILE
    symbol: str = SYMBOL
    source_tz: str = SOURCE_TZ
    cache: bool = True


@dataclass(frozen=True)
class FeatureConfig:
    atr_window: int = 14
    swing_n: int = 5  # pivot lookback for liquidity pools
    htf_timeframes: tuple[str, ...] = ("15min", "1h", "4h", "1D")
    fracdiff_window: int = 250
    news_before_min: int = NEWS_BEFORE_MIN
    news_after_min: int = NEWS_AFTER_MIN


@dataclass
class Config:
    paths: Paths = field(default_factory=Paths)
    data: DataConfig = field(default_factory=DataConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    killzones: dict[str, tuple[int, int]] = field(default_factory=lambda: dict(KILLZONES))
    primary_killzone: str = PRIMARY_KILLZONE
