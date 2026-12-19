"""News / macro-event flags from news.csv (NFP, CPI, PPI, FOMC ...) + W40 headline-flow ingest.

W40 (docs/research/news-features-2026-12-19.md): besides the calendar events (``news.csv``),
this module ingests the ashraq/financial-news headline parquet and exposes cached processed
parquets (UTC index) that ``sbdrl.features.news.add_news_features`` consumes:

- ``processed/news_events.parquet``    — UTC index, column ``news`` (from ``load_news_csv``)
- ``processed/news_headlines.parquet`` — UTC index = RAW day-granular ``date``, columns
  ``headline``, ``stock``, ``publisher`` (effective-time embargo / sentiment / relevance are
  derived in ``sbdrl.features.news.prepare_headlines``, not stored — reproducible from code).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from sbdrl.config import HIGH_IMPACT_NEWS, NEWS_AFTER_MIN, NEWS_BEFORE_MIN, DataConfig, Paths
from sbdrl.data.loaders import download_hf_file, load_news_csv

# ---- W40: headline dataset pin (ashraq/financial-news; no explicit license -> internal use) --
ASHRAQ_NEWS_REPO = "ashraq/financial-news"
ASHRAQ_NEWS_REVISION = "7fedd76a179cb2b6e1230a0d095c5a290ed4c2f0"
ASHRAQ_NEWS_FILE = "data/train-00000-of-00001-8ec327f23bbe0948.parquet"

NEWS_EVENTS_PARQUET = "news_events.parquet"
NEWS_HEADLINES_PARQUET = "news_headlines.parquet"


def load_news_events(cfg: DataConfig | None = None, paths: Paths | None = None) -> pd.DataFrame:
    """Download news.csv from HF and return a UTC-indexed events frame."""
    cfg = cfg or DataConfig()
    paths = paths or Paths()
    paths.ensure()
    local = download_hf_file(cfg.news_file, paths.raw, cfg.hf_base_url)
    return load_news_csv(local)


def add_news_flags(
    df: pd.DataFrame,
    events: pd.DataFrame,
    before_min: int = NEWS_BEFORE_MIN,
    after_min: int = NEWS_AFTER_MIN,
) -> pd.DataFrame:
    """Add News_Impact (any event within [t-before, t+after]) and News_High_Impact."""
    df = df.copy()
    impact = np.zeros(len(df), dtype=bool)
    high = np.zeros(len(df), dtype=bool)
    if len(events):
        ev_times = events.index
        ev_names = events["news"].to_numpy()
        # vectorised: for each event, mark the bar window
        idx = df.index
        for t, name in zip(ev_times, ev_names, strict=False):
            lo = t - pd.Timedelta(minutes=before_min)
            hi = t + pd.Timedelta(minutes=after_min)
            mask = (idx >= lo) & (idx <= hi)
            impact |= np.asarray(mask)
            if str(name).upper() in {h.upper() for h in HIGH_IMPACT_NEWS}:
                high |= np.asarray(mask)
    df["News_Impact"] = impact.astype("int8")
    df["News_High_Impact"] = high.astype("int8")
    return df


# ---------------------------------------------------------------------------
# W40 headline flow (ashraq/financial-news) + cached processed news parquets


def load_news_headlines_raw(path: Path) -> pd.DataFrame:
    """Parse the ashraq/financial-news file into a RAW UTC-indexed headline frame.

    Schema (probed 2026-12-19): ``headline, url, publisher, date (string), stock``. ``date``
    is DAY-granular (``... 00:00:00``) — parsed as UTC and kept RAW here; the causal
    effective-time embargo is applied in ``sbdrl.features.news.prepare_headlines``.
    Returns a frame indexed by ``utc`` with columns ``headline, stock, publisher`` (upper-cased
    ticker), sorted, duplicates dropped.
    """
    path = Path(path)
    if path.suffix == ".csv":
        raw = pd.read_csv(path)
    else:
        raw = pd.read_parquet(path)
    raw.columns = [str(c).strip().lower() for c in raw.columns]
    ts = pd.to_datetime(raw["date"], utc=True, errors="coerce", format="mixed")
    df = pd.DataFrame(
        {
            "ts": ts,
            "headline": raw["headline"].astype(str) if "headline" in raw else "",
            "stock": (raw["stock"].astype(str).str.strip().str.upper() if "stock" in raw else ""),
            "publisher": raw["publisher"].astype(str) if "publisher" in raw else "",
        }
    )
    df = df.dropna(subset=["ts"]).set_index("ts").sort_index()
    # NOTE: no duplicate-index drop here (unlike the 1m bars) — ashraq timestamps are
    # DAY-granular, so many headlines legitimately share one instant; the downstream
    # searchsorted/cumsum aggregation in features/news.py handles duplicate times fine.
    df.index = pd.DatetimeIndex(df.index)
    df.index.name = "utc"
    return df


def load_cached_news_events(paths: Paths | None = None) -> pd.DataFrame | None:
    """``processed/news_events.parquet`` if present (written by ``ingest_news_files``), else None."""
    paths = paths or Paths()
    p = paths.processed / NEWS_EVENTS_PARQUET
    if p.exists() and p.stat().st_size > 0:
        return pd.read_parquet(p)
    return None


def load_cached_news_headlines(paths: Paths | None = None) -> pd.DataFrame | None:
    """``processed/news_headlines.parquet`` (raw frame) if present, else None."""
    paths = paths or Paths()
    p = paths.processed / NEWS_HEADLINES_PARQUET
    if p.exists() and p.stat().st_size > 0:
        return pd.read_parquet(p)
    return None


def ingest_news_files(
    cfg: DataConfig | None = None,
    paths: Paths | None = None,
    *,
    headlines_file: str = ASHRAQ_NEWS_FILE,
    headlines_base_url: str = "",
    force: bool = False,
) -> dict:
    """Download news.csv + the headline parquet to ``paths.raw`` and write the UTC processed
    parquets to ``paths.processed``. IDEMPOTENT: existing non-empty outputs are kept (and the
    downloads are cached by ``download_hf_file``); pass ``force=True`` to rebuild.

    Returns a summary dict (row counts, paths, cached flags, source revisions).
    """
    cfg = cfg or DataConfig()
    paths = paths or Paths()
    paths.ensure()
    ev_out = paths.processed / NEWS_EVENTS_PARQUET
    hl_out = paths.processed / NEWS_HEADLINES_PARQUET
    ev_cached = ev_out.exists() and ev_out.stat().st_size > 0
    hl_cached = hl_out.exists() and hl_out.stat().st_size > 0
    if force or not ev_cached:
        local = download_hf_file(cfg.news_file, paths.raw, cfg.hf_base_url)
        ev = load_news_csv(local)
        ev.to_parquet(ev_out)
        ev_cached = False
    else:
        ev = pd.read_parquet(ev_out)
    if force or not hl_cached:
        base = headlines_base_url or (
            f"https://huggingface.co/datasets/{ASHRAQ_NEWS_REPO}/resolve/{ASHRAQ_NEWS_REVISION}/"
        )
        local = download_hf_file(headlines_file, paths.raw, base)
        hl = load_news_headlines_raw(local)
        hl.to_parquet(hl_out)
        hl_cached = False
    else:
        hl = pd.read_parquet(hl_out)
    return {
        "news_events_rows": int(len(ev)),
        "news_events_path": str(ev_out),
        "news_events_cached": bool(ev_cached),
        "news_headlines_rows": int(len(hl)),
        "news_headlines_path": str(hl_out),
        "news_headlines_cached": bool(hl_cached),
        "calendar_source": cfg.news_file,
        "headlines_file": headlines_file,
        "headlines_repo": f"{ASHRAQ_NEWS_REPO}@{ASHRAQ_NEWS_REVISION}",
    }
