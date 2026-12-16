"""News / macro-event flags from news.csv (NFP, CPI, PPI, FOMC ...)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from sbdrl.config import HIGH_IMPACT_NEWS, NEWS_AFTER_MIN, NEWS_BEFORE_MIN, DataConfig, Paths
from sbdrl.data.loaders import download_hf_file, load_news_csv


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
