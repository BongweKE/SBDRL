"""Killzone-aware, strictly causal news features (calendar events + headline flow) — W40.

Leakage contract (spec: docs/research/news-features-2026-12-19.md §3):

1. OCCURRENCE features (``news_minutes_since_last_event``, ``news_ev_<type>`` one-hots,
   ``news_n_events_last_4h``, ``news_high_impact_within_2h``): an event is *visible* at bar ``t``
   iff ``event_time + embargo_min <= t`` (bar close time). An event at 10:00 never flags the 09:59
   bar (tested in tests/test_news.py).
2. HEADLINE flow (``news_headline_count_last_{1,4}h``, ``news_headline_sentiment_last_{1,4}h``):
   the ashraq headline source has DAY-granular timestamps (``date`` = midnight), so a headline
   dated ``D`` may have been published any time during day ``D``. Convention:
   ``effective_time = D + headline_embargo_h`` (default 24 h) — a headline only enters a window
   once ``effective_time <= t``. No intraday publication-time leakage is possible.
3. SCHEDULE features (``news_minutes_to_next_event``, ``news_event_in_killzone``) use only the
   public event *schedule* (calendar event times are known ex-ante) — no outcome information.
   This is the only forward-looking piece and it is schedule-only by construction.

All columns are finite (caps/zeros — never NaN): events farther than the 7-day horizon (incl.
"before the first" / "after the last" event) are capped at ``NEWS_HORIZON_MIN`` in both
minutes features; empty headline windows give count 0 / sentiment 0. All columns are
``news_``-prefixed, so the train-side ``--extra-drop-cols news_`` prefix drop ablates the whole
group (registered as ``FEATURE_GROUPS["news_"]`` in ``sbdrl/features/__init__.py``).
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from sbdrl.config import HIGH_IMPACT_NEWS, KILLZONES
from sbdrl.data.sessions import to_new_york

# ---- knobs (module constants — config.py is owned by another workstream) -----------------
NEWS_EMBARGO_MIN = 5  # event visible only from event_time + embargo (occurrence features)
NEWS_HEADLINE_EMBARGO_H = 24  # day-granular headline dates usable from D + 24h (00:00 UTC next day)
NEWS_LOOKBACK_H = 24  # event-type one-hot lookback
NEWS_HORIZON_MIN = 7 * 24 * 60  # cap (minutes) when no event within the 7-day horizon

# ---- event taxonomy -----------------------------------------------------------------------
EVENT_TYPES: tuple[str, ...] = (
    "fomc",
    "cpi",
    "ppi",
    "nfp",
    "gdp",
    "pce",
    "retail_sales",
    "ism",
    "other",
)

# (substring of upper-cased event name, canonical type) — first match wins.
_EVENT_TYPE_RULES: tuple[tuple[str, str], ...] = (
    ("FOMC", "fomc"),
    ("CPI", "cpi"),
    ("PPI", "ppi"),
    ("NFP", "nfp"),
    ("NONFARM", "nfp"),
    ("PAYROLL", "nfp"),
    ("UNEMPLOY", "nfp"),
    ("JOBLESS", "nfp"),
    ("GDP", "gdp"),
    ("PCE", "pce"),
    ("RETAIL", "retail_sales"),
    ("ISM", "ism"),
    ("PMI", "ism"),
)


def classify_event(name: str) -> str:
    """Map a raw ``news.csv`` event name to its canonical type (substring match, upper-cased)."""
    up = str(name).upper()
    for needle, typ in _EVENT_TYPE_RULES:
        if needle in up:
            return typ
    return "other"


# ---- FOMC static calendar (NY statement dates 2021-2023, 14:00 ET) ------------------------
# news.csv contains only NFP/CPI/PPI rows, so the FOMC day flag needs the published schedule
# (federalreserve.gov FOMC calendars 2021-2023; statement released 14:00 ET on day 2 of the
# meeting). Strings "YYYY-MM-DD" in America/New_York local dates.
FOMC_ANNOUNCE_DATES_NY: frozenset[str] = frozenset(
    {
        # 2021
        "2021-01-27",
        "2021-03-17",
        "2021-04-28",
        "2021-06-16",
        "2021-07-28",
        "2021-09-22",
        "2021-11-03",
        "2021-12-15",
        # 2022
        "2022-01-26",
        "2022-03-16",
        "2022-05-04",
        "2022-06-15",
        "2022-07-27",
        "2022-09-21",
        "2022-11-02",
        "2022-12-14",
        # 2023
        "2023-02-01",
        "2023-03-22",
        "2023-05-03",
        "2023-06-14",
        "2023-07-26",
        "2023-09-20",
        "2023-11-01",
        "2023-12-13",
    }
)

# ---- deterministic headline lexicon (documented; validated vs FinBERT labels, see spec §2.2:
# 68.98% 3-class agreement on zeroshot/twitter-financial-news-sentiment vs 64.91% majority) ----
POSITIVE_WORDS: tuple[str, ...] = (
    "beat",
    "beats",
    "surge",
    "surges",
    "rally",
    "rallies",
    "gain",
    "gains",
    "upgrade",
    "upgraded",
    "bullish",
    "outperform",
    "record high",
    "raises",
    "growth",
    "profit",
    "soar",
    "soars",
    "jump",
    "jumps",
    "rise",
    "rises",
    "tops",
    "strong",
    "buy",
    "boost",
    "exceed",
    "exceeds",
    "win",
    "positive",
    "higher",
    "lift",
)
NEGATIVE_WORDS: tuple[str, ...] = (
    "miss",
    "misses",
    "cut",
    "cuts",
    "downgrade",
    "downgraded",
    "bearish",
    "fall",
    "falls",
    "drop",
    "drops",
    "plunge",
    "plunges",
    "sink",
    "sinks",
    "loss",
    "losses",
    "weak",
    "weakness",
    "sell",
    "underperform",
    "lawsuit",
    "probe",
    "recall",
    "crash",
    "crisis",
    "fear",
    "worry",
    "concern",
    "lower",
    "decline",
    "declines",
    "slump",
    "slam",
    "warns",
    "warning",
    "negative",
    "bankruptcy",
    "default",
)
_POS_RE = "|".join(re.escape(w) for w in POSITIVE_WORDS)
_NEG_RE = "|".join(re.escape(w) for w in NEGATIVE_WORDS)

# Market-relevance filter for the headline flow (index/ETF tickers + macro keywords).
MARKET_TICKERS: frozenset[str] = frozenset(
    {
        "SPY",
        "QQQ",
        "DIA",
        "IWM",
        "SPX",
        "ES",
        "NQ",
        "XLF",
        "XLK",
        "XLE",
        "XLI",
        "XLP",
        "XLY",
        "XLV",
        "XLB",
        "XLU",
        "XLC",
        "EEM",
        "VIX",
        "GLD",
        "TLT",
    }
)
MARKET_KEYWORDS: tuple[str, ...] = (
    "s&p 500",
    "s&p500",
    "spx",
    "dow jones",
    "nasdaq",
    "fed",
    "fomc",
    "cpi",
    "ppi",
    "nfp",
    "nonfarm",
    "payroll",
    "inflation",
    "interest rate",
    "treasury",
    "ecb",
    "recession",
    "gdp",
    "pce",
    "pmi",
    "ism",
    "retail sales",
    "rate hike",
    "rate cut",
    "hawkish",
    "dovish",
    "tariff",
    "opec",
    "crude",
    "china",
    "default",
    "bankruptcy",
)
_MKT_RE = "|".join(re.escape(k) for k in MARKET_KEYWORDS)


def headline_sentiment(text: str) -> float:
    """Lexicon sentiment of one headline in [-1, 1]: ``(pos - neg) / max(pos + neg, 1)``."""
    tl = str(text).lower()
    p = len(re.findall(_POS_RE, tl))
    n = len(re.findall(_NEG_RE, tl))
    return (p - n) / max(p + n, 1)


def headline_sentiment_series(s: pd.Series) -> pd.Series:
    """Vectorised :func:`headline_sentiment` (same substring-lexicon semantics)."""
    sl = s.astype(str).str.lower()
    p = sl.str.count(_POS_RE)
    n = sl.str.count(_NEG_RE)
    return ((p - n) / (p + n).clip(lower=1)).astype("float64")


def is_market_relevant(stock: str, headline: str) -> bool:
    """Index/ETF ticker or macro keyword in the headline (deterministic filter)."""
    if str(stock).strip().upper() in MARKET_TICKERS:
        return True
    return re.search(_MKT_RE, str(headline).lower()) is not None


def prepare_headlines(
    raw: pd.DataFrame, headline_embargo_h: int = NEWS_HEADLINE_EMBARGO_H
) -> pd.DataFrame:
    """Raw headline frame (UTC index = raw day-granular ``date``, cols ``headline``/``stock``)
    -> effective-time frame (index = raw date + ``headline_embargo_h``, sorted UTC) with
    ``sentiment`` (lexicon) and ``relevant`` (market filter) columns. Causal by construction:
    effective_time <= t implies the whole publication day has elapsed."""
    idx = pd.DatetimeIndex(raw.index)
    if idx.tz is None:
        idx = idx.tz_localize("UTC")
    else:
        idx = idx.tz_convert("UTC")
    eff = pd.DatetimeIndex(idx + pd.Timedelta(hours=headline_embargo_h))
    sent = headline_sentiment_series(raw["headline"]).to_numpy(dtype="float64")
    if "stock" in raw.columns:
        stock = raw["stock"].astype(str).str.strip().str.upper()
    else:
        stock = pd.Series("", index=raw.index)
    hl = raw["headline"].astype(str).str.lower()
    rel = (
        stock.isin(MARKET_TICKERS).to_numpy()
        | hl.str.contains(_MKT_RE, case=False, na=False).to_numpy()
    )
    out = pd.DataFrame({"sentiment": sent, "relevant": rel}, index=eff)
    out = out.sort_index()
    out.index.name = "utc"
    return out


def _normalize_events(events: pd.DataFrame | None) -> pd.DataFrame:
    """Events frame -> UTC-sorted frame with ``news`` / ``event_type`` / ``high_impact``."""
    if events is None or len(events) == 0:
        return pd.DataFrame(columns=["news", "event_type", "high_impact"])
    ev = events.copy()
    idx = pd.DatetimeIndex(ev.index)
    if idx.tz is None:
        idx = idx.tz_localize("UTC")
    else:
        idx = idx.tz_convert("UTC")
    ev.index = pd.DatetimeIndex(idx)
    ev.index.name = "utc"
    if "news" not in ev.columns:
        ev["news"] = ""
    names = ev["news"].astype(str)
    ev["event_type"] = [classify_event(x) for x in names]
    hi = {h.upper() for h in HIGH_IMPACT_NEWS}
    ev["high_impact"] = names.str.upper().isin(hi).to_numpy()
    return ev.sort_index()


# ---- feature columns (fixed order; registered as FEATURE_GROUPS["news"]) -------------------
NEWS_FEATURE_COLUMNS: tuple[str, ...] = (
    "news_minutes_to_next_event",
    "news_minutes_since_last_event",
    "news_event_in_killzone",
    "news_n_events_last_4h",
    "news_high_impact_within_2h",
    "news_headline_count_last_1h",
    "news_headline_count_last_4h",
    "news_headline_sentiment_last_1h",
    "news_headline_sentiment_last_4h",
    "news_fomc_day",
) + tuple(f"news_ev_{t}" for t in EVENT_TYPES)


def add_news_features(
    df: pd.DataFrame,
    events: pd.DataFrame | None = None,
    headlines: pd.DataFrame | None = None,
    *,
    embargo_min: int = NEWS_EMBARGO_MIN,
    lookback_h: int = NEWS_LOOKBACK_H,
    horizon_min: int = NEWS_HORIZON_MIN,
    headline_embargo_h: int = NEWS_HEADLINE_EMBARGO_H,
    killzones: dict[str, tuple[int, int]] | None = None,
) -> pd.DataFrame:
    """Add the ``news_`` feature group to a 1-minute frame (UTC index, any tz is converted).

    ``events``: calendar events frame (UTC index, ``news`` column) — e.g.
    :func:`sbdrl.data.news.load_news_events` / ``load_cached_news_events``. ``headlines``:
    RAW headline frame (UTC index = raw day-granular dates, ``headline``/``stock`` columns) —
    e.g. :func:`sbdrl.data.news.load_cached_news_headlines`; embargo+sentiment+relevance are
    derived here via :func:`prepare_headlines`. ``None``/empty -> well-defined zero/cap values
    (never NaN). See module docstring for the leakage contract.
    """
    df = df.copy()
    idx = pd.DatetimeIndex(df.index)
    if idx.tz is None:
        idx = idx.tz_localize("UTC")
    else:
        idx = idx.tz_convert("UTC")
    t = pd.DatetimeIndex(idx)
    n = len(df)
    killzones = killzones or KILLZONES
    embargo = pd.Timedelta(minutes=embargo_min)
    cols: dict[str, np.ndarray] = {}

    ev = _normalize_events(events)
    if len(ev):
        ev_times = ev.index
        vis_times = ev_times + embargo
        # -- schedule features: next event (public schedule only, ex-ante) --
        j = ev_times.searchsorted(t, side="left")
        has_next = j < len(ev_times)
        jc = np.where(has_next, j, len(ev_times) - 1)
        d_next = (ev_times[jc] - t).total_seconds().to_numpy() / 60.0
        # cap at the horizon (also for bars before the first event: a far-away event counts
        # as "no event within the horizon")
        cols["news_minutes_to_next_event"] = np.where(
            has_next, np.minimum(d_next, float(horizon_min)), float(horizon_min)
        ).astype("float32")
        # -- occurrence: last visible event (event_time + embargo <= t), minutes since event --
        i = vis_times.searchsorted(t, side="right") - 1
        has_last = i >= 0
        ic = np.where(has_last, i, 0)
        d_since = (t - ev_times[ic]).total_seconds().to_numpy() / 60.0
        cols["news_minutes_since_last_event"] = np.where(
            has_last, np.minimum(d_since, float(horizon_min)), float(horizon_min)
        ).astype("float32")
        # -- killzone relevance of the next scheduled event (NY hours, IANA tz) --
        eh = to_new_york(ev_times).hour.to_numpy()
        ev_in_kz = np.zeros(len(ev_times), dtype=bool)
        for start, end in killzones.values():
            ev_in_kz |= (eh >= start) & (eh < end)
        cols["news_event_in_killzone"] = (has_next & ev_in_kz[jc]).astype("int8")
        # -- event-type one-hots within lookback (visible events only) --
        et = ev["event_type"].to_numpy()
        lookback_min = float(lookback_h) * 60.0
        for typ in EVENT_TYPES:
            mt = ev_times[et == typ]
            if len(mt) == 0:
                cols[f"news_ev_{typ}"] = np.zeros(n, dtype="int8")
                continue
            vt = mt + embargo
            ii = vt.searchsorted(t, side="right") - 1
            has = ii >= 0
            iic = np.where(has, ii, 0)
            dt = (t - mt[iic]).total_seconds().to_numpy() / 60.0
            cols[f"news_ev_{typ}"] = (has & (dt <= lookback_min)).astype("int8")
        # -- count of visible events in (t-4h, t] --
        r = vis_times.searchsorted(t, side="right")
        l = vis_times.searchsorted(t - pd.Timedelta(hours=4), side="right")
        cols["news_n_events_last_4h"] = (r - l).astype("int32")
        # -- high-impact event occurred within the last 2h --
        ht = ev_times[ev["high_impact"].to_numpy()]
        if len(ht):
            hv = ht + embargo
            ii = hv.searchsorted(t, side="right") - 1
            has = ii >= 0
            iic = np.where(has, ii, 0)
            dt = (t - ht[iic]).total_seconds().to_numpy() / 60.0
            cols["news_high_impact_within_2h"] = (has & (dt <= 120.0)).astype("int8")
        else:
            cols["news_high_impact_within_2h"] = np.zeros(n, dtype="int8")
    else:
        cols["news_minutes_to_next_event"] = np.full(n, float(horizon_min), dtype="float32")
        cols["news_minutes_since_last_event"] = np.full(n, float(horizon_min), dtype="float32")
        cols["news_event_in_killzone"] = np.zeros(n, dtype="int8")
        for typ in EVENT_TYPES:
            cols[f"news_ev_{typ}"] = np.zeros(n, dtype="int8")
        cols["news_n_events_last_4h"] = np.zeros(n, dtype="int32")
        cols["news_high_impact_within_2h"] = np.zeros(n, dtype="int8")

    # -- FOMC day: static NY statement calendar OR a visible FOMC event within the lookback --
    ny = to_new_york(t)
    fomc_static = np.asarray(ny.strftime("%Y-%m-%d").isin(FOMC_ANNOUNCE_DATES_NY))
    cols["news_fomc_day"] = (fomc_static | (cols["news_ev_fomc"] == 1)).astype("int8")

    # -- headline flow (effective-time windows, strictly causal) --
    hl = (
        prepare_headlines(headlines, headline_embargo_h)
        if headlines is not None and len(headlines)
        else None
    )
    if hl is not None:
        rel = hl[hl["relevant"]]
        times = pd.DatetimeIndex(rel.index)
        sent = rel["sentiment"].to_numpy(dtype="float64")
        cs = np.concatenate(([0.0], np.cumsum(sent)))
        for hours, tag in ((1, "1h"), (4, "4h")):
            r = times.searchsorted(t, side="right")
            l = times.searchsorted(t - pd.Timedelta(hours=hours), side="right")
            cnt = (r - l).astype("int32")
            ssum = cs[r] - cs[l]
            mean = np.where(cnt > 0, ssum / np.maximum(cnt, 1), 0.0).astype("float32")
            cols[f"news_headline_count_last_{tag}"] = cnt
            cols[f"news_headline_sentiment_last_{tag}"] = mean
    else:
        for tag in ("1h", "4h"):
            cols[f"news_headline_count_last_{tag}"] = np.zeros(n, dtype="int32")
            cols[f"news_headline_sentiment_last_{tag}"] = np.zeros(n, dtype="float32")

    for c in NEWS_FEATURE_COLUMNS:
        df[c] = cols[c]
    return df
