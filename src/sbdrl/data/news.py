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

import re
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


# ---------------------------------------------------------------------------
# W46: extended macro-event calendar ("news2") from the ForexFactory historical
# calendar on HF + a schedule-only tail. Fixes the shipped-calendar gaps
# (h0d4r1/SPX news.csv = 108 rows, 08:30 NY NFP/CPI/PPI 2021-2023 only — no 14:00
# FOMC, nothing after 2023): the FF cache carries intraday times (scraped in a
# fixed +03:30/+04:30 local tz WITH explicit UTC offsets, so DST-safe parsing via
# utc=True), impact, and actual/forecast/previous for 2007-01-01 -> 2025-04-07.
# The XOOMAR mirror (US public domain, BLS/BEA/Census/Fed schedules in UTC) fills
# the schedule-only tail 2025-04 -> 2028 (no actual/consensus there — surprise is
# NaN and coalesced to 0 by the features). Coverage vs the pool bars
# (syncster 5sym 2016-05 -> 2026-10): full schedule 2016 -> 2026-10, actual/consensus
# 2016 -> 2025-04.

FF_NEWS2_REPO = "Ehsanrs2/Forex_Factory_Calendar"
FF_NEWS2_REVISION = "5cf3d34732b7995b3bc455139495257e64b2e1b4"  # MIT; snapshot 2007 -> 2025-04-07
FF_NEWS2_FILE = "forex_factory_cache.csv"
XOOMAR_NEWS2_REPO = "XOOMAR/us-economic-release-calendar"
XOOMAR_NEWS2_REVISION = "7e4ae2088cec74375b082e19d9ab9b4ee324201a"  # US public domain; 2021 -> 2028-02
XOOMAR_NEWS2_FILE = "us-economic-release-calendar.csv"

NEWS2_EVENTS_PARQUET = "news2_events.parquet"

# Only USD high/medium-impact events enter the news2 calendar (the pool is US
# indices/futures; low-impact and non-USD rows are noise for the gate cells).
NEWS2_CURRENCY = "USD"
NEWS2_IMPACTS = ("High Impact Expected", "Medium Impact Expected")
_IMPACT_MAP = {
    "High Impact Expected": "high",
    "Medium Impact Expected": "medium",
    "Low Impact Expected": "low",
    "Non-Economic": "non_economic",
}

# ---- news2 event taxonomy (canonical types for the news2_ev_* one-hots) -------------------
EVENT2_TYPES: tuple[str, ...] = (
    "fomc",  # statement / rate decision / projections / press conference
    "fomc_minutes",
    "cpi",
    "ppi",
    "nfp",
    "unemployment",
    "gdp",
    "pce",
    "retail_sales",
    "ism",
    "confidence",
    "housing",
    "oil",
    "speech",
    "other",
)

# (regex on the upper-cased event name, canonical type) — first match wins. SPEAKS/
# TESTIFIES precede the generic FOMC rule so "FOMC Member Evans Speaks" -> speech.
_EVENT2_TYPE_RULES: tuple[tuple[str, str], ...] = (
    (r"FOMC MEETING MINUTES", "fomc_minutes"),
    (r"SPEAKS", "speech"),
    (r"TESTIFIES", "speech"),
    (r"BEIGE BOOK", "speech"),
    (r"FOMC|FEDERAL FUNDS RATE|FED ANNOUNCEMENT|ECONOMIC PROJECTIONS", "fomc"),
    (r"CPI|CONSUMER PRICE", "cpi"),
    (r"PPI|PRODUCER PRICE", "ppi"),
    (r"NON-FARM|NONFARM|ADP|PAYROLL", "nfp"),
    (r"UNEMPLOY|JOBLESS|CLAIMS", "unemployment"),
    (r"GDP", "gdp"),
    (r"PCE|PERSONAL INCOME|PERSONAL SPENDING", "pce"),
    (r"RETAIL", "retail_sales"),
    (r"ISM|PMI", "ism"),
    (r"CONSUMER CONFIDENCE|SENTIMENT", "confidence"),
    (r"HOME SALES|HOUSING STARTS|BUILDING PERMITS|NAHB", "housing"),
    (r"CRUDE OIL|NATURAL GAS", "oil"),
)

# FOMC *statement-day* events (the 14:00 ET releases) drive news2_fomc_today.
# "Fed Announcement" (emergency statements, e.g. 2023-03-12 SVB Sunday) stays type
# ``fomc`` but is NOT a statement day, so it is excluded here.
_FOMC_STATEMENT_RE = r"FOMC STATEMENT|FEDERAL FUNDS RATE|FOMC RATE DECISION|ECONOMIC PROJECTIONS"


def classify_event2(name: str) -> str:
    """Map a raw calendar event name to its canonical news2 type (regex, upper-cased)."""
    up = str(name).upper()
    for pat, typ in _EVENT2_TYPE_RULES:
        if re.search(pat, up):
            return typ
    return "other"


def parse_ff_number(s) -> float:
    """Parse a ForexFactory numeric cell to float: handles ``%``, ``K``/``M``/``B``
    suffixes, ``$``, thousands separators, and blanks/``-`` (-> NaN)."""
    if s is None:
        return float("nan")
    t = str(s).strip().replace(",", "").replace("$", "")
    if t in ("", "-", "--", "NaN", "nan", "N/A"):
        return float("nan")
    mult = 1.0
    if t and t[-1] in "KkMmBb":
        mult = {"k": 1e3, "m": 1e6, "b": 1e9}[t[-1].lower()]
        t = t[:-1]
    if t.endswith("%"):
        t = t[:-1]
    try:
        return float(t) * mult
    except ValueError:
        return float("nan")


# ---- canonical NY release time for all-day (midnight-local) placeholder rows ------------
# FF scrapes all-day/tentative events at 00:00 in the scraper's local tz (+03:30), which
# lands at 15:30/16:30 ET — NOT a real release time. For USD high/medium rows we re-anchor
# the event to the canonical America/New_York release time of its type on the same local
# date (08:30 BLS data default, 10:00 surveys, 10:30 EIA, 13:00 auctions, 14:00 FOMC,
# 14:30 FOMC press conference). Timed rows keep their scraped instant (parsed with the
# explicit UTC offset, DST-safe).
_CANONICAL_NY_TIME_RULES: tuple[tuple[str, str], ...] = (
    (r"PRESS CONFERENCE", "14:30"),
    (r"FOMC|FEDERAL FUNDS RATE|FED ANNOUNCEMENT|ECONOMIC PROJECTIONS|BEIGE BOOK", "14:00"),
    (r"AUCTION", "13:00"),
    (r"CRUDE OIL|NATURAL GAS", "10:30"),
    (
        r"ISM|PMI|CONSUMER CONFIDENCE|SENTIMENT|HOME SALES|NAHB|PHILLY|EMPIRE|RICHMOND|"
        r"CHICAGO|CONSUMER CREDIT|NFIB|OPTIMISM|VEHICLE SALES|WHOLESALE|SPEAKS|TESTIFIES",
        "10:00",
    )
)
_CANONICAL_NY_TIME_DEFAULT = "08:30"  # BLS/Census/BEA release default


def canonical_ny_time(event_name: str) -> str:
    """Canonical ``HH:MM`` America/New_York release time for an event name."""
    up = str(event_name).upper()
    for pat, hhmm in _CANONICAL_NY_TIME_RULES:
        if re.search(pat, up):
            return hhmm
    return _CANONICAL_NY_TIME_DEFAULT


def load_ff_calendar_raw(path: Path) -> pd.DataFrame:
    """Parse the Ehsanrs2 ForexFactory CSV into the news2 events frame (UTC index).

    Schema of the source CSV (probed 2026-12-19, 83,427 rows): ``DateTime`` (ISO with
    explicit +03:30/+04:30 offset), ``Currency``, ``Impact``, ``Event``, ``Actual``,
    ``Forecast``, ``Previous``, ``Detail``. Only USD high/medium-impact rows are kept.
    Returns a frame indexed by ``event_time_utc`` (UTC) with columns ``event``,
    ``currency``, ``impact`` ('high'/'medium'), ``event_type``, ``fomc_statement`` (bool),
    ``actual``, ``consensus``, ``forecast``, ``previous``, ``surprise_rel``, ``surprise_z``,
    ``surprise``, ``source`` ('ff'). Midnight-local placeholder rows are re-anchored to
    the canonical NY time (see :func:`canonical_ny_time`).
    """
    raw = pd.read_csv(path, dtype=str)
    raw.columns = [str(c).strip().lower() for c in raw.columns]
    keep = raw["currency"].str.upper().eq(NEWS2_CURRENCY) & raw["impact"].isin(NEWS2_IMPACTS)
    raw = raw.loc[keep].reset_index(drop=True)
    names = raw["event"].astype(str)
    ts_utc = pd.to_datetime(raw["datetime"], utc=True, format="ISO8601")
    local_t = raw["datetime"].str[11:16]
    placeholder = local_t.eq("00:00")
    # placeholders: local date + canonical NY time -> UTC (DST-safe via IANA tz)
    if placeholder.any():
        naive = pd.to_datetime(
            raw.loc[placeholder, "datetime"].str[:19], format="%Y-%m-%dT%H:%M:%S"
        )
        canon = pd.Series(
            [canonical_ny_time(n) for n in names.loc[placeholder]], index=naive.index
        )
        ph = pd.to_datetime(
            naive.dt.strftime("%Y-%m-%d") + " " + canon, format="%Y-%m-%d %H:%M"
        )
        ts_ph = ph.dt.tz_localize(
            "America/New_York", ambiguous="NaT", nonexistent="shift_forward"
        ).dt.tz_convert("UTC")
        ts_utc = ts_utc.where(~placeholder, ts_ph.reindex(ts_utc.index))
    ev = pd.DataFrame(
        {
            "event": names.to_numpy(),
            "currency": raw["currency"].str.upper().to_numpy(),
            "impact": raw["impact"].map(_IMPACT_MAP).fillna("low").to_numpy(),
            "actual": [parse_ff_number(x) for x in raw["actual"]],
            "consensus": [parse_ff_number(x) for x in raw["forecast"]],
            "previous": [parse_ff_number(x) for x in raw["previous"]],
            "source": "ff",
        }
    )
    ev.index = pd.DatetimeIndex(ts_utc)
    ev = ev[pd.notna(ev.index)].copy()
    ev.index.name = "event_time_utc"
    ev["event_type"] = [classify_event2(n) for n in ev["event"]]
    ev["fomc_statement"] = (
        ev["event"].str.upper().str.contains(_FOMC_STATEMENT_RE, regex=True).to_numpy()
    )
    # forecast == consensus in the FF schema (the FF "Forecast" column IS the consensus);
    # kept as a separate column for schema completeness with the task spec.
    ev["forecast"] = ev["consensus"]
    # surprise: relative (actual-consensus)/|consensus|, plus a causal trailing-1y
    # z-score per event_type (shift(1): the current event never enters its own stats).
    with np.errstate(divide="ignore", invalid="ignore"):
        rel = (ev["actual"] - ev["consensus"]) / ev["consensus"].abs()
    rel = rel.where(ev["consensus"].abs() > 1e-9)
    ev["surprise_rel"] = rel
    ev = ev.sort_index()
    # causal trailing-1y z per event_type: shift(1) so the current event never enters
    # its own mean/std (no lookahead in the surprise standardization either).
    z_vals = np.full(len(ev), np.nan)
    for _typ, pos in ev.groupby("event_type", sort=False).indices.items():
        sub = ev.iloc[pos]
        s = sub["surprise_rel"]
        rm = s.rolling("365D", min_periods=5).mean().shift(1)
        rs = s.rolling("365D", min_periods=5).std().shift(1)
        z_vals[pos] = ((s - rm) / rs).to_numpy(dtype="float64")
    ev["surprise_z"] = pd.Series(z_vals, index=ev.index)
    # a trailing window with zero std (e.g. a year of unchanged Fed rates) gives
    # +-inf z — replace with NaN so the clipped relative surprise is used instead
    ev["surprise_z"] = ev["surprise_z"].replace([np.inf, -np.inf], np.nan)
    ev["surprise"] = ev["surprise_z"].where(
        ev["surprise_z"].notna(), ev["surprise_rel"].clip(-3.0, 3.0)
    )
    # final guard: the surprise column must always be finite or NaN (never inf)
    ev["surprise"] = ev["surprise"].where(np.isfinite(ev["surprise"]), np.nan)
    ev["surprise"] = ev["surprise"].clip(-10.0, 10.0)
    ev = ev.sort_index()
    # dedupe on (time, event name): the FF cache can carry a tentative + a confirmed
    # row for the same release; distinct events sharing one minute are kept.
    ev = ev.reset_index().drop_duplicates(subset=["event_time_utc", "event"]).set_index(
        "event_time_utc"
    )
    return ev


def load_xoomar_tail(path: Path, after: pd.Timestamp) -> pd.DataFrame:
    """Parse the XOOMAR US release calendar CSV (schedule-only, UTC) into news2 rows
    with ``event_time_utc > after`` (the FF snapshot ends 2025-04-07; this fills the
    schedule tail to 2028). No actual/consensus -> ``surprise`` NaN. Impact is assigned
    'high' for the known market-moving releases, else 'medium'."""
    raw = pd.read_csv(path, dtype=str)
    raw.columns = [str(c).strip().lower() for c in raw.columns]
    ts = pd.to_datetime(raw["scheduled_at"], utc=True, format="ISO8601")
    after_ts = pd.Timestamp(after)
    if after_ts.tzinfo is None:
        after_ts = after_ts.tz_localize("UTC")
    else:
        after_ts = after_ts.tz_convert("UTC")
    keep = (ts > after_ts).to_numpy()
    raw = raw.loc[keep].reset_index(drop=True)
    ts = ts.loc[keep].reset_index(drop=True)
    names = raw["event_name"].astype(str)
    high_re = (
        r"FOMC|CPI|PPI|PAYROLL|EMPLOYMENT SITUATION|GDP|PCE|RETAIL SALES|ISM|"
        r"INDUSTRIAL PRODUCTION|HOUSING STARTS|JOLTS|DURABLE GOODS"
    )
    ev = pd.DataFrame(
        {
            "event": names.to_numpy(),
            "currency": NEWS2_CURRENCY,
            "impact": np.where(
                names.str.upper().str.contains(high_re, regex=True).to_numpy(), "high", "medium"
            ),
            "actual": np.nan,
            "consensus": np.nan,
            "previous": np.nan,
            "source": "xoomar",
        }
    )
    ev.index = pd.DatetimeIndex(ts)
    ev.index.name = "event_time_utc"
    ev["event_type"] = [classify_event2(n) for n in ev["event"]]
    ev["fomc_statement"] = (
        ev["event"].str.upper().str.contains(_FOMC_STATEMENT_RE, regex=True).to_numpy()
    )
    ev["forecast"] = ev["consensus"]
    ev["surprise_rel"] = np.nan
    ev["surprise_z"] = np.nan
    ev["surprise"] = np.nan
    return ev.sort_index()


def build_news2_events(ff_path: Path, xoomar_path: Path | None = None) -> pd.DataFrame:
    """FF calendar + optional XOOMAR tail -> one UTC-sorted news2 events frame."""
    ev = load_ff_calendar_raw(ff_path)
    if xoomar_path is not None and Path(xoomar_path).exists():
        tail = load_xoomar_tail(xoomar_path, after=ev.index.max())
        ev = pd.concat([ev, tail])
        ev = ev.sort_index()
    return ev


def load_cached_news2_events(paths: Paths | None = None) -> pd.DataFrame | None:
    """``processed/news2_events.parquet`` if present (written by ``ingest_news2_files``), else None."""
    paths = paths or Paths()
    p = paths.processed / NEWS2_EVENTS_PARQUET
    if p.exists() and p.stat().st_size > 0:
        return pd.read_parquet(p)
    return None


def ingest_news2_files(
    cfg: DataConfig | None = None,
    paths: Paths | None = None,
    *,
    ff_dataset: str = FF_NEWS2_REPO,
    ff_revision: str = FF_NEWS2_REVISION,
    ff_file: str = FF_NEWS2_FILE,
    xoomar_dataset: str = XOOMAR_NEWS2_REPO,
    xoomar_revision: str = XOOMAR_NEWS2_REVISION,
    xoomar_file: str = XOOMAR_NEWS2_FILE,
    force: bool = False,
) -> dict:
    """Download the FF calendar CSV + XOOMAR tail CSV to ``paths.raw`` and write the UTC
    processed ``paths.processed/news2_events.parquet``. IDEMPOTENT: an existing non-empty
    output is kept unless ``force=True`` (downloads are cached by ``download_hf_file``).

    Returns a summary dict (row counts, span, surprise coverage, source revisions).
    """
    cfg = cfg or DataConfig()
    paths = paths or Paths()
    paths.ensure()
    out = paths.processed / NEWS2_EVENTS_PARQUET
    cached = out.exists() and out.stat().st_size > 0
    if force or not cached:
        ff_local = download_hf_file(
            ff_file, paths.raw, f"https://huggingface.co/datasets/{ff_dataset}/resolve/{ff_revision}/"
        )
        xoomar_local = download_hf_file(
            xoomar_file,
            paths.raw,
            f"https://huggingface.co/datasets/{xoomar_dataset}/resolve/{xoomar_revision}/",
        )
        ev = build_news2_events(ff_local, xoomar_local)
        ev.to_parquet(out)
        cached = False
    else:
        ev = pd.read_parquet(out)
    by_year: dict[str, int] = {}
    if len(ev):
        yrs = pd.DatetimeIndex(ev.index).year
        by_year = {str(y): int((yrs == y).sum()) for y in sorted(set(yrs.tolist()))}
    return {
        "news2_events_rows": int(len(ev)),
        "news2_events_path": str(out),
        "news2_events_cached": bool(cached),
        "span": [str(pd.DatetimeIndex(ev.index).min()), str(pd.DatetimeIndex(ev.index).max())]
        if len(ev)
        else [],
        "n_with_surprise": int(pd.notna(ev["surprise"]).sum()) if len(ev) else 0,
        "n_fomc_statement": int(ev["fomc_statement"].sum()) if len(ev) else 0,
        "rows_by_year": by_year,
        "ff_source": f"{ff_dataset}@{ff_revision}/{ff_file}",
        "xoomar_source": f"{xoomar_dataset}@{xoomar_revision}/{xoomar_file}",
    }
