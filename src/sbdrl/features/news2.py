"""W46 ``news2_`` feature group — extended ForexFactory calendar (surprise + intraday times).

Data: ``processed/news2_events.parquet`` (``sbdrl.data.news.ingest_news2_files`` /
Modal ``--job ingest-news2``) — USD high/medium-impact events 2007 -> 2028 with UTC
``event_time_utc``, ``event_type``, ``impact``, ``actual``, ``consensus``, ``forecast``,
``previous``, ``surprise`` (trailing-1y z per event_type, falling back to the clipped
relative surprise), ``fomc_statement``. Fixes the shipped ``news.csv`` gaps (108 rows,
08:30 NY NFP/CPI/PPI 2021-2023 only — no 14:00 FOMC, nothing after 2023).

Leakage contract (same shape as ``news_``, spec: docs/research/w46-news2-2026-12-19.md):

1. OCCURRENCE features (``news2_ev_<type>`` one-hots, ``news2_n_events_last_4h``,
   ``news2_high_impact_within_2h``, ``news2_surprise_*``): an event is *visible* at bar
   ``t`` iff ``event_time + embargo_min <= t`` (bar close time). An event at 14:00 never
   flags the 13:59 bar (tested in tests/test_news2.py).
2. The surprise features use the most recent VISIBLE event that carries a non-NaN
   surprise (a 14:00 FOMC statement has no actual/consensus and must NOT wipe the 08:30
   CPI surprise during the PM killzone), decayed by ``0.5 ** (minutes_since / halflife)``.
3. SCHEDULE features (``news2_minutes_to_next_event``, ``news2_event_in_killzone``,
   ``news2_fomc_today``) use only the public event *schedule* — calendar times are known
   ex-ante; ``news2_fomc_today`` is the NY date of a scheduled FOMC statement day. No
   outcome information.

All columns are finite (caps/zeros — never NaN): events farther than the 7-day horizon
are capped at ``NEWS2_HORIZON_MIN`` in ``news2_minutes_to_next_event``; bars before the
first event / after the last get the cap / zeros. All columns are ``news2_``-prefixed, so
the train-side ``--extra-drop-cols news2_`` prefix drop ablates the whole group
(registered as ``FEATURE_GROUPS["news2_"]`` in ``sbdrl/features/__init__.py``, immediately
after the ``news_`` line) — the two groups ablate independently.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from sbdrl.config import KILLZONES
from sbdrl.data.news import EVENT2_TYPES
from sbdrl.data.sessions import to_new_york

# ---- knobs (module constants — config.py is owned by another workstream) -----------------
NEWS2_EMBARGO_MIN = 5  # event visible only from event_time + embargo (occurrence features)
NEWS2_LOOKBACK_H = 24  # event-type one-hot lookback
NEWS2_HORIZON_MIN = 7 * 24 * 60  # cap (minutes) when no event within the 7-day horizon
NEWS2_DECAY_HALFLIFE_MIN = 60.0  # surprise decay half-life (minutes since the event)

# ---- feature columns (fixed order; registered as FEATURE_GROUPS["news2_"]) ---------------
NEWS2_FEATURE_COLUMNS: tuple[str, ...] = (
    "news2_minutes_to_next_event",
    "news2_event_in_killzone",
    "news2_surprise_last_event",
    "news2_surprise_abs_last",
    "news2_high_impact_within_2h",
    "news2_fomc_today",
    "news2_n_events_last_4h",
) + tuple(f"news2_ev_{t}" for t in EVENT2_TYPES)


def _normalize_events2(events: pd.DataFrame | None) -> pd.DataFrame:
    """news2 events frame -> UTC-sorted frame with ``event_type`` / ``impact`` / ``surprise``
    / ``fomc_statement`` columns (missing columns get well-defined defaults)."""
    if events is None or len(events) == 0:
        return pd.DataFrame(
            columns=["event_type", "impact", "surprise", "fomc_statement"],
            index=pd.DatetimeIndex([], tz="UTC", name="event_time_utc"),
        )
    ev = events.copy()
    idx = pd.DatetimeIndex(ev.index)
    if idx.tz is None:
        idx = idx.tz_localize("UTC")
    else:
        idx = idx.tz_convert("UTC")
    ev.index = pd.DatetimeIndex(idx)
    ev.index.name = "event_time_utc"
    if "event_type" not in ev.columns:
        ev["event_type"] = "other"
    if "impact" not in ev.columns:
        ev["impact"] = "medium"
    if "surprise" not in ev.columns:
        ev["surprise"] = np.nan
    if "fomc_statement" not in ev.columns:
        ev["fomc_statement"] = False
    ev["surprise"] = pd.to_numeric(ev["surprise"], errors="coerce").astype("float64")
    # guard: non-finite surprise (inf from a degenerate standardization) is treated as
    # "no surprise" (NaN -> excluded by the has_s mask in add_news2_features)
    ev["surprise"] = ev["surprise"].where(np.isfinite(ev["surprise"]), np.nan)
    return ev.sort_index()


def add_news2_features(
    df: pd.DataFrame,
    events: pd.DataFrame | None = None,
    *,
    embargo_min: int = NEWS2_EMBARGO_MIN,
    lookback_h: int = NEWS2_LOOKBACK_H,
    horizon_min: int = NEWS2_HORIZON_MIN,
    decay_halflife_min: float = NEWS2_DECAY_HALFLIFE_MIN,
    killzones: dict[str, tuple[int, int]] | None = None,
) -> pd.DataFrame:
    """Add the ``news2_`` feature group to a 1-minute frame (UTC index, any tz converted).

    ``events``: the news2 events frame (UTC index ``event_time_utc``, columns
    ``event_type``/``impact``/``surprise``/``fomc_statement``) — e.g.
    :func:`sbdrl.data.news.load_cached_news2_events`. ``None``/empty -> well-defined
    zero/cap values (never NaN). Only the bar *index* is read — the features are pure
    functions of the timestamps, so the same call joins them onto any frame (incl. the
    pooled multi-symbol parquet, see :func:`add_news2_features_to_pool`). See the module
    docstring for the leakage contract.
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
    horizon = float(horizon_min)
    cols: dict[str, np.ndarray] = {}

    ev = _normalize_events2(events)
    if len(ev):
        ev_times = ev.index
        vis_times = ev_times + embargo
        # -- schedule features: next event (public schedule only, ex-ante) --
        j = ev_times.searchsorted(t, side="left")
        has_next = j < len(ev_times)
        jc = np.where(has_next, j, len(ev_times) - 1)
        d_next = (ev_times[jc] - t).total_seconds().to_numpy() / 60.0
        cols["news2_minutes_to_next_event"] = np.where(
            has_next, np.minimum(d_next, horizon), horizon
        ).astype("float32")
        # -- killzone relevance of the next scheduled event (NY hours, IANA tz) --
        eh = to_new_york(ev_times).hour.to_numpy()
        ev_in_kz = np.zeros(len(ev_times), dtype=bool)
        for start, end in killzones.values():
            ev_in_kz |= (eh >= start) & (eh < end)
        cols["news2_event_in_killzone"] = (has_next & ev_in_kz[jc]).astype("int8")
        # -- count of visible events in (t-4h, t] --
        r = vis_times.searchsorted(t, side="right")
        l = vis_times.searchsorted(t - pd.Timedelta(hours=4), side="right")
        cols["news2_n_events_last_4h"] = (r - l).astype("int32")
        # -- high-impact event visible within the last 2h --
        ht = ev_times[(ev["impact"].to_numpy() == "high")]
        if len(ht):
            hv = ht + embargo
            ii = hv.searchsorted(t, side="right") - 1
            has = ii >= 0
            iic = np.where(has, ii, 0)
            dt = (t - ht[iic]).total_seconds().to_numpy() / 60.0
            cols["news2_high_impact_within_2h"] = (has & (dt <= 120.0)).astype("int8")
        else:
            cols["news2_high_impact_within_2h"] = np.zeros(n, dtype="int8")
        # -- surprise of the last VISIBLE event that carries a surprise, decayed --
        s = ev["surprise"].to_numpy(dtype="float64")
        has_s = ~np.isnan(s)
        st = ev_times[has_s]
        if len(st):
            sv = st + embargo
            sv_s = s[has_s]
            i = sv.searchsorted(t, side="right") - 1
            has_last = i >= 0
            ic = np.where(has_last, i, 0)
            d_since = (t - st[ic]).total_seconds().to_numpy() / 60.0
            decay = 0.5 ** (np.minimum(d_since, horizon) / float(decay_halflife_min))
            s_vis = np.where(has_last, sv_s[ic] * decay, 0.0)
        else:
            s_vis = np.zeros(n, dtype="float64")
        cols["news2_surprise_last_event"] = s_vis.astype("float32")
        cols["news2_surprise_abs_last"] = np.abs(s_vis).astype("float32")
        # -- event-type one-hots within lookback (visible events only) --
        et = ev["event_type"].to_numpy()
        lookback_min = float(lookback_h) * 60.0
        for typ in EVENT2_TYPES:
            mt = ev_times[et == typ]
            if len(mt) == 0:
                cols[f"news2_ev_{typ}"] = np.zeros(n, dtype="int8")
                continue
            vt = mt + embargo
            ii = vt.searchsorted(t, side="right") - 1
            has = ii >= 0
            iic = np.where(has, ii, 0)
            dt = (t - mt[iic]).total_seconds().to_numpy() / 60.0
            cols[f"news2_ev_{typ}"] = (has & (dt <= lookback_min)).astype("int8")
        # -- FOMC statement day (schedule-only: NY dates of scheduled FOMC statement events)
        fdates = set(
            to_new_york(ev_times[ev["fomc_statement"].to_numpy().astype(bool)]).strftime(
                "%Y-%m-%d"
            )
        )
        ny = to_new_york(t)
        cols["news2_fomc_today"] = ny.strftime("%Y-%m-%d").isin(fdates).astype("int8")
    else:
        cols["news2_minutes_to_next_event"] = np.full(n, horizon, dtype="float32")
        cols["news2_event_in_killzone"] = np.zeros(n, dtype="int8")
        cols["news2_surprise_last_event"] = np.zeros(n, dtype="float32")
        cols["news2_surprise_abs_last"] = np.zeros(n, dtype="float32")
        cols["news2_high_impact_within_2h"] = np.zeros(n, dtype="int8")
        cols["news2_fomc_today"] = np.zeros(n, dtype="int8")
        cols["news2_n_events_last_4h"] = np.zeros(n, dtype="int32")
        for typ in EVENT2_TYPES:
            cols[f"news2_ev_{typ}"] = np.zeros(n, dtype="int8")

    for c in NEWS2_FEATURE_COLUMNS:
        df[c] = cols[c]
    return df


def add_news2_features_to_pool(pool: pd.DataFrame, events: pd.DataFrame | None) -> pd.DataFrame:
    """Join the ``news2_`` columns onto a pooled multi-symbol feature frame.

    ``pool`` must carry the ``symbol`` column (sbdrl.pool.SYMBOL_COL); the pooled index
    has duplicate timestamps across symbols, so the per-symbol blocks are located
    POSITIONALLY (``groupby(...).indices``), never by label. The news2 features are pure
    functions of the bar timestamps, so each symbol block gets its own causal frame.
    """
    from sbdrl.pool import SYMBOL_COL

    if SYMBOL_COL not in pool.columns:
        raise ValueError(f"pool frame must carry the {SYMBOL_COL!r} column")
    out = pool.copy()
    n = len(out)
    acc: dict[str, np.ndarray] = {
        c: np.zeros(n, dtype="float32" if "surprise" in c or "minutes" in c else "int8")
        for c in NEWS2_FEATURE_COLUMNS
    }
    acc["news2_n_events_last_4h"] = np.zeros(n, dtype="int32")
    for _sym, pos in out.groupby(SYMBOL_COL, sort=False).indices.items():
        pos = np.asarray(pos)
        block = add_news2_features(pd.DataFrame(index=out.index[pos]), events)
        for c in NEWS2_FEATURE_COLUMNS:
            acc[c][pos] = block[c].to_numpy()
    for c in NEWS2_FEATURE_COLUMNS:
        out[c] = acc[c]
    return out
