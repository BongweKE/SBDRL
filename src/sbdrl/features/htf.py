"""HTF/session reference features (W16 owner idea 2 — ADR-0013, docs/plans/W16.md §2.1).

Complements the existing inventory (NOT duplicated here): ``temporal.add_htf_context``
emits ``htf_{15min,1h,4h,1D}_{open,high,low,close,ret}``, ``temporal.add_overnight_features``
emits the previous-session H/L/C, ``ict_ext.add_dol_map`` emits the prev-day / prev-ISO-week /
session / equal-cluster / HTF-FVG DoL levels. What was missing and is emitted here:

- last-3-SESSIONS OHLC: ``htf_dist_sess_{open,high,low}_{k}_atr`` (k = 1..3) plus the raw
  levels ``htf_sess_{open,high,low}_{k}`` (raw levels go to ``train.DROP_COLS``), and
  ``htf_range_3sess_atr`` = (max high, min low over the last 3 completed sessions)/ATR;
- weekly frame (ISO week of the NY date, ``ict_ext._ny_parts``): ``htf_dist_week_open_atr``
  (raw ``htf_week_open``) and previous-3-weeks extremes ``htf_dist_w3_{high,low}_atr``
  (raw ``htf_prev3w_high`` / ``htf_prev3w_low``);
- monthly frame (NY month): ``htf_dist_month_open_atr`` (raw ``htf_month_open``).

All distances are ATR-scaled (scale-free); every emitted column carries the ``htf_``
prefix so the train-side ``--extra-drop-cols htf_`` prefix drop removes the whole group.

STRICTLY CAUSAL (ADR-0009): session segment ids come from
``microstructure.session_segments`` (flags of the bar's OWN time), and every period
aggregate is ``shift(k)``-ed on the PERIOD frame before being mapped back onto the 1-min
index (the ``add_overnight_features`` / ``atr_pctile_20d`` patterns), so a bar only ever
sees COMPLETED sessions / weeks / months. Week and month boundaries are computed in
America/New_York via the IANA tz (ADR-0003) — never fixed offsets, so DST is handled.

Nothing here uses volume, so the SPX CFD Volume=0 case is unaffected (the volume-gated
block elsewhere auto-skips there); these features are pure price/ATR and always computed.
"""

from __future__ import annotations

import pandas as pd

from sbdrl.features.microstructure import _atr, session_segments

# Raw price LEVEL columns emitted by this module (exact names — added to train.DROP_COLS;
# only the *_atr distances survive select_feature_cols). Exported so train.py can drop them
# without hardcoding the list twice.
HTF_REF_RAW_COLS: tuple[str, ...] = tuple(
    [f"htf_sess_{f}_{k}" for k in (1, 2, 3) for f in ("open", "high", "low")]
    + ["htf_week_open", "htf_prev3w_high", "htf_prev3w_low", "htf_month_open"]
)

# Scale-free ATR-scaled columns emitted by this module.
HTF_REF_ATR_COLS: tuple[str, ...] = tuple(
    [f"htf_dist_sess_{f}_{k}_atr" for k in (1, 2, 3) for f in ("open", "high", "low")]
    + [
        "htf_range_3sess_atr",
        "htf_dist_week_open_atr",
        "htf_dist_w3_high_atr",
        "htf_dist_w3_low_atr",
        "htf_dist_month_open_atr",
    ]
)

SESSION_K = (1, 2, 3)  # last-3 completed sessions
PREV_WEEKS = 3  # previous-3-weeks high/low


def _ny_keys(df: pd.DataFrame):
    """(NY date, ISO-week key, NY-month key) per bar — IANA tz, DST-safe (ADR-0003)."""
    idx = df.index if df.index.tz is not None else df.index.tz_localize("UTC")
    ny = idx.tz_convert("America/New_York")
    date = pd.Series(ny.date, index=df.index)
    iso = ny.isocalendar()
    week_key = pd.Series(iso["year"].astype(str) + "-" + iso["week"].astype(str), index=df.index)
    month_key = pd.Series(ny.strftime("%Y-%m"), index=df.index)
    return date, week_key, month_key


def add_htf_ref_features(df: pd.DataFrame, atr: pd.Series | None = None) -> pd.DataFrame:
    """HTF/session reference features (W16 idea 2) — completed periods only, causal.

    ``atr`` defaults to ``df["ATR"]`` (or a 14-bar TR mean when absent). ATR==0 maps to
    NaN distances (never inf), same convention as ``ict_ext.add_dol_map``.
    """
    df = df.copy()
    if atr is None:
        atr = df["ATR"] if "ATR" in df.columns else _atr(df, 14)
    a = atr.where(atr > 0).astype(float)
    c = df["Close"].astype(float)
    out = pd.DataFrame(index=df.index)

    # ---- session frame: segment aggregates shifted by k completed segments ----
    seg = session_segments(df)
    sess = df.groupby(seg).agg(
        s_open=("Open", "first"),
        s_high=("High", "max"),
        s_low=("Low", "min"),
        s_close=("Close", "last"),
    )
    hi_list: list[pd.Series] = []
    lo_list: list[pd.Series] = []
    for k in SESSION_K:
        o_k = sess["s_open"].shift(k)
        h_k = sess["s_high"].shift(k)
        l_k = sess["s_low"].shift(k)
        out[f"htf_sess_open_{k}"] = seg.map(o_k)
        out[f"htf_sess_high_{k}"] = seg.map(h_k)
        out[f"htf_sess_low_{k}"] = seg.map(l_k)
        out[f"htf_dist_sess_open_{k}_atr"] = (c - out[f"htf_sess_open_{k}"]) / a
        out[f"htf_dist_sess_high_{k}_atr"] = (out[f"htf_sess_high_{k}"] - c) / a
        out[f"htf_dist_sess_low_{k}_atr"] = (c - out[f"htf_sess_low_{k}"]) / a
        hi_list.append(out[f"htf_sess_high_{k}"])
        lo_list.append(out[f"htf_sess_low_{k}"])
    hi3 = pd.concat(hi_list, axis=1).max(axis=1)  # max high over the last 3 sessions
    lo3 = pd.concat(lo_list, axis=1).min(axis=1)  # min low over the last 3 sessions
    out["htf_range_3sess_atr"] = (hi3 - lo3) / a

    # ---- weekly frame: ISO week of the NY date; aggregates shifted by 1 completed week ----
    _date, week_key, month_key = _ny_keys(df)
    wk = df.groupby(week_key).agg(
        w_open=("Open", "first"), w_high=("High", "max"), w_low=("Low", "min")
    )
    w_open = wk["w_open"].shift(1)  # last COMPLETED week's open
    # previous-3-weeks extremes: rolling over the shifted weekly frame = weeks W-3..W-1
    prev3w_high = wk["w_high"].shift(1).rolling(PREV_WEEKS, min_periods=1).max()
    prev3w_low = wk["w_low"].shift(1).rolling(PREV_WEEKS, min_periods=1).min()
    out["htf_week_open"] = week_key.map(w_open)
    out["htf_prev3w_high"] = week_key.map(prev3w_high)
    out["htf_prev3w_low"] = week_key.map(prev3w_low)
    out["htf_dist_week_open_atr"] = (c - out["htf_week_open"]) / a
    out["htf_dist_w3_high_atr"] = (out["htf_prev3w_high"] - c) / a
    out["htf_dist_w3_low_atr"] = (c - out["htf_prev3w_low"]) / a

    # ---- monthly frame: NY month; month open shifted by 1 completed month ----
    mo = df.groupby(month_key).agg(m_open=("Open", "first"))
    m_open = mo["m_open"].shift(1)
    out["htf_month_open"] = month_key.map(m_open)
    out["htf_dist_month_open_atr"] = (c - out["htf_month_open"]) / a

    return out
