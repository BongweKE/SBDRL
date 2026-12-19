"""ICT OTE / session / dealing-range feature group (W41) — all causal, closed bars only.

Two NEW ablatable prefixes (registered in ``FEATURE_GROUPS``, ablated train-side via
``--extra-drop-cols ote_`` / ``sess_``):

- ``ote_`` — entry-relative dealing-range features from the ICT Silver Bullet spec
  (docs/strategy.md, docs/research/inbox/ict-sb-validation-spec-2026-12-17.md §2.2/2.4):
  - ``ote_dist_to_fvg_ce`` — signed distance of close to the consequent-encroachment
    (CE = 50% midpoint) of the most recent VALID FVG, in ATR units. Reuses the existing
    ``fvg_bull/bear`` + ``fvg_*_bot/top`` columns from ``features/ict.detect_fvg`` (3-candle
    imbalance, causal by construction); "valid" = not older than ``fvg_max_age`` bars.
  - ``ote_dist_to_dol`` / ``ote_dol_side`` — signed distance to the NEAREST draw-on-
    liquidity candidate in ATR units (reuses the enriched ``dol_buy``/``dol_sell`` levels
    from ``ict_ext.add_dol_map`` when present — PDH/PDL, prev-week, session-so-far,
    equal-H/L clusters, HTF FVG levels — else the base ``draw_on_liquidity_levels``).
    Sign: + = nearest DoL above price (buy-side), − = below (sell-side).
  - ``ote_fib_pos`` / ``ote_leg_dir`` — position of close within the last impulse leg as a
    fib fraction (0..1+, can exceed 1 when price overshoots the leg start). The leg is
    built from the CONFIRMED swing pivots (``swing_high``/``swing_low`` as returned by
    ``detect_swings`` — shifted by ``swing_n``, so causal): if the last confirmed pivot is
    a high, the leg is the preceding confirmed swing low -> that high, and
    ``fib_pos = (high - close) / (high - low)`` (retracement of the up impulse); mirrored
    for a down leg. ``ote_fib_62`` / ``ote_fib_705`` / ``ote_fib_79`` are band flags
    (|fib_pos - level| <= ``fib_band``) for the ICT OTE retracement levels 62% / 70.5% / 79%.
- ``sess_`` — session-level reference (dealing-range) distances, all signed
  ``(level - close) / ATR`` (positive = level above close), plus ``_from_open`` variants
  ``(level - open) / ATR``: previous NY **day** high/low/mid (PDH/PDL — the primary ICT
  draw on liquidity), previous **NY / London / Asia session** high/low/mid, and the
  current ISO-week open. All references are COMPLETED periods only (see causality below).

WHY THESE DIFFER FROM THE DROPPED ``htf_`` GROUP (docs/council/ROUND17+ — every eval arm
drops ``htf_``): the ``htf_`` columns were resampled HTF *price levels/slopes* (15min..1D)
whose absolute level dominated splits; these are **session-level references** (not
resampled HTF bars) expressed as **entry-relative distances normalized by ATR** —
scale-free, dealing-range-relative quantities the Silver Bullet spec actually judges
entries by (distance to CE, to the DoL, fib position within the impulse, position vs
prior session/day ranges). No resample is used anywhere in this module.

STRICTLY CAUSAL (ADR-0009) — no bar > t ever contributes:
- Session partition: a bar's session is a function of its OWN timestamp (NY hour via the
  IANA tz, America/New_York — DST-safe, ADR-0003). Session order ids come from the
  chronological order of first appearance of (NY date, session name).
- Previous-session references: the session frame (one row per session, aggregated from
  that session's own bars) is looked up per bar as the last session **of the same name
  with a strictly smaller session id** (``searchsorted(sids_X, cur_sid, 'left') - 1``) —
  a session with a smaller id has fully completed before the current bar, so its
  aggregate is visible; the CURRENT session's aggregate is never used (its id is not
  < cur_sid). Same pattern for the previous NY day (last date strictly < current date on
  the daily frame).
- Current-week open = first Open of the bar's OWN ISO week — known from the week's first
  bar (<= t), causal.
- FVG CE and the impulse leg use only the causal ``detect_fvg`` output and the confirmed
  (shifted) ``detect_swings`` pivots already in ``df``.
- DoL uses ``dol_buy``/``dol_sell`` when already in ``df`` (enriched map, causal), else
  recomputes the base causal ``draw_on_liquidity_levels``.

ZERO-NaN POLICY: every emitted column is finite everywhere. Where the reference does not
exist yet (first day/session of the sample) or ATR is not yet defined (first
``atr_window - 1`` bars) or the leg is degenerate (zero height), the distance is 0 and
the matching existence flag (``ote_has_fvg`` / ``ote_has_dol`` / ``ote_has_leg`` /
``sess_has_*``) is 0; otherwise the flag is 1. Flags make the 0-fill distinguishable from
a genuine zero distance.

``add_ote_session_features(df)`` requires OHLC + (when present in ``df``) the ``ATR``,
``fvg_*``, ``swing_high/low``, ``dol_buy/dol_sell`` columns produced earlier in
``pipeline.build_features``; pass ``atr=`` explicitly to override. In the pipeline it is
concatenated after the week-5 layer, so all inputs exist.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from sbdrl.features.ict import draw_on_liquidity_levels
from sbdrl.features.ict_ext import _last_pos, _ny_parts

# ICT OTE retracement levels and the band half-width for the flag columns.
OTE_FIB_LEVELS: dict[str, float] = {"62": 0.62, "705": 0.705, "79": 0.79}
DEFAULT_FIB_BAND = 0.03

# Reference levels emitted by the sess_ group: (column stem, kind) where kind is
# "hlm" (high/low/mid) or "open".
_SESS_REFS: tuple[tuple[str, str], ...] = (
    ("prev_day", "hlm"),
    ("prev_ny", "hlm"),
    ("prev_london", "hlm"),
    ("asia", "hlm"),
    ("week_open", "open"),
)


def _sess_levels(df: pd.DataFrame) -> dict[str, pd.Series]:
    """Per-bar reference LEVELS (raw price) for completed sessions/days + current week open.

    Returns a dict stem -> level Series (NaN where the reference does not exist yet).
    All lookups use only periods that completed strictly before the bar (see module
    docstring); the current week open is the bar's own week's first Open (causal).
    """
    date, _hour, sess = _ny_parts(df)
    key = date.astype(str) + "|" + sess
    # session order id: chronological order of first appearance (df is time-sorted)
    sid = pd.Series(pd.factorize(key)[0], index=df.index)
    sess_frame = df.groupby(sid).agg(
        high=("High", "max"), low=("Low", "min"), open=("Open", "first")
    )
    sess_frame["sess_name"] = pd.Series(sess.values, index=df.index).groupby(sid).first()
    sess_frame["date"] = date.groupby(sid).first()

    out: dict[str, pd.Series] = {}
    cur_sid = sid.to_numpy()
    for name, stem in (("NY", "prev_ny"), ("London", "prev_london"), ("Asian", "asia")):
        sub = sess_frame[sess_frame["sess_name"] == name]
        ids = sub.index.to_numpy()
        pos = np.searchsorted(ids, cur_sid, side="left") - 1
        ok = pos >= 0
        hi = np.full(len(df), np.nan)
        lo = np.full(len(df), np.nan)
        op = np.full(len(df), np.nan)
        hi[ok] = sub["high"].to_numpy()[pos[ok]]
        lo[ok] = sub["low"].to_numpy()[pos[ok]]
        op[ok] = sub["open"].to_numpy()[pos[ok]]
        out[stem + "_high"] = pd.Series(hi, index=df.index)
        out[stem + "_low"] = pd.Series(lo, index=df.index)
        out[stem + "_mid"] = pd.Series((hi + lo) / 2.0, index=df.index)
        out[stem + "_open"] = pd.Series(op, index=df.index)

    # previous NY day (strictly earlier date on the daily frame)
    daily = df.groupby(date).agg(dh=("High", "max"), dl=("Low", "min"))
    dates = daily.index.to_numpy()
    cur_date = date.to_numpy()
    pos = np.searchsorted(dates, cur_date, side="left") - 1
    ok = pos >= 0
    dh = np.full(len(df), np.nan)
    dl = np.full(len(df), np.nan)
    dh[ok] = daily["dh"].to_numpy()[pos[ok]]
    dl[ok] = daily["dl"].to_numpy()[pos[ok]]
    out["prev_day_high"] = pd.Series(dh, index=df.index)
    out["prev_day_low"] = pd.Series(dl, index=df.index)
    out["prev_day_mid"] = pd.Series((dh + dl) / 2.0, index=df.index)

    # current ISO-week open (the bar's own week — first Open of that week, causal)
    idx = df.index if df.index.tz is not None else df.index.tz_localize("UTC")
    wk = idx.tz_convert("America/New_York").isocalendar()
    week_key = pd.Series(
        wk["year"].astype(str).to_numpy() + "-W" + wk["week"].astype(str).to_numpy(),
        index=df.index,
    )
    w_open = df.groupby(week_key)["Open"].first()
    out["week_open"] = week_key.map(w_open).astype(float)
    return out


def _last_fvg_ce(df: pd.DataFrame, max_age: int) -> tuple[pd.Series, pd.Series]:
    """CE (50% midpoint) and direction of the most recent VALID (age <= max_age) FVG.

    Uses the causal ``fvg_bull/bear`` flags + zone bounds from ``detect_fvg``. Returns
    (ce_level, direction) with direction +1 bull / -1 bear / 0 none; ce NaN when no valid
    FVG exists yet (or it is stale).
    """
    pos = np.arange(len(df))
    fb = df["fvg_bull"].to_numpy() == 1
    fr = df["fvg_bear"].to_numpy() == 1
    f_any = fb | fr
    f = _last_pos(f_any, pos)
    age = np.where(f >= 0, pos - f, np.inf)
    valid = f >= 0
    ce_bull = (df["fvg_bull_top"] + df["fvg_bull_bot"]) / 2.0
    ce_bear = (df["fvg_bear_top"] + df["fvg_bear_bot"]) / 2.0
    ce = pd.Series(np.where(fb, ce_bull, np.nan), index=df.index).ffill().to_numpy(dtype=float)
    ce_r = pd.Series(np.where(fr, ce_bear, np.nan), index=df.index).ffill().to_numpy(dtype=float)
    # which side was the LAST fvg
    fb_pos = _last_pos(fb, pos)
    fr_pos = _last_pos(fr, pos)
    last_is_bull = fb_pos >= fr_pos
    last_is_bear = ~last_is_bull
    ce_val = np.where(last_is_bull, ce, np.where(last_is_bear, ce_r, np.nan))
    direction = np.where(last_is_bull & valid, 1, np.where(last_is_bear & valid, -1, 0))
    stale = valid & (age > max_age)
    ce_val = np.where(stale, np.nan, ce_val)
    direction = np.where(stale, 0, direction)
    return pd.Series(ce_val, index=df.index), pd.Series(direction, index=df.index).astype("int8")


def _impulse_leg_fib(df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Fib position of close within the last impulse leg from CONFIRMED swing pivots.

    ``swing_high``/``swing_low`` are the causal confirmed pivots (``detect_swings``,
    shifted by ``swing_n``). If the last confirmed pivot is a high at price H (preceded
    by a confirmed low at L), the leg is L -> H and ``fib_pos = (H - close)/(H - L)``;
    if the last pivot is a low, the leg is H -> L and ``fib_pos = (close - L)/(H - L)``.
    Returns (fib_pos, leg_dir) with leg_dir +1 (up leg) / -1 (down leg) / 0 (no leg);
    degenerate zero-height legs -> NaN fib (zero-NaN policy fills it later).
    """
    sh = df["swing_high"]
    sl = df["swing_low"]
    pos = np.arange(len(df))
    ph = _last_pos(sh.notna().to_numpy(), pos)
    pl = _last_pos(sl.notna().to_numpy(), pos)
    has = (ph >= 0) & (pl >= 0)
    high_ff = (
        pd.Series(np.where(sh.notna(), sh, np.nan), index=df.index).ffill().to_numpy(dtype=float)
    )
    low_ff = (
        pd.Series(np.where(sl.notna(), sl, np.nan), index=df.index).ffill().to_numpy(dtype=float)
    )
    # the leg's far endpoint = the opposite-pivot value as of the last pivot's position:
    # a confirmed high's leg starts at the last confirmed low at pos <= ph (etc.)
    safe_ph = np.clip(ph, 0, len(df) - 1)
    safe_pl = np.clip(pl, 0, len(df) - 1)
    low_before_high = np.where(ph >= 0, low_ff[safe_ph], np.nan)
    high_before_low = np.where(pl >= 0, high_ff[safe_pl], np.nan)
    close = df["Close"].to_numpy(dtype=float)
    up_leg = has & (ph > pl)  # last pivot is a high -> leg low->high
    dn_leg = has & (pl > ph)  # last pivot is a low  -> leg high->low
    leg_h = np.where(up_leg, high_ff, np.where(dn_leg, high_before_low, np.nan))
    leg_l = np.where(up_leg, low_before_high, np.where(dn_leg, low_ff, np.nan))
    size = leg_h - leg_l
    fib = np.where(
        up_leg & (size > 0),
        (leg_h - close) / np.where(size > 0, size, 1.0),
        np.where(dn_leg & (size > 0), (close - leg_l) / np.where(size > 0, size, 1.0), np.nan),
    )
    direction = np.where(up_leg, 1, np.where(dn_leg, -1, 0)).astype("int8")
    return pd.Series(fib, index=df.index), pd.Series(direction, index=df.index)


def add_ote_session_features(
    df: pd.DataFrame,
    atr: pd.Series | None = None,
    fvg_max_age: int = 200,
    fib_band: float = DEFAULT_FIB_BAND,
) -> pd.DataFrame:
    """Build the ``ote_`` + ``sess_`` feature columns (causal, zero-NaN). See module docstring."""
    if atr is None:
        atr = df["ATR"] if "ATR" in df.columns else pd.Series(np.nan, index=df.index)
    a = atr.where(atr > 0).astype(float).to_numpy(dtype=float)  # ATR<=0/NaN -> NaN (never inf)
    a_ok = np.isfinite(a)
    close = df["Close"].to_numpy(dtype=float)
    open_ = df["Open"].to_numpy(dtype=float)
    out = pd.DataFrame(index=df.index)

    def _dist(level: pd.Series) -> tuple[np.ndarray, np.ndarray]:
        """(signed distance from close /ATR, existence flag) with the zero-NaN policy."""
        lev = level.to_numpy(dtype=float)
        d = (lev - close) / a
        flag = np.isfinite(lev) & a_ok
        val = np.where(flag, d, 0.0)
        return val, flag.astype("int8")

    def _dist_open(level: pd.Series) -> np.ndarray:
        lev = level.to_numpy(dtype=float)
        d = (lev - open_) / a
        flag = np.isfinite(lev) & a_ok
        return np.where(flag, d, 0.0)

    # ---- sess_ group: reference-level distances (completed periods only) ----
    levels = _sess_levels(df)
    for stem, kind in _SESS_REFS:
        if kind == "hlm":
            for part in ("high", "low", "mid"):
                lev = levels[f"{stem}_{part}"]
                v, flag = _dist(lev)
                out[f"sess_{stem}_{part}"] = v
                out[f"sess_{stem}_{part}_from_open"] = _dist_open(lev)
            out[f"sess_has_{stem}"] = (
                np.isfinite(levels[f"{stem}_high"].to_numpy(dtype=float)) & a_ok
            ).astype("int8")
        else:  # week_open
            lev = levels[stem]
            v, flag = _dist(lev)
            out[f"sess_{stem}"] = v
            out[f"sess_{stem}_from_open"] = _dist_open(lev)
            out[f"sess_has_{stem}"] = flag

    # ---- ote_ group ----
    # distance to the most recent valid FVG's CE midpoint
    ce, fvg_dir = _last_fvg_ce(df, fvg_max_age)
    v, flag = _dist(ce)
    out["ote_dist_to_fvg_ce"] = v
    out["ote_has_fvg"] = flag
    out["ote_fvg_dir"] = np.where(flag == 1, fvg_dir.to_numpy(), 0).astype("int8")

    # signed distance to the nearest draw-on-liquidity candidate
    if {"dol_buy", "dol_sell"} <= set(df.columns):
        dol_buy, dol_sell = df["dol_buy"], df["dol_sell"]
    else:
        dol = draw_on_liquidity_levels(df)
        dol_buy, dol_sell = dol["dol_buy"], dol["dol_sell"]
    db = (dol_buy.to_numpy(dtype=float) - close) / a
    ds = (dol_sell.to_numpy(dtype=float) - close) / a
    has_b = np.isfinite(db)
    has_s = np.isfinite(ds)
    # nearest side: compare |distance|; tie -> buy side (arbitrary but deterministic)
    dist_dol = np.where(has_b & (~has_s | (np.abs(db) <= np.abs(ds))), db, ds)
    has_dol = (has_b | has_s) & a_ok
    out["ote_dist_to_dol"] = np.where(has_dol, dist_dol, 0.0)
    side = np.where(has_b & (~has_s | (np.abs(db) <= np.abs(ds))), 1, -1)
    out["ote_dol_side"] = np.where(has_dol, side, 0).astype("int8")
    out["ote_has_dol"] = has_dol.astype("int8")

    # fib position within the last impulse leg + OTE band flags
    fib, leg_dir = _impulse_leg_fib(df)
    fib_val = fib.to_numpy(dtype=float)
    has_leg = np.isfinite(fib_val)
    out["ote_fib_pos"] = np.where(has_leg, fib_val, 0.0)
    out["ote_leg_dir"] = np.where(has_leg, leg_dir.to_numpy(), 0).astype("int8")
    for tag, level in OTE_FIB_LEVELS.items():
        out[f"ote_fib_{tag}"] = (has_leg & (np.abs(fib_val - level) <= fib_band)).astype("int8")
    out["ote_has_leg"] = has_leg.astype("int8")

    # zero-NaN guarantee (defensive): no NaN/inf may survive in the emitted columns
    for c in out.columns:
        out[c] = pd.to_numeric(out[c], errors="coerce").fillna(0.0)
    return out


# ---- feature columns (fixed order; registered as FEATURE_GROUPS["ote_"/"sess_"]) --------
def _sess_col_names() -> list[str]:
    cols: list[str] = []
    for stem, kind in _SESS_REFS:
        if kind == "hlm":
            cols += [
                f"sess_{stem}_{part}{sfx}"
                for part in ("high", "low", "mid")
                for sfx in ("", "_from_open")
            ]
        else:
            cols += [f"sess_{stem}", f"sess_{stem}_from_open"]
        cols.append(f"sess_has_{stem}")
    return cols


SESS_FEATURE_COLUMNS: tuple[str, ...] = tuple(_sess_col_names())
OTE_FEATURE_COLUMNS: tuple[str, ...] = (
    "ote_dist_to_fvg_ce",
    "ote_has_fvg",
    "ote_fvg_dir",
    "ote_dist_to_dol",
    "ote_dol_side",
    "ote_has_dol",
    "ote_fib_pos",
    "ote_leg_dir",
    "ote_has_leg",
) + tuple(f"ote_fib_{tag}" for tag in OTE_FIB_LEVELS)

__all__ = [
    "add_ote_session_features",
    "OTE_FEATURE_COLUMNS",
    "SESS_FEATURE_COLUMNS",
    "OTE_FIB_LEVELS",
]
