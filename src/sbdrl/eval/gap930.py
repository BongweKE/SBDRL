"""W20 (ADR-0015) — the 9:30 opening-gap claim, validated standalone (spec Part A/B-3,
Part C-1: "large 09:30 NY gap vs prior settlement -> its 50% CE is hit within the first
30 min (by 10:00) ~70% of the time").

For each NY session (2016-2026 on the ES/NAS100USD 1m frames) this computes:
- ``prev_close`` = the **prior NY session's last 1m bar close** (documented choice: the
  spec allows "prior day 16:00 close or 17:00 settle" — on the 1m frame the settlement is
  the last bar of the prior session, so prior-session last close covers both readings);
- ``open930`` = the **open of the first bar with NY time >= 09:30** on the session date;
- ``gap = open930 - prev_close``; the gap's 50% CE level = ``prev_close + 0.5 * gap``;
- ``touched_by_1000`` = whether any bar with NY time in [09:30, 10:00] touches the CE
  (gap up: any ``Low <= ce``; gap down: any ``High >= ce``).

"Large" gap definitions (sweep): top-quartile ``|gap|`` of the sample, and
``|gap| >= k * ATR(14)`` at the 09:30 bar for k in (0.25, 0.5, 1.0). Per threshold it
reports the hit-rate of "CE touched by 10:00" with a Wilson 95% CI, so the ~70% claim is
checked OOS with an interval, not a point estimate.

Pure claim validation — NO trading, no labels, no model (spec Part C-1 "standalone claims
first"). Output: ``runs/gap930_<SYM>.json`` (the Modal ``--job gap930 --symbol ES`` job)
plus a docs note (docs/evaluation.md §W20).

All timestamps UTC internally; NY session dates / times via the IANA tz (ADR-0003).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

NY_TZ = "America/New_York"

OPEN_MIN = 9 * 60 + 30  # 09:30 NY in minutes-of-day
CE_BY_MIN = 10 * 60  # 10:00 NY — the claim's deadline ("within the first 30 min")

# threshold sweep for "large" gap (spec Part B-3: "top-quartile |gap| and thresholds
# > 0.25*ATR etc.")
ATR_MULTIPLES = (0.25, 0.5, 1.0)
TOP_QUARTILE = 0.75

_Z975 = 1.959963984540054  # two-sided 95% normal quantile (Wilson score interval)


def atr_series(df: pd.DataFrame, window: int = 14) -> pd.Series:
    """ATR(window) = rolling mean of the true range (uses the frame's ``ATR`` column when
    present, e.g. the features parquet; otherwise computes it from OHLC)."""
    if "ATR" in df.columns:
        return df["ATR"].astype(float)
    h, l, c = (
        df["High"].to_numpy(dtype=float),
        df["Low"].to_numpy(dtype=float),
        df["Close"].to_numpy(dtype=float),
    )
    prev_c = np.concatenate([[np.nan], c[:-1]])
    tr = np.maximum(h - l, np.maximum(np.abs(h - prev_c), np.abs(l - prev_c)))
    return pd.Series(tr, index=df.index).rolling(window, min_periods=window).mean()


def gap930_table(
    df: pd.DataFrame,
    atr_window: int = 14,
    open_min: int = OPEN_MIN,
    ce_by_min: int = CE_BY_MIN,
) -> pd.DataFrame:
    """Per-NY-session 9:30 gap table (index = NY session date).

    Columns: ``prev_close`` (prior NY session's last bar close — the documented
    settlement choice), ``open930`` (first bar with NY time >= 09:30), ``gap``,
    ``atr930`` (ATR at the 09:30 bar), ``ce`` (50% of the gap), ``touched_by_1000``
    (CE touched by any bar in [09:30, 10:00] NY), ``minutes_to_touch`` (NY minutes after
    09:30 of the first touch, NaN if none), ``n_bars_window``.
    """
    idx = pd.DatetimeIndex(df.index)
    if idx.tz is None:
        idx = idx.tz_localize("UTC")
    ny = idx.tz_convert(NY_TZ)
    date = pd.Series(ny.date, index=df.index)
    mod = ny.hour.to_numpy() * 60 + ny.minute.to_numpy()
    atr = atr_series(df, atr_window)
    op, hi, lo, cl = (
        df["Open"].to_numpy(dtype=float),
        df["High"].to_numpy(dtype=float),
        df["Low"].to_numpy(dtype=float),
        df["Close"].to_numpy(dtype=float),
    )
    dates = sorted(date.unique())
    rows = []
    for d in dates:
        m = (date == d).to_numpy()
        pos = np.where(m)[0]
        # prior session's last close (documented choice — covers the 16:00 close / 17:00
        # settle readings: both are the last 1m bar of the prior NY session)
        prior = [dd for dd in dates if dd < d]
        if not prior:
            continue  # first session: no prior settlement
        pm = (date == prior[-1]).to_numpy()
        prev_close = float(cl[np.where(pm)[0][-1]])
        # 09:30 open bar: first bar of the session with NY time-of-day >= open_min
        cand = pos[mod[pos] >= open_min]
        if len(cand) == 0:
            continue  # no 09:30 bar this session (holiday / early close) — skip
        o = int(cand[0])
        open930 = float(op[o])
        gap = open930 - prev_close
        ce = prev_close + 0.5 * gap
        # touch window: bars with open_min <= NY time-of-day <= ce_by_min
        win = pos[(mod[pos] >= open_min) & (mod[pos] <= ce_by_min)]
        if gap > 0:
            touch_pos = win[lo[win] <= ce]
        elif gap < 0:
            touch_pos = win[hi[win] >= ce]
        else:
            touch_pos = np.array([], dtype=int)
        touched = len(touch_pos) > 0
        mins = float(mod[touch_pos[0]] - open_min) if touched else float("nan")
        rows.append(
            {
                "date": d,
                "prev_close": prev_close,
                "open930": open930,
                "gap": gap,
                "atr930": float(atr.iloc[o]) if not pd.isna(atr.iloc[o]) else float("nan"),
                "ce": ce,
                "touched_by_1000": bool(touched),
                "minutes_to_touch": mins,
                "n_bars_window": int(len(win)),
            }
        )
    return (
        pd.DataFrame(rows).set_index("date")
        if rows
        else pd.DataFrame(
            columns=[
                "prev_close",
                "open930",
                "gap",
                "atr930",
                "ce",
                "touched_by_1000",
                "minutes_to_touch",
                "n_bars_window",
            ]
        )
    )


def wilson_ci(hits: int, n: int, z: float = _Z975) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion (hit-rate CI)."""
    if n <= 0:
        return (float("nan"), float("nan"))
    p = hits / n
    den = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = (z / den) * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (float(max(0.0, centre - half)), float(min(1.0, centre + half)))


def gap930_analysis(
    df: pd.DataFrame,
    atr_window: int = 14,
) -> dict:
    """The full 9:30-gap claim analysis on a 1m OHLCV frame (UTC index). Returns the
    summary dict (also written to JSON by :func:`run_gap930`)."""
    table = gap930_table(df, atr_window=atr_window)
    abs_gap = table["gap"].abs()
    rules: dict[str, pd.Series] = {}
    if len(table):
        q = float(abs_gap.quantile(TOP_QUARTILE))
        rules["top_quartile_abs_gap"] = abs_gap >= q
        for k in ATR_MULTIPLES:
            rules[f"abs_gap_ge_{k:g}_atr"] = abs_gap >= (k * table["atr930"])
    thresholds: dict[str, dict] = {}
    for name, sel in rules.items():
        sub = table[sel.to_numpy()]
        n = int(len(sub))
        hits = int(sub["touched_by_1000"].sum()) if n else 0
        lo, hi = wilson_ci(hits, n)
        thresholds[name] = {
            "n_sessions": n,
            "n_touched": hits,
            "hit_rate": (hits / n) if n else None,
            "ci95_lower": lo,
            "ci95_upper": hi,
            "mean_abs_gap": float(abs_gap[sel.to_numpy()].mean()) if n else None,
        }
    # the claim itself: "large gap CE hit by 10:00 ~70%" — per threshold vs 0.70
    claim = {
        "text": "large 09:30 NY gap vs prior settlement -> 50% CE touched by 10:00 NY ~70%",
        "deadline": "10:00 NY (first 30 min after the open)",
        "per_threshold_vs_0.70": {
            name: {
                "hit_rate": t["hit_rate"],
                "ci95": [t["ci95_lower"], t["ci95_upper"]],
                "consistent_with_70pct": bool(
                    t["hit_rate"] is not None and t["ci95_lower"] <= 0.70 <= t["ci95_upper"]
                ),
            }
            for name, t in thresholds.items()
        },
    }
    summary = {
        "symbol": None,  # filled by run_gap930
        "n_sessions": int(len(table)),
        "prev_close_choice": "prior NY session's last 1m bar close (documented: covers the "
        "'prior day 16:00 close or 17:00 settle' readings — both are the last bar of the "
        "prior session on the 1m frame)",
        "open_choice": "open of the first bar with NY time >= 09:30 (IANA tz, ADR-0003)",
        "ce_definition": "prev_close + 0.5 * gap (50% of the gap)",
        "touch_window": f"NY time in [09:30, 10:00] inclusive ({OPEN_MIN}-{CE_BY_MIN} min-of-day)",
        "gap_stats": {
            "mean_abs": float(abs_gap.mean()) if len(table) else None,
            "std_abs": float(abs_gap.std()) if len(table) else None,
            "q25": float(abs_gap.quantile(0.25)) if len(table) else None,
            "q75": float(abs_gap.quantile(0.75)) if len(table) else None,
            "min": float(abs_gap.min()) if len(table) else None,
            "max": float(abs_gap.max()) if len(table) else None,
        },
        "all_sessions_hit_rate": (float(table["touched_by_1000"].mean()) if len(table) else None),
        "thresholds": thresholds,
        "claim_70pct_by_1000": claim,
        "note": "W20 (ADR-0015, spec Part A/B-3/C-1): standalone validation of the 9:30-gap "
        "claim on the raw 1m bars — NO trading, no labels, no model. 'Large' = top-quartile "
        "|gap| or |gap| >= k*ATR(14) at 09:30 (k sweep). Hit-rate = 50% CE touched by 10:00 NY, "
        "Wilson 95% CI.",
    }
    return summary


def run_gap930(
    df: pd.DataFrame,
    symbol: str,
    out_json: Path | None = None,
    atr_window: int = 14,
) -> dict:
    """Run the 9:30-gap analysis on a 1m OHLCV frame and optionally write
    ``runs/gap930_<SYM>.json``. Returns the summary dict."""
    summary = gap930_analysis(df, atr_window=atr_window)
    summary["symbol"] = symbol
    if out_json is not None:
        out_json = Path(out_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(summary, indent=2, default=str))
    return summary
