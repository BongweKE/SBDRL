"""Supervision labels for the Silver Bullet advisor.

Confluence event = liquidity sweep + market structure shift + FVG, all in the same
direction, inside a killzone. Label each event with the triple-barrier method
(Lopez de Prado): TP at the Draw on Liquidity / R-multiple, SL beyond the sweep
extreme (vol-scaled), vertical barrier = killzone end / N bars. Records MFE/MAE in R.
No lookahead: only bars strictly after the event bar are used.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class BarrierConfig:
    tp_r: float = 2.0  # take-profit at entry + tp_r * risk
    sl_atr_mult: float = 1.0  # stop-loss at entry - sl_atr_mult * ATR (per direction)
    vertical_bars: int = 60  # vertical barrier (max holding period in bars)


def find_confluence_events(
    df: pd.DataFrame,
    killzone_col: str = "In_SB_Window",
    window: int = 30,
    min_separation: int = 10,
) -> pd.DataFrame:
    """Windowed confluence events (v2).

    An event fires at a **FVG bar** ``t`` inside a killzone when, within the preceding ``window``
    bars, there is a liquidity sweep, an MSS, and an FVG all in the same direction:
      - bull (+1): sweep_SSL & MSS_up & fvg_bull
      - bear (-1): sweep_BSL & MSS_down & fvg_bear
    ``min_separation`` suppresses duplicate events closer than that many bars.
    (v1 was same-bar only and produced 0 events on real data — see council ROUND2.)
    """
    req = ["sweep_BSL", "sweep_SSL", "MSS_up", "MSS_down", "fvg_bull", "fvg_bear"]
    missing = [c for c in req if c not in df.columns]
    if missing:
        raise KeyError(f"missing detector columns: {missing}")
    in_kz = (
        df[killzone_col].astype(bool)
        if killzone_col in df.columns
        else pd.Series(True, index=df.index)
    )

    def any_win(col: str) -> pd.Series:
        return df[col].rolling(window, min_periods=1).max()

    bull = in_kz & (df["fvg_bull"] == 1) & (any_win("sweep_SSL") == 1) & (any_win("MSS_up") == 1)
    bear = in_kz & (df["fvg_bear"] == 1) & (any_win("sweep_BSL") == 1) & (any_win("MSS_down") == 1)
    event = (bull | bear).to_numpy()
    direction = np.where(bull.to_numpy(), 1, np.where(bear.to_numpy(), -1, 0))
    keep = np.ones(len(df), dtype=bool)
    last = -(10**9)
    for i in range(len(df)):
        if event[i] and (i - last) < min_separation:
            keep[i] = False
        if event[i]:
            last = i
    idx = np.where(event & keep)[0]
    return pd.DataFrame({"direction": direction[idx].astype("int8")}, index=df.index[idx])


def triple_barrier_label(
    df: pd.DataFrame,
    events: pd.DataFrame,
    atr: pd.Series,
    cfg: BarrierConfig | None = None,
) -> pd.DataFrame:
    """Label each confluence event with the triple-barrier outcome.

    Returns a frame indexed by event time with: direction, label (1 win / -1 loss / 0 vertical),
    ret_R (R-multiple outcome), mfe_R, mae_R, bars_held, exit_time.
    """
    cfg = cfg or BarrierConfig()
    high = df["High"].to_numpy()
    low = df["Low"].to_numpy()
    close = df["Close"].to_numpy()
    atr_v = atr.to_numpy()
    idx = df.index
    n = len(df)

    rows = []
    for t, direction in events["direction"].items():
        i = df.index.get_loc(t)
        entry = close[i]
        risk = cfg.sl_atr_mult * (atr_v[i] if not np.isnan(atr_v[i]) else (high[i] - low[i]))
        if risk <= 0 or np.isnan(risk):
            continue
        if direction == 1:  # long
            tp, sl = entry + cfg.tp_r * risk, entry - risk
        else:  # short
            tp, sl = entry - cfg.tp_r * risk, entry + risk
        end = min(i + 1 + cfg.vertical_bars, n)
        label, ret_R, mfe, mae, held = 0, 0.0, 0.0, 0.0, cfg.vertical_bars
        for j in range(i + 1, end):
            mfe = max(mfe, (high[j] - entry) / risk * direction)
            mae = min(mae, (low[j] - entry) / risk * direction)
            hit_tp = (high[j] >= tp) if direction == 1 else (low[j] <= tp)
            hit_sl = (low[j] <= sl) if direction == 1 else (high[j] >= sl)
            if hit_sl and not hit_tp:
                label, ret_R, held = -1, -1.0, j - i
                break
            if hit_tp and not hit_sl:
                label, ret_R, held = 1, cfg.tp_r, j - i
                break
            if hit_tp and hit_sl:  # ambiguous same-bar: conservative SL
                label, ret_R, held = -1, -1.0, j - i
                break
        rows.append(
            {
                "event_time": t,
                "direction": direction,
                "label": label,
                "ret_R": ret_R,
                "mfe_R": mfe,
                "mae_R": mae,
                "bars_held": held,
                "exit_time": idx[min(i + held, n - 1)],
            }
        )
    cols = ["direction", "label", "ret_R", "mfe_R", "mae_R", "bars_held", "exit_time"]
    if not rows:
        return pd.DataFrame(columns=cols, index=pd.DatetimeIndex([], name="event_time"))
    return pd.DataFrame(rows).set_index("event_time")
