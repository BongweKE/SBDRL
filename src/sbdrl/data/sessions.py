"""Session + Silver Bullet killzone flags and cyclical time features.

All flags are derived from New York local time (America/New_York) computed via
the IANA tz database on the UTC index, so DST transitions are correct. The three
ICT Silver Bullet killzones are 03:00-04:00, 10:00-11:00, 14:00-15:00 NY time.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from sbdrl.config import KILLZONES, SESSIONS

NY_TZ = "America/New_York"


def to_new_york(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Convert a UTC DatetimeIndex to New York local time."""
    if index.tz is None:
        index = index.tz_localize("UTC")
    return index.tz_convert(NY_TZ)


def add_session_flags(df: pd.DataFrame) -> pd.DataFrame:
    """Add binary session flags (Asian/London/NY) based on NY hour."""
    ny_hour = to_new_york(df.index).hour
    df = df.copy()
    for name, (start, end) in SESSIONS.items():
        if name == "Asian":  # wraps past midnight: 20:00-24:00
            df[f"Session_{name}"] = ((ny_hour >= start) | (ny_hour < 3)).astype("int8")
        else:
            df[f"Session_{name}"] = ((ny_hour >= start) & (ny_hour < end)).astype("int8")
    return df


def add_killzone_flags(
    df: pd.DataFrame, killzones: dict[str, tuple[int, int]] | None = None
) -> pd.DataFrame:
    """Add one binary flag per Silver Bullet killzone + an In_SB_Window flag."""
    killzones = killzones or KILLZONES
    ny_hour = to_new_york(df.index).hour
    df = df.copy()
    in_any = np.zeros(len(df), dtype=bool)
    for name, (start, end) in killzones.items():
        mask = (ny_hour >= start) & (ny_hour < end)
        df[name] = np.asarray(mask).astype("int8")
        in_any |= np.asarray(mask)
    df["In_SB_Window"] = in_any.astype("int8")
    return df


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Cyclical time encodings + normalised minute-of-day (NY time)."""
    ny = to_new_york(df.index)
    hour = ny.hour.to_numpy()
    minute = ny.minute.to_numpy()
    df = df.copy()
    df["Time_sin"] = np.sin(2 * np.pi * hour / 24.0)
    df["Time_cos"] = np.cos(2 * np.pi * hour / 24.0)
    df["Minute_of_day"] = (hour * 60 + minute) / (24.0 * 60.0)
    df["Day_of_week"] = ny.dayofweek.to_numpy().astype("int8")
    df["Is_Monday"] = (df["Day_of_week"] == 0).astype("int8")
    df["Is_Friday"] = (df["Day_of_week"] == 4).astype("int8")
    return df
