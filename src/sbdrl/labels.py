"""Supervision labels for the Silver Bullet advisor (v2 — see ADR-0009).

Confluence event = liquidity sweep -> MSS -> FVG, **strictly in that causal order**
(``idx_sweep < idx_mss < idx_fvg``), all inside the killzone and within
``ConfluenceConfig.window`` bars (default 30). The event is anchored at the FVG bar;
the **entry** is the first subsequent retrace into the FVG zone within
``retrace_bars`` bars (ICT: "price returns into the FVG — that is the entry").

Exact fill rule (entry_mode="fvg_retrace"): for a bullish FVG with zone [bot, top] formed
at bar t, the entry bar is the first j in (t, t+retrace_bars] with ``Low[j] <= top``
(price retraced into the gap); the fill price is ``entry = min(Close[j], top)`` — at the
close if the bar closed inside the gap, otherwise at the zone edge (limit fill at top).
Bearish mirrored: first j with ``High[j] >= bot``, ``entry = max(Close[j], bot)``.
If no retrace occurs within ``retrace_bars``, no event is taken. entry_mode="fvg_bar"
keeps the v2 behaviour (entry = close of the FVG bar).

Label each event with the triple-barrier method (Lopez de Prado) — default TP at 2R,
SL at 1xATR, vertical = ``BarrierConfig.vertical_bars`` bars. Variants (ROUND5 P0-5):
``sl_mode="sweep_extreme"`` (SL beyond the swept extreme) and
``tp_mode="dol"`` (TP at the opposing draw-on-liquidity, see features/ict.py
``draw_on_liquidity_levels``). No lookahead: only bars strictly after the entry bar are
used for the barriers.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from sbdrl.config import BarrierConfig, Config, ConfluenceConfig

__all__ = [
    "BarrierConfig",
    "ConfluenceConfig",
    "find_confluence_events",
    "label_variant_sets",
    "triple_barrier_label",
    "variant_suffix_meta",
]

KILLZONE_COLS = ("SB_London", "SB_AM", "SB_PM")


def find_confluence_events(
    df: pd.DataFrame,
    killzone_col: str = "In_SB_Window",
    window: int | None = None,
    min_separation: int | None = None,
    entry_mode: str | None = None,
    retrace_bars: int | None = None,
    require_killzone_members: bool | None = None,
    cfg: ConfluenceConfig | None = None,
) -> pd.DataFrame:
    """Confluence events with strict causal order sweep < MSS < FVG inside the killzone.

    For a FVG bar ``t`` inside the killzone, direction bull (+1) requires a sell-side
    sweep (``sweep_SSL``) at bar ``s`` and an ``MSS_up`` at bar ``m`` with
    ``s < m < t``, all within ``window`` bars of ``t`` and (optionally) inside the
    killzone themselves. Bear (-1) mirrored with ``sweep_BSL`` / ``MSS_down`` / ``fvg_bear``.

    Returns a frame indexed by the ENTRY time with columns:
    direction, sweep_time, mss_time, fvg_time, entry_time, entry_price, killzone.
    ``min_separation`` suppresses events closer than that many bars (first of a cluster
    is kept and recorded).
    """
    cfg = cfg or ConfluenceConfig()
    window = cfg.window if window is None else int(window)
    min_separation = cfg.min_separation if min_separation is None else int(min_separation)
    entry_mode = cfg.entry_mode if entry_mode is None else entry_mode
    retrace_bars = cfg.retrace_bars if retrace_bars is None else int(retrace_bars)
    if require_killzone_members is None:
        require_killzone_members = cfg.require_killzone_members

    req = ["sweep_BSL", "sweep_SSL", "MSS_up", "MSS_down", "fvg_bull", "fvg_bear"]
    if entry_mode == "fvg_retrace":
        req += ["fvg_bull_bot", "fvg_bull_top", "fvg_bear_bot", "fvg_bear_top"]
    missing = [c for c in req if c not in df.columns]
    if missing:
        raise KeyError(f"missing detector columns: {missing}")
    if entry_mode not in ("fvg_retrace", "fvg_bar"):
        raise ValueError(f"unknown entry_mode {entry_mode!r}")
    in_kz = (
        df[killzone_col].astype(bool).to_numpy()
        if killzone_col in df.columns
        else np.ones(len(df), dtype=bool)
    )
    n = len(df)
    pos = np.arange(n)
    high = df["High"].to_numpy()
    low = df["Low"].to_numpy()
    close = df["Close"].to_numpy()
    kz_name = np.full(n, "", dtype=object)
    for col in KILLZONE_COLS:
        if col in df.columns:
            kz_name[df[col].to_numpy() == 1] = col

    specs = [
        (+1, "sweep_SSL", "MSS_up", "fvg_bull", "fvg_bull_bot", "fvg_bull_top"),
        (-1, "sweep_BSL", "MSS_down", "fvg_bear", "fvg_bear_bot", "fvg_bear_top"),
    ]
    events: list[dict] = []
    for direction, sweep_col, mss_col, fvg_col, bot_col, top_col in specs:
        sweep_pos = pos[df[sweep_col].to_numpy() == 1]
        mss_pos = pos[df[mss_col].to_numpy() == 1]
        fvg_pos = pos[df[fvg_col].to_numpy() == 1]
        for t in fvg_pos:
            if not in_kz[t]:
                continue
            mi = np.searchsorted(mss_pos, t, side="left") - 1  # last MSS strictly before t
            if mi < 0:
                continue
            m = int(mss_pos[mi])
            si = np.searchsorted(sweep_pos, m, side="left") - 1  # last sweep strictly before m
            if si < 0:
                continue
            s = int(sweep_pos[si])
            if t - s >= window:  # all three strictly inside the `window`-bar span
                continue
            if require_killzone_members and not (in_kz[s] and in_kz[m]):
                continue
            bot, top = df[bot_col].iloc[t], df[top_col].iloc[t]
            if pd.isna(bot) or pd.isna(top):
                continue
            if entry_mode == "fvg_retrace":
                entry_pos, entry_price = -1, np.nan
                hi = min(t + retrace_bars, n - 1)
                for j in range(t + 1, hi + 1):
                    if direction == 1 and low[j] <= top:  # retrace down into bullish gap
                        entry_pos, entry_price = j, min(close[j], top)
                        break
                    if direction == -1 and high[j] >= bot:  # retrace up into bearish gap
                        entry_pos, entry_price = j, max(close[j], bot)
                        break
                if entry_pos < 0:
                    continue  # no retrace into the FVG within retrace_bars -> no trade
            else:  # fvg_bar: entry at the close of the FVG bar
                entry_pos, entry_price = t, close[t]
            events.append(
                {
                    "entry_pos": entry_pos,
                    "direction": direction,
                    "sweep_time": df.index[s],
                    "mss_time": df.index[m],
                    "fvg_time": df.index[t],
                    "entry_time": df.index[entry_pos],
                    "entry_price": float(entry_price),
                    "killzone": str(kz_name[t]),
                    "bars_sweep_to_mss": m - s,  # causal-order gap features (week-5 layer)
                    "bars_mss_to_fvg": t - m,
                }
            )
    if not events:
        cols = [
            "direction",
            "sweep_time",
            "mss_time",
            "fvg_time",
            "entry_time",
            "entry_price",
            "killzone",
            "bars_sweep_to_mss",
            "bars_mss_to_fvg",
        ]
        return pd.DataFrame(columns=cols, index=pd.DatetimeIndex([], name="event_time"))
    ev = pd.DataFrame(events).sort_values("entry_pos")
    # min_separation: keep the first event of each cluster (recorded, deterministic)
    keep = np.ones(len(ev), dtype=bool)
    last = -(10**9)
    for i, ep in enumerate(ev["entry_pos"].to_numpy()):
        if ep - last < min_separation:
            keep[i] = False
        else:
            last = ep
    ev = ev[keep]
    ev = ev.set_index(pd.DatetimeIndex(ev["entry_time"], name="event_time"))
    return ev.drop(columns=["entry_pos"])


def triple_barrier_label(
    df: pd.DataFrame,
    events: pd.DataFrame,
    atr: pd.Series,
    cfg: BarrierConfig | None = None,
    dol: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Label each confluence event with the triple-barrier outcome.

    Entry = ``events["entry_price"]`` when present (retrace fill), else the close of the
    event bar. SL per ``cfg.sl_mode`` ("atr": entry -/+ sl_atr_mult*ATR; "sweep_extreme":
    the swept extreme at the sweep bar). TP per ``cfg.tp_mode`` ("2R": entry +/- tp_r*risk;
    "dol": opposing draw-on-liquidity level at the entry bar, falling back to 2R when no
    DoL exists on that side). Vertical barrier = ``cfg.vertical_bars`` bars after entry.
    Only bars strictly after the entry bar are used (no lookahead).

    Returns a frame indexed by event (entry) time with: direction, label (1 win / -1 loss /
    0 vertical), ret_R, mfe_R, mae_R, bars_held, exit_time, entry_price, killzone,
    sl_source, tp_source.
    """
    cfg = cfg or BarrierConfig()
    high = df["High"].to_numpy()
    low = df["Low"].to_numpy()
    close = df["Close"].to_numpy()
    atr_v = atr.to_numpy()
    idx = df.index
    n = len(df)
    has_entry_price = "entry_price" in events.columns
    has_sweep_time = "sweep_time" in events.columns
    has_kz = "killzone" in events.columns
    dol_buy = dol["dol_buy"].to_numpy() if dol is not None and "dol_buy" in dol else None
    dol_sell = dol["dol_sell"].to_numpy() if dol is not None and "dol_sell" in dol else None

    rows = []
    for t, row in events.iterrows():
        direction = int(row["direction"])
        i = df.index.get_loc(t)
        entry = (
            float(row["entry_price"])
            if has_entry_price and not pd.isna(row["entry_price"])
            else close[i]
        )
        # --- SL ---
        if cfg.sl_mode == "sweep_extreme" and has_sweep_time:
            s = df.index.get_loc(row["sweep_time"])
            sl_price = low[s] if direction == 1 else high[s]  # swept extreme
            risk = abs(entry - sl_price)
            sl_source = "sweep_extreme"
        else:
            risk = cfg.sl_atr_mult * (atr_v[i] if not np.isnan(atr_v[i]) else (high[i] - low[i]))
            sl_price = entry - risk if direction == 1 else entry + risk
            sl_source = "atr"
        if risk <= 0 or np.isnan(risk):
            continue
        # --- TP ---
        tp_source = "2R"
        tp_price = None
        if cfg.tp_mode == "dol":
            level = None
            if direction == 1 and dol_buy is not None:
                level = dol_buy[i]
            elif direction == -1 and dol_sell is not None:
                level = dol_sell[i]
            if (
                level is not None
                and not np.isnan(level)
                and ((level > entry) if direction == 1 else (level < entry))
            ):
                tp_price = float(level)
                tp_source = "dol"
            else:
                tp_source = "2R_fallback"  # no opposing DoL on that side -> fixed 2R
        if tp_price is None:
            tp_price = entry + cfg.tp_r * risk if direction == 1 else entry - cfg.tp_r * risk
        tp, sl = tp_price, sl_price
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
                label, held = 1, j - i
                if tp_source == "dol":
                    ret_R = (tp - entry) / risk if direction == 1 else (entry - tp) / risk
                else:
                    ret_R = cfg.tp_r  # exact 2R (or configured R-multiple)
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
                "entry_price": entry,
                "killzone": row["killzone"] if has_kz else "",
                "sl_source": sl_source,
                "tp_source": tp_source,
            }
        )
    cols = [
        "direction",
        "label",
        "ret_R",
        "mfe_R",
        "mae_R",
        "bars_held",
        "exit_time",
        "entry_price",
        "killzone",
        "sl_source",
        "tp_source",
    ]
    if not rows:
        return pd.DataFrame(columns=cols, index=pd.DatetimeIndex([], name="event_time"))
    return pd.DataFrame(rows).set_index("event_time")


def variant_suffix_meta(suffix: str, cfg: Config, base_window: int) -> tuple[int, int, str | None]:
    """Decode a variant suffix -> ``(confluence_window, vertical_bars, killzone | None)``.

    - ``""``            -> (base_window, cfg.barrier.vertical_bars, None) — the default set
    - ``"w<w>"``        -> (w, cfg.barrier.vertical_bars, None)
    - ``"v<v>"``        -> (base_window, v, None)
    - ``"w<w>_v<v>"``   -> (w, v, None) — a window x horizon combo
    - ``"SB_London"`` etc. (a ``KILLZONE_COLS`` name) -> (cfg.variants.killzone_window,
      cfg.barrier.vertical_bars, suffix) — per-killzone events at the killzone window
    """
    if suffix == "":
        return base_window, cfg.barrier.vertical_bars, None
    if suffix in KILLZONE_COLS:
        return int(cfg.variants.killzone_window), cfg.barrier.vertical_bars, suffix
    if "_v" in suffix:  # combo w<w>_v<v>
        wpart, vpart = suffix.split("_v", 1)
        return int(wpart[1:]), int(vpart), None
    if suffix.startswith("w"):
        return int(suffix[1:]), cfg.barrier.vertical_bars, None
    if suffix.startswith("v"):
        return base_window, int(suffix[1:]), None
    raise ValueError(f"unknown variant suffix {suffix!r}")


def label_variant_sets(
    features: pd.DataFrame,
    cfg: Config,
    window: int | None = None,
    dol: pd.DataFrame | None = None,
) -> dict[str, tuple[pd.DataFrame, pd.DataFrame]]:
    """Build every enabled label set in ONE pass over the confluence events (ROUND7 week-6,
    extended ROUND8 week-7).

    Returns ``{suffix: (events, labels)}`` (decode suffixes with ``variant_suffix_meta``):
      - ``""``  — the default set (-> ``labels.parquet``): confluence ``window`` (param, else
        ``cfg.confluence.window``) x ``cfg.barrier.vertical_bars``;
      - ``"w<w>"`` — one entry per extra confluence window ``w`` in ``cfg.variants.windows``
        (-> ``labels_w<w>.parquet``), labeled at the DEFAULT vertical barrier. Emitted when
        ``cfg.variants.enable_window_variants`` (or legacy
        ``cfg.confluence.enable_window_variants``, which then uses
        ``cfg.confluence.window_variants`` as the list). Week-7 windows (30, 45, 60) emit
        ``labels_w45.parquet`` and ``labels_w60.parquet``;
      - ``"v<v>"`` — one entry per extra vertical barrier ``v`` in ``cfg.variants.verticals``
        (-> ``labels_v<v>.parquet``): the DEFAULT-window events relabeled at horizon ``v``
        (same events, different barrier horizon). Emitted when
        ``cfg.variants.enable_vertical_variants``;
      - ``"w<w>_v<v>"`` — one entry per (window, vertical) pair in ``cfg.variants.combos``
        (-> ``labels_w<w>_v<v>.parquet``), e.g. ``w45_v30``: the window-``w`` events relabeled
        at horizon ``v``. Emitted when BOTH enable flags are on and both values appear in
        ``windows`` / ``verticals`` (week-7 default combo: (45, 30));
      - ``"SB_London" / "SB_AM" / "SB_PM"`` — the events at ``cfg.variants.killzone_window``
        (default 45) FILTERED to that killzone (-> ``labels_SB_<kz>.parquet``), labeled at
        the default vertical barrier — per-killzone label files for per-killzone training
        (ROUND8 week-7). Emitted when ``cfg.variants.enable_window_variants`` is on.

    Causality is identical to the default path — ``find_confluence_events`` +
    ``triple_barrier_label`` use only bars at/before the entry bar for the event and only
    post-entry bars for the barriers (no lookahead; covered by future-mutation tests incl.
    the variant sets). With all enable flags off (default) only ``{"": ...}`` is returned.
    """
    base_window = cfg.confluence.window if window is None else int(window)
    if dol is None and {"dol_buy", "dol_sell"} <= set(features.columns):
        dol = features[["dol_buy", "dol_sell"]]
    events_base = find_confluence_events(features, cfg=cfg.confluence, window=base_window)
    atr = features["ATR"]
    sets: dict[str, tuple[pd.DataFrame, pd.DataFrame]] = {
        "": (
            events_base,
            triple_barrier_label(features, events_base, atr, cfg=cfg.barrier, dol=dol),
        )
    }
    v = cfg.variants
    if v.enable_window_variants:
        win_list = [int(w) for w in v.windows]
    elif cfg.confluence.enable_window_variants:
        win_list = [int(w) for w in cfg.confluence.window_variants]
    else:
        win_list = []
    for w in win_list:
        if w == base_window:
            continue  # the default set already covers the base window
        ev_w = find_confluence_events(features, cfg=cfg.confluence, window=w)
        sets[f"w{w}"] = (
            ev_w,
            triple_barrier_label(features, ev_w, atr, cfg=cfg.barrier, dol=dol),
        )
    if v.enable_vertical_variants:
        for vb in v.verticals:
            vb = int(vb)
            if vb == cfg.barrier.vertical_bars:
                continue  # the default set already covers the base horizon
            bcfg = replace(cfg.barrier, vertical_bars=vb)
            sets[f"v{vb}"] = (
                events_base,  # same events, different barrier horizon
                triple_barrier_label(features, events_base, atr, cfg=bcfg, dol=dol),
            )
    # window x horizon combos (week-7): reuse the window-variant events when present
    if v.enable_window_variants and v.enable_vertical_variants:
        vert_list = {int(vb) for vb in v.verticals}
        for w, vb in v.combos:
            w, vb = int(w), int(vb)
            if w == base_window or vb == cfg.barrier.vertical_bars:
                continue  # already covered by the plain w- or v-variant
            if w not in win_list or vb not in vert_list:
                continue  # only combos of configured windows x verticals
            ev_w = (
                sets[f"w{w}"][0]
                if f"w{w}" in sets
                else find_confluence_events(features, cfg=cfg.confluence, window=w)
            )
            sets[f"w{w}_v{vb}"] = (
                ev_w,
                triple_barrier_label(
                    features, ev_w, atr, cfg=replace(cfg.barrier, vertical_bars=vb), dol=dol
                ),
            )
    # per-killzone files at the killzone window (week-7): events filtered to one killzone
    if v.enable_window_variants:
        kz_w = int(v.killzone_window)
        ev_kz = (
            sets[f"w{kz_w}"][0]
            if f"w{kz_w}" in sets
            else find_confluence_events(features, cfg=cfg.confluence, window=kz_w)
        )
        for kz in KILLZONE_COLS:
            ev_k = ev_kz[ev_kz["killzone"] == kz] if len(ev_kz) else ev_kz
            sets[kz] = (
                ev_k,
                triple_barrier_label(features, ev_k, atr, cfg=cfg.barrier, dol=dol),
            )
    return sets
