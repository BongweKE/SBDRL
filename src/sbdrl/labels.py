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
``draw_on_liquidity_levels``). Label target modes (W9-B): ``label_mode`` in
``hit`` (default barrier outcome) / ``sign_ret_R`` (sign of the realized ret_R, vertical
events use the realized close return at the horizon) / ``mfe_sign`` (sign of MFE when
|MFE| > |MAE| else 0). The ICT min-move filter ``ConfluenceConfig.min_move_atr`` (default
0 = off) drops events whose |entry - sweep extreme| < min_move_atr * ATR. No lookahead: only
bars strictly after the entry bar are used for the barriers.

``label_variant_sets`` emits the whole label-variant matrix in ONE features run (W9-B,
ROUND11 diagnosis items 1-2): window / vertical / barrier (tp_r x sl_mode x tp_mode) /
label-mode / entry / separation axes plus legacy w x v combos, per-killzone sets and
``extra_combos`` compound cells (W11: window x barrier at w45/w60 + sep5 at w45/w60 —
the two ROUND12 winning axes combined; W15-a1 adds the 10 new TP:SL-sweep cells
tp_r {1.0,1.5,2.0} x window {45,60} x exit {slsweep, slsweep+dol_r}), each with a
decodable file suffix (``variant_spec`` / ``suffix_for_spec``).

W16 idea 3 (ADR-0013) adds the ``mindol`` filter axis: ``ConfluenceConfig.min_dol_r``
(default 0 = off) drops events whose opposing-DoL distance at entry
(``dist_dol_buy_R`` / ``dist_dol_sell_R``, entry-time only — causal) is < min_dol_r; combos
carrying it encode with the ``mdol<r*10>`` suffix token (e.g. ``mdol20`` = 2.0R) and are
emitted only when ``VariantsConfig.enable_filter_variants`` is on (default OFF ->
byte-compatible ``labels_<sym>.parquet``).

W15-a1 (docs/plans/W15.md §2) adds the capped-DoL TP mode ``tp_mode="dol_r"``
(``"dol_cap"`` accepted as an alias): TP at the opposing DoL level **capped at
``tp_r * risk``** — ``tp_price = clip(dol_level, entry ± tp_r·risk)`` — so the tpdol x
tp_r cells are non-degenerate (uncapped ``"dol"`` ignores ``tp_r``). When the cap binds,
``tp_source="dol_r"`` and the TP ``ret_R`` is exactly ``tp_r``; when the DoL is nearer
than the cap, ``tp_source="dol"`` and ``ret_R = dist/risk`` as before. The cap uses only
the entry-time DoL level and entry-time risk — no post-entry information (ADR-0009).

W20 (ADR-0015, owner spec docs/research/inbox/ict-sb-validation-spec-2026-12-17.md) adds
four more variant axes, all entry-time/causal, all OFF by default (the default
``labels_<sym>.parquet`` stays byte-identical):
- ``all_day`` (suffix ``kzall``): confluence events WITHOUT the killzone constraint
  (``killzone=None`` — the FVG bar and the sweep/MSS members may sit outside every SB
  window). This is the all-day label file the ``--job kz-control`` eval splits into
  inside-window vs outside-window arms (spec Part C-2).
- ``min_dol_range_pts`` / ``dol_range_pool`` (suffix ``dr<pts>`` day pool, ``drw<pts>``
  week pool; spec 2.2): drop events whose DOL **pool range** at entry (prior NY session
  high-low / prior ISO week high-low, in price points — ``dol_range_day_pts`` /
  ``dol_range_week_pts`` from ``features/ict_ext.add_dol_map``, causal) is < the threshold
  (ICT: >= 10 pts / 40 ticks on index futures, ES 1 pt = 4 ticks). This re-tests the
  correct quantity — the W16 ``mindol`` distance axis tested the wrong one and failed.
- entry modes ``tick<n>`` (suffix ``etick<n>``; spec Part A: limit entry at the FVG edge
  + n·``tick_size_pts`` toward price) and ``ote62``/``ote705``/``ote79`` (suffix
  ``ote62``/``ote705``/``ote79``; spec 2.4: entry at the 62%/70.5%/79% fib retracement of
  the displacement swing sweep/MSS-low -> FVG-bar-high, bull mirrored; events whose FVG
  bar is outside the OTE window 08:30-11:00 NY are masked).
- ``fvg_invalidate`` (suffix ``fvgbody``/``fvgwick``; spec 2.3): invalidation check between
  the FVG bar and the entry bar — ``bodyclose`` invalidates only on a BODY close beyond
  the FVG far edge ("wicks do the damage, bodies tell the story"), ``wick`` on any wick
  beyond it, ``none`` (default) keeps the current behaviour.

W40 (exit-time caps, owner rule "PM-session trades must close before 15:30 NY, AM before
12:30 NY") adds the time-cap axis: ``triple_barrier_label(..., exit_cap=...)`` caps the
vertical barrier of every event in a killzone at a NY-time-of-day — bars after the cap
time for that session are not scanned; if no barrier is hit before the cap, the trade
exits AT the cap bar with ``ret_R`` = the realized close return at the cap
(``(close[cap] - entry) / risk * direction``; in ``hit`` label mode the label is
``sign(ret_R)`` so y and ret_R stay consistent — the cap realizes the trade, it is not
a flat vertical). The cap uses the EVENT time only (entry NY date + killzone cap) —
causal, no post-entry information. The default cap map is
:const:`EXIT_CAP_NY_DEFAULT` (``{"SB_AM": "12:30", "SB_PM": "15:30"}``), overridable
per call (``exit_cap="default"`` | ``{"SB_AM": "11:00", ...}`` | ``"SB_AM=11:00,SB_PM=15:00"``)
or per variant. Variant suffix tokens: ``timecap`` for the default map, ``tc<kz><hhmm>...``
for a custom map (e.g. ``tcam1100pm1500`` = AM 11:00 / PM 15:00). The axis rides the
BARRIER lever: with ``enable_barrier_variants`` the features run emits the standalone
base+cap cells (``labels_<sym>_timecap.parquet``, ``labels_<sym>_tcam1100pm1500.parquet``,
...) and — when the window lever is also on — the same caps on the W11
``w45_slsweep_tpdol`` combo (``labels_<sym>_w45_slsweep_tpdol_timecap.parquet`` etc.),
the W40 sweep base. With all levers off (default) nothing changes and
``labels_<sym>.parquet`` stays byte-identical.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, replace
from dataclasses import fields as _dc_fields
from datetime import time as _dt_time

import numpy as np
import pandas as pd

from sbdrl.config import (
    BarrierConfig,
    Config,
    ConfluenceConfig,
    VariantCombo,
    VariantsConfig,
)

__all__ = [
    "EXIT_CAP_NY_DEFAULT",
    "EXIT_CAP_SWEEP_GRID",
    "EXIT_CAP_VARIANTS",
    "BarrierConfig",
    "ConfluenceConfig",
    "KILLZONE_COLS",
    "TP_MODES",
    "VariantSpec",
    "exit_cap_from_token",
    "exit_cap_token",
    "find_confluence_events",
    "label_variant_sets",
    "parse_exit_cap",
    "suffix_for_spec",
    "triple_barrier_label",
    "variant_spec",
    "variant_suffix_meta",
]

KILLZONE_COLS = ("SB_London", "SB_AM", "SB_PM")

LABEL_MODES = ("hit", "sign_ret_R", "mfe_sign")

# suffix token for each label_mode ("hit" is the default -> no token)
_LABEL_MODE_TOKEN = {"hit": "labhit", "sign_ret_R": "labret", "mfe_sign": "labmfe"}
_LABEL_MODE_FROM_TOKEN = {v: k for k, v in _LABEL_MODE_TOKEN.items()}
_ENTRY_MODE_TOKEN = {"fvg_retrace": "entryretrace", "fvg_bar": "entrybar"}
_ENTRY_MODE_FROM_TOKEN = {v: k for k, v in _ENTRY_MODE_TOKEN.items()}
# W20 (ADR-0015): FVG-invalidation axis tokens (spec 2.3) and OTE fib levels (spec 2.4).
_FVG_INVAL_TOKEN = {"wick": "fvgwick", "bodyclose": "fvgbody"}
_FVG_INVAL_FROM_TOKEN = {v: k for k, v in _FVG_INVAL_TOKEN.items()}
_OTE_LEVELS = {"ote62": 0.62, "ote705": 0.705, "ote79": 0.79}  # suffix token -> fib retracement

# ---- W40 exit-time caps (time-capped vertical barrier) --------------------------
# Owner rule: PM-session trades must close before 15:30 NY, AM before 12:30 NY. This is
# the DEFAULT cap map used when a variant/call enables the cap with "default"; override
# per call/variant with an explicit map (dict or "SB_AM=11:00,SB_PM=15:00" comma string).
EXIT_CAP_NY_DEFAULT: dict[str, str] = {"SB_AM": "12:30", "SB_PM": "15:30"}

# W40 sweep grid: AM cap in {11:00, 12:00, 12:30} x PM cap in {15:00, 15:30, 16:00}. The
# (12:30, 15:30) cell IS the default map -> emitted once as the "timecap" token, so the
# grid below excludes it (8 custom cells + "default" = 9 cap specs in EXIT_CAP_VARIANTS).
EXIT_CAP_SWEEP_GRID: tuple[str, ...] = tuple(
    f"SB_AM={am},SB_PM={pm}"
    for am in ("11:00", "12:00", "12:30")
    for pm in ("15:00", "15:30", "16:00")
    if not (am == "12:30" and pm == "15:30")
)
# All cap specs emitted on the barrier lever: "default" plus the 8-cell sweep grid.
EXIT_CAP_VARIANTS: tuple[str, ...] = ("default",) + EXIT_CAP_SWEEP_GRID

# killzone -> short token fragment (SB_AM -> "am") and back
_KZ_SHORT = {kz: kz.replace("SB_", "").lower() for kz in KILLZONE_COLS}
_KZ_FROM_SHORT = {v: k for k, v in _KZ_SHORT.items()}


def parse_exit_cap(exit_cap: str | dict[str, str] | None) -> dict[str, str] | None:
    """Resolve an exit-cap spec to ``{killzone: "HH:MM"}`` (``None`` = cap OFF).

    ``None`` -> ``None`` (off — the default, byte-compatible). ``"default"`` ->
    :data:`EXIT_CAP_NY_DEFAULT`. A dict or comma string (``"SB_AM=11:00,SB_PM=15:00"``)
    -> the explicit map (validated: killzone must be one of ``KILLZONE_COLS``, time must
    be ``HH:MM`` in 00:00-23:59)."""
    if exit_cap is None:
        return None
    if isinstance(exit_cap, str):
        if exit_cap.strip() == "default":
            return dict(EXIT_CAP_NY_DEFAULT)
        raw = exit_cap
    else:
        raw = ",".join(f"{k}={v}" for k, v in exit_cap.items())
    out: dict[str, str] = {}
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            raise ValueError(
                f"bad exit_cap {exit_cap!r}: expected 'SB_AM=11:00,SB_PM=15:00' (comma map) "
                "or 'default'"
            )
        kz, hhmm = part.split("=", 1)
        kz = kz.strip()
        hhmm = hhmm.strip()
        if kz not in KILLZONE_COLS:
            raise ValueError(f"bad exit_cap killzone {kz!r} (expected one of {KILLZONE_COLS})")
        m = re.fullmatch(r"(\d{1,2}):(\d{2})", hhmm)
        if not m or not (0 <= int(m.group(1)) <= 23 and 0 <= int(m.group(2)) <= 59):
            raise ValueError(f"bad exit_cap time {hhmm!r} (expected HH:MM in 00:00-23:59)")
        out[kz] = f"{int(m.group(1)):02d}:{m.group(2)}"
    return out or None


def exit_cap_token(exit_cap: str) -> str:
    """Suffix token for a VariantSpec ``exit_cap`` spec: ``"timecap"`` for ``"default"``,
    else ``"tc"`` + ``<kzshort><hhmm>`` per killzone (sorted), e.g. ``"tcam1100pm1500"``."""
    if exit_cap == "default":
        return "timecap"
    caps = parse_exit_cap(exit_cap)
    if caps is None:
        raise ValueError(f"bad exit_cap {exit_cap!r}")
    return "tc" + "".join(
        f"{_KZ_SHORT[kz]}{caps[kz].replace(':', '')}"
        for kz in sorted(caps, key=lambda k: _KZ_SHORT[k])
    )


def exit_cap_from_token(token: str) -> str:
    """Inverse of :func:`exit_cap_token`: ``"timecap"`` -> ``"default"``;
    ``"tcam1100pm1500"`` -> ``"SB_AM=11:00,SB_PM=15:00"``."""
    if token == "timecap":
        return "default"
    if not (token.startswith("tc") and re.fullmatch(r"(?:[a-z]+\d{4})+", token[2:])):
        raise ValueError(f"unknown exit-cap token {token!r}")
    pairs = re.findall(r"([a-z]+)(\d{4})", token[2:])
    parts = []
    for short, hhmm in pairs:
        if short not in _KZ_FROM_SHORT:
            raise ValueError(f"unknown exit-cap killzone fragment {short!r} in {token!r}")
        parts.append(f"{_KZ_FROM_SHORT[short]}={hhmm[:2]}:{hhmm[2:]}")
    return ",".join(parts)


def entry_mode_token(mode: str) -> str:
    """Suffix token for an entry_mode (W20: also ``tick<n>`` -> ``etick<n>`` and the OTE
    modes -> their own token, e.g. ``ote62``)."""
    if mode in _ENTRY_MODE_TOKEN:
        return _ENTRY_MODE_TOKEN[mode]
    if mode.startswith("tick") and mode[4:].isdigit():
        return f"etick{mode[4:]}"
    if mode in _OTE_LEVELS:
        return mode
    raise ValueError(f"unknown entry_mode {mode!r}")


def entry_mode_from_token(token: str) -> str:
    """Inverse of :func:`entry_mode_token`."""
    if token in _ENTRY_MODE_FROM_TOKEN:
        return _ENTRY_MODE_FROM_TOKEN[token]
    if token.startswith("etick") and token[5:].isdigit():
        return f"tick{token[5:]}"
    if token in _OTE_LEVELS:
        return token
    raise ValueError(f"unknown entry_mode token {token!r}")


def is_retrace_mode(entry_mode: str) -> bool:
    """True for retrace-style entries that need the FVG zone columns and post-FVG bars:
    ``fvg_retrace`` (default), W20 ``tick<n>`` and ``ote*`` (vs ``fvg_bar``)."""
    return (
        entry_mode == "fvg_retrace"
        or (entry_mode.startswith("tick") and entry_mode[4:].isdigit())
        or entry_mode in _OTE_LEVELS
    )


# suffix token for each non-default tp_mode ("2R" is the default -> no token; any other
# fixed-R mode encodes as "tpr"). W15-a1: "dol_r" (capped DoL, "dol_cap" alias) -> "tpdolr".
_TP_MODE_TOKEN = {"dol": "tpdol", "dol_r": "tpdolr", "dol_cap": "tpdolr"}
# tp_mode values that take the DoL branch in triple_barrier_label, and the capped subset
_DOL_MODES = ("dol", "dol_r", "dol_cap")
_DOL_CAP_MODES = ("dol_r", "dol_cap")
TP_MODES = ("2R", "dol", "dol_r")  # accepted tp_mode values (BarrierConfig.tp_mode)


@dataclass(frozen=True)
class VariantSpec:
    """One label-variant set (W9-B): the default values plus any overridden axes.

    ``None`` fields mean "the config default". ``window`` / ``vertical_bars`` are
    always concrete (they default to the config values when the spec is built).
    """

    window: int  # confluence window in bars
    vertical_bars: int  # barrier horizon in bars
    killzone: str | None = None  # per-killzone filter (standalone suffix, e.g. "SB_AM")
    tp_r: float | None = None
    sl_mode: str | None = None
    tp_mode: str | None = None
    label_mode: str | None = None
    entry_mode: str | None = None
    min_separation: int | None = None
    min_dol_r: float | None = None  # W16 (ADR-0013): ICT min-trade filter in R units
    # W20 (ADR-0015, owner spec 2026-12-17):
    all_day: bool = False  # True -> killzone=None: events outside every SB window too ("kzall")
    min_dol_range_pts: float | None = (
        None  # spec 2.2: DOL pool RANGE >= k points (dr<pts>/drw<pts>)
    )
    dol_range_pool: str | None = None  # "day" (prior NY session H-L) | "week" (prior ISO week)
    fvg_invalidate: str | None = None  # spec 2.3: "none" | "wick" | "bodyclose"
    # W40 exit-time cap: None = OFF (default, byte-compatible); "default" = the
    # EXIT_CAP_NY_DEFAULT map (AM 12:30 / PM 15:30 NY); else a comma map
    # "SB_AM=11:00,SB_PM=15:00". Suffix token "timecap" / "tc<kz><hhmm>...".
    exit_cap: str | None = None


def suffix_for_spec(spec: VariantSpec, cfg: Config, base_window: int) -> str:
    """Encode a VariantSpec as a decodable file suffix (canonical token order:
    ``w<w> v<v> tp<r> slsweep|slatr tpdol|tpr lab* entry* sep<n> mdol<r*10> dr<pts>|drw<pts>
    fvgwick|fvgbody etick<n>|ote<p> kzall timecap|tc<kz><hhmm>...``; the all-default spec
    encodes as ``""`` -> ``labels.parquet``)."""
    if spec.killzone:
        return spec.killzone  # per-killzone sets are standalone suffixes
    tokens: list[str] = []
    if spec.all_day:  # W20 (ADR-0015): killzone=None all-day set
        tokens.append("kzall")
    if spec.window != base_window:
        tokens.append(f"w{spec.window}")
    if spec.vertical_bars != cfg.barrier.vertical_bars:
        tokens.append(f"v{spec.vertical_bars}")
    if spec.tp_r is not None and abs(spec.tp_r - cfg.barrier.tp_r) > 1e-9:
        tokens.append(f"tp{int(round(spec.tp_r * 10))}")
    if spec.sl_mode is not None and spec.sl_mode != cfg.barrier.sl_mode:
        tokens.append("slsweep" if spec.sl_mode == "sweep_extreme" else "slatr")
    if spec.tp_mode is not None and spec.tp_mode != cfg.barrier.tp_mode:
        if spec.tp_mode not in _TP_MODE_TOKEN and spec.tp_mode != "2R":
            raise ValueError(f"unknown tp_mode {spec.tp_mode!r}")
        tokens.append(_TP_MODE_TOKEN.get(spec.tp_mode, "tpr"))
    if spec.label_mode is not None and spec.label_mode != cfg.barrier.label_mode:
        if spec.label_mode not in _LABEL_MODE_TOKEN:
            raise ValueError(f"unknown label_mode {spec.label_mode!r}")
        tokens.append(_LABEL_MODE_TOKEN[spec.label_mode])
    if spec.entry_mode is not None and spec.entry_mode != cfg.confluence.entry_mode:
        tokens.append(entry_mode_token(spec.entry_mode))  # W20: tick<n>/ote* too
    if spec.min_separation is not None and spec.min_separation != cfg.confluence.min_separation:
        tokens.append(f"sep{spec.min_separation}")
    if spec.min_dol_r is not None and abs(spec.min_dol_r - cfg.confluence.min_dol_r) > 1e-9:
        # W16 (ADR-0013): mindol token, e.g. min_dol_r=2.0 -> "mdol20"
        tokens.append(f"mdol{int(round(spec.min_dol_r * 10))}")
    if (
        spec.min_dol_range_pts is not None
        and abs(spec.min_dol_range_pts - cfg.confluence.min_dol_range_pts) > 1e-9
    ):
        # W20 (ADR-0015, spec 2.2): dolrange token, e.g. 10 pts day pool -> "dr10",
        # week pool -> "drw10"
        pts = int(round(spec.min_dol_range_pts))
        pool = spec.dol_range_pool or cfg.confluence.dol_range_pool
        if pool not in ("day", "week"):
            raise ValueError(f"unknown dol_range_pool {pool!r} (expected 'day'|'week')")
        tokens.append(f"drw{pts}" if pool == "week" else f"dr{pts}")
    if spec.fvg_invalidate is not None and spec.fvg_invalidate != cfg.confluence.fvg_invalidate:
        if spec.fvg_invalidate not in _FVG_INVAL_TOKEN:
            raise ValueError(f"unknown fvg_invalidate {spec.fvg_invalidate!r}")
        tokens.append(_FVG_INVAL_TOKEN[spec.fvg_invalidate])
    if spec.exit_cap is not None:  # W40 exit-time cap: "timecap" | "tc<kz><hhmm>..."
        tokens.append(exit_cap_token(spec.exit_cap))
    return "_".join(tokens)


def variant_spec(suffix: str, cfg: Config, base_window: int) -> VariantSpec:
    """Decode a variant suffix -> full :class:`VariantSpec` (inverse of
    ``suffix_for_spec``). Legacy suffixes (``""``, ``w<w>``, ``v<v>``, ``w<w>_v<v>``,
    ``SB_<killzone>``) decode exactly as before."""
    b = cfg.barrier
    if suffix == "":
        return VariantSpec(window=base_window, vertical_bars=b.vertical_bars)
    if suffix in KILLZONE_COLS:
        return VariantSpec(
            window=int(cfg.variants.killzone_window),
            vertical_bars=b.vertical_bars,
            killzone=suffix,
        )
    window, vertical = base_window, b.vertical_bars
    tp_r = sl_mode = tp_mode = label_mode = entry_mode = None
    min_separation: int | None = None
    min_dol_r: float | None = None
    # W20 (ADR-0015)
    all_day = False
    min_dol_range_pts: float | None = None
    dol_range_pool: str | None = None
    fvg_invalidate: str | None = None
    exit_cap: str | None = None  # W40: "timecap" -> "default"; "tc<kz><hhmm>..." -> map
    for token in suffix.split("_"):
        if token == "kzall":  # W20 (ADR-0015): all-day set (killzone=None)
            all_day = True
        elif token == "timecap" or (token.startswith("tc") and token != "tc"):
            # W40 exit-cap token (checked before the generic tp* branch is irrelevant:
            # "timecap"/"tc..." never start with "tp")
            exit_cap = exit_cap_from_token(token)
        elif token.startswith("w") and token[1:].isdigit():
            window = int(token[1:])
        elif token.startswith("v") and token[1:].isdigit():
            vertical = int(token[1:])
        elif token.startswith("mdol") and token[4:].isdigit():  # W16 (ADR-0013) mindol
            min_dol_r = int(token[4:]) / 10.0
        elif token.startswith("drw") and token[3:].isdigit():  # W20 dolrange, week pool
            min_dol_range_pts = float(int(token[3:]))
            dol_range_pool = "week"
        elif token.startswith("dr") and token[2:].isdigit():  # W20 dolrange, day pool
            min_dol_range_pts = float(int(token[2:]))
            dol_range_pool = "day"
        elif token in _FVG_INVAL_FROM_TOKEN:  # W20 (ADR-0015): fvgbody / fvgwick
            fvg_invalidate = _FVG_INVAL_FROM_TOKEN[token]
        elif token.startswith("tp"):
            rest = token[2:]
            if rest == "dol":
                tp_mode = "dol"
            elif rest == "dolr":  # W15-a1: capped DoL ("dol_r" / "dol_cap" alias)
                tp_mode = "dol_r"
            elif rest.lower() == "r":
                tp_mode = "2R"
            elif rest.isdigit():
                tp_r = int(rest) / 10.0
            else:
                raise ValueError(f"unknown variant suffix {suffix!r} (token {token!r})")
        elif token == "slsweep":
            sl_mode = "sweep_extreme"
        elif token == "slatr":
            sl_mode = "atr"
        elif token in _LABEL_MODE_FROM_TOKEN:
            label_mode = _LABEL_MODE_FROM_TOKEN[token]
        elif (
            token in _ENTRY_MODE_FROM_TOKEN
            or (token.startswith("etick") and token[5:].isdigit())
            or token in _OTE_LEVELS
        ):
            entry_mode = entry_mode_from_token(token)  # W20: etick<n> / ote<p> too
        elif token.startswith("sep") and token[3:].isdigit():
            min_separation = int(token[3:])
        else:
            raise ValueError(f"unknown variant suffix {suffix!r} (token {token!r})")
    return VariantSpec(
        window=window,
        vertical_bars=vertical,
        tp_r=tp_r,
        sl_mode=sl_mode,
        tp_mode=tp_mode,
        label_mode=label_mode,
        entry_mode=entry_mode,
        min_separation=min_separation,
        min_dol_r=min_dol_r,
        all_day=all_day,
        min_dol_range_pts=min_dol_range_pts,
        dol_range_pool=dol_range_pool,
        fvg_invalidate=fvg_invalidate,
        exit_cap=exit_cap,
    )


def find_confluence_events(
    df: pd.DataFrame,
    killzone_col: str = "In_SB_Window",
    window: int | None = None,
    min_separation: int | None = None,
    entry_mode: str | None = None,
    retrace_bars: int | None = None,
    require_killzone_members: bool | None = None,
    min_move_atr: float | None = None,
    min_dol_r: float | None = None,
    cfg: ConfluenceConfig | None = None,
    all_day: bool | None = None,
    min_dol_range_pts: float | None = None,
    dol_range_pool: str | None = None,
    fvg_invalidate: str | None = None,
    tick_size_pts: float | None = None,
) -> pd.DataFrame:
    """Confluence events with strict causal order sweep < MSS < FVG inside the killzone.

    For a FVG bar ``t`` inside the killzone, direction bull (+1) requires a sell-side
    sweep (``sweep_SSL``) at bar ``s`` and an ``MSS_up`` at bar ``m`` with
    ``s < m < t``, all within ``window`` bars of ``t`` and (optionally) inside the
    killzone themselves. Bear (-1) mirrored with ``sweep_BSL`` / ``MSS_down`` / ``fvg_bear``.

    Returns a frame indexed by the ENTRY time with columns:
    direction, sweep_time, mss_time, fvg_time, entry_time, entry_price, killzone.
    ``min_separation`` suppresses events closer than that many bars (first of a cluster
    is kept and recorded). ``min_move_atr`` (default ``ConfluenceConfig.min_move_atr``,
    0 = off) drops events whose |entry - sweep extreme| < min_move_atr * ATR(entry) — the
    ICT minimum-move filter (ROUND11 diagnosis item 1); needs an ``ATR`` column when > 0.
    ``min_dol_r`` (W16 idea 3, ADR-0013; default ``ConfluenceConfig.min_dol_r``, 0 = off)
    drops events whose OPPOSING-DoL distance at entry < min_dol_r (``dist_dol_buy_R`` for
    direction +1, ``dist_dol_sell_R`` for -1 — entry-time values from ``add_dol_map``,
    causal); needs those columns when > 0. NaN distance (no DoL on that side) = infinitely
    far -> the event is kept.

    W20 (ADR-0015, owner spec 2026-12-17) — all default-off, entry-time/causal only:
    - ``all_day=True``: killzone=None — the killzone constraint is lifted entirely (FVG
      bar and, with ``require_killzone_members`` forced off, the sweep/MSS members may
      sit outside every SB window); events carry their ``killzone`` name ("" outside).
    - ``min_dol_range_pts`` > 0 (spec 2.2, ``dolrange``): drops events whose DOL **pool
      range** at the entry bar < the threshold — ``dol_range_day_pts`` (prior NY session
      H-L) or ``dol_range_week_pts`` (prior ISO week H-L, ``dol_range_pool``) from
      ``add_dol_map``. NaN range (no completed prior period) keeps the event. Needs the
      column when > 0.
    - entry_mode ``tick<n>`` (spec Part A): limit-style entry at the FVG edge + n·
      ``tick_size_pts`` toward price — bull trigger ``top + n*tick`` (first j with
      ``Low[j] <= trigger``, fill ``min(Close[j], trigger)``), bear mirrored with
      ``bot - n*tick`` / ``max(Close[j], trigger)``.
    - entry_mode ``ote62``/``ote705``/``ote79`` (spec 2.4): entry at the fib retracement of
      the displacement swing — bull: swing_lo = min(Low[s], Low[m]), swing_hi =
      High[t], trigger ``level = swing_hi - p*(swing_hi - swing_lo)``, first j with
      ``Low[j] <= level``, fill ``min(Close[j], level)``; bear mirrored. Events whose
      FVG bar is outside the OTE window (``ConfluenceConfig.ote_window_ny`` =
      08:30-11:00 NY, minutes-of-day, IANA tz) are masked.
    - ``fvg_invalidate`` (spec 2.3): for retrace-style entries, any bar in (t, entry]
      with a wick beyond the FVG far edge (``wick``) or a BODY close beyond it
      (``bodyclose``) invalidates the event; ``none`` (default) keeps current behaviour.
    """
    cfg = cfg or ConfluenceConfig()
    window = cfg.window if window is None else int(window)
    min_separation = cfg.min_separation if min_separation is None else int(min_separation)
    entry_mode = cfg.entry_mode if entry_mode is None else entry_mode
    retrace_bars = cfg.retrace_bars if retrace_bars is None else int(retrace_bars)
    min_move_atr = cfg.min_move_atr if min_move_atr is None else float(min_move_atr)
    min_dol_r = cfg.min_dol_r if min_dol_r is None else float(min_dol_r)
    all_day = False if all_day is None else bool(all_day)
    min_dol_range_pts = (
        cfg.min_dol_range_pts if min_dol_range_pts is None else float(min_dol_range_pts)
    )
    dol_range_pool = cfg.dol_range_pool if dol_range_pool is None else dol_range_pool
    fvg_invalidate = cfg.fvg_invalidate if fvg_invalidate is None else fvg_invalidate
    tick_size_pts = cfg.tick_size_pts if tick_size_pts is None else float(tick_size_pts)
    if require_killzone_members is None:
        require_killzone_members = cfg.require_killzone_members
    if all_day:  # W20 kzall: lift the killzone constraint entirely (members included)
        require_killzone_members = False

    req = ["sweep_BSL", "sweep_SSL", "MSS_up", "MSS_down", "fvg_bull", "fvg_bear"]
    if is_retrace_mode(entry_mode):
        req += ["fvg_bull_bot", "fvg_bull_top", "fvg_bear_bot", "fvg_bear_top"]
    missing = [c for c in req if c not in df.columns]
    if missing:
        raise KeyError(f"missing detector columns: {missing}")
    if entry_mode != "fvg_bar" and not is_retrace_mode(entry_mode):
        raise ValueError(f"unknown entry_mode {entry_mode!r}")
    if fvg_invalidate not in ("none", "wick", "bodyclose"):
        raise ValueError(f"unknown fvg_invalidate {fvg_invalidate!r}")
    if dol_range_pool not in ("day", "week"):
        raise ValueError(f"unknown dol_range_pool {dol_range_pool!r} (expected 'day'|'week')")
    in_kz = (
        np.ones(len(df), dtype=bool)
        if all_day
        else (
            df[killzone_col].astype(bool).to_numpy()
            if killzone_col in df.columns
            else np.ones(len(df), dtype=bool)
        )
    )
    # W20 OTE window mask (spec 2.4): 08:30-11:00 NY as minutes-of-day on the IANA tz.
    ote_mask: np.ndarray | None = None
    if entry_mode in _OTE_LEVELS:
        idx = df.index if df.index.tz is not None else df.index.tz_localize("UTC")
        ny = idx.tz_convert("America/New_York")
        mod = ny.hour.to_numpy() * 60 + ny.minute.to_numpy()
        ote_mask = (mod >= cfg.ote_window_ny[0]) & (mod < cfg.ote_window_ny[1])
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
            if ote_mask is not None and not ote_mask[t]:  # W20 OTE window 08:30-11:00 NY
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
            if entry_mode == "fvg_bar":  # entry at the close of the FVG bar
                entry_pos, entry_price = t, close[t]
            else:  # retrace-style entry: fvg_retrace / W20 tick<n> / ote*
                # trigger level + fill rule per entry mode (all entry-time/causal)
                if entry_mode == "fvg_retrace":
                    trig = top if direction == 1 else bot
                elif entry_mode.startswith("tick"):  # W20 spec Part A: edge + n ticks toward price
                    n_ticks = int(entry_mode[4:])
                    trig = (
                        top + n_ticks * tick_size_pts
                        if direction == 1
                        else bot - n_ticks * tick_size_pts
                    )
                else:  # W20 spec 2.4: OTE fib retracement of the displacement swing
                    p = _OTE_LEVELS[entry_mode]
                    if direction == 1:
                        swing_lo = min(low[s], low[m])
                        swing_hi = high[t]
                        trig = swing_hi - p * (swing_hi - swing_lo)
                    else:
                        swing_hi = max(high[s], high[m])
                        swing_lo = low[t]
                        trig = swing_lo + p * (swing_hi - swing_lo)
                entry_pos, entry_price = -1, np.nan
                hi = min(t + retrace_bars, n - 1)
                for j in range(t + 1, hi + 1):
                    if direction == 1 and low[j] <= trig:  # retrace down to the trigger
                        entry_pos, entry_price = j, min(close[j], trig)
                        break
                    if direction == -1 and high[j] >= trig:  # retrace up to the trigger
                        entry_pos, entry_price = j, max(close[j], trig)
                        break
                if entry_pos < 0:
                    continue  # no retrace to the trigger within retrace_bars -> no trade
                if fvg_invalidate != "none":  # W20 spec 2.3: FVG invalidation before entry
                    invalid = False
                    for j in range(t + 1, entry_pos + 1):
                        if direction == 1:
                            pierced = low[j] < bot if fvg_invalidate == "wick" else close[j] < bot
                        else:
                            pierced = high[j] > top if fvg_invalidate == "wick" else close[j] > top
                        if pierced:
                            invalid = True
                            break
                    if invalid:
                        continue  # FVG invalidated before the entry -> no trade
            if min_move_atr > 0:  # ICT min-move filter: |entry - sweep extreme| >= k * ATR
                if "ATR" not in df.columns:
                    raise KeyError("ATR column required when min_move_atr > 0")
                sweep_extreme = low[s] if direction == 1 else high[s]
                if abs(entry_price - sweep_extreme) < min_move_atr * df["ATR"].iloc[entry_pos]:
                    continue  # move into the entry too small -> drop the event
            if min_dol_r > 0:  # W16 mindol: opposing-DoL distance at entry >= k (R units)
                dol_col = "dist_dol_buy_R" if direction == 1 else "dist_dol_sell_R"
                if dol_col not in df.columns:
                    raise KeyError(
                        f"{dol_col} column required when min_dol_r > 0 (add_dol_map output)"
                    )
                d_dol = df[dol_col].iloc[entry_pos]
                if pd.notna(d_dol) and d_dol < min_dol_r:
                    continue  # opposing DoL too close -> truncated-payoff trade, drop
            if min_dol_range_pts > 0:  # W20 (spec 2.2) dolrange: pool RANGE >= k points
                dr_col = "dol_range_day_pts" if dol_range_pool == "day" else "dol_range_week_pts"
                if dr_col not in df.columns:
                    raise KeyError(
                        f"{dr_col} column required when min_dol_range_pts > 0 (add_dol_map output)"
                    )
                r = df[dr_col].iloc[entry_pos]
                if pd.notna(r) and r < min_dol_range_pts:
                    continue  # DOL pool range too small -> framework fails, drop the event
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
    exit_cap: str | dict[str, str] | None = None,
) -> pd.DataFrame:
    """Label each confluence event with the triple-barrier outcome.

    Entry = ``events["entry_price"]`` when present (retrace fill), else the close of the
    event bar. SL per ``cfg.sl_mode`` ("atr": entry -/+ sl_atr_mult*ATR; "sweep_extreme":
    the swept extreme at the sweep bar). TP per ``cfg.tp_mode`` ("2R": entry +/- tp_r*risk;
    "dol": opposing draw-on-liquidity level at the entry bar, falling back to 2R when no
    DoL exists on that side; "dol_r"/"dol_cap" (W15-a1): the DoL level capped at
    tp_r*risk — ``tp_source="dol_r"`` and ``ret_R = tp_r`` exactly when the cap binds,
    else ``tp_source="dol"`` with ``ret_R = dist/risk``). Vertical barrier =
    ``cfg.vertical_bars`` bars after entry. Only bars strictly after the entry bar are
    used (no lookahead).

    W40 ``exit_cap`` (time-capped vertical barrier; owner rule PM<15:30 / AM<12:30 NY):
    ``None`` (default) = OFF (byte-compatible). ``"default"`` -> :data:`EXIT_CAP_NY_DEFAULT`
    (``{"SB_AM": "12:30", "SB_PM": "15:30"}``); a dict or comma string
    (``"SB_AM=11:00,SB_PM=15:00"``) overrides it (see :func:`parse_exit_cap`). For an event
    in a capped killzone, the cap datetime = the event's ENTRY NY date + the killzone's cap
    time (IANA tz, DST-safe) — EVENT TIME ONLY, causal. Bars after the cap are not scanned:
    the barrier scan stops at the cap bar, and if no barrier is hit before the cap, the
    trade exits AT the cap bar with ``ret_R = (close[cap] - entry) / risk * direction``
    ("exit at cap with ret = price at cap"); in ``hit`` label mode the label is
    ``sign(ret_R)`` (0 if exactly 0) so y and ret_R stay consistent — the cap realizes the
    trade rather than leaving it flat. ``sign_ret_R``/``mfe_sign`` treat the capped exit
    like the vertical one (realized return / MFE-MAE sign over the scanned bars up to the
    cap). A cap at/before the entry bar leaves the event uncapped (vertical governs).

    Returns a frame indexed by event (entry) time with: direction, label (1 win / -1 loss /
    0 vertical), ret_R, mfe_R, mae_R, bars_held, exit_time, entry_price, killzone,
    sl_source, tp_source.

    ``cfg.label_mode`` (W9-B, ROUND11 diagnosis item 1) selects the label target:
      - ``"hit"`` (default): the triple-barrier outcome as above (label in {1, -1, 0},
        ret_R = +tp_r / -1 / 0; W40 capped exits: label = sign(ret_R at cap));
      - ``"sign_ret_R"``: sign of the realized ret_R — barrier events keep sign(ret_R);
        vertical-barrier (flat) events use the realized close return at the horizon,
        ret_R = (close[horizon] - entry) / risk * direction, label = sign(ret_R);
      - ``"mfe_sign"``: label = sign(mfe_R) if |mfe_R| > |mae_R| else 0 (ret_R unchanged).
    """
    cfg = cfg or BarrierConfig()
    if cfg.label_mode not in LABEL_MODES:
        raise ValueError(f"unknown label_mode {cfg.label_mode!r} (expected one of {LABEL_MODES})")
    if cfg.tp_mode not in (*TP_MODES, "dol_cap"):
        raise ValueError(
            f"unknown tp_mode {cfg.tp_mode!r} (expected one of {TP_MODES} or the "
            "'dol_cap' alias of 'dol_r')"
        )
    caps = parse_exit_cap(exit_cap)  # W40: None (off) | {killzone: "HH:MM"}
    high = df["High"].to_numpy()
    low = df["Low"].to_numpy()
    close = df["Close"].to_numpy()
    atr_v = atr.to_numpy()
    idx = df.index
    n = len(df)
    # W40: NY-local index for the cap datetimes (IANA tz -> DST-safe); cap uses the
    # event (entry) time only — causal.
    ny_index = (
        idx.tz_convert("America/New_York")
        if idx.tz is not None
        else idx.tz_localize("UTC").tz_convert("America/New_York")
    )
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
        dol_capped = False
        if cfg.tp_mode in _DOL_MODES:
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
                if cfg.tp_mode in _DOL_CAP_MODES:
                    # W15-a1 dol_r ("dol_cap"): cap the DoL distance at tp_r * risk —
                    # tp_price = clip(level, entry +/- tp_r*risk); entry-time DoL level and
                    # entry-time risk only, no post-entry information (ADR-0009).
                    cap = entry + cfg.tp_r * risk if direction == 1 else entry - cfg.tp_r * risk
                    if (direction == 1 and level > cap) or (direction == -1 and level < cap):
                        tp_price, tp_source, dol_capped = cap, "dol_r", True
                    else:
                        tp_price, tp_source = float(level), "dol"
                else:
                    tp_price = float(level)
                    tp_source = "dol"
            else:
                tp_source = "2R_fallback"  # no opposing DoL on that side -> fixed 2R
        if tp_price is None:
            tp_price = entry + cfg.tp_r * risk if direction == 1 else entry - cfg.tp_r * risk
        tp, sl = tp_price, sl_price
        # W40: cap_pos = last bar at/before the cap datetime (event NY date + killzone
        # cap time); cap_active only when the cap is strictly after the entry bar.
        cap_pos = -1
        if caps and has_kz:
            cap_str = caps.get(str(row["killzone"]))
            if cap_str:
                hh, mm = (int(x) for x in cap_str.split(":"))
                cap_ny = pd.Timestamp.combine(ny_index[i].date(), _dt_time(hh, mm)).tz_localize(
                    "America/New_York"
                )
                cap_utc = cap_ny.tz_convert(idx.tz if idx.tz is not None else "UTC")
                cap_pos = int(np.searchsorted(idx, cap_utc, side="right")) - 1
                cap_pos = min(cap_pos, n - 1)
        cap_active = cap_pos > i
        end = min(i + 1 + cfg.vertical_bars, n)
        if cap_active:  # bars after the cap time are not scanned
            end = min(end, cap_pos + 1)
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
                elif tp_source == "dol_r":
                    # W15-a1: capped DoL -> ret_R is exactly tp_r; uncapped -> dist/risk
                    ret_R = (
                        cfg.tp_r
                        if dol_capped
                        else ((tp - entry) / risk if direction == 1 else (entry - tp) / risk)
                    )
                else:
                    ret_R = cfg.tp_r  # exact 2R (or configured R-multiple)
                break
            if hit_tp and hit_sl:  # ambiguous same-bar: conservative SL
                label, ret_R, held = -1, -1.0, j - i
                break
        # W40 time-capped exit: no barrier before the cap and the cap truncated the
        # vertical horizon -> exit AT the cap bar with the realized return at the cap.
        capped_exit = label == 0 and cap_active and cap_pos < i + cfg.vertical_bars
        if capped_exit:
            held = cap_pos - i
            ret_R = (close[cap_pos] - entry) / risk * direction
        # W9-B label target modes (ROUND11 diagnosis item 1)
        if cfg.label_mode == "sign_ret_R":
            if label == 0:  # vertical (or capped) exit: realized return at the last scanned bar
                ret_R = (close[end - 1] - entry) / risk * direction
            label = int(np.sign(ret_R)) if ret_R != 0 else 0
        elif cfg.label_mode == "mfe_sign":
            label = int(np.sign(mfe)) if abs(mfe) > abs(mae) else 0
        elif capped_exit:
            # W40 hit mode: the cap realizes the trade -> label = sign(ret_R at cap)
            label = int(np.sign(ret_R)) if ret_R != 0 else 0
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

    Kept for backward compatibility; the full decode (all W9-B axes) is
    ``variant_spec``. Grammar (tokens joined by ``_``, any subset):
    ``w<w>`` window, ``v<v>`` vertical, ``tp<r*10>`` tp_r, ``slsweep|slatr`` sl_mode,
    ``tpdol|tpdolr|tpr`` tp_mode ("dol" | "dol_r" capped-DoL W15-a1 | fixed-R),
    ``labhit|labret|labmfe`` label_mode, ``entrybar|entryretrace`` entry_mode,
    ``sep<n>`` min_separation, ``mdol<r*10>`` min_dol_r (W16 mindol filter),
    W20 (ADR-0015): ``dr<pts>``/``drw<pts>`` min_dol_range_pts (day/week pool),
    ``fvgbody``/``fvgwick`` fvg_invalidate, ``etick<n>``/``ote62``/``ote705``/``ote79``
    entry modes, ``kzall`` all_day — or a standalone ``SB_<killzone>``.
    """
    spec = variant_spec(suffix, cfg, base_window)
    return spec.window, spec.vertical_bars, spec.killzone


# enable flag for each variant axis family a VariantCombo can override
_COMBO_AXIS_FLAG = {
    "window": "enable_window_variants",
    "vertical": "enable_vertical_variants",
    "barrier": "enable_barrier_variants",  # tp_r / sl_mode / tp_mode / label_mode
    "entry": "enable_entry_variants",
    "separation": "enable_separation_variants",
    "filter": "enable_filter_variants",  # W16 (ADR-0013): min_dol_r (mindol)
}


def _combo_axis_families(combo, cfg: Config, base_window: int) -> set[str]:
    """Axis families a ``VariantCombo`` actually overrides (value != config default).

    ``None`` fields (or values equal to the config default, e.g. ``sl_mode="atr"`` or
    ``tp_mode="2R"``) do NOT count — the combo then does not depend on that lever.
    """
    b, c = cfg.barrier, cfg.confluence
    fams: set[str] = set()
    if combo.window is not None and int(combo.window) != base_window:
        fams.add("window")
    if combo.vertical_bars is not None and int(combo.vertical_bars) != b.vertical_bars:
        fams.add("vertical")
    if combo.tp_r is not None and abs(float(combo.tp_r) - b.tp_r) > 1e-9:
        fams.add("barrier")
    if combo.sl_mode is not None and combo.sl_mode != b.sl_mode:
        fams.add("barrier")
    if combo.tp_mode is not None and combo.tp_mode != b.tp_mode:
        fams.add("barrier")
    if combo.label_mode is not None and combo.label_mode != b.label_mode:
        fams.add("barrier")
    if combo.entry_mode is not None and combo.entry_mode != c.entry_mode:
        fams.add("entry")
    if combo.min_separation is not None and int(combo.min_separation) != c.min_separation:
        fams.add("separation")
    if combo.min_dol_r is not None and abs(float(combo.min_dol_r) - c.min_dol_r) > 1e-9:
        fams.add("filter")  # W16 (ADR-0013) mindol
    # W20 (ADR-0015): dolrange pool-range axis rides the same filter lever
    if (
        combo.min_dol_range_pts is not None
        and abs(float(combo.min_dol_range_pts) - c.min_dol_range_pts) > 1e-9
    ):
        fams.add("filter")
    if combo.dol_range_pool is not None and combo.dol_range_pool != c.dol_range_pool:
        fams.add("filter")
    return fams


# W48 (feat/w48-exit): per-run extra compound cells via env ``SBDRL_EXTRA_COMBOS`` — lets a
# Modal features/labels run emit cells not listed in ``VariantsConfig.extra_combos`` without
# a code change (e.g. the time-stop sweep ``w45_v{15,30,45}_slsweep_tpdol``). Format:
# ``;``-separated combos, each a comma-separated ``key=value`` list over ``VariantCombo``
# fields; short aliases ``w``=window, ``v``=vertical_bars, ``sl``=sl_mode, ``tp``=tp_mode.
# Example: ``w=45,v=45,sl=sweep_extreme,tp=dol`` -> suffix ``w45_v45_slsweep_tpdol``
# (base window 30, default vertical 60). The same axis-lever gating as config
# ``extra_combos`` applies in ``_variant_specs``.
_EXTRA_COMBO_ALIASES = {"w": "window", "v": "vertical_bars", "sl": "sl_mode", "tp": "tp_mode"}
_EXTRA_COMBO_INT_KEYS = {"window", "vertical_bars", "min_separation"}
_EXTRA_COMBO_FLOAT_KEYS = {"tp_r", "min_dol_r", "min_dol_range_pts"}


def extra_combos_from_env() -> tuple[VariantCombo, ...]:
    """Parse ``SBDRL_EXTRA_COMBOS`` into :class:`VariantCombo` cells (empty tuple when unset).

    Raises ``ValueError`` on an unknown key or a bad value — a malformed cell must never
    silently drop out of the variant matrix.
    """
    raw = os.environ.get("SBDRL_EXTRA_COMBOS", "").strip()
    if not raw:
        return ()
    valid = {f.name for f in _dc_fields(VariantCombo)}
    combos: list[VariantCombo] = []
    for part in raw.split(";"):
        part = part.strip()
        if not part:
            continue
        kwargs: dict = {}
        for kv in part.split(","):
            key, sep, val = kv.partition("=")
            key = _EXTRA_COMBO_ALIASES.get(key.strip(), key.strip())
            val = val.strip()
            if not sep or key not in valid:
                raise ValueError(f"SBDRL_EXTRA_COMBOS: bad key=value {kv!r} in cell {part!r}")
            try:
                if key in _EXTRA_COMBO_INT_KEYS:
                    kwargs[key] = int(val)
                elif key in _EXTRA_COMBO_FLOAT_KEYS:
                    kwargs[key] = float(val)
                else:
                    kwargs[key] = val
            except ValueError as e:
                raise ValueError(f"SBDRL_EXTRA_COMBOS: bad value in {kv!r} (cell {part!r})") from e
        combos.append(VariantCombo(**kwargs))
    return tuple(combos)


def _variant_specs(cfg: Config, base_window: int) -> dict[str, VariantSpec]:
    """The full variant matrix for one features run: ``{suffix: VariantSpec}``.

    Always contains ``""`` (the default set). Adds, per enable flag (W9-B):
    window axis, vertical axis, legacy (w, v) combos, per-killzone sets, the full
    barrier cross tp_rs x sl_modes x tp_modes, label modes, entry modes, separation
    values and ``extra_combos``. A combo (W11 default: window x barrier cells at
    w45/w60 + sep5 at w45/w60) is emitted only when EVERY axis it overrides has its
    enable lever on — with all levers off (default run) no combo is emitted and only
    ``""`` is returned, keeping the default ``labels_<symbol>.parquet`` contract.
    """
    v: VariantsConfig = cfg.variants
    b, c = cfg.barrier, cfg.confluence
    specs: dict[str, VariantSpec] = {}

    def add(spec: VariantSpec) -> None:
        specs.setdefault(suffix_for_spec(spec, cfg, base_window), spec)

    add(VariantSpec(window=base_window, vertical_bars=b.vertical_bars))  # "" default
    win_list: list[int] = []
    if v.enable_window_variants:
        win_list = [int(w) for w in v.windows]
    elif c.enable_window_variants:  # legacy alias
        win_list = [int(w) for w in c.window_variants]
    for w in win_list:
        if w != base_window:
            add(VariantSpec(window=w, vertical_bars=b.vertical_bars))
    if v.enable_window_variants:
        if v.enable_vertical_variants:  # legacy (window, vertical) combos
            vert_set = {int(vb) for vb in v.verticals}
            for w, vb in v.combos:
                w, vb = int(w), int(vb)
                if w == base_window or vb == b.vertical_bars:
                    continue
                if w not in win_list or vb not in vert_set:
                    continue
                add(VariantSpec(window=w, vertical_bars=vb))
        kz_w = int(v.killzone_window)  # per-killzone sets at the killzone window
        for kz in KILLZONE_COLS:
            add(VariantSpec(window=kz_w, vertical_bars=b.vertical_bars, killzone=kz))
        # W20 (ADR-0015): the all-day set (killzone=None, suffix "kzall") at the base
        # window — the label file the kz-control eval splits into inside/outside arms
        add(VariantSpec(window=base_window, vertical_bars=b.vertical_bars, all_day=True))
    if v.enable_vertical_variants:
        for vb in v.verticals:
            vb = int(vb)
            if vb != b.vertical_bars:
                add(VariantSpec(window=base_window, vertical_bars=vb))
    if v.enable_barrier_variants:
        # full TP/SL cross at the default window/vertical/entry/separation (E2 sweep)
        for tp_r in v.tp_rs:
            for sl in v.sl_modes:
                for tpm in v.tp_modes:
                    if abs(float(tp_r) - b.tp_r) < 1e-9 and sl == b.sl_mode and tpm == b.tp_mode:
                        continue  # the default cell is labels.parquet
                    add(
                        VariantSpec(
                            window=base_window,
                            vertical_bars=b.vertical_bars,
                            tp_r=float(tp_r),
                            sl_mode=sl,
                            tp_mode=tpm,
                        )
                    )
        for lm in v.label_modes:  # label target modes (E3)
            if lm != b.label_mode:
                add(VariantSpec(window=base_window, vertical_bars=b.vertical_bars, label_mode=lm))
        # W40 exit-time caps ride the BARRIER lever: standalone base+cap cells
        # (suffix "timecap" / "tc<kz><hhmm>...", e.g. labels_<sym>_timecap.parquet,
        # labels_<sym>_tcam1100pm1500.parquet) ...
        for cap in EXIT_CAP_VARIANTS:
            add(VariantSpec(window=base_window, vertical_bars=b.vertical_bars, exit_cap=cap))
        if v.enable_window_variants:
            # ... and the same caps on the W11 w45_slsweep_tpdol combo cell (the W40
            # sweep base): labels_<sym>_w45_slsweep_tpdol_timecap.parquet etc. (emitted
            # only when the window lever is on too, since the combo overrides window)
            for cap in EXIT_CAP_VARIANTS:
                add(
                    VariantSpec(
                        window=45,
                        vertical_bars=b.vertical_bars,
                        sl_mode="sweep_extreme",
                        tp_mode="dol",
                        exit_cap=cap,
                    )
                )
    if v.enable_entry_variants:
        for em in v.entry_modes:
            if em != c.entry_mode:
                # W20 (ADR-0015): entry_modes now also carry tick1 / ote62 / ote79
                add(VariantSpec(window=base_window, vertical_bars=b.vertical_bars, entry_mode=em))
        # W20 (ADR-0015, spec 2.3): FVG-invalidation axis (body-close variant), emitted
        # under the entry lever (it modifies the retrace entry mechanics)
        for fi in v.fvg_invalidations:
            if fi != c.fvg_invalidate:
                add(
                    VariantSpec(
                        window=base_window, vertical_bars=b.vertical_bars, fvg_invalidate=fi
                    )
                )
    if v.enable_separation_variants:
        for ms in v.min_separations:
            ms = int(ms)
            if ms != c.min_separation:
                add(
                    VariantSpec(
                        window=base_window, vertical_bars=b.vertical_bars, min_separation=ms
                    )
                )
    if v.enable_filter_variants:
        # W20 (ADR-0015, spec 2.2): standalone dolrange cells dr<pts> (day pool) /
        # drw<pts> (week pool) per threshold in dol_range_pts x dol_range_pools
        for pts in v.dol_range_pts:
            for pool in v.dol_range_pools:
                if abs(float(pts) - c.min_dol_range_pts) < 1e-9 and pool == c.dol_range_pool:
                    continue  # the default cell is labels.parquet
                add(
                    VariantSpec(
                        window=base_window,
                        vertical_bars=b.vertical_bars,
                        min_dol_range_pts=float(pts),
                        dol_range_pool=pool,
                    )
                )
    # arbitrary compound cells (W11: window x barrier + sep5) + W48 per-run env cells
    for combo in (*v.extra_combos, *extra_combos_from_env()):
        fams = _combo_axis_families(combo, cfg, base_window)
        if any(not getattr(v, _COMBO_AXIS_FLAG[f]) for f in fams):
            continue  # combo overrides an axis whose lever is off in this run
        add(
            VariantSpec(
                window=int(combo.window) if combo.window else base_window,
                vertical_bars=int(combo.vertical_bars) if combo.vertical_bars else b.vertical_bars,
                tp_r=combo.tp_r,
                sl_mode=combo.sl_mode,
                tp_mode=combo.tp_mode,
                label_mode=combo.label_mode,
                entry_mode=combo.entry_mode,
                min_separation=int(combo.min_separation) if combo.min_separation else None,
                min_dol_r=combo.min_dol_r,  # W16 (ADR-0013) mindol
                min_dol_range_pts=combo.min_dol_range_pts,  # W20 (ADR-0015) dolrange
                dol_range_pool=combo.dol_range_pool,
            )
        )
    return specs


def label_variant_sets(
    features: pd.DataFrame,
    cfg: Config,
    window: int | None = None,
    dol: pd.DataFrame | None = None,
) -> dict[str, tuple[pd.DataFrame, pd.DataFrame]]:
    """Build every enabled label set in ONE pass over the confluence events (ROUND7
    week-6, ROUND8 week-7, extended W9-B — the ROUND11 diagnosis items 1-2 label/target
    matrix, branch fix/w9-labels).

    Returns ``{suffix: (events, labels)}`` — decode suffixes with ``variant_spec``
    (``variant_suffix_meta`` gives the legacy 3-tuple). The matrix (all in one run):
      - ``""`` — the default set (-> ``labels.parquet``): confluence ``window`` (param, else
        ``cfg.confluence.window``) x ``cfg.barrier.vertical_bars`` x default barrier /
        label / entry / separation;
      - ``"w<w>"`` — one entry per extra confluence window in ``cfg.variants.windows``
        (30, 45, 60, 90) when ``enable_window_variants`` (or the legacy
        ``confluence.enable_window_variants`` alias);
      - ``"v<v>"`` — one entry per extra horizon in ``cfg.variants.verticals`` (60, 30, 20)
        when ``enable_vertical_variants``: the DEFAULT-window events relabeled at ``v``;
      - ``"w<w>_v<v>"`` — legacy (window, vertical) ``combos`` when both levers are on;
      - ``"SB_<killzone>"`` — the ``killzone_window`` events filtered to one killzone
        (per-killzone files, ROUND8 week-7) when the window lever is on;
      - barrier cross ``tp_rs`` x ``sl_modes`` x ``tp_modes`` (suffixes like ``tp15``,
        ``slsweep``, ``tpdol``, ``tp15_slsweep_tpdol``) at the default window/vertical/
        entry/separation when ``enable_barrier_variants``;
      - label-mode sets ``labret`` / ``labmfe`` per non-default ``label_modes``;
      - entry sets (``entrybar`` = entry at the FVG-bar close, the "next-bar-close"
        alternative) when ``enable_entry_variants``;
      - separation sets (``sep5``) when ``enable_separation_variants``;
      - ``extra_combos`` compound cells (W11 defaults: ``w45_slsweep_tpdol``,
        ``w45_slsweep``, ``w45_tpdol``, ``w60_slsweep_tpdol``, ``w45_sep5``,
        ``w60_sep5`` — window x barrier cross at the winning w45/w60 + sep5 there),
        each emitted only when every axis it overrides has its enable lever on.

    Causality is identical for every set — ``find_confluence_events`` +
    ``triple_barrier_label`` use only bars at/before the entry bar for the event (and the
    min-move filter only ATR/extreme at bars <= entry) and only post-entry bars for the
    barriers (no lookahead; covered by the future-mutation tests over ALL suffixes). With
    all enable flags off (default) only ``{"": ...}`` is returned.
    """
    base_window = cfg.confluence.window if window is None else int(window)
    if dol is None and {"dol_buy", "dol_sell"} <= set(features.columns):
        dol = features[["dol_buy", "dol_sell"]]
    atr = features["ATR"]
    b, c = cfg.barrier, cfg.confluence
    specs = _variant_specs(cfg, base_window)

    events_cache: dict[tuple, pd.DataFrame] = {}

    def events_for(spec: VariantSpec) -> pd.DataFrame:
        entry_mode = spec.entry_mode if spec.entry_mode is not None else c.entry_mode
        min_sep = spec.min_separation if spec.min_separation is not None else c.min_separation
        min_dol = spec.min_dol_r if spec.min_dol_r is not None else c.min_dol_r
        min_dr = (
            spec.min_dol_range_pts if spec.min_dol_range_pts is not None else c.min_dol_range_pts
        )
        pool = spec.dol_range_pool if spec.dol_range_pool is not None else c.dol_range_pool
        inval = spec.fvg_invalidate if spec.fvg_invalidate is not None else c.fvg_invalidate
        key = (spec.window, entry_mode, min_sep, min_dol, min_dr, pool, inval, bool(spec.all_day))
        if key not in events_cache:
            events_cache[key] = find_confluence_events(
                features,
                cfg=c,
                window=spec.window,
                entry_mode=entry_mode,
                min_separation=min_sep,
                min_dol_r=min_dol,  # W16 (ADR-0013) mindol filter
                all_day=spec.all_day,  # W20 (ADR-0015) kzall
                min_dol_range_pts=min_dr,  # W20 dolrange (spec 2.2)
                dol_range_pool=pool,
                fvg_invalidate=inval,  # W20 (spec 2.3)
            )
        ev = events_cache[key]
        if spec.killzone:
            ev = ev[ev["killzone"] == spec.killzone] if len(ev) else ev
        return ev

    sets: dict[str, tuple[pd.DataFrame, pd.DataFrame]] = {}
    for suffix, spec in specs.items():
        ev = events_for(spec)
        bcfg = replace(
            b,
            vertical_bars=spec.vertical_bars,
            tp_r=spec.tp_r if spec.tp_r is not None else b.tp_r,
            sl_mode=spec.sl_mode if spec.sl_mode is not None else b.sl_mode,
            tp_mode=spec.tp_mode if spec.tp_mode is not None else b.tp_mode,
            label_mode=spec.label_mode if spec.label_mode is not None else b.label_mode,
        )
        sets[suffix] = (
            ev,
            triple_barrier_label(
                features,
                ev,
                atr,
                cfg=bcfg,
                dol=dol,
                exit_cap=spec.exit_cap,  # W40 time-cap
            ),
        )
    return sets
