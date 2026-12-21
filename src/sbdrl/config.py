"""Central configuration: data source, killzones, sessions, paths.

All paths are relative to the repo root. All timestamps are stored in UTC
internally; New York (America/New_York) is used only to derive killzones and
sessions, via the IANA tz database so DST is handled correctly (never fixed
UTC offsets). See ADR-0003 (timezones) and docs/data.md.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]  # .../SBDRL (src/sbdrl/config.py -> parents[2])

# ---- Data source (Hugging Face, public, apache-2.0) ------------------------
HF_REPO_ID = "h0d4r1/SPX"  # https://huggingface.co/datasets/h0d4r1/SPX
HF_REPO_TYPE = "dataset"
HF_BASE_URL = f"https://huggingface.co/datasets/{HF_REPO_ID}/resolve/main/"
# Pinned dataset revision (commit sha). Every run artifact (runs/<run_id>/config.json)
# must record this revision + a data hash so evals are reproducible (ROUND5 P0/P1).
# Matches evals/baseline.json. Accept override via CLI/env (SBDRL_DATASET_REVISION).
HF_DATASET_REVISION = "283f84cfd31abd344a9899ec5efdba2f3660f902"
# Yearly 1-minute bars, MetaTrader export, headerless: Date,Time,Open,High,Low,Close,Volume
HF_YEARS = [y for y in range(2010, 2024) if y != 2013]  # 2013 is absent in the dataset
HF_NEWS_FILE = "news.csv"  # Date,Time,News  (NFP/CPI/PPI ... events)

SYMBOL = "SPXUSD"  # S&P 500 CFD, 1-minute bars

# Timezone of the CSV "Time" column in the MT4 export. This is an ASSUMPTION that
# must be validated in EDA (docs/research-plan.md, step 1): we expect volatility
# to peak during the NY session once converted. Default matches the prior
# working assumption that bar hour == New York hour.
SOURCE_TZ = "America/New_York"

# ---- Silver Bullet killzones (New York local time) -------------------------
# ICT Silver Bullet: three 60-minute windows per day (EST/NY local).
KILLZONES: dict[str, tuple[int, int]] = {
    "SB_London": (3, 4),  # 03:00-04:00 NY  (London open)
    "SB_AM": (10, 11),  # 10:00-11:00 NY  (NY AM — PRIMARY)
    "SB_PM": (14, 15),  # 14:00-15:00 NY  (NY PM)
}
PRIMARY_KILLZONE = "SB_AM"

# ---- Trading sessions (New York local time, inclusive start, exclusive end) -
SESSIONS: dict[str, tuple[int, int]] = {
    "Asian": (20, 24),  # 20:00-24:00 NY (wraps past midnight)
    "London": (3, 11),
    "NY": (10, 17),
}

# ---- News event flag window -------------------------------------------------
NEWS_BEFORE_MIN = 15
NEWS_AFTER_MIN = 30
HIGH_IMPACT_NEWS = {"NFP", "CPI", "PPI", "FOMC", "GDP", "PCE", "Retail Sales", "ISM"}

# ---- Paths ------------------------------------------------------------------
DATA_DIR = REPO_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
RUNS_DIR = REPO_ROOT / "runs"
MODELS_DIR = REPO_ROOT / "models"

# ---- Run / experiment tracking ---------------------------------------------
# run_id format: <experiment>-<git_sha_short>-<yyyymmdd-hhmmss>
RUN_ID_FORMAT = "{exp}-{sha}-{ts}"

# ---- Modal (see docs/sops.md, modal_app/app.py) -----------------------------
MODAL_APP_NAME = "sbdrl"
MODAL_VOLUME_DATA = "sbdrl-data"  # cached datasets  -> mounted at /data
MODAL_VOLUME_RUNS = "sbdrl-runs"  # run artifacts    -> mounted at /runs
MODAL_VOLUME_MODELS = "sbdrl-models"  # model weights    -> mounted at /models
MODAL_GPU_DEFAULT = "L40S"  # best $/hr for training (A100/H100 when needed)
MODAL_TIMEOUT_S = 4 * 3600


@dataclass(frozen=True)
class Paths:
    repo_root: Path = REPO_ROOT
    data: Path = DATA_DIR
    raw: Path = RAW_DIR
    processed: Path = PROCESSED_DIR
    runs: Path = RUNS_DIR
    models: Path = MODELS_DIR

    def ensure(self) -> None:
        for p in (self.data, self.raw, self.processed, self.runs, self.models):
            p.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class DataConfig:
    hf_repo_id: str = HF_REPO_ID
    hf_base_url: str = HF_BASE_URL
    hf_revision: str = HF_DATASET_REVISION  # pinned dataset revision (run artifacts record this)
    years: tuple[int, ...] = tuple(HF_YEARS)
    news_file: str = HF_NEWS_FILE
    symbol: str = SYMBOL
    source_tz: str = SOURCE_TZ
    cache: bool = True
    # Source layout inside the HF repo: "mt4_csv" (default — yearly
    # DAT_MT_<symbol>_M1_<YYYY>.csv files, CSV Time in source_tz) or "parquet"
    # (single file per symbol with ts already in UTC, e.g.
    # syncster-data/historical-market-data data/futures/1m/ES.parquet — ROUND11 W9).
    # source_file is the parquet path inside the repo ("" -> "<symbol>.parquet").
    source_format: str = "mt4_csv"
    source_file: str = ""


@dataclass(frozen=True)
class FeatureConfig:
    atr_window: int = 14
    swing_n: int = 5  # pivot lookback for liquidity pools (pivots are causal, see features/ict.py)
    htf_timeframes: tuple[str, ...] = ("15min", "1h", "4h", "1D")
    fracdiff_window: int = 250
    fracdiff_d: float = (
        0.4  # pinned FFD order d (no full-sample ADF grid search -> no cross-time leak)
    )
    news_before_min: int = NEWS_BEFORE_MIN
    news_after_min: int = NEWS_AFTER_MIN
    # Volume block (illiq_amihud, ofi, vwap_dev) gate. "auto" (default, ROUND11 W9):
    # ON iff the ingested frame actually carries nonzero volume — ES/NQ futures yes,
    # SPX CFD (Volume=0 on every bar of h0d4r1/SPX) no, where the block would be NaN
    # everywhere -> dead features (ROUND5 P0-6). Explicit True/False overrides "auto".
    # Resolved against the data frame in features/microstructure.py.
    enable_volume_features: bool | str = "auto"
    # ---- week-5 ICT feature layer (ROUND6 diagnosis item 3; features/ict_ext.py) ----
    # All causal (closed bars <= t only); see docs/features.md §7.
    dol_equal_lookback: int = 50  # bars of confirmed swing H/L scanned for equal clusters
    dol_equal_tol_atr: float = 0.1  # equal-high/low tolerance = 0.1 * ATR
    htf_fvg_timeframes: tuple[str, ...] = ("4h", "1D")  # HTF FVG levels as DoL candidates
    htf_fvg_lookback: int = 2  # last N closed HTF bars whose FVG zones count as DoL
    fvg_max_age: int = 200  # FVG age cap in bars (older -> NaN age)
    mss_disp_k: float = 1.0  # displacement-bar threshold for n_disp_bars_since_mss (body > k*ATR)
    sweep_window: int = 30  # bars for both_sides_swept (default = confluence window)
    pd_roll_window: int = 20  # rolling dealing-range window for pd_pos_roll
    atr_pctile_days: int = 20  # ATR percentile lookback in sessions (completed days only)
    htf_slope_bars: tuple[tuple[str, int], ...] = (
        ("15min", 4),
        ("1h", 12),
        ("4h", 6),
    )  # (timeframe, HTF bars back) for slope_<tf>_atr
    # W16 idea 2 (ADR-0013): HTF/session reference features (features/htf.py) —
    # last-3-sessions OHLC distances, weekly/monthly opens, previous-3-weeks highs/lows,
    # all ATR-scaled and 'htf_'-prefixed, completed periods only (strictly causal).
    # Default ON; the off arm is the train-side `--extra-drop-cols htf_` prefix drop
    # (select_feature_cols), so features and train-days are never confounded (W15c lesson).
    enable_htf_ref_features: bool = True
    # W46 (lit-dl-drl DO-NEXT: regime as input, never a hard filter): the ``hmm_``
    # regime group (features/hmm.py + models/hmm.py). OFF by default so a plain
    # features run is unchanged; when ON, ``pipeline.build_features`` bakes the group
    # into the features parquet. The train-side arm is Modal ``--job train
    # --hmm-regimes K`` (train.load_event_dataset computes the SAME group on the fly
    # from the features parquet's Close column — no pool rebuild needed).
    enable_hmm_features: bool = False
    hmm_states: int = 3  # number of HMM states (2..6)
    hmm_window_days: int = 60  # rolling fit window (1h bars) ending strictly before the refit day
    hmm_refit_every_days: int = 7  # refit cadence in trading days (params always from bars < t)
    hmm_min_history_days: int = 20  # min history before the first refit (uniform fallback before)


@dataclass(frozen=True)
class BarrierConfig:
    """Triple-barrier label configuration (default = classic triple barrier)."""

    tp_r: float = 2.0  # take-profit at entry + tp_r * risk (tp_mode="2R")
    sl_atr_mult: float = (
        1.0  # stop-loss at entry - sl_atr_mult * ATR (per direction, sl_mode="atr")
    )
    vertical_bars: int = 60  # vertical barrier (max holding period in bars) = label horizon
    # Label variants (ROUND5 P0-5; keep triple-barrier as default):
    sl_mode: str = "atr"  # "atr" (default) | "sweep_extreme" (SL beyond the swept extreme)
    tp_mode: str = "2R"  # "2R" (default) | "dol" (TP at the opposing draw-on-liquidity)
    # Label TARGET mode (ROUND11 diagnosis item 1, W9-B): how the barrier outcome becomes
    # the supervised label. "hit" (default) = current triple-barrier outcome
    # (1 TP / -1 SL / 0 vertical). "sign_ret_R" = sign of the realized ret_R, where the
    # vertical-barrier (flat) events use the realized close return at the horizon instead
    # of 0. "mfe_sign" = sign(MFE) if |MFE| > |MAE| else 0 (MFE/MAE are recorded in R).
    label_mode: str = "hit"  # "hit" | "sign_ret_R" | "mfe_sign"


@dataclass(frozen=True)
class ConfluenceConfig:
    """Silver Bullet confluence event spec (ROUND5 P0-5, ADR-0009).

    Canonical ICT sequence, strictly ordered and time-boxed inside the killzone:
    idx_sweep < idx_mss < idx_fvg, all within ``window`` bars and inside the killzone.
    """

    window: int = (
        30  # bars; ICT setups complete in minutes -> 15-30 (was 30-vs-60 drift cli/pipeline)
    )
    min_separation: int = 10  # min bars between kept events (first of a cluster is kept)
    entry_mode: str = "fvg_retrace"  # "fvg_retrace" (ICT entry on retrace into the FVG) | "fvg_bar"
    retrace_bars: int = 10  # max bars after the FVG bar to wait for the retrace entry
    require_killzone_members: bool = True  # sweep & MSS bars must also be inside the killzone
    # ICT minimum-move filter (ROUND11 diagnosis item 1, W9-B): drop events whose
    # |entry - sweep extreme| < min_move_atr * ATR(entry). Default 0 = OFF (keeps the
    # current event set exactly; ICT's own minimum is 10 pts ES ~ 4R at the AM ATR).
    min_move_atr: float = 0.0
    # W16 idea 3 (ADR-0013): ICT minimum-trade filter in R units — drop events whose
    # opposing-DoL distance at entry < min_dol_r * ATR (entry-time dist_dol_*_R only,
    # causal). Default 0 = OFF (keeps the current event set exactly; parallel to
    # min_move_atr, which covers the points/ATR form of the same ICT 10-pt minimum).
    min_dol_r: float = 0.0
    # ---- W20 (ADR-0015, owner spec 2026-12-17 docs/research/inbox/ict-sb-validation-spec) ----
    # Entry mechanics: entry_mode="tick<n>" places a limit-style entry at the FVG edge
    # + n * tick_size_pts toward price (spec Part A: "long entry = limit at candle3 low
    # + 1 tick"); entry_mode="ote62"/"ote705"/"ote79" enters at the 62%/70.5%/79% fib
    # retracement of the displacement swing (sweep/MSS low -> FVG-bar high, bull mirrored)
    # and masks events whose FVG bar is outside ote_window_ny (08:30-11:00 NY, spec 2.4).
    tick_size_pts: float = 0.25  # ES 1 pt = 4 ticks -> 0.25 pt per tick
    # FVG invalidation (spec 2.3: "wicks do the damage, bodies tell the story" — bodies must
    # respect the FVG boundary, wicks may pierce): "none" (default = current behaviour,
    # no invalidation check at entry), "wick" (any wick beyond the FVG far edge between the
    # FVG bar and the entry bar invalidates), "bodyclose" (only a BODY CLOSE beyond the
    # far edge invalidates). Applies to retrace-style entries only.
    fvg_invalidate: str = "none"  # "none" | "wick" | "bodyclose"
    # DOL-range framework (spec 2.2 — corrects the failed W16 mindol): the size of the
    # draw-on-liquidity POOL's range (prior NY session high-low, or prior ISO week high-low,
    # in price points — ES 1 pt = 4 ticks), NOT the distance from entry to the DoL.
    # ``min_dol_range_pts`` > 0 drops events whose pool range at entry (entry-time columns
    # ``dol_range_day_pts`` / ``dol_range_week_pts`` from features/ict_ext.add_dol_map,
    # causal) is < the threshold (ICT: >= 10 pts / 40 ticks on index futures). 0 = OFF.
    min_dol_range_pts: float = 0.0
    dol_range_pool: str = "day"  # "day" (prior NY session H-L) | "week" (prior ISO week H-L)
    # OTE entry window (spec 2.4): 08:30-11:00 NY as minutes-of-day [start, end);
    # entry_mode "ote*" masks events whose FVG bar falls outside it (NY local, IANA tz).
    ote_window_ny: tuple[int, int] = (510, 660)  # 08:30-11:00 NY
    # Event-scarcity window variants (ROUND6 item 4 / ROUND7 week-6): LEGACY alias kept for
    # backward compatibility — the source of truth is now ``VariantsConfig`` below. When
    # ``enable_window_variants`` is on, the pipeline also labels ``window_variants``
    # (e.g. 45) alongside ``window``. Default OFF = only ``window`` is used.
    # The train-window lever belongs to train.py (other agent).
    window_variants: tuple[int, ...] = (45,)
    enable_window_variants: bool = False


@dataclass(frozen=True)
class VariantCombo:
    """One compound label variant (W9-B; W11 defaults below): any subset of the axes
    overridden; ``None`` means "keep the default". Used in ``VariantsConfig.extra_combos``
    for cells that are not covered by the automatic per-axis / barrier-cross emission
    (e.g. window x barrier cells such as w45_slsweep_tpdol). A combo is emitted by a
    features run only when EVERY axis it overrides (value != config default) has its
    ``enable_*_variants`` lever on — see ``labels._variant_specs``; with all levers off
    (default run) no combo is emitted and ``labels_<symbol>.parquet`` stays the only file.

    ``tp_mode="R"`` is accepted as an alias of the default fixed-R mode ``"2R"`` (normalized
    in ``__post_init__``) so a combo written with the short form still encodes without a
    suffix token and round-trips through ``labels.suffix_for_spec`` / ``variant_spec``.
    ``tp_mode="dol_cap"`` is accepted as an alias of the W15 capped-DoL mode ``"dol_r"``
    (TP = min(DoL, tp_r*R); both encode to the ``tpdolr`` suffix token).
    W16 (ADR-0013): ``min_dol_r`` overrides ``ConfluenceConfig.min_dol_r`` — the ICT
    minimum-trade filter (drop events whose opposing-DoL distance at entry < min_dol_r·R);
    combos using it encode with the ``mdol<r*10>`` suffix token and need the
    ``enable_filter_variants`` lever.
    """

    window: int | None = None  # confluence window (None = ConfluenceConfig.window)
    vertical_bars: int | None = None  # barrier horizon (None = BarrierConfig.vertical_bars)
    tp_r: float | None = None  # None = BarrierConfig.tp_r
    sl_mode: str | None = None  # None = BarrierConfig.sl_mode
    tp_mode: str | None = None  # None = BarrierConfig.tp_mode; "R" -> "2R" (default fixed-R TP)
    label_mode: str | None = None  # None = BarrierConfig.label_mode
    entry_mode: str | None = None  # None = ConfluenceConfig.entry_mode
    min_separation: int | None = None  # None = ConfluenceConfig.min_separation
    min_dol_r: float | None = None  # None = ConfluenceConfig.min_dol_r (W16 mindol filter)
    # W20 (ADR-0015): dolrange filter cells — pool RANGE >= k points (spec 2.2), suffix
    # token dr<pts> (day pool) / drw<pts> (week pool); gated by enable_filter_variants.
    min_dol_range_pts: float | None = None  # None = ConfluenceConfig.min_dol_range_pts
    dol_range_pool: str | None = None  # None = ConfluenceConfig.dol_range_pool ("day"|"week")

    def __post_init__(self) -> None:
        if self.tp_mode == "R":  # alias for the default fixed-R TP mode "2R"
            object.__setattr__(self, "tp_mode", "2R")
        if self.tp_mode == "dol_cap":  # W15-a1 alias for the capped-DoL mode "dol_r"
            object.__setattr__(self, "tp_mode", "dol_r")


@dataclass(frozen=True)
class VariantsConfig:
    """Label-variant matrix (ROUND7 week-6 / ROUND8 week-7; extended W9-B for the
    ROUND11 diagnosis items 1-2 label/target matrix, branch fix/w9-labels).

    A features run ALWAYS writes the default label set ``labels.parquet`` at
    (``ConfluenceConfig.window`` = 30, ``BarrierConfig.vertical_bars`` = 60,
    entry ``fvg_retrace``, barrier tp_r=2.0 / sl_mode="atr" / tp_mode="2R", label_mode
    "hit") — the default contract is unchanged so existing evals stay comparable.
    When the enable flags are on, the SAME run additionally emits one label set per
    non-default axis value plus the barrier cross product (all in ONE features run,
    files named ``labels_<symbol>_<suffix>.parquet``, suffix decodable via
    ``labels.variant_spec``):
      - window axis (``enable_window_variants``): ``labels_w<w>.parquet`` per extra
        window ``w`` in ``windows`` (30, 45, 60, 90) — plus the legacy
        ``labels_w<w>_v<v>.parquet`` combos (``combos``) when the vertical lever is also
        on, and the per-killzone ``labels_SB_<killzone>.parquet`` at
        ``killzone_window`` (ROUND8 week-7);
      - vertical axis (``enable_vertical_variants``): ``labels_v<v>.parquet`` per extra
        horizon ``v`` in ``verticals`` (60, 30, 20) — the DEFAULT-window events relabeled
        at horizon ``v``;
      - barrier axis (``enable_barrier_variants``): the FULL cross product
        ``tp_rs`` x ``sl_modes`` x ``tp_modes`` at the default window/vertical/entry/
        separation (suffixes like ``tp15``, ``slsweep``, ``tpdol``,
        ``tp15_slsweep_tpdol``), minus the default cell (that is ``labels.parquet``);
        plus one set per non-default ``label_modes`` value (``labret`` / ``labmfe``);
      - entry axis (``enable_entry_variants``): ``labels_entrybar.parquet`` per
        non-default ``entry_modes`` value ("fvg_bar" = entry at the FVG-bar close,
        i.e. the "next bar close" alternative to the retrace fill);
      - separation axis (``enable_separation_variants``): ``labels_sep<n>.parquet`` per
        non-default ``min_separations`` value (5 vs default 10);
      - ``extra_combos``: arbitrary compound cells (``VariantCombo``) — the W11 default
        cells combine the two winning axes (ROUND12 ES: w45 won, slsweep_tpdol won):
        window x barrier cells at w45/w60 plus sep5 at w45/w60 (suffixes
        ``w45_slsweep_tpdol``, ``w45_slsweep``, ``w45_tpdol``, ``w60_slsweep_tpdol``,
        ``w45_sep5``, ``w60_sep5``). A combo is emitted only when every axis it overrides
        has its enable lever on (``labels._variant_specs``); with ALL flags off (default
        run) no combo is emitted.
    Per-variant event/label counts land in the summary under ``window_variants`` /
    ``vertical_variants`` / ``combo_variants`` (any cell overriding >= 2 axes, e.g.
    ``w45_v30`` and the W11 ``w45_slsweep_tpdol`` / ``w45_sep5`` cells) /
    ``killzone_variants`` / ``barrier_variants`` / ``label_mode_variants`` /
    ``entry_variants`` / ``separation_variants`` plus a flat ``label_files``
    {file: n_events} map and a top-level ``label_mode_counts`` {mode: label_distribution}.
    Defaults keep current behaviour: all enable flags False -> only window 30 + vertical
    60 are written (``labels.parquet`` stays byte-compatible; the W11 default combos are
    not emitted). Flip per run via ``sbdrl features --variants`` (ALL axes, incl. the W16
    ``filter``/mindol axis), Modal ``--job features --variants`` + ``SBDRL_VARIANTS=all``,
    or env ``SBDRL_VARIANTS`` (see apply_env_overrides).
    """

    windows: tuple[int, ...] = (30, 45, 60, 90)  # confluence windows to label (30 = default)
    verticals: tuple[int, ...] = (60, 30, 20)  # barrier horizons to label (60 = default)
    combos: tuple[tuple[int, int], ...] = ((45, 30),)  # (window, vertical) cross combos
    killzone_window: int = 45  # confluence window for the per-killzone label files
    # W9-B barrier/label axis value sets (ROUND11 diagnosis item 1); W15-a1 adds tp_r=1.0
    # and the capped-DoL TP mode "dol_r" (TP = min(DoL, tp_r*R); "dol_cap" is an alias,
    # normalized to "dol_r" — see labels.py):
    tp_rs: tuple[float, ...] = (1.0, 1.5, 2.0, 3.0)  # TP multiples in R (2.0 = default)
    sl_modes: tuple[str, ...] = ("atr", "sweep_extreme")  # "atr" = default
    tp_modes: tuple[str, ...] = (
        "2R",
        "dol",
        "dol_r",
    )  # "2R" (fixed R) = default, "dol" = DoL, "dol_r" = DoL capped at tp_r*R
    label_modes: tuple[str, ...] = ("hit", "sign_ret_R", "mfe_sign")  # "hit" = default
    # W9-B entry / separation axes:
    # W20 (ADR-0015) adds the spec entry modes: "tick1" (limit at FVG edge + 1 tick toward
    # price, spec Part A) and "ote62"/"ote79" (62%/79% fib retracement of the displacement
    # swing inside 08:30-11:00 NY, spec 2.4). "fvg_retrace" = default.
    entry_modes: tuple[str, ...] = ("fvg_retrace", "fvg_bar", "tick1", "ote62", "ote79")
    min_separations: tuple[int, ...] = (10, 5)  # 10 = default
    # W20 (ADR-0015): FVG-invalidation axis (spec 2.3) — emitted under the ENTRY lever;
    # "bodyclose" = invalidate only on a body close beyond the FVG far edge (suffix fvgbody).
    fvg_invalidations: tuple[str, ...] = ("bodyclose",)
    # W20 (ADR-0015): dolrange filter axis (spec 2.2, corrects W16 mindol) — pool RANGE >=
    # k points, emitted under the FILTER lever as standalone suffixes dr<pts> (prior NY
    # session H-L) / drw<pts> (prior ISO week H-L).
    dol_range_pts: tuple[float, ...] = (10.0,)  # ICT index-futures minimum: 10 pts (40 ticks ES)
    dol_range_pools: tuple[str, ...] = ("day", "week")
    # W11 combo cells (ROUND12_ES, branch fix/w11-combos): the two winning axes
    # combined — confluence window 45/60 (on ES w45 won: PBO 0.003, all killzone CIs
    # clear, exp@0.1R +0.455 CI>0) x the barrier cross (slsweep_tpdol won on ES:
    # PR-AUC 0.595, London/AM CI-lo 0.58/0.56; the cross was previously only emitted
    # at the default w30) — plus min_separation 5 at w45/w60 for denser event sets.
    # Resulting suffixes: w45_slsweep_tpdol, w45_slsweep, w45_tpdol, w60_slsweep_tpdol,
    # w45_sep5, w60_sep5 (all decodable via labels.variant_spec / suffix_for_spec).
    # W15-a1 (docs/plans/W15.md §2) appends the 10 new TP:SL-sweep cells of the 12-cell
    # matrix: tp_r {1.0, 1.5, 2.0} x window {45, 60} x exit {slsweep+fixed-R, slsweep+dol_r}
    # (w45_slsweep and w60_slsweep_tpdol already exist from W11) — suffixes
    # w45_tp10_slsweep, w45_tp15_slsweep, w45_tp10_slsweep_tpdolr, w45_tp15_slsweep_tpdolr,
    # w45_slsweep_tpdolr, w60_tp10_slsweep, w60_tp15_slsweep, w60_slsweep,
    # w60_tp10_slsweep_tpdolr, w60_tp15_slsweep_tpdolr, w60_slsweep_tpdolr.
    # Emitted only when every axis a combo overrides is enabled (labels._variant_specs),
    # so the default all-flags-off run is unchanged: only labels_<symbol>.parquet.
    extra_combos: tuple[VariantCombo, ...] = (
        VariantCombo(window=45, sl_mode="sweep_extreme", tp_mode="dol"),  # w45_slsweep_tpdol
        VariantCombo(window=45, sl_mode="sweep_extreme", tp_mode="R"),  # w45_slsweep ("R" = 2R)
        VariantCombo(window=45, sl_mode="atr", tp_mode="dol"),  # w45_tpdol (SL at 1xATR)
        VariantCombo(window=60, sl_mode="sweep_extreme", tp_mode="dol"),  # w60_slsweep_tpdol
        VariantCombo(window=45, min_separation=5),  # w45_sep5
        VariantCombo(window=60, min_separation=5),  # w60_sep5
        # W15-a1 TP:SL sweep cells (docs/plans/W15.md §2 label matrix, 10 new of 12):
        VariantCombo(
            window=45, tp_r=1.0, sl_mode="sweep_extreme", tp_mode="2R"
        ),  # w45_tp10_slsweep
        VariantCombo(
            window=45, tp_r=1.5, sl_mode="sweep_extreme", tp_mode="2R"
        ),  # w45_tp15_slsweep
        VariantCombo(
            window=45, tp_r=1.0, sl_mode="sweep_extreme", tp_mode="dol_r"
        ),  # w45_tp10_slsweep_tpdolr
        VariantCombo(
            window=45, tp_r=1.5, sl_mode="sweep_extreme", tp_mode="dol_r"
        ),  # w45_tp15_slsweep_tpdolr
        VariantCombo(
            window=45, tp_r=2.0, sl_mode="sweep_extreme", tp_mode="dol_r"
        ),  # w45_slsweep_tpdolr
        VariantCombo(
            window=60, tp_r=1.0, sl_mode="sweep_extreme", tp_mode="2R"
        ),  # w60_tp10_slsweep
        VariantCombo(
            window=60, tp_r=1.5, sl_mode="sweep_extreme", tp_mode="2R"
        ),  # w60_tp15_slsweep
        VariantCombo(window=60, tp_r=2.0, sl_mode="sweep_extreme", tp_mode="2R"),  # w60_slsweep
        VariantCombo(
            window=60, tp_r=1.0, sl_mode="sweep_extreme", tp_mode="dol_r"
        ),  # w60_tp10_slsweep_tpdolr
        VariantCombo(
            window=60, tp_r=1.5, sl_mode="sweep_extreme", tp_mode="dol_r"
        ),  # w60_tp15_slsweep_tpdolr
        VariantCombo(
            window=60, tp_r=2.0, sl_mode="sweep_extreme", tp_mode="dol_r"
        ),  # w60_slsweep_tpdolr
        # W16 idea 3 (ADR-0013): mindol filter cells (opposing-DoL distance at entry >= 2R,
        # suffix token mdol20) on the pre-registered W16 label cells; emitted only when the
        # window + barrier + filter levers are all on (labels._variant_specs).
        VariantCombo(
            window=45, sl_mode="sweep_extreme", tp_mode="dol", min_dol_r=2.0
        ),  # w45_slsweep_tpdol_mdol20
        VariantCombo(
            window=60, sl_mode="sweep_extreme", tp_mode="dol_r", min_dol_r=2.0
        ),  # w60_slsweep_tpdolr_mdol20
        VariantCombo(
            window=60, tp_r=1.5, sl_mode="sweep_extreme", tp_mode="dol_r", min_dol_r=2.0
        ),  # w60_tp15_slsweep_tpdolr_mdol20
        # W20 (ADR-0015, spec 2.2): dolrange cells on the pre-registered W16 label cells —
        # DOL pool RANGE >= 10 pts (prior NY session H-L; ES 1 pt = 4 ticks), suffix token
        # dr10. The pool-range form of the ICT minimum-trade framework (the W16 mindol
        # distance axis failed — this re-tests the correct quantity). Emitted only when
        # the window + barrier + filter levers are all on.
        VariantCombo(
            window=45, sl_mode="sweep_extreme", tp_mode="dol", min_dol_range_pts=10.0
        ),  # w45_slsweep_tpdol_dr10
        VariantCombo(
            window=60, sl_mode="sweep_extreme", tp_mode="dol", min_dol_range_pts=10.0
        ),  # w60_slsweep_tpdol_dr10
    )
    enable_window_variants: bool = False  # write labels_w<w>.parquet for w != default window
    enable_vertical_variants: bool = False  # write labels_v<v>.parquet for v != default vertical
    enable_barrier_variants: bool = False  # write the tp_r x sl_mode x tp_mode cross + label modes
    enable_entry_variants: bool = False  # write labels_entrybar.parquet etc.
    enable_separation_variants: bool = False  # write labels_sep5.parquet etc.
    enable_filter_variants: bool = False  # W16 (ADR-0013): write the mindol filter combos
    # W20 (ADR-0015): the filter lever also emits the dolrange cells (dr<pts>/drw<pts>
    # standalones + the w45/w60_slsweep_tpdol_dr10 extra_combos); the window lever emits
    # the all-day "kzall" set (killzone=None — the kz-control eval arms); the entry lever
    # emits the tick1/ote62/ote79 entry modes and the fvgbody (body-close invalidation) cell.


@dataclass(frozen=True)
class CostConfig:
    """Per-killzone cost model inputs (ROUND11 diagnosis item 2, W9-B; consumed by
    ``sbdrl.eval.costs``).

    The gate's old flat 0.1R understated RTH cost 2-4x and the 03:00 (SB_London)
    killzone 10-30x. The cost model converts a spread in POINTS to R per killzone via
    the measured R size (median ATR at event time, see ``eval.costs.r_size_per_killzone``):
    ``cost_R[kz] = spread_pts(kz) / R_size_pt[kz]``.

    Defaults are realistic SPX CFD values (ROUND11_diagnosis §6, broker reviews
    accessed 2026-12-16): ~0.3 pt spread during RTH (IC Markets ~0.2 / IG ~0.4 peak),
    widening to ~1-3 pt overnight -> 1.5 pt at the 03:00-04:00 SB_London window.
    """

    spread_pts: float = 0.3  # default SPX CFD spread in points (RTH)
    # per-killzone overrides (killzone name -> spread in points); 03:00 (SB_London) widens
    spread_pts_per_killzone: dict[str, float] = field(
        default_factory=lambda: {"SB_London": 1.5, "SB_AM": 0.3, "SB_PM": 0.3}
    )

    def spread_pts_for(self, killzone: str) -> float:
        """Spread in points for a killzone (override if configured, else the default)."""
        return float(self.spread_pts_per_killzone.get(killzone, self.spread_pts))


@dataclass(frozen=True)
class WalkForwardConfig:
    train_size_days: int = 365
    test_size_days: int = 90
    step_days: int = 30
    # Embargo between train_end and test_start. Must cover the label vertical horizon,
    # else train events near the boundary have outcomes computed from test bars.
    # Default = BarrierConfig.vertical_bars (60 bars = 60 one-minute bars).
    embargo_bars: int = BarrierConfig.vertical_bars


@dataclass
class Config:
    paths: Paths = field(default_factory=Paths)
    data: DataConfig = field(default_factory=DataConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    barrier: BarrierConfig = field(default_factory=BarrierConfig)
    confluence: ConfluenceConfig = field(default_factory=ConfluenceConfig)
    variants: VariantsConfig = field(default_factory=VariantsConfig)
    cost: CostConfig = field(default_factory=CostConfig)
    walkforward: WalkForwardConfig = field(default_factory=WalkForwardConfig)
    killzones: dict[str, tuple[int, int]] = field(default_factory=lambda: dict(KILLZONES))
    primary_killzone: str = PRIMARY_KILLZONE


def apply_env_overrides(cfg: Config) -> Config:
    """Per-run overrides from the environment — lets the coordinator flip the label
    variants per Modal run without a code change.

    ``SBDRL_VARIANTS``: unset/``0``/``off`` -> config flags unchanged; ``1``/``all``/``true``
    -> ALL variant axes (window, vertical, barrier, entry, separation, filter — W16 mindol);
    ``windows``/``verticals``/``barrier``/``entry``/``separation``/``filter`` -> only that axis
    (comma-separated combos allowed, e.g. ``windows,barrier``). Applied in
    ``pipeline.run_features_and_labels`` so CLI, Modal and env all funnel through one
    place (the Modal container reads it like any other env var).
    """
    raw = os.environ.get("SBDRL_VARIANTS", "").strip().lower()
    if raw in ("", "0", "false", "off", "none"):
        return cfg
    parts = {p.strip() for p in raw.split(",") if p.strip()}
    all_axes = parts & {"1", "all", "true"}
    axes = parts - {"1", "all", "true"}
    known = {"windows", "verticals", "barrier", "entry", "separation", "filter"}
    axes = axes & known
    if not all_axes and not axes:
        return cfg

    def on(name: str) -> bool:
        return bool(all_axes) or name in axes

    v = cfg.variants
    return replace(
        cfg,
        variants=replace(
            v,
            enable_window_variants=v.enable_window_variants or on("windows"),
            enable_vertical_variants=v.enable_vertical_variants or on("verticals"),
            enable_barrier_variants=v.enable_barrier_variants or on("barrier"),
            enable_entry_variants=v.enable_entry_variants or on("entry"),
            enable_separation_variants=v.enable_separation_variants or on("separation"),
            enable_filter_variants=v.enable_filter_variants or on("filter"),
        ),
    )
