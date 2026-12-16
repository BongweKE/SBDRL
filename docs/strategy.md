# ICT Silver Bullet — strategy (consolidated)

Source: `/home/pro-g/NOTES/Trading/Models/Silver Bullet.md` and `SB according to NotebookLM.md`
(further notes in `Models/From NotebookLM FX/`). This is the canonical statement of what the ML
advisor must detect.

## What it is
A **time-based algorithmic** intraday model built on **liquidity** and **fair value gaps (FVG)**,
that repeats in three fixed 60-minute windows each day.

### Silver Bullet windows (New York local time)
| Session        | NY time      | GMT (winter) |
|----------------|--------------|--------------|
| London Open    | 03:00–04:00  | 08:00–09:00  |
| **NY AM (primary)** | **10:00–11:00** | **15:00–16:00** |
| NY PM          | 14:00–15:00  | 19:00–20:00  |

A setup **forms inside** the window but the trade may **resolve beyond** it — be patient.
Best session: **NY AM (10:00–11:00)** — high volatility, London/NY overlap, equity open 09:30.
Best instruments: NQ / ES index futures, major FX (GBPUSD, EURUSD), XAUUSD. Our data: **SPXUSD**.

## Core mechanics
1. **Mark liquidity** before the window on the 15m chart: nearest **buy-side (BSL)** and
   **sell-side (SSL)** liquidity.
2. At the window open, wait for a **liquidity sweep** (price takes one side's stops) and a
   **Market Structure Shift (MSS)** on a lower timeframe (1m/3m) toward the next **Draw on
   Liquidity (DoL)**.
3. After the MSS, a **Fair Value Gap (FVG)** is left behind. Price often returns into the FVG —
   that is the **entry**.
4. **SL** above/below the sweep extreme (the FVG-candle high/low); **TP** at the opposing DoL.
   Minimum expectancy: 10 pts / 40 ticks (ES), 20 pts / 80 ticks (NQ), 15 pips (FX).

### Key concepts
- **FVG**: 3-candle imbalance. Bullish FVG when `Low[i] > High[i-2]` (gap between wick of 1st and
  wick of 3rd); zone = `[High[i-2], Low[i]]`. Bearish mirrored. Market revisits imbalances.
- **MSS**: close breaks a short-term swing high/low against the trend, with **displacement**
  (strong, fast move) — often leaves an FVG / order block.
- **Liquidity**: buy stops above highs (BSL), sell stops below lows (SSL). Sweep = wick beyond a
  pool with close back inside.
- **Draw on Liquidity (DoL)**: prev day/session/week high-low, week opening gaps, equal
  highs/lows, HTF FVGs.
- **Premium/Discount**: trade only in discount for longs, premium for shorts (PD arrays:
  breaker, mitigation block, inversion FVG).

## How we operationalize it (→ features/labels) — see ADR-0009 for the full spec
- **Killzones** → binary flags `SB_London/SB_AM/SB_PM`, `In_SB_Window` (NY time, DST-safe).
- **Detectors** (`src/sbdrl/features/ict.py`, all causal — pivots confirmed only at
  `i+swing_n`, order blocks flagged via `shift(1)`, HTF via shifted `merge_asof`):
  FVG, swing pivots, trend-aware MSS (BOS/CHoCH state machine), liquidity sweeps vs prev-day
  pools, order blocks, and draw-on-liquidity levels (`dol_buy/dol_sell` = min/max of
  prev-day / prev-week / current-session H-L beyond price).
- **Confluence event** (`src/sbdrl/labels.py`, `ConfluenceConfig` in config.py): strict
  causal order **sweep → MSS → FVG**, all inside the killzone and within `window` bars
  (default 30). The event is anchored at the FVG bar; the **entry is the first retrace into
  the FVG** within `retrace_bars` bars (fill rule: `min(Close, fvg_top)` bull /
  `max(Close, fvg_bot)` bear — zone edge when the bar closes outside the gap);
  `entry_mode="fvg_bar"` keeps the old FVG-bar-close entry.
- **Label** = triple-barrier outcome from the entry bar (post-entry bars only): default
  **TP = 2R, SL = 1×ATR, vertical = 60 bars**; variants `sl_mode="sweep_extreme"` (SL beyond
  the swept extreme) and `tp_mode="dol"` (TP at the opposing DoL) behind config flags, with
  `sl_source`/`tp_source` recorded per label. MFE/MAE in R recorded.
  **W9-B (ROUND11 items 1–2, `fix/w9-labels`)**: label target modes `label_mode` ∈
  {`hit` (default barrier outcome), `sign_ret_R` (sign of realized `ret_R`; vertical events
  use the realized close return at the horizon), `mfe_sign` (sign of MFE if |MFE| > |MAE|
  else 0)}; the ICT **min-move filter** `min_move_atr` (default 0 = off) dropping events
  with |entry − sweep extreme| < min_move_atr·ATR (ICT's own minimum is 10 pts ES ≈ 4×R at
  the AM ATR); and the **per-killzone cost model** (`eval/costs.py` + `CostConfig`): R size
  = median ATR at event time per killzone, `cost_R = spread_pts(kz) / R_size` (0.3 pt RTH,
  1.5 pt at the 03:00 SB_London window), accepted as per-event costs by
  `cost_sweep`/`apply_cost_R`; the features-run summary carries the per-killzone
  `cost_model`.
- **Walk-forward** carries an **embargo** between `train_end` and `test_start` equal to the
  label vertical horizon (`WalkForwardConfig.embargo_bars = 60` one-minute bars), so train
  events near the boundary never have outcomes computed from test bars.
- **Week-5 feature layer** (`src/sbdrl/features/ict_ext.py`, ROUND6 diagnosis item 3 — all causal,
  known-answer + future-mutation tested; see docs/features.md §7):
  - **DoL map** beyond prev-day H/L: prev-ISO-week H/L, current-session H/L, equal-H/L clusters
    (within 0.1·ATR), HTF FVG levels → `dist_dol_R = (nearest opposing DoL − entry)/ATR`,
    `has_dol_within_2R` (TP feasibility at 2R).
  - **Premium/discount**: `pd_pos = (close − range_low)/(range_high − range_low)` vs 0.5 over
    the session / NY-day / rolling range (longs only in discount, `pd_pos < 0.5`).
  - **FVG metrics**: size/ATR, age in bars, mitigated flag, bars-to-retrace (the ICT entry).
  - **MSS displacement**: `(close_at_mss − broken_swing)/ATR` + count of causal displacement bars
    after the MSS; events also carry `bars_sweep_to_mss` / `bars_mss_to_fvg`.
  - **Sweep quality**: wick beyond pool / ATR, close-back-inside / ATR, `both_sides_swept` in the
    window.
  - **HTF alignment**: 15m/1h/4h close slopes in ATR, alignment flags, `bars_since_kz_open`,
    `atr_pctile_20d` (vol regime).
  - **Event/label variant matrix** (ROUND7 week-6 + ROUND8 week-7 + **W9-B `fix/w9-labels`**,
    `VariantsConfig`; off by default): one features run writes the default
    `labels.parquet` (window 30 × vertical 60, retrace entry, hit label — unchanged) plus,
    when enabled via `sbdrl features --variants` (all axes), Modal `--job features
    --variants`, or env `SBDRL_VARIANTS`: `labels_w{45,60,90}.parquet` (windows),
    `labels_v{30,20}.parquet` (horizons), `labels_w45_v30.parquet` (combo),
    `labels_SB_{London,AM,PM}.parquet` (per-killzone, window 45), the W9-B **barrier cross**
    `labels_tp{15,30}_slsweep_tpdol....parquet` (tp_r 1.5/3.0 × sl sweep_extreme × tp dol),
    **label modes** `labels_labret/labmfe.parquet`, **entry** `labels_entrybar.parquet`
    (FVG-bar/next-bar close) and **separation** `labels_sep5.parquet` — files are
    `labels_<symbol>_<suffix>.parquet` with a decodable suffix (`labels.variant_spec`).
    Denser per-fold event sets are the point: ROUND7 found only 35–56 train events per fold
    (858 events / 145 folds), which made the GBM a constant predictor.

## Caution (from research, docs/research/inbox/ml-research.md §1)
Standalone FVG win rate on 1-min data collapses toward ~50% after costs — **the confluence
(sweep+MSS+FVG+killzone+DoL) is the hypothesis**, not the FVG alone. Set realistic targets and
evaluate per-killzone.
