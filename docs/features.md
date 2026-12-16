# Features

All features are computed on **closed bars only** — no lookahead, enforced by
future-mutation tests (`tests/test_features.py::test_future_mutation_no_lookahead_all_features`:
mutate all bars after `T`, every feature at bars `<= T` must be bit-identical).

## Causality contract (ADR-0009)
- Swing pivots are **causal**: `detect_swings` computes the centered fractal pivot at bar
  `i` but returns it `shift(swing_n)` — a pivot at bar `i` is only *confirmed* (and usable) at
  `t >= i + swing_n`. `detect_mss` ffills only these confirmed pivots.
- Order blocks are flagged at the **displacement bar** via `shift(1)` — never `shift(-1)`.
- HTF context uses `resample(closed='left', label='left').shift(1)` then **`merge_asof`**
  (backward) onto the 1-min index, so HTF columns are populated on ~100% of bars (the old
  exact-index `join` left them ~93–99% NaN). HTF bins with no underlying bars (overnight /
  weekend gaps) are dropped before the merge.
- FFD (`frac_ret`) uses `np.convolve(series, w)` — weights `w[0]=1` on the **current** bar,
  decaying into the past — with the order `d` **pinned** in config (`fracdiff_d=0.4`), no
  full-sample ADF grid search. (The old code convolved with `w[::-1]`, i.e. time-mirrored.)

## Groups (src/sbdrl/features/)
1. **Temporal / killzones** (`data/sessions.py`): `SB_London/SB_AM/SB_PM`, `In_SB_Window`,
   `Session_Asian/London/NY`, `Time_sin/cos`, `Minute_of_day`, `Day_of_week`, `Is_Monday/Friday`.
2. **News** (`data/news.py`): `News_Impact`, `News_High_Impact`. **Known dead**: all 108
   events in `news.csv` are stamped 08:30 NY and only NFP/CPI/PPI appear, so the
   08:15–09:00 window never overlaps a killzone → both columns are constant 0 on every
   confluence event. Scheduling fix (per-event real release times, FOMC 14:00, scheduled-event
   features) is a later task (ROUND5 P0-6); do not read edge from these columns.
3. **ICT / SMC detectors** (`features/ict.py):
   - `fvg_bull/bear` + zone bounds + `fvg_size` — 3-candle imbalance (vectorised).
   - `swing_high/swing_low` — causal confirmed fractal pivots (see causality contract).
   - `MSS_up/MSS_down/MSS` + `BOS_up/BOS_down` + `trend` — trend state machine from the last two
     confirmed pivot pairs (HH+HL → +1, LL+LH → −1, carried forward); MSS = **counter-trend**
     break with displacement > k·ATR (CHoCH), BOS = with-trend break. Raw pivot breaks without
     trend state over-fire and dilute the confluence (ROUND5 P0-5).
   - `sweep_BSL/sweep_SSL` — wick beyond the prev-day pool, close back inside.
   - `OB_bull/OB_bear` — last opposite candle before a strong displacement, flagged causally.
   - `dol_buy/dol_sell` — opposing draw-on-liquidity levels: min/max of prev-day, prev-ISO-week
     and current-session H/L strictly beyond price (TP-at-DoL label variant), enriched with
     equal-H/L clusters and HTF FVG levels in §7 (`add_dol_map`).
4. **Microstructure** (`features/microstructure.py`): `ATR`, `range`, `range_atr_ratio`, `body`,
   `body_ratio`, `upper/lower_wick`, `wick_ratio`, `ret_1/5/15/60`, `vol_20/60`, `roll_spread`.
   **Volume block gated OFF** (`FeatureConfig.enable_volume_features=False`): `illiq_amihud`,
   `ofi`, `vwap_dev` are NaN on every bar of h0d4r1/SPX (CFD `Volume=0`) — dead columns; flip
   the flag on only with a volume-bearing source (e.g. ES futures).
5. **HTF context** (`features/temporal.py`): for 15m/1h/4h/1D — `htf_<tf>_open/high/low/close`,
   `htf_<tf>_ret` (merge_asof on shifted closed HTF bars, ~100% populated, lookahead-safe).
6. **Fractional differentiation** (`features/temporal.py`): `frac_ret` (fixed-weight FFD, causal
   orientation, `d` pinned by config), `frac_d`.

## Confluence event (label trigger) — ADR-0009
`labels.find_confluence_events` with `ConfluenceConfig` (config.py, single source of truth —
the old 30-vs-60 `window` drift between `pipeline.py` and `cli.py` is gone):
- strict causal order **`idx_sweep < idx_mss < idx_fvg`**, all inside the killzone and within
  `window` bars (default 30; ICT setups complete in minutes → 15–30);
- bull (+1): `sweep_SSL` → `MSS_up` → `fvg_bull`; bear (−1): `sweep_BSL` → `MSS_down` → `fvg_bear`;
- **entry on retrace into the FVG** (`entry_mode="fvg_retrace"`, default): first bar `j` within
  `retrace_bars` (default 10) after the FVG bar whose wick enters the zone
  (`Low[j] <= top` bull / `High[j] >= bot` bear); fill = `min(Close[j], top)` bull
  (zone edge if the bar closed above), `max(Close[j], bot)` bear. `entry_mode="fvg_bar"` keeps
  the old FVG-bar-close entry. Events are indexed at the **entry** time and carry
  `sweep_time/mss_time/fvg_time/entry_price/killzone`.
- `min_separation` (default 10) keeps the first event of a cluster.

## Labels (`labels.py`)
Triple barrier from the entry bar (only bars strictly after entry): default **TP = 2R**,
**SL = 1×ATR**, vertical = `BarrierConfig.vertical_bars` = 60 bars. Variants behind config
flags: `sl_mode="sweep_extreme"` (SL beyond the swept extreme) and `tp_mode="dol"` (TP at the
opposing DoL, `2R_fallback` when no DoL on that side). Labels record `ret_R` (trade-signed),
`mfe_R/mae_R`, `bars_held`, `entry_price`, `killzone`, `sl_source`, `tp_source`.
**Event-scarcity label variants** (ROUND7 week-6, extended ROUND8 week-7):
`labels.label_variant_sets` emits multiple label sets in one features run — the default
`labels.parquet` plus, when `VariantsConfig.enable_*_variants` are on, `labels_w45/w60.parquet`
(confluence windows 45/60), `labels_v30/v20.parquet` (same window-30 events at vertical horizon
30/20), `labels_w45_v30.parquet` (window 45 × horizon 30 combo) and `labels_SB_{London,AM,PM}`
`.parquet` (per-killzone events at window 45) — see §7 below.

## Training features
`train.select_feature_cols` drops **exact-name** price levels (`Open/High/Low/Close/Volume/ATR`,
swing/fvg-zone/pool/DoL levels, `htf_*_open/high/low/close`) — the old substring drop `"atr"`
also killed `range_atr_ratio`, which now survives.

## 7. Week-5 ICT feature layer (`features/ict_ext.py`, ROUND6 diagnosis item 3)

All groups are causal (closed bars `<= t` only) and covered by known-answer tests plus a
future-mutation leak test over the whole `pipeline.build_features`
(`tests/test_features.py::test_future_mutation_no_lookahead_week5_layer`: mutate all bars after
`T`, every feature at bars `<= T` bit-identical).

1. **DoL map beyond prev-day H/L** (`add_dol_map`): buy/sell-side candidates = prev-NY-day H/L,
   prev-ISO-week H/L, current-session H/L (as before), **plus** equal-high/equal-low clusters
   (confirmed swing pivots within `dol_equal_tol_atr * ATR` = 0.1·ATR of each other inside
   `dol_equal_lookback` = 50 bars) and **HTF FVG levels** (FVG zones of the last
   `htf_fvg_lookback` = 2 closed 4h/1D bars, pulled with a backward asof on the shifted HTF
   frame). Emits the enriched `dol_buy`/`dol_sell` levels (same names → still dropped by exact-name
   `DROP_COLS`) plus scale-free: `dist_dol_buy_R`, `dist_dol_sell_R`, `dist_dol_R` =
   (nearest opposing DoL − close)/ATR (R = ATR under the default SL=1×ATR),
   `has_dol_within_2R` (TP feasibility under the 2R label), `eq_high/low_count`,
   `dist_eq_high/low_atr`, `htf_fvg_dist_buy/sell_atr`.
2. **Premium/discount** (`add_premium_discount`): `pd_pos = (close − range_low)/(range_high −
   range_low)` vs 0.5 over the current-session range (`pd_pos`), the NY-day range
   (`pd_pos_day`) and a rolling 20-bar range (`pd_pos_roll`); `pd_premium`/`pd_discount` flags
   (ICT: longs only in discount). Degenerate ranges → 0.5.
3. **FVG metrics** (`add_fvg_metrics`): per direction and for the most recent FVG of either
   kind — `fvg_size_atr`, `fvg_age` (bars since formation, capped at `fvg_max_age` = 200),
   `fvg_mitigated` (wick retraced into the zone since formation), `fvg_bars_to_return` (bars from
   formation to the first retrace — the true ICT entry). Vectorised via groupby-cummin/cummax
   over the segment since the FVG bar.
4. **MSS displacement** (`add_mss_features`): `mss_disp_atr` = (close_at_mss − broken_swing)/ATR
   (broken swing = last *confirmed* swing pivot), carried forward; `bars_since_mss`,
   `n_disp_bars_since_mss` (count of bars after the MSS with body > k·ATR — the causal
   displacement bars), `mss_dir`. Events additionally record `bars_sweep_to_mss` /
   `bars_mss_to_fvg` (`labels.find_confluence_events`).
5. **Sweep quality** (`add_sweep_features`): `sweep_wick_atr` (wick beyond the pool / ATR),
   `sweep_close_back_atr` (close-back-inside / ATR), carried `last_sweep_*`, and
   `both_sides_swept` (BSL & SSL both swept within `sweep_window` = 30 bars).
6. **HTF alignment + time + vol regime** (`add_htf_alignment`): `slope_<tf>_atr` = (htf close −
   htf close k HTF-bars ago)/ATR for 15m (k=4), 1h (k=12), 4h (k=6) — the HTF columns are
   populated ~100% after the `merge_asof` fix; `align_15m_1h`, `align_15m_1h_4h` ∈ {−1,0,+1},
   `htf_trend_1h`; `bars_since_kz_open` (bars since the current killzone's opening bar, NaN
   outside); `atr_pctile_20d` = percentile of the last *completed* session's mean ATR within the
   prior 20 sessions (daily frame — no same-day lookahead).

**Event-scarcity variants** (ROUND6 item 4, extended ROUND7 week-6 + ROUND8 week-7 —
`VariantsConfig` in config.py): every features run always writes the default
`labels.parquet` at (`ConfluenceConfig.window` = 30, `BarrierConfig.vertical_bars` = 60).
When the variant flags are on, the SAME run additionally writes, via
`labels.label_variant_sets` (suffixes decoded by `labels.variant_suffix_meta`):
- `labels_w<w>.parquet` per extra confluence window `w` in
  `VariantsConfig.windows = (30, 45, 60)` → `labels_w45.parquet` / `labels_w60.parquet`
  (window 45/60 events, labeled at the default vertical 60);
- `labels_v<v>.parquet` per extra barrier horizon `v` in `VariantsConfig.verticals = (60, 30, 20)`
  → `labels_v30.parquet` / `labels_v20.parquet` (the DEFAULT window-30 events relabeled at
  horizon 30/20 — same events, shorter vertical barrier);
- `labels_w<w>_v<v>.parquet` per (window, horizon) pair in `VariantsConfig.combos = ((45, 30),)`
  → `labels_w45_v30.parquet` (the window-45 events at horizon 30 — the densest combo),
  emitted when BOTH enable flags are on and both values are in `windows` / `verticals`;
- `labels_SB_<killzone>.parquet` per killzone (`SB_London` / `SB_AM` / `SB_PM`) — the events at
  `VariantsConfig.killzone_window = 45` FILTERED to that killzone, labeled at the default
  vertical barrier (ROUND8 week-7: per-killzone label files so per-killzone models train
  from one features run). Emitted when the window lever is on.

Defaults keep current behaviour: `enable_window_variants = enable_vertical_variants = False`,
so only window 30 + vertical 60 are written (`labels.parquet` = w30/v60, unchanged contract
for `train.py`). Flip per run via `sbdrl features --variants` (both), Modal
`modal run modal_app/app.py --job features --variants`, or env
`SBDRL_VARIANTS=1|all|windows|verticals` (`config.apply_env_overrides`, applied inside
`pipeline.run_features_and_labels`). The summary gains `window_variants` / `vertical_variants`
/ `combo_variants` / `killzone_variants` with per-variant `n_events`, `direction_counts`,
`label_distribution`, `events_per_killzone`, config echo (`confluence_window`,
`vertical_bars`) and the output `file` name, plus a flat `label_files` {file: n_events} map.
(`ConfluenceConfig.window_variants` / `enable_window_variants` remain as a legacy alias for
the window lever.) Causality is unchanged — variant sets use the same
`find_confluence_events` + `triple_barrier_label` (post-entry bars only; per-killzone sets
only filter the event rows) and are covered by the future-mutation leak test over
`label_variant_sets`. The train-window lever (365→180d etc.) belongs to `train.py` (other
workstream).

**Volume block stays gated OFF** (`FeatureConfig.enable_volume_features=False`, SPX CFD
`Volume=0`); `dol_buy/dol_sell/swing_high/swing_low` keep their exact names so
`train.DROP_COLS` drops them as price levels.

## Engineering notes
- Detectors are pure functions of OHLCV, unit-tested with known answers + future-mutation
  leak tests; feature matrix cached to `data/processed/features.parquet`.
- SHAP (week 3+) verifies features behave as ICT theory says; drop features that only help
  in-sample (week 5 overfitting audit).
