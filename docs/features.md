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
   confluence event. Do not read edge from these columns. The W40 `news_` group
   (`features/news.py`, `FEATURE_GROUPS["news_"]`) and the W46 `news2_` group (§11) are the
   causal schedule/occurrence/surprise layers on top; the shipped-calendar gaps (no 14:00
   FOMC, nothing after 2023) are fixed by the W46 extended calendar (ADR-0018, §11).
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
   **Volume block gated OFF** (`FeatureConfig.enable_volume_features=False` / `"auto"`):
   `illiq_amihud`, `ofi`, `vwap_dev` are NaN on every bar of h0d4r1/SPX (CFD `Volume=0`) — dead
   columns; flip the flag on only with a volume-bearing source (e.g. ES futures).
   **W15-a4 additions** (all causal, ADR-0009 contract): always on — `vwap_session_dev_atr`
   (session-anchored VWAP distance in ATR units; volume-weighted session VWAP with a
   typical-price fallback when Volume=0; resets at each session open via
   `session_segments`), `parkinson_vol_20` / `gk_vol_20` (Parkinson + Garman-Klass range vol),
   `ret_skew_60` / `ret_kurt_60`; volume block only (auto-skipped when Volume=0) —
   `poc_dist_atr` (session volume-profile POC distance, 0.25-pt buckets, causal argmax),
   `vol_pctile_session` (expanding rank of bar volume within its session), `ofi_slope_20`
   (OLS slope of `ofi`/20 bars), `signed_vol_20` (Σ sign(ret_1)·vol / Σ vol over 20 bars).
5. **HTF context** (`features/temporal.py`): for 15m/1h/4h/1D — `htf_<tf>_open/high/low/close`,
   `htf_<tf>_ret` (merge_asof on shifted closed HTF bars, ~100% populated, lookahead-safe).
   **W15-a4**: `add_overnight_features` adds `prev_sess_high/low/close` (previous *completed*
   session via segment-shift; raw levels → `train.DROP_COLS`) and the ATR-normalized
   `overnight_range_atr`, `gap_open_atr`, `dist_onh_atr`, `dist_onl_atr`.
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
flags: `sl_mode="sweep_extreme"` (SL beyond the swept extreme) and `tp_mode` — `"dol"` (TP at
the opposing DoL, `2R_fallback` when no DoL on that side) and **W15-a1 `"dol_r"`** (`"dol_cap"`
alias; TP at the DoL **capped at `tp_r·R`**, `tp_source="dol_r"` with `ret_R = tp_r` exactly
when the cap binds, else `"dol"` with `ret_R = dist/risk`; suffix token `tpdolr`). Labels
record `ret_R` (trade-signed), `mfe_R/mae_R`, `bars_held`, `entry_price`, `killzone`,
`sl_source`, `tp_source`.

**W9-B additions (ROUND11 diagnosis items 1–2, branch `fix/w9-labels`):**
- **Label target modes** (`BarrierConfig.label_mode`, default `"hit"` = the triple-barrier
  outcome 1/−1/0): `"sign_ret_R"` = sign of the realized `ret_R` — barrier events keep
  sign(ret_R), vertical-barrier (flat) events use the realized close return at the horizon
  (`ret_R = (close[horizon] − entry)/risk·dir`); `"mfe_sign"` = sign(MFE) when |MFE|>|MAE|
  else 0. Per-mode counts land in the summary under `label_mode_counts`.
- **ICT min-move filter** (`ConfluenceConfig.min_move_atr`, default **0 = off**): events
  with `|entry − sweep extreme| < min_move_atr · ATR(entry)` are dropped in
  `find_confluence_events` (needs the `ATR` column when > 0). ICT's own minimum is
  10 pts ES ≈ 4×R at the AM ATR — off by default so the current event set is unchanged.
- **Event/label variant matrix** (ROUND7 week-6, ROUND8 week-7, extended W9-B; **W11
  `fix/w11-combos` adds the default `extra_combos`**): `labels.label_variant_sets` emits
  the whole matrix in ONE features run — the default `labels.parquet` (w30 × v60, retrace
  entry, hit label — **unchanged contract**) plus, when the `VariantsConfig.enable_*_variants`
  flags are on: window axis `labels_w{45,60,90}.parquet`, vertical axis
  `labels_v{30,20}.parquet`, legacy `labels_w45_v30.parquet` combo, per-killzone
  `labels_SB_{London,AM,PM}.parquet` (window 45), the **barrier cross**
  `tp_r {1.5,3.0} × sl_mode {sweep_extreme} × tp_mode {dol}` (11 cells:
  `labels_tp15/tp30/slsweep/tpdol/tp15_slsweep/…/slsweep_tpdol.parquet`), label modes
  `labels_labret/labmfe.parquet`, entry `labels_entrybar.parquet` (FVG-bar close = next-bar
  entry), separation `labels_sep5.parquet`, and the W11 compound cells
  `labels_w45_slsweep_tpdol/w45_slsweep/w45_tpdol/w60_slsweep_tpdol/w45_sep5/w60_sep5.parquet`
  (window × barrier cross at w45/w60 + sep5 at w45/w60 — the two ROUND12 winning axes
  combined; see §7). Files are `labels_<symbol>_<suffix>.parquet`
  with a decodable suffix (`labels.variant_spec` / `suffix_for_spec`; legacy
  `variant_suffix_meta` still returns the 3-tuple) — see §7 below.
- **W20 variant axes (ADR-0015, owner spec 2026-12-17; all off by default)**: `kzall`
  (all-day, killzone=None — the `--job kz-control` eval arms; window lever),
  `dr<pts>`/`drw<pts>` (`min_dol_range_pts`, day/week pool; filter lever, plus the
  `w45_slsweep_tpdol_dr10` / `w60_slsweep_tpdol_dr10` extra_combos), entry modes
  `etick1` (`tick1`: limit at FVG edge + 1·`tick_size_pts` toward price) and
  `ote62`/`ote705`/`ote79` (fib retracement of the displacement swing, OTE window
  08:30-11:00 NY masks events outside), and `fvgbody`/`fvgwick`
  (`fvg_invalidate="bodyclose"` — invalidate only on a body close beyond the FVG far
  edge; `"wick"` on any wick). Entry modes and invalidation ride the entry lever.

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
   **W20 (ADR-0015, spec 2.2)** also emits the DOL **pool range** columns `dol_range_day_pts`
   (prior NY session High−Low, in price points) and `dol_range_week_pts` (prior ISO week High−Low),
   both via `shift(1)` on the daily/weekly period frame — completed periods only, so a bar at
   `t` never sees the current session/week. These feed the `dolrange` label filter
   (`ConfluenceConfig.min_dol_range_pts`): the ICT minimum-trade framework is the pool's RANGE
   (≥ 10 pts / 40 ticks on index futures, ES 1 pt = 4 ticks), not the entry-to-DoL distance.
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

**Event/label variant matrix** (ROUND6 item 4, ROUND7 week-6, ROUND8 week-7, **W9-B
`fix/w9-labels`** — `VariantsConfig` in config.py): every features run always writes the
default `labels.parquet` at (`ConfluenceConfig.window` = 30, `BarrierConfig.vertical_bars`
= 60, entry `fvg_retrace`, `min_separation` 10, barrier tp_r=2.0 / sl `atr` / tp `2R`,
label `hit`, `min_move_atr` 0 — **unchanged contract for `train.py`**). When the variant
flags are on, the SAME run additionally writes, via `labels.label_variant_sets`, files
named `labels_<symbol>_<suffix>.parquet` with a decodable suffix
(`labels.variant_spec` / `labels.suffix_for_spec`; token grammar
`w<w> v<v> tp<r*10> slsweep|slatr tpdol|tpdolr|tpr labhit|labret|labmfe entrybar|entryretrace sep<n>`,
standalone `SB_<killzone>`; legacy `labels.variant_suffix_meta` still returns the
3-tuple `(window, vertical, killzone)`):
- `labels_w<w>.parquet` per extra confluence window `w` in
  `VariantsConfig.windows = (30, 45, 60, 90)` → `labels_w45/w60/w90.parquet`
  (labeled at the default vertical 60);
- `labels_v<v>.parquet` per extra barrier horizon `v` in `VariantsConfig.verticals = (60, 30, 20)`
  → `labels_v30.parquet` / `labels_v20.parquet` (the DEFAULT window-30 events relabeled at
  horizon 30/20 — same events, shorter vertical barrier);
- `labels_w<w>_v<v>.parquet` per (window, horizon) pair in `VariantsConfig.combos = ((45, 30),)`
  → `labels_w45_v30.parquet` (the window-45 events at horizon 30 — the densest combo),
  emitted when BOTH the window and vertical levers are on and both values are in
  `windows` / `verticals`;
- `labels_SB_<killzone>.parquet` per killzone (`SB_London` / `SB_AM` / `SB_PM`) — the events at
  `VariantsConfig.killzone_window = 45` FILTERED to that killzone, labeled at the default
  vertical barrier (ROUND8 week-7: per-killzone label files so per-killzone models train
  from one features run). Emitted when the window lever is on;
- **W9-B barrier cross**: when `enable_barrier_variants` is on, the full cross
  `tp_rs = (1.0, 1.5, 2.0, 3.0)` × `sl_modes = ("atr", "sweep_extreme")` ×
  `tp_modes = ("2R", "dol", "dol_r")` at the default window/vertical/entry/separation
  (minus the default cell) → 23 cells: `labels_tp10/tp15/tp30/slsweep/tpdol/tpdolr/
  slsweep_tpdolr/tp10_slsweep/…/tp30_slsweep_tpdolr.parquet` (W15-a1 adds the `tp10` and
  `tpdolr` cells);
- **W9-B label modes**: per non-default `label_modes = ("hit", "sign_ret_R", "mfe_sign")` →
  `labels_labret.parquet` / `labels_labmfe.parquet` (same default events, different label
  target; per-mode counts in the summary under `label_mode_counts`);
- **W9-B entry axis**: per non-default `entry_modes = ("fvg_retrace", "fvg_bar")` →
  `labels_entrybar.parquet` (entry at the FVG-bar close — the "next-bar-close" alternative
  to the retrace fill);
- **W9-B separation axis**: per non-default `min_separations = (10, 5)` →
  `labels_sep5.parquet`;
- **`extra_combos` (`VariantCombo`)** — arbitrary compound cells. **W11 defaults
  (`fix/w11-combos`, ROUND12_ES)**: the two winning axes combined —
  `VariantCombo(window=45, sl_mode="sweep_extreme", tp_mode="dol")` →
  `labels_w45_slsweep_tpdol.parquet`, `(window=45, sl_mode="sweep_extreme",
  tp_mode="R")` ("R" = the default fixed-R TP "2R", normalized by
  `VariantCombo.__post_init__`) → `labels_w45_slsweep.parquet`,
  `(window=45, sl_mode="atr", tp_mode="dol")` → `labels_w45_tpdol.parquet`,
  `(window=60, sl_mode="sweep_extreme", tp_mode="dol")` →
  `labels_w60_slsweep_tpdol.parquet`, plus `(window=45, min_separation=5)` →
  `labels_w45_sep5.parquet` and `(window=60, min_separation=5)` →
  `labels_w60_sep5.parquet`. **W15-a1** appends the 11 new TP:SL-sweep cells of the 12-cell
  matrix `tp_r {1.0,1.5,2.0} × window {45,60} × exit {slsweep+fixed-R, slsweep+dol_r}`
  (`labels_w45_tp10_slsweep/w45_tp15_slsweep/w45_tp10_slsweep_tpdolr/w45_tp15_slsweep_tpdolr/
  w45_slsweep_tpdolr/w60_tp10_slsweep/w60_tp15_slsweep/w60_slsweep/w60_tp10_slsweep_tpdolr/
  w60_tp15_slsweep_tpdolr/w60_slsweep_tpdolr.parquet`; `w45_slsweep` already existed).
  A combo is emitted only when **every axis it overrides**
  (value ≠ config default) has its `enable_*_variants` lever on
  (`labels._combo_axis_families` / `_variant_specs`), so `sbdrl features --variants`
  or `SBDRL_VARIANTS=all` emits all of them, while the default all-flags-off run emits
  none (the `labels_<symbol>.parquet` contract stays byte-compatible).

Defaults keep current behaviour: all `enable_*` flags False, so only window 30 + vertical 60
are written (the W11 default combos included in `extra_combos` are NOT emitted then). Flip
per run via `sbdrl features --variants` (ALL axes), Modal
`modal run modal_app/app.py --job features --variants` (+ `SBDRL_VARIANTS=all` for the W9-B/W11
axes beyond window/vertical), or env `SBDRL_VARIANTS`
(`1|all` = all axes; `windows|verticals|barrier|entry|separation`, comma-separated combos —
`config.apply_env_overrides`, applied inside `pipeline.run_features_and_labels`). The
summary gains `window_variants` / `vertical_variants` / `combo_variants` (any cell overriding
≥ 2 axes — legacy `w45_v30` and the W11 `w45_slsweep_tpdol` / `w45_sep5` cells) /
`killzone_variants` / `barrier_variants` / `label_mode_variants` / `entry_variants` /
`separation_variants` (per-variant `n_events`, `direction_counts`, `label_distribution`,
`events_per_killzone`, full spec echo `confluence_window`/`vertical_bars`/`entry_mode`/
`min_separation`/`tp_r`/`sl_mode`/`tp_mode`/`label_mode`/`killzone`, and the output `file`),
plus a flat `label_files` {file: n_events} map, `label_mode_counts` {mode: distribution},
a `variants_config` echo (now incl. `extra_combos`) and a per-killzone **`cost_model`**
(W9-B: R size = median ATR at event time, `spread_pts` from `CostConfig` — 0.3 pt RTH /
1.5 pt at 03:00 SB_London — and `cost_R = spread_pts / r_size_pt`, computed by
`eval.costs.cost_model_per_killzone`).
(`ConfluenceConfig.window_variants` / `enable_window_variants` remain as a legacy alias for
the window lever.) Causality is unchanged — every variant set uses the same
`find_confluence_events` + `triple_barrier_label` (event uses only bars ≤ entry, incl. the
min-move filter's ATR/sweep extreme; barriers only post-entry bars; per-killzone sets
only filter event rows; combo sets only re-run detection/labeling at their overridden
window/separation and barriers at their overridden tp/sl) and is covered by the
future-mutation leak test over ALL emitted suffixes (54 with the W11 + W15-a1 combos) plus a
synthetic end-to-end leak test over `run_features_and_labels` (54 files, base vs
post-T-mutated, T chosen so even the v60 horizon is pre-cut). The train-window lever
(365→180d etc.) belongs to `train.py` (other workstream).

**Volume block stays gated OFF** (`FeatureConfig.enable_volume_features=False`, SPX CFD
`Volume=0`); `dol_buy/dol_sell/swing_high/swing_low` keep their exact names so
`train.DROP_COLS` drops them as price levels.

## 8. HTF/session reference features (`features/htf.py`, W16 idea 2 — ADR-0013)

Wired in `pipeline.build_features` right after `add_overnight_features`, behind
`FeatureConfig.enable_htf_ref_features` (default ON; the features on/off arm is the
train-side `--extra-drop-cols htf_` prefix drop in `select_feature_cols`, so features and
train-days are never confounded — W15c lesson). Complements (does not duplicate)
`add_htf_context` / `add_overnight_features` / `add_dol_map`: the missing pieces of the
ICT draw-on-liquidity hierarchy. All emitted columns carry the `htf_` prefix; raw price
LEVELS (`htf_sess_{open,high,low}_{1,2,3}`, `htf_week_open`, `htf_prev3w_high/low`,
`htf_month_open`) go to `train.DROP_COLS`; only the scale-free `*_atr` distances survive
`select_feature_cols`.

- **Last-3-sessions OHLC**: session segment ids from `microstructure.session_segments`
  (flags of the bar's OWN time -> causal), segment aggregates `shift(k)`-ed on the session
  frame for k = 1..3 (COMPLETED sessions only) -> `htf_dist_sess_{open,high,low}_{k}_atr`,
  plus `htf_range_3sess_atr` = (max high − min low over the last 3 completed sessions)/ATR.
- **Weekly frame** (ISO week of the NY date): `htf_dist_week_open_atr` (raw `htf_week_open`,
  last completed week's open) and previous-3-weeks extremes `htf_dist_w3_{high,low}_atr`
  (rolling(3) max/min over the shifted weekly frame) with raw `htf_prev3w_high/low`.
- **Monthly frame** (NY month): `htf_dist_month_open_atr` (raw `htf_month_open`).

Week/month boundaries are computed in America/New_York via the IANA tz (ADR-0003) —
DST-aware known-answer tests pin the 2024-03-10 spring-forward (NY midnight = 04:00 UTC)
and 2024-11-03 fall-back (05:00 UTC) week flips. Nothing in this module uses volume, so the
SPX CFD `Volume=0` case is unaffected (the volume-gated microstructure block auto-skips
there). All groups are covered by future-mutation leak tests through
`pipeline.build_features` (volume on and off) plus known answers at session/week/month
boundaries (`tests/test_features.py`, W16 block).

## 9. OTE / session / dealing-range features (`features/ote.py`, W41)

New ablatable groups registered in `FEATURE_GROUPS` — `--extra-drop-cols ote_` removes the
whole `ote_` group, `--extra-drop-cols sess_` the whole `sess_` group (prefix match in
`train.select_feature_cols`; both can be dropped independently). Wired in
`pipeline.build_features` right after the week-5 layer (it reuses the causal `fvg_*`,
`swing_high/low`, `dol_buy/dol_sell`, `ATR` columns). **These are NOT the dropped `htf_`
group**: no resampled HTF bars — session-level references and entry-relative distances,
all ATR-normalized (see `docs/research/ote-session-features-2026-12-19.md` for the leakage
argument and why they differ from `htf_`).

Sign convention for every distance: **signed `(level − price) / ATR`** — positive = the
reference level is above price. All references are COMPLETED periods only (session/day
lookups use a strictly-smaller session id / strictly-earlier date on the period frame,
so the current session/day is never visible); the current ISO-week open is the bar's own
week's first Open (causal). NY session assignment is by NY hour via the IANA tz
(America/New_York, DST-safe — known-answer DST tests pin 2024-03-10 / 2024-11-03).

**Zero-NaN policy**: every column is finite everywhere; where a reference does not exist
yet (first day/session of the sample) or ATR is undefined (first `atr_window−1` bars) or
the leg/FVG is absent/stale, the value is `0` and the matching `*_has_*` existence flag is
`0` (flag `1` = genuine value, so a real zero distance stays distinguishable).

`ote_` group (`OTE_FEATURE_COLUMNS`):
- `ote_dist_to_fvg_ce` — signed distance of close to the **consequent encroachment** (CE =
  50% midpoint) of the most recent VALID FVG (age ≤ `fvg_max_age` = 200 bars), in ATR:
  `(CE − close)/ATR`. Reuses the causal `detect_fvg` zone columns.
- `ote_has_fvg`, `ote_fvg_dir` — existence flag (+1 bull / −1 bear / 0 none) of that FVG.
- `ote_dist_to_dol` — signed distance to the **nearest draw-on-liquidity** candidate in
  ATR, from the enriched `dol_buy`/`dol_sell` (PDH/PDL, prev-week, session-so-far,
  equal-H/L clusters, HTF FVG levels; base `draw_on_liquidity_levels` when absent):
  `(dol − close)/ATR` on the nearer side. `ote_dol_side` (+1 buy-side above / −1 sell-side
  below / 0 none), `ote_has_dol`.
- `ote_fib_pos` — position of close within the **last impulse leg** as a fib fraction
  (0..1+, can exceed 1 on overshoot): leg = last two CONFIRMED swing pivots
  (`detect_swings`, shifted by `swing_n`); up leg low→high: `(high − close)/(high − low)`,
  down leg high→low: `(close − low)/(high − low)`. `ote_leg_dir` (+1/−1/0), `ote_has_leg`.
- `ote_fib_62` / `ote_fib_705` / `ote_fib_79` — band flags `|fib_pos − level| ≤ 0.03` for
  the ICT OTE retracement levels 62% / 70.5% / 79% (spec 2.4, window 08:30–11:00 NY is
  already enforced on the `ote62/705/79` label entry modes, not duplicated here).

`sess_` group (`SESS_FEATURE_COLUMNS`) — for each reference, the signed distance from
**close** (`sess_<ref>_<part>`) and from **open** (`sess_<ref>_<part>_from_open`), in ATR,
plus `sess_has_<ref>`:
- `sess_prev_day_high/low/mid` — previous NY **day** high/low/mid = PDH/PDL (the primary
  ICT draw on liquidity) and their midpoint.
- `sess_prev_ny_high/low/mid`, `sess_prev_london_high/low/mid`, `sess_asia_high/low/mid` —
  previous completed NY / London / Asian session high/low/mid (session partition by NY
  hour: Asian 20:00–03:00, London 03:00–10:00, NY 10:00–17:00+; a bar never sees its own
  session's aggregate — lookup is the last same-name session with a strictly smaller
  session id).
- `sess_week_open` — current ISO-week open (NY-date week) distance.

All groups are covered by known-answer tests (fib/CE/DoL/prev-session arithmetic, DST
boundaries), the zero-NaN test, and future-mutation leak tests standalone AND through
`pipeline.build_features` (`tests/test_ote_features.py`).

## 10. `dl_` group — frozen SSL-encoder embeddings (`features/dl_ssl.py`, W45)

New ablatable group registered in `FEATURE_GROUPS` as `"dl_"` = `dl_emb_0..63` (64 float32
columns) — ablate train-side with `--extra-drop-cols dl_` (prefix match in
`train.select_feature_cols`; the X2 control arm). The embeddings come from a **frozen
self-supervised masked-patch encoder** (`models/ssl.py`, PatchTST-style: 256-bar window →
16 patches of 16 → d_model 64, 4-layer transformer, pretrained by masked-patch
reconstruction on the FULL 1m history of the 5 pool symbols — no labels, no lookahead).
Design: `docs/research/w45-ssl-2026-12-19.md`; results: `docs/analysis/w45-ssl/`.

- **Causality (ADR-0009)**: the embedding at time `t` is the encoder output over the
  right-aligned window `[t−255, t]` only. Bars `> t` never contribute → future-mutation
  invariant (test-pinned at the numpy level AND through the real torch encoder in
  `tests/test_dl_ssl.py`). Windows are instance-normalized per window (RevIN-style), so no
  full-sample statistics leak across time.
- **Delivery path (sidecar, not a pool rebuild)**: Modal jobs `ssl-pretrain` (GPU checkpoint →
  `/models/ssl-<tag>/encoder.pt` + HF) and `ssl-embed` (GPU batched pass over all pool bars →
  `/data/processed/dl_emb_<tag>.parquet` keyed by `(event_time, symbol)`), then `ssl-join`
  (CPU glue) left-joins the sidecar onto the existing pool parquet
  (`features_pool_ES-NAS100USD-NQ-GC-SI_w45_slsweep_tpdol_v2.parquet` →
  `..._dlv3.parquet`, 239 → 303 cols) with `validate="one_to_one"`, asserting the
  pre-existing columns are bit-identical and the `dl_` block is finite on every row
  (zero-NaN + completeness). Train on the v3 parquet via `--features-file`; the pooled
  `(event_time, symbol)` alignment in `train.load_event_dataset` is unchanged.
- **Zero-NaN policy**: channels sanitized (`ohlcv_channels`), embeddings asserted finite at
  embed time, `load_sidecar` rejects non-finite/duplicate keys, `join_dl_sidecar` raises on
  NaN or missing keys (`require_complete=True`).

## 11. `news2_` group — extended ForexFactory calendar (W46, ADR-0018)

New ablatable group registered in `FEATURE_GROUPS` as `"news2_"` — **immediately after the
`"news_"` line** — ablate train-side with `--extra-drop-cols news2_` (prefix match in
`train.select_feature_cols`; the two prefixes do not collide: `"news2_x".startswith("news_")`
is False). Data: `processed/news2_events.parquet` (index `event_time_utc`; columns `event`,
`currency`, `impact`, `event_type`, `fomc_statement`, `actual`, `consensus`, `forecast`,
`previous`, `surprise_rel`, `surprise_z`, `surprise`, `source`) built by
`sbdrl.data.news.ingest_news2_files` / Modal `--job ingest-news2` from
`Ehsanrs2/Forex_Factory_Calendar@5cf3d34` (MIT; 2007-01-01 → 2025-04-07, intraday times with
explicit UTC offsets + actual/forecast/previous) + `XOOMAR/us-economic-release-calendar@7e4ae20`
(US public domain; schedule-only UTC tail to 2028) — USD high/medium-impact events only.
All-day (midnight-local) FF placeholder rows are re-anchored to the canonical
America/New_York release time of their type (08:30 BLS default, 10:00 surveys, 10:30 EIA,
13:00 auctions, 14:00 FOMC, 14:30 press conference). Design + coverage:
`docs/research/w46-news2-2026-12-19.md`.

Features (`features/news2.py::add_news2_features`, 7 + 15 one-hot columns, all finite):

- `news2_minutes_to_next_event`, `news2_event_in_killzone`, `news2_fomc_today` — SCHEDULE
  features: public event schedule only (calendar times known ex-ante; `news2_fomc_today` =
  NY date of a scheduled FOMC statement day). 7-day horizon cap.
- `news2_surprise_last_event`, `news2_surprise_abs_last` — OCCURRENCE: surprise of the most
  recent event with `event_time + 5min <= bar close` **that carries a non-NaN surprise**
  (a 14:00 FOMC statement has no actual/consensus and must not wipe the 08:30 CPI surprise
  in the PM killzone), decayed `0.5 ** (minutes_since / 60)`. `surprise` itself is the
  trailing-1y per-type z-score (shifted — no self-inclusion), falling back to the clipped
  relative surprise `(actual−consensus)/|consensus|`.
- `news2_high_impact_within_2h`, `news2_n_events_last_4h`, `news2_ev_<type>` one-hots —
  OCCURRENCE, embargo-gated exactly like `news_` (an event at 14:00 never flags the 13:59
  bar; test-pinned in `tests/test_news2.py`).

- **Delivery path (sidecar join, not a pool rebuild)**: Modal `--job news2-join` computes the
  group per symbol block (positional — pooled index has duplicate timestamps across
  symbols) onto the existing pool parquet → `features_pool_..._v2_news2.parquet`
  (239 → 261 cols), asserting zero-NaN; `pipeline.build_features` also adds the group on
  fresh feature builds via `load_cached_news2_events`. Train the arms on the joined parquet
  via `--features-file`. Arms results: `docs/analysis/w46-news/`.
## 12. `hmm_` group — Gaussian HMM regime probabilities (`features/hmm.py` + `models/hmm.py`, W46)

New ablatable group registered in `FEATURE_GROUPS` as `"hmm_"` (default 3 states) =
`hmm_state0, hmm_state1, hmm_state2, hmm_regime, hmm_vol_state` — ablate train-side with
`--extra-drop-cols hmm_`. Design: `docs/research/w46-hmm-seedbag-2026-12-19.md`; results:
`docs/analysis/w46-hmm/`. Per the lit-dl-drl DO-NEXT rule the regime is an **input feature
only, never a hard filter** (the W16–W18 hard-filter falsification).

- **Model**: K-state Gaussian-emission HMM on 1h log returns, pure-numpy Baum-Welch
  (`models/hmm.py::GaussianHMM`, no new dependency), deterministic (quantile init, states
  sorted by mean ascending per fit so `hmm_state0` is locally the lowest-mean state).
- **Causality (ADR-0009)**: rolling `window_days=60` window of 1h bars, refit every
  `refit_every_days=7` trading days on bars **strictly before** the refit day; per-bar
  posteriors are FORWARD-FILTERED (causal) on the 1h grid and broadcast to each 1m bar as
  the posterior of the **last completed 1h bar** (shift(1) at the 1h grid + ffill —
  smoothing would use bars after `t` within the day, i.e. lookahead, so we filter).
  Future-mutation invariant pinned in `tests/test_w46_hmm_bag.py`.
- **Columns**: `hmm_state0..K-1` = filtered posteriors (rows sum to 1); `hmm_regime` =
  argmax; `hmm_vol_state` = highest-emission-variance state of the active fit.
- **Zero-NaN**: 1m bars before the first possible refit (< `hmm_min_history_days=20` of
  history) get the uniform fallback `1/K`, `hmm_regime=0`, `hmm_vol_state=0`.
- **Delivery paths (both causal, same code)**: (a) `pipeline.build_features` bakes the
  group when `FeatureConfig.enable_hmm_features` is on; (b) train-side
  `--hmm-regimes K` on the Modal train job (`train.load_event_dataset` computes the group
  on the full bar frame from the features parquet's `Close` column — pooled frames per
  symbol via the `symbol` column — so **no pool rebuild is needed**). `hmm_regimes=0`
  (default) is byte-identical to pre-W46.

## Engineering notes
- Detectors are pure functions of OHLCV, unit-tested with known answers + future-mutation
  leak tests; feature matrix cached to `data/processed/features.parquet`.
- SHAP (week 3+) verifies features behave as ICT theory says; drop features that only help
  in-sample (week 5 overfitting audit).
