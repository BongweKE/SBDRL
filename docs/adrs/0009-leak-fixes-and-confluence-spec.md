# ADR-0009: P0 leak fixes (causal pivots, causal OB, HTF asof-join, FFD orientation, WFO embargo) + Silver Bullet confluence spec
- **Status:** accepted
- **Date:** 2026-12-16

## Context
Council ROUND5 (2026-03-30, `docs/council/ROUND5_COUNCIL.md` P0 items 1–6, evidence in
`REVIEW_2026-03-30_{data-features,ict-domain,model-eval,antioverfit}.md`) confirmed with repros:
(1) `detect_swings` used a **centered** window and `detect_mss` ffilled it un-shifted ⇒ up to
`swing_n` bars of lookahead in every MSS/confluence event and hence in triple-barrier labels;
`detect_order_blocks` used `shift(-1)` (explicit next-bar leak); the HTF `join` left HTF columns
~93–99% NaN; the FFD fallback convolved with `w[::-1]` (time-mirrored weights) and chose `d` by
ADF on the full sample; walk-forward had **zero embargo** while labels carry a 60-bar vertical
horizon; (2) `train.py` computed `pos * ret_R` although `ret_R` is already trade-signed (shorts
double-flipped; payoff_ratio 0.967 instead of 2.0); (3) the per-fold act rule (conformal singleton
∧ p≥0.5) differed from the aggregate rule (p≥0.5 only); (4) isotonic + conformal were fit on
the model's own training data (`cal_brier=0` in 129/131 folds); (5) the confluence ignored the
canonical ICT causal order and the 30-vs-60 window drifted between `pipeline.py` and `cli.py`;
(6) the volume block is NaN on all bars (SPX CFD `Volume=0`) and the substring feature drop `"atr"`
killed `range_atr_ratio`.

## Decision
**Causality contract (enforced by future-mutation tests — mutate all bars after `T`, every feature
at `<= T` must be unchanged):**
- `detect_swings` computes the centered fractal pivot at bar `i` (window `[i−swing_n, i+swing_n]`)
  but returns it **`shift(swing_n)`**: a pivot at `i` is only *confirmed* at `i+swing_n` and is
  usable only at `t >= i+swing_n`. `detect_mss` ffills **only confirmed pivots**.
- `detect_mss` is trend-aware (BOS/CHoCH state machine): `trend` from the last two confirmed
  pivot pairs (HH+HL → +1, LL+LH → −1, carried forward); `MSS_*` = counter-trend break with
  displacement > k·ATR (CHoCH); `BOS_*` = with-trend break. Raw pivot breaks are not MSS.
- `detect_order_blocks` flags the OB at the **displacement bar**: `strong_up & ~up.shift(1)` —
  never `shift(-1)`.
- HTF context: `resample(closed='left', label='left').shift(1)` then **`pd.merge_asof`
  (direction='backward')** on the 1-min index (unpopulated HTF bins dropped first), so HTF
  columns are populated on ~100% of bars; bar `t` still only sees HTF bars closed at/before `t`.
- FFD: `np.convolve(series, w)` (w[0]=1 on the current bar, decaying into the past; the old
  `w[::-1]` mirrored it) with `d` **pinned** in config (`FeatureConfig.fracdiff_d=0.4`) — no
  full-sample ADF search.
- Walk-forward: `anchored_walk_forward(..., embargo=...)` puts `test_start = train_end + embargo`
  (`WalkForwardConfig.embargo_bars` defaults to `BarrierConfig.vertical_bars` = 60 one-minute
  bars = the label vertical horizon); `tests/test_eval.py` asserts `train_end + embargo <=
  test_start`.

**Confluence spec (`ConfluenceConfig` in `config.py`, single source of truth — removes the
pipeline.py/cli.py 30-vs-60 drift):**
- strict causal order **`idx_sweep < idx_mss < idx_fvg`**, all inside the killzone and within
  `window` bars (default 30; 15–30 per ICT); bull = `sweep_SSL → MSS_up → fvg_bull`, bear mirrored;
- event anchored at the FVG bar, **entry on retrace into the FVG** within `retrace_bars`
  (default 10): first `j` with `Low[j] <= fvg_top` (bull); fill rule `entry = min(Close[j], top)`
  (zone edge if the bar closed above the gap), mirrored for bears; no retrace ⇒ no event.
  `entry_mode="fvg_bar"` keeps the v2 FVG-bar-close entry;
- events are indexed at the entry time and carry `sweep_time/mss_time/fvg_time/entry_price/killzone`.

**Labels (`BarrierConfig` in `config.py`):** triple barrier from the entry bar (post-entry bars
only) stays the default — TP=2R, SL=1×ATR, vertical=60 bars. Variants behind flags:
`sl_mode="sweep_extreme"` (SL beyond the swept extreme) and `tp_mode="dol"` (TP at the opposing
draw-on-liquidity; DoL = min/max of prev-day / prev-ISO-week / current-session H-L beyond price,
`draw_on_liquidity_levels` in `features/ict.py`; `2R_fallback` when no DoL on that side).
`ret_R` is trade-signed and recorded with `mfe_R/mae_R/bars_held/killzone/sl_source/tp_source`.

**Training (`train.py`):** per-trade P&L = `ret_R − cost·|pos|` when acted (`strategy_pnl_R`) —
`ret_R` is already trade-signed, so it is **not** multiplied by `pos` (sign fix; short trades
were double-flipped). ONE act rule everywhere — **conformal singleton ∧ p_cal ≥ p_thresh**,
per fold and in the aggregate; `(alpha, p_thresh)` are tuned per fold on a purged/embargoed
validation tail of the train fold (objective: cost-aware net R on that tail), and isotonic +
the conformal quantile are fit on that same **held-out** tail (never on the model's fit data);
the calibrated proba is used for the conformal set, the act threshold and the reported OOS
metrics. OOS conformal coverage, per-fold `(alpha, p_thresh)`, honest `cal_brier` (val-heldout)
and `act_rate` are recorded in `metrics.json`; per-event OOS predictions go to
`artifacts/oos_predictions.parquet`. Feature drops are **exact names** (`DROP_COLS`), so
`range_atr_ratio` survives. Run artifacts record `dataset_revision`
(`h0d4r1/SPX@283f84cfd31abd344a9899ec5efdba2f3660f902`, overridable via CLI/env
`SBDRL_DATASET_REVISION`) and sha256 data hashes in `runs/<run_id>/config.json`.

**Dead features:** the volume block (`illiq_amihud`, `ofi`, `vwap_dev`) is gated behind
`FeatureConfig.enable_volume_features` (**default OFF** — SPX CFD `Volume=0` makes them
all-NaN). News flags are constant-0 on all events (all news stamped 08:30, never overlapping a
killzone) — documented in `docs/features.md`; scheduling fix deferred.

## Consequences
- Event times and labels are lookahead-free (pivot/OB/HTF/FFD fixes + tests), so the
  3,912-event baseline must be **re-baselined** after these fixes before comparing PR-AUC.
- HTF context is actually present (~100% populated) and FFD is the real filter; MSS is rarer but
  faithful (counter-trend only) — expect fewer, higher-quality confluence events.
- Reported trading numbers become sign-correct and produced by the advisor's own unified act
  rule; calibration/conformal metrics (`cal_brier`, `act_rate`, `coverage`) are honest
  (held-out), and runs are pinned to a dataset revision + data hash.
- Week-4 training runs must re-run detectors and re-baseline event counts before any edge claim
  (ROUND5 plan adjustment).

---

## Note 2026-12-16 — week-5 feature layer (ROUND6 diagnosis items 3+4), branch `fix/w5-features`

Implements the ROUND6 week-5 feature plan in `src/sbdrl/features/ict_ext.py` (all causal — a
feature at bar `t` uses closed bars `<= t` only; every group has a known-answer test and the
whole layer is covered by a future-mutation leak test through `pipeline.build_features`):

1. **DoL map beyond prev-day H/L** (`add_dol_map`): candidates now include prev-ISO-week H/L,
   current-session H/L, equal-high/equal-low clusters (confirmed swing pivots within
   `dol_equal_tol_atr*ATR` = 0.1·ATR inside `dol_equal_lookback` = 50 bars), and HTF FVG levels
   (last `htf_fvg_lookback` = 2 closed 4h/1D FVG zones, backward-asof on the shifted HTF frame).
   New scale-free features: `dist_dol_R` = (nearest opposing DoL − close)/ATR (R = ATR under the
   default SL=1×ATR), `dist_dol_buy_R`/`dist_dol_sell_R`, `has_dol_within_2R`, `eq_high/low_count`,
   `dist_eq_high/low_atr`, `htf_fvg_dist_buy/sell_atr`. The enriched levels keep the names
   `dol_buy`/`dol_sell`, so `train.DROP_COLS` (exact names) still drops them; `tp_mode="dol"`
   labels now use the enriched map (pipeline passes the feature-matrix columns).
2. **Premium/discount**: `pd_pos` vs 0.5 over session / NY-day / rolling-20-bar ranges +
   `pd_premium`/`pd_discount`.
3. **FVG metrics**: `fvg_size_atr`, `fvg_age` (cap `fvg_max_age` = 200), `fvg_mitigated`,
   `fvg_bars_to_return`, per direction and for the latest FVG of either kind (vectorised
   groupby-cummin/cummax over the segment since the FVG bar).
4. **MSS displacement**: `mss_disp_atr` = (close_at_mss − broken confirmed swing)/ATR, carried;
   `bars_since_mss`, `n_disp_bars_since_mss` (body > k·ATR after the MSS), `mss_dir`; events carry
   `bars_sweep_to_mss` / `bars_mss_to_fvg`.
5. **Sweep quality**: `sweep_wick_atr`, `sweep_close_back_atr` (+ carried `last_*`),
   `both_sides_swept` over `sweep_window` = 30 bars.
6. **HTF alignment / time / vol regime**: `slope_15min/1h/4h_atr`, `align_15m_1h`,
   `align_15m_1h_4h`, `htf_trend_1h`, `bars_since_kz_open`, `atr_pctile_20d` (percentile of the
   last completed session's mean ATR over the prior 20 sessions — daily frame, causal).

Causality contract unchanged and still enforced: HTF FVG levels use the same
`resample(closed='left', label='left').shift(k)` + backward-asof pattern as the HTF context
join, so a 1-min bar only sees HTF FVGs from HTF bars closed strictly before it.

**Event-scarcity options (ROUND6 item 4)**: `ConfluenceConfig.window_variants = (45,)` +
`enable_window_variants = False` (default keeps current behaviour — only `window` = 30 is
labelled; `sbdrl features --variants` / the config flag additionally writes `labels_w45.parquet`
and reports per-window event counts). The train-window lever stays with `train.py` (untouched).

**Unchanged**: volume block stays gated OFF (`enable_volume_features=False`, SPX CFD
`Volume=0`); `DROP_COLS` exact-name drops keep working (new raw levels are not introduced under
new names — only scale-free distances are emitted; `swing_high`/`swing_low` are now concatenated
into the feature matrix and are already in `DROP_COLS`).

Gates: pytest 86 passed / 1 skipped (12 new tests: known answers + future-mutation leak tests),
ruff check + format clean, mypy clean. Modal `features` job re-run on this branch: see the w5
report (new event counts / label distribution / feature shape in `runs/features_label_summary.json`).

---

## Note 2026-12-16 — week-6 event-scarcity label variants (ROUND7, branch `fix/w6-events`)

ROUND7 root cause: 858 events / 145 anchored windows ⇒ only **35–56 train events per fold**,
so `min_data_in_leaf=50` forbade any split and the GBM was constant 0.5 on every fold. The
week-6 event-scarcity levers (this note) multiply the label sets per features run so the
training workstream can pick the densest variant per fold — all under WFO, no peeking at test.

**Decision** (implemented in `config.py` `VariantsConfig`, `labels.py::label_variant_sets`,
`pipeline.run_features_and_labels`, `cli.py --variants`, Modal `--job features --variants`):

- Every features run still writes the default `labels.parquet`
  (`ConfluenceConfig.window` = 30 × `BarrierConfig.vertical_bars` = 60) — unchanged contract
  for `train.py`, which reads only `labels.parquet`.
- `VariantsConfig` (new section of `Config`): `windows = (30, 45)`,
  `verticals = (60, 30, 20)`, `enable_window_variants = enable_vertical_variants = False`
  (default: only window 30 + vertical 60 written). When enabled, the SAME run also writes
  `labels_w45.parquet` (window-45 events, default vertical) and `labels_v30/v20.parquet`
  (the default window-30 events relabeled at horizon 30/20 — same events, shorter barrier),
  via `labels.label_variant_sets` returning `{suffix: (events, labels)}`. The summary gains
  `window_variants` / `vertical_variants` with per-variant `n_events`, `direction_counts`,
  `label_distribution`, `events_per_killzone` and the output `file`.
- Flip per run: `sbdrl features --variants` (both levers), Modal
  `modal run modal_app/app.py --job features --variants` (entrypoint passthrough added), or
  env `SBDRL_VARIANTS=1|all|windows|verticals` (`config.apply_env_overrides`, applied at the
  top of `run_features_and_labels` so CLI/Modal/env funnel through one place).
  `ConfluenceConfig.window_variants` / `enable_window_variants` stay as a legacy alias for
  the window lever.
- **Causality unchanged**: variant sets reuse `find_confluence_events` + `triple_barrier_label`
  (event uses bars ≤ entry, barriers only post-entry bars). New
  `tests/test_labels.py::test_variant_label_sets_future_mutation_no_lookahead` mutates all
  bars after `T` and asserts every variant's events entering ≤ T — and every variant label
  whose whole horizon ends ≤ T — are bit-identical; plus known-answer tests (w45 catches a
  span-35 setup that w30 rejects; v-variants share the default event index with
  `bars_held ≤ v`) and a synthetic end-to-end test of `run_features_and_labels` writing
  `labels.parquet` + `labels_w45/v30/v20.parquet` with the summary counts.

**Consequences**: `train.py`/`models`/`eval` untouched (other workstream); the coordinator
trains gbm-v5 on the densest variant (`labels_w45.parquet` or the v-horizon sets) by pointing
`labels_path` at the variant file. Modal features job with `--variants` (run from this
worktree, app `ap-kdKPQqcs1pAn4dJg5FpQun`, 2026-12-16, CPU) wrote all four label files to
`/data/processed` and the per-window / per-horizon counts to `/runs/features_label_summary.json`:

| label file | window × vertical | events | direction | label dist (down/up/flat) | per killzone (L/AM/PM) |
|---|---|---|---|---|---|
| `labels.parquet` (default) | 30 × 60 | **858** | 451 / 407 | 536 / 321 / 1 | 220 / 395 / 243 |
| `labels_w45.parquet` | 45 × 60 | **1,155** | 625 / 530 | 717 / 437 / 1 | 298 / 544 / 313 |
| `labels_v30.parquet` | 30 × 30 | 858 (same events) | 451 / 407 | 533 / 319 / 6 | 220 / 395 / 243 |
| `labels_v20.parquet` | 30 × 20 | 858 (same events) | 451 / 407 | 519 / 308 / 31 | 220 / 395 / 243 |

`feature_shape` unchanged (3,497,069 × 122) and the default set reproduces the ROUND7
858-event baseline exactly — the variants only ADD label sets. Window 45 gives **+35% events
(858 → 1,155, ~40 train events/fold at 145 windows → ~47)**; the v-horizon sets keep the same
858 events with more vertical (flat) exits at shorter horizons (6 at v30, 31 at v20).

---

## Note 2026-12-16 — week-7 event variants: per-killzone label files + denser combos (ROUND8, branch `fix/w7-events`)

ROUND8 week-6 (w45 run: 1,155 events / 96 folds, gate FAIL 3/14) spawned w7-events so the
coordinator can train **per-killzone models** and the **densest combo** from ONE features run.
Decisions (implemented in `config.py` `VariantsConfig`, `labels.py::label_variant_sets` +
`labels.variant_suffix_meta`, `pipeline.run_features_and_labels`, `cli.py --variants`; tests in
`tests/test_labels.py`):

- `VariantsConfig` gains `windows = (30, 45, 60)`, `verticals = (60, 30, 20)` (as before),
  **`combos = ((45, 30),)`** (window × horizon cross products) and
  **`killzone_window = 45`** (the confluence window of the per-killzone files). Both enable
  flags stay default OFF — the default contract is untouched: `labels.parquet` = w30 × v60.
- When the window lever is on, `label_variant_sets` additionally emits:
  - `labels_w60.parquet` (new window-60 variant) alongside `labels_w45.parquet`;
  - **`labels_SB_{London,AM,PM}.parquet`** — the `killzone_window` (45) events **filtered to
    one killzone**, labeled at the default vertical barrier (suffix = the killzone name);
  - when BOTH levers are on, **`labels_w45_v30.parquet`** per `combos` entry (the w45 events
    relabeled at horizon 30; only pairs present in `windows` × `verticals` are emitted).
- `pipeline.run_features_and_labels` writes every variant file in the same run and the summary
  gains `combo_variants` / `killzone_variants` (same per-variant fields as
  `window_variants` / `vertical_variants`, plus `killzone` for the per-killzone entries) and a
  flat **`label_files` {file: n_events}** map. Suffix decoding lives in
  `labels.variant_suffix_meta` (`""`/`w<w>`/`v<v>`/`w<w>_v<v>`/`SB_<kz>`).
- Flip per run: `sbdrl features --variants` or Modal
  `modal run modal_app/app.py --job features --variants` (the existing passthrough — combos
  and per-killzone files ride on the two enable flags, so **modal_app/app.py needed no
  change**), or env `SBDRL_VARIANTS`. `train.py`/`models`/`eval` untouched; the coordinator
  points `labels_path` (`--labels`) at any variant file, e.g. `labels_SB_AM.parquet` or
  `labels_w45_v30.parquet`.
- **Causality unchanged**: per-killzone sets only FILTER the event rows of the killzone-window
  set and combo sets only re-run `triple_barrier_label` at a shorter horizon — same
  `find_confluence_events` + post-entry-only barriers. The future-mutation leak test over
  `label_variant_sets` now covers ALL suffixes (events entering ≤ T bit-identical; labels
  whose whole horizon ends ≤ T bit-identical). New tests: suffix parser, per-killzone labels
  == w45 labels restricted to that killzone, combo labels == w45 events at v30, config
  defaults, and an end-to-end `run_features_and_labels` test asserting all nine files +
  `label_files`; the default-off path still writes only `labels.parquet` (w30/v60).

**Consequences / Modal run** — `modal run modal_app/app.py --job features --variants` from the
fix/w7-events worktree (app `sbdrl`, run `ap-Pr354pNf83QdOuPm2hmxGh`, CPU, 2026-12-16, code sha
`a07f24f`) wrote all nine label files to `/data/processed` and the summary to
`/runs/features_label_summary.json`. Per-file event counts (`label_files`):

| label file | window × vertical | events | direction (−1/+1) | label dist (−1/+1/0) | per killzone (L/AM/PM) |
|---|---|---|---|---|---|
| `labels.parquet` (default) | 30 × 60 | **858** | 451 / 407 | 536 / 321 / 1 | 220 / 395 / 243 |
| `labels_w45.parquet` | 45 × 60 | **1,155** | 625 / 530 | 717 / 437 / 1 | 298 / 544 / 313 |
| `labels_w60.parquet` | 60 × 60 | **1,274** | 684 / 590 | 774 / 499 / 1 | 327 / 605 / 342 |
| `labels_v30.parquet` | 30 × 30 | 858 | 451 / 407 | 533 / 319 / 6 | 220 / 395 / 243 |
| `labels_v20.parquet` | 30 × 20 | 858 | 451 / 407 | 519 / 308 / 31 | 220 / 395 / 243 |
| `labels_w45_v30.parquet` | 45 × 30 | **1,155** | 625 / 530 | 713 / 435 / 7 | 298 / 544 / 313 |
| `labels_SB_London.parquet` | 45 × 60, London only | 298 | 168 / 130 | 181 / 117 / 0 | 298 / 0 / 0 |
| `labels_SB_AM.parquet` | 45 × 60, AM only | 544 | 305 / 239 | 346 / 198 / 0 | 0 / 544 / 0 |
| `labels_SB_PM.parquet` | 45 × 60, PM only | 313 | 152 / 161 | 190 / 122 / 1 | 0 / 0 / 313 |

The default set reproduces the ROUND7/ROUND8 baseline **exactly** (858 events, 536/321/1,
220/395/243 — unchanged behaviour verified), `labels_w45` reproduces the week-6 1,155, the
per-killzone files sum to the w45 total (298+544+313 = 1,155), and `feature_shape` is
unchanged (3,497,069 × 122). Window 60 adds **+10% over w45 (1,274)**; w45×v30 keeps the
densest event count (1,155) with a shorter barrier (7 flat exits at v30 vs 1 at v60).
Gates: pytest 105 passed / 1 skipped, ruff check + format clean, mypy clean,
`scripts/check_gates.sh` ALL GATES PASSED.

---

## Note 2026-12-16 — week-9 label/target variant matrix + per-killzone cost model (ROUND11 diagnosis items 1–2, branch `fix/w9-labels`)

Implements the W9-B slice of `docs/council/ROUND11_next-phase.md` (E1–E5 label files + E10
cost model) in `config.py` / `labels.py` / `pipeline.py` / `cli.py` / `eval/costs.py`. **The
default label set is unchanged** (`labels.parquet` = window 30 × vertical 60 × entry
`fvg_retrace` × `min_separation` 10 × barrier tp_r=2.0 / `sl_mode="atr"` / `tp_mode="2R"`
× `label_mode="hit"` × `min_move_atr=0`), so all existing evals stay comparable; every new
knob is a variant axis behind an `enable_*` flag (default OFF).

**Decisions:**

1. **Variant matrix in ONE features run** (`VariantsConfig` + `labels._variant_specs` +
   `labels.label_variant_sets`, files `labels_<symbol>_<suffix>.parquet`):
   - window axis `windows=(30,45,60,90)` → `labels_w{45,60,90}.parquet` (+ legacy
     `combos` `w45_v30` + per-killzone `labels_SB_*` at `killzone_window=45`, as week-7);
   - vertical axis `verticals=(60,30,20)` → `labels_v{30,20}.parquet`;
   - **barrier cross** (new `enable_barrier_variants`): full `tp_rs=(2.0,1.5,3.0)` ×
     `sl_modes=("atr","sweep_extreme")` × `tp_modes=("2R","dol")` at the default
     window/vertical/entry/separation (default cell = `labels.parquet`) → 11 cells
     (`tp15`, `tp30`, `slsweep`, `tpdol`, `tp15_slsweep`, …, `slsweep_tpdol`);
   - **label target modes** (`BarrierConfig.label_mode`, axis `label_modes=(hit, sign_ret_R,
     mfe_sign)`): `hit` = current triple-barrier outcome; `sign_ret_R` = sign of realized
     `ret_R` — vertical-barrier (flat) events use the realized close return at the
     horizon (`ret_R=(close[horizon]−entry)/risk·dir`) instead of 0; `mfe_sign` =
     sign(MFE) if |MFE|>|MAE| else 0. → `labels_labret/labmfe.parquet`, per-mode counts in
     the summary under `label_mode_counts`;
   - entry axis `entry_modes=("fvg_retrace","fvg_bar")` → `labels_entrybar.parquet`
     (FVG-bar close = the "next-bar-close" entry alternative);
   - separation axis `min_separations=(10,5)` → `labels_sep5.parquet`;
   - `extra_combos` (`VariantCombo`) for arbitrary compound cells.
   Suffixes are **decodable**: `labels.variant_spec` / `labels.suffix_for_spec` round-trip a
   `VariantSpec` (token grammar `w<w> v<v> tp<r*10> slsweep|slatr tpdol|tpr
   labhit|labret|labmfe entrybar|entryretrace sep<n>`, standalone `SB_<killzone>`);
   legacy `variant_suffix_meta` keeps returning `(window, vertical, killzone)`.
2. **ICT min-move filter** (`ConfluenceConfig.min_move_atr`, default **0 = off**): events
   with `|entry − sweep extreme| < min_move_atr·ATR(entry)` are dropped in
   `find_confluence_events` (ROUND11 diagnosis item 1: ICT's minimum is 10 pts ES ≈ 4×R at
   the AM ATR). Off by default ⇒ current event set unchanged.
3. **Per-killzone cost model** (`eval/costs.py` + new `CostConfig` in config.py, ROUND11
   diagnosis item 2): R size per killzone = **median ATR at event entry time**
   (`r_size_per_killzone`); `cost_R[kz] = spread_pts(kz) / R_size_pt[kz]`
   (`spread_cost_R_per_killzone`, `cost_model_per_killzone`) with `CostConfig.spread_pts`
   = 0.3 pt (SPX CFD RTH) and per-killzone overrides `{"SB_London": 1.5, "SB_AM": 0.3,
   "SB_PM": 0.3}` (03:00 widens to ~1–3 pt). `cost_sweep` / `cost_sweep_with_ci` accept
   `killzone=` + `cost_R_by_killzone=` (grid value = **multiplier** on the per-killzone
   base cost; `1.0` = realistic) or an explicit `cost_per_event=` vector; `apply_cost_R` /
   `breakeven_cost_R` accept per-event costs (breakeven then = multiplier λ* on the base
   vector); sweep rows gain a `per_killzone` breakdown. `DEFAULT_COST_GRID_R` extended to
   0–1.0R (keeps the gate's 0.1R entry). The features-run summary gains `cost_model`
   (per-killzone r_size_pt / spread_pts / cost_R) and `variants_config`.
4. **CLI**: `sbdrl features --variants` now enables ALL axes (window, vertical, barrier,
   entry, separation); env `SBDRL_VARIANTS` = `1|all` → all axes,
   `windows|verticals|barrier|entry|separation` (comma-separated) narrows them.
   `modal_app` untouched (the existing `--variants` passthrough picks up the new axes via
   `apply_env_overrides`).

**Causality unchanged and extended to every variant**: event detection (incl. the
min-move filter's ATR/sweep extreme) uses only bars ≤ entry; barriers only post-entry
bars. The future-mutation leak test over `label_variant_sets` now covers ALL 25 suffixes
(events entering ≤ T bit-identical; labels whose whole horizon ends ≤ T bit-identical),
plus a synthetic end-to-end leak test over `run_features_and_labels` (base vs post-T
mutated OHLC, all 25 written files compared). Known-answer tests cover the suffix
round-trip, min-move filter, all three label modes, the per-killzone cost model
(known R sizes/spreads/costs) and the per-killzone cost sweep.

**Gates** (branch `fix/w9-labels`): pytest green (incl. new `tests/test_costs.py`),
ruff check + format clean, mypy clean, `scripts/check_gates.sh` ALL GATES PASSED.
No Modal runs on this branch (coordinator runs the features/train jobs after merge).

---

## Note 2026-12-16 — W11 combo cells: the two winning axes combined (ROUND12_ES, branch `fix/w11-combos`)

ROUND12 (ES futures, `syncster-data/historical-market-data@eff0dac5`): **w45 won**
(es-v1-w45: PBO 0.003, all killzone CIs clear, exp@0.1R +0.455 with CI-lo +0.149) and
**slsweep_tpdol won** (SL=sweep-extreme, TP=DoL: PR-AUC 0.595, London/AM CI-lo 0.582/0.558)
— but the barrier cross had only been emitted at the default w30. This note extends
`VariantsConfig.extra_combos` so one features run also emits the **cross at w45 (and
w60)** plus sep5 there — the two winning axes combined.

**Decision** (implemented in `config.py` `VariantCombo`/`VariantsConfig`,
`labels.py::_variant_specs`, `pipeline.py`, tests in `tests/test_labels.py`):

1. **Default `extra_combos` (W11 cells)** — six compound cells, each decodable through
   the existing suffix grammar (`w<w> slsweep tpdol sep<n>` tokens; no grammar change):
   - `VariantCombo(window=45, sl_mode="sweep_extreme", tp_mode="dol")` → `w45_slsweep_tpdol`
   - `VariantCombo(window=45, sl_mode="sweep_extreme", tp_mode="R")` → `w45_slsweep`
     (`tp_mode="R"` is normalized to the default fixed-R `"2R"` in
     `VariantCombo.__post_init__`, so the combo encodes without a token and the suffix
     round-trips — a literal `"R"` would emit a dangling non-round-tripping `tpr` token)
   - `VariantCombo(window=45, sl_mode="atr", tp_mode="dol")` → `w45_tpdol`
   - `VariantCombo(window=60, sl_mode="sweep_extreme", tp_mode="dol")` → `w60_slsweep_tpdol`
   - `VariantCombo(window=45, min_separation=5)` → `w45_sep5`
   - `VariantCombo(window=60, min_separation=5)` → `w60_sep5`
2. **Gating**: a combo is emitted only when **every axis it overrides** (value ≠ config
   default) has its `enable_*_variants` lever on (`labels._combo_axis_families` +
   `_variant_specs`). Hence `sbdrl features --variants` / `SBDRL_VARIANTS=all` (all axes)
   emits all six; `SBDRL_VARIANTS=windows,barrier` emits the four barrier combos but not
   the sep5 cells; the default all-flags-off run emits **none** — `labels_<symbol>.parquet`
   stays the only file and is **byte-compatible** (pinned by
   `test_default_labels_parquet_byte_compatible_with_variants_on`, which compares the
   parquet bytes of the default set with variants off vs on), so existing evals stay
   comparable. The Modal `--variants` flag alone still sets only window+vertical — use
   `SBDRL_VARIANTS=all` in the features container for the full W11 matrix.
3. **Summary**: compound cells (≥ 2 axes overridden — legacy `w45_v30` plus the six W11
   cells) land in `combo_variants` (keyed by suffix, with the full spec echo); pure
   window/vertical/barrier/label-mode/entry/separation cells keep their existing buckets.
   `variants_config` now echoes `extra_combos` too. Full-matrix run = 31 label files.
4. **Causality unchanged and extended to the new cells**: combos reuse
   `find_confluence_events` at their window/separation and `triple_barrier_label` with
   their barrier overrides (event uses only bars ≤ entry; barriers only post-entry
   bars). The future-mutation leak tests now cover **ALL 31 suffixes at the label level**
   (synthetic event entry at bar 18, mutation cut T=80 on 120 bars, so even the v60
   horizon 18+60=78 is pre-cut): `test_variant_label_sets_future_mutation_no_lookahead`
   and the end-to-end `test_run_features_and_labels_variant_files_leak_free` both assert
   every W11 combo suffix is compared bit-identical. Suffix round-trip tests extended to
   all six new suffixes (`test_variant_suffix_meta_parsing`,
   `test_variant_suffix_roundtrip_all_matrix_cells`,
   `test_variant_combo_tp_mode_R_alias_roundtrips`).

**Consequences**: the coordinator's features run (ES, full matrix) now also writes
`labels_ES_w45_slsweep_tpdol/w45_slsweep/w45_tpdol/w60_slsweep_tpdol/w45_sep5/w60_sep5.parquet`
for the w45 × barrier-cross trains of ROUND12's W11 plan; more w45×barrier cells (e.g.
tp15/tp30 at w45) can be added by extending `extra_combos` — no code change needed.
`train.py`/`models`/`eval` untouched (other workstreams).

**Gates** (branch `fix/w11-combos`): pytest green, ruff check + format clean, mypy
clean, `scripts/check_gates.sh` ALL GATES PASSED. No Modal runs on this branch
(coordinator runs the features/train jobs).
