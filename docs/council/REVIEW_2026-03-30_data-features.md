# Council Review — Data & Features (2026-03-30)

**Role:** Data & features reviewer. **Scope:** `docs/data.md`, `docs/features.md`, `docs/strategy.md`,
`docs/council/ROUND2_EDA.md`, `docs/council/ROUND3_LABELS.md`, `runs/features_label_summary.json`,
`runs/eda/eda_summary.json`, `src/sbdrl/data/{loaders,sessions,news}.py`,
`src/sbdrl/features/{ict,microstructure,temporal}.py`, `src/sbdrl/labels.py`, `src/sbdrl/pipeline.py`,
plus `NOTES/Trading/Models/Silver Bullet.md` and `SB according to NotebookLM.md`.
**Branch:** `feat/groundwork-v2` @ `6b51540`. **Verdict: NEEDS WORK — the data layer's tz/killzone
core is validated and solid, but the feature layer has two confirmed bugs (HTF join sparsity,
swing-pivot lookahead in MSS), one confirmed dead feature block (volume is 100 % zeros), one wrong
filter (mirrored FFD weights), and the windowed confluence is not a faithful ICT Silver Bullet
operationalization (wrong anchor, no causal order, sweep not gated to the killzone).**

Evidence gathered directly for this review: pulled `news.csv` and `DAT_MT_SPXUSD_M1_{2015,2020,2023}.csv`
from HF `h0d4r1/SPX`, and ran local repros (pandas 3.1.2) for the HTF join and the FFD weights.

---

## 1. Source-tz validation — SOLID (with three gaps)

`load_mt4_csv` (`src/sbdrl/data/loaders.py:84`) localizes the MT4 `Time` to `config.SOURCE_TZ`
(`America/New_York`) via the IANA db (`ambiguous="NaT"`, `nonexistent="shift_forward"`), converts to
UTC, dedupes, sorts. The EDA validation (`docs/council/ROUND2_EDA.md`, `runs/eda/eda_summary.json`)
is methodologically sound and run on the full 3,497,069 bars: 1-min return-vol by NY hour is elevated
08:00–17:00, peaks at 17:00 (0.00076) and the 18:00 CFD-reset bar (0.00093), quiet 19:00–07:00; the
CSV=UTC hypothesis was tested and rejected (flat profile). 0 dup/NaN, monotonic. **Conclusion:
CSV `Time` is America/New_York; killzones are aligned. I endorse this.**

Gaps to close:

1. **Volume was never validated because it is all zeros.** I downloaded 2015/2020/2023 CSVs: **100 % of
   rows have `Volume=0`** (291,439/291,439 in 2023). The EDA plan (`docs/data.md` step 1) promised a
   volume-by-hour profile; `runs/eda/eda_summary.json` contains only return-vol, no volume stats.
   Consequence: `illiq_amihud`, `ofi`, `vwap_dev` (`src/sbdrl/features/microstructure.py:40,49,53`)
   are **NaN on every bar of the feature matrix** — three dead columns the GBM sees as constants.
   Drop them or replace with price-based proxies (you already have `range_atr_ratio`, `body_ratio`,
   `wick_ratio`).
2. **The 18:00 NY reset bar contaminates daily extremes.** Verified in the raw CSV
   (`2023.01.03,18:00,3820.439,3820.439,3817.276,...` — `High==Open`, the CFD roll). It is the
   highest-vol bar of the day (EDA) and is included in `liquidity_pool_levels`' daily H/L
   (`src/sbdrl/features/ict.py:94`), so "previous day's high/low" can be set by an artificial roll
   bar. Exclude the 18:00 bar (or compute pools over the CFD day 18:00→17:59 NY, not the NY calendar
   date — the current `groupby(NY date)` splits the 18:00–24:00 evening session from the next day).
3. **The tz check is not automated.** It lives in a Modal EDA artifact. Add a CI assertion in the
   pinned-revision data-validation step (`docs/data.md` "Data validation in CI"): e.g. assert the
   argmax of per-UTC-hour return-vol falls in 13:00–23:00 UTC, else fail and demand a `SOURCE_TZ` flip.
   Also fix the doc/code mismatch: the HEAD commit says "dedupe DST fall-back duplicates", but
   `ambiguous="NaT"` (`loaders.py:84`) *drops* the repeated hour entirely (both copies) — ~60 bars lost
   each November (outside killzones, harmless, but the comment lies). Spring-forward
   `shift_forward` maps 02:xx→03:xx, colliding with real 03:xx bars at the **SB_London open**;
   `keep="first"` (`loaders.py:89`) then keeps an arbitrary one. Prefer `nonexistent` bars being
   dropped or tagged, with a deterministic tie-break.

## 2. Killzones — RIGHT

`config.KILLZONES` = 03:00–04:00 / 10:00–11:00 / 14:00–15:00 **NY local**, derived via
`to_new_york` (`src/sbdrl/data/sessions.py:15-19`) from the UTC index with the tz db — DST-safe, no
fixed offsets, exactly per ADR-0003. This matches the canonical ICT windows (2026 sources confirm the
windows are quoted and applied in New York local time year-round, i.e. EDT in summer) and the source
notes (`Silver Bullet.md`: 03:00–04:00, 10:00–11:00, 14:00–15:00). Counts are sane
(SB_AM 181,700 ≈ 60 × ~3,028 trading days). The EDA vol profile (peak 17:00 close) independently
puts the 10:00–11:00 window right after the 09:30 equity open — the documented "best" session.
One caveat worth an ADR line: ICT's published table mixes EST/GMT; some practitioners hold fixed EST
(windows shift 1 h in summer). Our DST-observing NY-local choice is the common convention and is
empirically supported here — just record it.

## 3. Windowed confluence — NOT a faithful Silver Bullet operationalization

Current: `find_confluence_events` (`src/sbdrl/labels.py:25-66`) fires at an **FVG bar inside a
killzone** if, within the preceding `window=60` bars, a same-direction sweep and MSS occurred —
**any order, anywhere in the window** (`any_win` rolling max, `labels.py:50-54`), `min_separation=10`
keeps the first of a cluster.

The canonical sequence (source notes + 2026 ICT references) is strictly ordered and time-boxed:
**liquidity sweep at/after window open → MSS with displacement on the LTF → FVG left behind →
entry when price retraces INTO the FVG; SL beyond the sweep/FVG-candle extreme; TP at the opposing
DoL.** Deviations in our implementation:

1. **No causal order.** A sweep at bar t−55 after an MSS at t−58 qualifies today; ICT requires
   sweep → MSS → FVG. Enforce `idx_sweep < idx_mss < idx_fvg`.
2. **Sweep/MSS are not gated to the killzone.** Only the FVG bar is checked against `In_SB_Window`
   (`labels.py:44-53`); a 09:00 NY sweep with a 10:30 FVG counts. ICT marks liquidity *before* the
   window on the 15 m and expects the sweep *during* it. Require sweep and MSS inside the killzone
   (or at most N bars before the FVG, all after the killzone open).
3. **Window=60 spans the whole hour** — sweep at 10:00 and FVG at 10:59 are a full hour apart; ICT
   setups complete in minutes. Tighten to ~15–30 bars and make `window` a config value
   (`pipeline.py:60,92` and `cli.py:84` disagree: default 30 in code, 60 in the run/ROUND3 — drift;
   put `confluence_window` in `FeatureConfig`).
4. **Anchor/entry mismatch.** Anchoring on the FVG-formation bar means "entry" = close of the
   displacement candle; ICT enters on the *return into* the gap. Keep the FVG bar as the event
   anchor for labeling (fine), but add an explicit retracement entry: first bar after the FVG whose
   `Low ≤ fvg_top` (bull) within N bars, and label from *that* bar. Alternatively anchor the event on
   the sweep/MSS and treat the FVG as confirmation — but don't mix orders inside one event.
5. `min_separation=10` keeping the *first* event of a cluster is arbitrary; keep the event with the
   largest displacement, or the last (most recent structure), and record it.

Label side (`triple_barrier_label`, `labels.py:69-129`) is lookahead-clean (bars strictly after the
event; same-bar TP/SL ambiguity → conservative SL — fine), but it deviates from the strategy doc:
**SL is `entry ∓ 1×ATR`, not the sweep extreme**, and **TP is fixed 2R, not the opposing DoL**
(`docs/strategy.md` says both). Add `sl_mode ∈ {atr, sweep_extreme}` and `tp_mode ∈ {2R, DoL}`
variants (keep 2R for comparability with ROUND3/4) and add a regression target `dol_reached_60b`.

## 4. Lookahead audit — one real label leak, one feature leak, two correctness bugs

| # | Where | Issue | Severity |
|---|-------|-------|----------|
| L1 | `ict.py:56` + `ict.py:70-71` | `detect_swings` uses a **centered** window (`h[i] == max(h[i-n:i+n+1])`), then `detect_mss` `ffill()`s it at bar *i* — a pivot at j is only confirmed at j+swing_n, so MSS at i can see up to `swing_n=5` bars of future. MSS feeds `find_confluence_events` → **event times (and hence triple-barrier labels) leak up to 5 bars**. Fix: `swings.shift(swing_n).ffill()` before use. | **HIGH — label lookahead** |
| L2 | `ict.py:117-118` | `detect_order_blocks` uses `strong_up.shift(-1)` — flags bar i off bar i+1 → **1-bar lookahead** in OB features. Fix: flag on the displacement bar (`ob_bull = strong_up & ~up.shift(1)`). | MEDIUM (feature leak; OB not in confluence) |
| B1 | `temporal.py:24` | `df.join(htf, how="left")` is an **exact-index join**: HTF values land only on boundary bars. Repro (pandas 3.1.2, 40 1-min bars, 15 m HTF): only 2/40 non-NaN (minutes :15, :30). So `htf_*` columns are ~93 % NaN for 15 m, ~98 % for 1 h, ~99.6 % for 4 h/1D — the whole "HTF context" group is effectively absent from the 74-column matrix. The existing test (`tests/test_features.py:66-72`) only asserts the boundary bar `iloc[15]`, so it cannot catch this. Fix: `htf.reindex(df.index, method="ffill")` after `shift(1)` (or `merge_asof`); extend the test to assert bars 16–29 are populated. | **HIGH — features missing** |
| B2 | `temporal.py:79` | `_apply_ffd` convolves with `w[::-1]` and takes `conv[:n]` — weights are **time-mirrored**. Repro: s=[1,2,3,4], w=[1,−0.5] → code gives [nan, 0, 0.5, 1] vs true FFD [nan, 1.5, 2.0, 2.5]. Still causal, but it is not the FFD filter; and since `fracdiff` isn't installed on Modal, this fallback is what actually ran on all 3.5 M bars. Additionally the fallback picks `d` by ADF over the **full sample** (`temporal.py:52-58`) — mild cross-time leakage in `frac_d`. Fix: `np.convolve(series, w, mode="full")[window-1:window-1+n]`; fix `d` on an expanding window or pin d≈0.4. | MEDIUM |
| B3 | `microstructure.py:53` | `vwap_dev` cumsums from 2010 across nights/weekends — not "intraday" (and NaN anyway due to zero volume, §1). Reset per CFD day (18:00 NY) if kept at all. | LOW (dead today) |

Checked and clean: `find_confluence_events` lookback is backward-only; `triple_barrier_label` uses
post-event bars only (`tests/test_labels.py:44` enforces); HTF `shift(1)` intent is correct (the bug is
the join, not the shift); `ret_*`, `vol_*`, `roll_spread`, `range/body/wick` are causal.

## 5. News flags are dead for this model — and the stamps are wrong

I pulled `news.csv` from HF: **all 108 events are stamped 08:30, and only NFP/CPI/PPI appear**
(36 each, 2021–2023). Consequences:
- `News_Impact` window = 08:15–09:00 NY (`NEWS_BEFORE_MIN=15`, `NEWS_AFTER_MIN=30`, `news.py:22-45`),
  which **never overlaps any killzone** (03–04, 10–11, 14–15) → both news columns are constant 0 on
  all 3,912 confluence events. Dead features as built.
- `HIGH_IMPACT_NEWS` lists FOMC/GDP/PCE/ISM/… but none of those events exist in the file, and FOMC
  (14:00 NY) — the one that matters for **SB_PM** — is absent entirely. The 08:30 stamp is only right
  for NFP/CPI/PPI; everything else is mis-stamped.
Fix: source real release times per event (FOMC 14:00, Beige Book 18:00, etc.), widen the window
asymmetrically (e.g. [t−5, t+45] for post-news expansion), and add **scheduled** features knowable
in advance: `minutes_to_next_high_impact`, `high_impact_in_killzone`, plus a realized
`post_news_vol_ratio` for labeling.

## 6. Week-4 features most likely to carry edge (ranked, with formulas)

All computed on closed bars ≤ event bar; ATR = 14-bar. Direction d = event direction (+1 long).

1. **Distance-to-DoL** (top priority — ROUND4 says the set lacks DoL entirely). DoL for d=+1 =
   nearest buy-side pool above entry: `DoL = min{PD_high, PW_high, London_high, Asian_high,
   equal-high cluster, HTF FVG top : > entry}` (mirror for shorts).
   `dist_dol_R = (DoL − entry)/ATR` for longs, `(entry − DoL)/ATR` for shorts; also `dist_dol_atr`
   raw and `has_dol_within_2R = |dist_dol_R| ≤ 2` — the TP feasibility flag given the 2R label.
2. **Premium/discount position.** Dealing range = last 20-bar (or prev-day) swing high/low
   (RH, RL), `eq = (RH+RL)/2`; `pd_pos = (close − RL)/(RH − RL)`; ICT: longs only in discount
   (`pd_pos < 0.5`). Add HTF (4 h/1D) `pd_pos_htf` and a breaker flag (price took eq + previous swing).
3. **FVG attributes** at the event FVG: `fvg_size_atr = fvg_size/ATR`;
   `fvg_age = event_bar − fvg_bar`; `fvg_mitigated = 1` if any `Low ≤ fvg_top` (bull) since formation;
   `bars_to_fvg_return` (first retrace into zone) — the true ICT entry.
4. **MSS displacement**: `mss_disp_atr = (close_mss − broken_swing)/ATR`;
   `bars_sweep→mss`, `bars_mss→fvg` (causal-order features, §3); `ret_3_after_mss`.
5. **Sweep quality**: `sweep_wick_atr = (High − pool_high)/ATR` (BSL sweep); close-back
   `(pool_high − Close)/ATR`; `both_sides_swept` (BSL & SSL within the window — classic reversal
   context); pools = prior session (Asian/London) H-L **and** prior day/week H-L, not just prev-day
   (`ict.py:84-99` currently only prev NY-date H/L).
6. **Equal highs/lows**: in last 50 bars, count swing highs within `0.1×ATR` of each other;
   `dist_equal_high_R = (nearest_equal_high_cluster − close)/ATR`.
7. **HTF trend** (after fixing B1): `slope_1h = (htf_1h_close − htf_1h_close.shift(12))/ATR`,
   `slope_4h` similarly; `align_15m_1h_4h = sign(ret_15)·sign(slope_1h)·sign(slope_4h)` ∈ {−1,0,+1};
   `htf_fvg_near_price` (distance to nearest 4 h FVG / ATR).
8. **Time-in-killzone**: `bars_since_kz_open` (0–59) and `kz_name` one-hot — setups cluster early in
   the window; currently absent.
9. **Vol regime**: `atr_pctile_20d` (percentile of ATR over prior 20 sessions); killzone-relative
   `ret_std_so_far_today / ret_std_daily`.
10. **News (fixed per §5)**: `minutes_to_next_high_impact`, `high_impact_scheduled_in_kz`.

Drop: `illiq_amihud`, `ofi`, `vwap_dev` (all-NaN, zero volume); `frac_ret`/`frac_d` until B2 is
fixed. Vectorize `detect_fvg`'s Python loop (`ict.py:33` — it's a 2-bar shift comparison) for the
3.5 M-bar runs.

## 7. Recommendations (actionable, in order)

1. Fix **L1** (`ict.py:70-71`): use `swings.shift(swing_n).ffill()` in `detect_mss`; add a known-answer
   test where a pivot's right shoulder is higher → MSS must not fire before bar j+swing_n. Re-run
   confluence counts; expect a small shift in event times and possibly different 3,912.
2. Fix **B1** (`temporal.py:24`): reindex-ffill the HTF frame onto the 1-min index; extend
   `test_htf_context_no_lookahead` to assert non-boundary bars are populated.
3. Fix **L2** (`ict.py:117-118`) and **B2** (`temporal.py:79`, and expanding-window `d`); re-run features.
4. Drop the three zero-volume columns; add a CI/EDA check `volume_nonzero_fraction > 0` so this is caught
   at ingest, not discovered in a council review.
5. Rework `find_confluence_events` per §3: causal order `sweep < MSS < FVG`, sweep & MSS inside the
   killzone, window 15–30 in `FeatureConfig`, entry-on-FVG-retrace variant; add `sl_mode`/`tp_mode` to
   `BarrierConfig` (`labels.py:13-18`) with sweep-extreme SL and DoL TP variants.
6. Fix news: real per-event release times (add FOMC 14:00 etc.), asymmetric window, scheduled-event
   features (§5, §6.10).
7. Exclude the 18:00 NY reset bar from daily H/L pools and define the CFD day as 18:00→17:59 NY
   (`ict.py:92-97`).
8. Add the §6 feature set (DoL distance, PD position, FVG size/age/mitigation, MSS displacement,
   session/week pools, equal H/L, HTF trend after B1, time-in-killzone, vol regime) and re-run the
   week-4 GBM under the same 131-fold WFO; compare PR-AUC vs the 0.318 baseline per killzone.
9. Automate the source-tz assertion in CI (§1.3) and fix the DST fall-back comment/behavior.

## Verdict

**Data layer: PASS** (tz validated on full data, DST-safe, killzones correct — close the volume/reset-bar/CI gaps).
**Feature/label layer: FAIL for training until fixed** — one label-lookahead leak (swing pivots),
one feature lookahead (OB), one near-total feature loss (HTF join), one wrong filter (FFD), three dead
columns (zero volume), dead news flags, and a confluence definition that is not the ICT sequence
(anchor/order/killzone gating). None of these are hard to fix; all are cheap now and expensive after
week-4 training. The 3,912-event / 32.5 % win-rate baseline (`runs/features_label_summary.json`) is
honest but computed on leaked event times — re-baseline after fixes before trusting ROUND4's
PR-AUC 0.318.
