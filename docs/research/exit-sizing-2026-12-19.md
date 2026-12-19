# W40 — Exit-time caps + Kelly/confidence sizing (research note, 2026-12-19)

Branch `feat/w40-exit-sizing`. Owner rule under test: **PM-session Silver Bullet trades must
close before 15:30 NY; AM-session before 12:30 NY** (desk/owner constraint). Today the label
vertical barrier is a flat 60 one-minute bars, so a PM event at 14:50 can "hold" until
15:50 — past the cap — and a winning trade that only reaches TP after the cap is labeled a
flat (label 0, ret_R 0) even though the desk would have been flat by then. W40 tests (A) a
time-capped vertical barrier as a label variant and (B) per-event Kelly sizing from the
calibrated probability.

## A. Time-capped exits (`src/sbdrl/labels.py`)

`triple_barrier_label(..., exit_cap=...)` caps the vertical barrier of every event in a
capped killzone at a NY-time-of-day:

- `exit_cap=None` (default) = OFF — `labels_<sym>.parquet` stays byte-identical.
- `exit_cap="default"` uses `EXIT_CAP_NY_DEFAULT = {"SB_AM": "12:30", "SB_PM": "15:30"}`
  (overridable per call with a dict or `"SB_AM=11:00,SB_PM=15:00"`).
- For an event in killzone k at entry time t: cap datetime = (t in America/New_York).date
  + cap[k], IANA tz (DST-safe). **Causality: the cap uses the event time only** — no
  post-entry information picks the cap.
- The barrier scan covers bars `(entry, min(entry+vertical_bars, cap_bar)]` — bars after
  the cap time are not scanned (a TP/SL touched only after the cap does NOT count).
- If no barrier is hit before the cap, the trade **exits at the cap bar** with
  `ret_R = (close[cap] − entry)/risk · direction` ("ret = price at cap") and, in `hit`
  label mode, `label = sign(ret_R)` — the cap realizes the trade, so y and ret_R stay
  consistent (a capped exit is not a flat vertical). `sign_ret_R`/`mfe_sign` treat it like
  the vertical exit (realized return / MFE-MAE sign over the scanned bars).
- A cap at/before the entry bar leaves the event uncapped (vertical governs).

Variant machinery: `VariantSpec.exit_cap` with suffix token `timecap` (default map) or
`tc<kz><hhmm>...` (custom map, e.g. `tcam1100pm1500`). The axis rides the **barrier
lever**: with `enable_barrier_variants` the features run emits standalone
`labels_<sym>_timecap.parquet` / `labels_<sym>_tcam1100pm1500.parquet` … and, when the
window lever is also on, the same caps on the W11 sweep base
`labels_<sym>_w45_slsweep_tpdol_timecap.parquet` etc. (`EXIT_CAP_VARIANTS` =
`"default"` + the 8-cell sweep grid AM∈{11:00,12:00,12:30} × PM∈{15:00,15:30,16:00} minus the
default cell). Pool side: `--job features-pool --label-suffix w45_slsweep_tpdol_timecap`
builds the pool from the per-symbol timecap files unchanged. Modal `--exit-cap` on the
train job is a passthrough: it records the cap in `metrics.jsonl` and fails loudly if the
`--labels-file` name does not carry the matching token.

## B. Kelly / confidence sizing (`src/sbdrl/train.py` sizing section)

Two new `train_advisor` sizing modes, both writing the causal OOS `size` column (consumed
unchanged by `scripts/eval_gate.py --oos`'s sized recompute, `pos*size`):

- **`kelly_p`** — half-Kelly from the calibrated p of the event's own fold:
  `f* = p − (1−p)/b` with `b` = the fold's val payoff ratio (mean win / |mean loss| on the
  fold's acted purged/embargoed val tail; fallback pooled payoff, then b=1), half =
  `f*/2`, size = `clip(f*/2, 0, cap_R)` per OOS event. Causal: `p_cal` is the fold's
  calibrator output (fit on the expanding val tail only, never OOS); `b` is fit on val
  only. No equity path.
- **`conf_kelly`** — `size = clip(half_kelly · 2·(p_cal − 0.5), 0, cap_R)` — the Kelly
  fraction scaled by the confidence in the signal (0 at p=0.5, full at p=1).

Math: for a bet paying `b` net per 1R risked with win probability `p`, Kelly
`f* = p − q/b` maximizes E[log(1 + f·X)]; half-Kelly (`f*/2`) halves the variance/growth
for a fraction of the edge (Thorp). Here `p = p_cal` (calibrated — the whole point of the
calibration arm) and `b` is measured per fold from val outcomes. ICT rationale: the
Silver Bullet's payoff is asymmetric (TP at the opposing DoL vs SL at the sweep extreme),
so a fixed 1R-per-trade size ignores exactly the information the model has about *how
likely* and *how big*; sizing by p_cal allocates more R to the high-confidence confluences
and (for conf_kelly) shrinks to 0 as p → 0.5. **Follow-up feature (noted, not built):**
let `b` come from the event's distance to TP/DoL in R (e.g. `dist_dol_*_R` at entry) —
`b ≈ tp_r` for fixed-R, `b = dist/risk` for DoL-capped — instead of the fold-level val
ratio; that is the per-event payoff ratio the ICT framework implies.

Bounds: size ∈ [0, cap_R=5R]; invalid b (≤0/NaN) or p outside [0,1] → size 0. Unit-size
gate contract unchanged (`oos_trading`); sized numbers live under `oos_trading_sized` /
`cost_sweep_sized`.

## C. W40 Modal sweep (Task D)

5sym pool (ES,GC,NAS100USD,NQ,SI), shrink-mon-s15 base (W37 champion config:
`--train-days 365 --min-train-events 30 --val-folds 8 --alpha-margin 0.12
--min-act-rate 0.2 --extra-drop-cols htf_ --step-days 15 --cal-method shrink
--cal-mondrian`, dataset `syncster-data/historical-market-data`, label base
`w45_slsweep_tpdol`). Runs: 4 timecap combos (no-cap base, default 12:30/15:30, tight
11:00/15:00, loose-PM 12:30/16:00) + 2 sizing runs (kelly_p, conf_kelly) on the best,
each gated with `scripts/eval_gate.py --profile v2 --exclude-killzones SB_London --oos`.
See the PR body / §"W40 sweep" for the results table.

## Tests

`tests/test_exit_sizing.py`: cap logic (PM event 14:50 with cap 15:30 exits AT 15:30,
bars after the cap ignored, ret = price at cap, SL before cap still counts, AM/London
caps, cap-before-entry ignored, future-mutation no-lookahead), suffix token round-trip +
matrix emission, kelly_p/conf_kelly known answers + bounds [0, cap_R], train_advisor
e2e (size column present, in bounds, exactly a function of (proba_cal, fold) — causal —
and consistent with `sized_pnl_R`), sizing=none byte-compat, invalid mode rejected.
