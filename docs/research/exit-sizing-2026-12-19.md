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

## C. W40 Modal sweep results (Task D, run 2026-12-19, PR #87)

5sym pool (ES,NAS100USD,NQ,GC,SI; pool tag `ES-NAS100USD-NQ-GC-SI`), shrink-mon-s15 base
(W37 champion config: `--train-days 365 --min-train-events 30 --val-folds 8
--alpha-margin 0.12 --min-act-rate 0.2 --extra-drop-cols htf_ --step-days 15 --cal-method
shrink --cal-mondrian`, dataset `syncster-data/historical-market-data@eff0dac`, label
base `w45_slsweep_tpdol`; per-symbol features re-run with `--variants` to emit the
timecap cells, pools rebuilt per cap suffix). Every run gated with
`scripts/eval_gate.py --profile v2 --exclude-killzones SB_London --oos <oos.parquet>`
(matrix N=95 via `--job eval`). Gate v2 excl-London `--oos` numbers ("exp (ci_lo)" at the
realistic per-(symbol,killzone) cost):

| run | gate | n | pooled exp (ci_lo) | AM exp (ci_lo) | PM exp (ci_lo) | ECE | PBO | DSR | sized cum_R vs unsized |
|---|---|---|---|---|---|---|---|---|---|
| `base` (no cap, w45_slsweep_tpdol) | **18/21** | 277 | **+0.278 (+0.012)** | **+0.304 (+0.014)** | +0.069 (−0.612) | 0.0487 | 0.009 | 0.9998 | — (unit +77.1R excl-London) |
| `tc1230-1530` (default cap 12:30/15:30) | 13/21 | 268 | −0.001 (−0.139) | +0.030 (−0.105) | −0.218 (−0.667) | 0.0588 FAIL | 0.062 | 0.699 FAIL | — (−0.2R) |
| `tc1100-1500` (tight 11:00/15:00) | 13/21 | 291 | +0.029 (−0.142) | +0.073 (−0.114) | −0.204 (−0.677) | 0.0472 | 0.140 FAIL | 0.809 FAIL | — (+8.4R) |
| `tc1230-1600` (AM 12:30 / PM 16:00) | 16/21 | 244 | +0.254 (−0.024) | +0.243 (−0.035) | **+0.391 (−0.721)** | 0.0400 | 0.011 | 0.9998 | — (+61.9R) |
| `kelly-p` (on base labels) | 18/21 | 277 | +0.278 (+0.012) unit | +0.304 (+0.014) | +0.069 (−0.612) | 0.0487 | 0.009 | 0.9998 | sized **+9.3R** vs unit +77.1R (mean size 0.17R, max 0.45R) |
| `conf-kelly` (on base labels) | 18/21 | 277 | +0.278 (+0.012) unit | +0.304 (+0.014) | +0.069 (−0.612) | 0.0487 | 0.009 | 0.9998 | sized **+4.9R** vs unit +77.1R (mean size 0.11R, max 0.42R) |

Run ids: `pool-w40-5sym-s15-{base-04c2e5f-20261219-125345,
tc1230-1530-04c2e5f-20261219-125344, tc1100-1500-04c2e5f-20261219-120204,
tc1230-1600-04c2e5f-20261219-120202, kelly-p-04c2e5f-20261219-130643,
conf-kelly-04c2e5f-20261219-130645}` on the `sbdrl-runs` volume (pulled into `runs/`,
gitignored). Sized-vs-unsized cum_R is the excl-London `--oos` recompute at the realistic
cost (unit = `where(pos≠0, ret_R, 0) − cost·|pos|`; sized = same with `size·` on both
terms — the gate's `cost_sweep_sized`/`oos_trading_sized` advisory keys; the gated rows
stay unit-size).

### Verdicts

1. **The in-branch no-cap base reproduces the W37 champion byte-for-byte on every gate
   value** (18/21, pooled +0.278/+0.012, AM +0.304/+0.014, PM +0.069/−0.612, n=277, ECE
   0.0487, PBO 0.009, DSR 0.9998) — the W40 code changes are byte-compatible on the
   uncapped path (all new axes default OFF).
2. **The owner-rule default cap (AM 12:30 / PM 15:30) HURTS the gate** (13/21, pooled
   expectancy collapses to ≈0, PM −0.218, ECE 0.0588 FAIL, DSR 0.699 FAIL): truncating
   PM trades at 15:30 cuts the PM winners that materialize in 15:00–15:30+ and realizes
   negative returns at the cap. The tight cap (11:00/15:00) is worse still (13/21,
   PBO 0.140 FAIL). **PM cap at 16:00 is the only capped variant that helps the PM point**
   (+0.391 vs +0.069, 16/21) but the PM CI stays a power wall (−0.721 at n≈30) and the
   pooled CI flips negative (−0.024) with n=244. **Timecap did not beat the uncapped base
   on the gate; the base (no cap) remains the promoted config.**
3. **kelly_p / conf_kelly did not help on the 5sym pool.** The pooled val payoff ratio
   is b≈0.557 (< 1: mean win < |mean loss| on the acted val tail), so half-Kelly
   `0.5·(p·b − q)/b` is small for every p_cal at the act threshold → mean size 0.17R
   (kelly_p) / 0.11R (conf_kelly), sized cum_R +9.3R / +4.9R vs unit +77.1R (excl-London;
   metrics-level incl. London: +19.1R / +11.4R vs +141.4R, sharpe/tr 1.95/2.09 vs 2.79).
   The gate is unit-size by contract so all six runs land 18/21 or lower on the same
   gated rows; the sized advisory keys are present and consumed. The per-event-p Kelly
   sizing is wired end-to-end (train → oos `size` column → gate `pos*size`) and causal
   (tested), but with b<1 it shrinks rather than adds — revisit only with the per-event
   `b` from distance-to-TP/DoL (follow-up above), which on this strategy is ≈tp_r≥1 and
   would flip the Kelly fraction positive for high-p events.


## Tests

`tests/test_exit_sizing.py`: cap logic (PM event 14:50 with cap 15:30 exits AT 15:30,
bars after the cap ignored, ret = price at cap, SL before cap still counts, AM/London
caps, cap-before-entry ignored, future-mutation no-lookahead), suffix token round-trip +
matrix emission, kelly_p/conf_kelly known answers + bounds [0, cap_R], train_advisor
e2e (size column present, in bounds, exactly a function of (proba_cal, fold) — causal —
and consistent with `sized_pnl_R`), sizing=none byte-compat, invalid mode rejected.
