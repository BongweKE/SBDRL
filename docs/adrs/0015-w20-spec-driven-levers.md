# ADR-0015: W20 — owner-spec validation levers (killzone control, 9:30-gap claim, `dolrange`, FVG body-close/`tick`/OTE entries, fill-probability haircut)
- **Status:** accepted
- **Date:** 2026-12-17

## Context
The owner supplied a formal validation spec (`docs/research/inbox/ict-sb-validation-spec-2026-12-17.md`,
verbatim gist of the 2026-12-17 owner message) for the ICT Silver Bullet / PD-array work. W20 implements its
encodable levers on top of W19 (`fix/w19-impl`, ADR-0014). Several spec rules **correct** earlier repo
quantities: the "minimum trade framework" is the size of the DOL **pool's range** (e.g. prior-day H-L),
NOT the distance from entry to the DoL — our W16 `mindol` (`dist_dol_R >= 2.0`) tested the wrong quantity
and failed (ROUND17 §2), so W20 re-tests it as `dolrange`. FVG invalidation is on **body close** beyond
the boundary ("wicks do the damage, bodies tell the story"), entries may be limit-style
(candle3-low + 1 tick) or OTE fib retracements, and the 9:30-gap / killzone-window claims are standalone
falsifiable claims. These change the label-variant contract, the eval-job contract and the cost
contract, so they are recorded here per the ADR rule (AGENTS.md §4). Leak rules ADR-0007/0009 apply
unchanged; ADR-0002 (GBM-only signals, filters only on frozen runs) is respected — all W20 eval jobs are
post-hoc filters/claims on frozen runs, never co-signals.

## Decision
1. **Killzone control (spec Part C-2)** — new label variant axis `all_day` (suffix `kzall`, emitted under
   the window lever): confluence events with `killzone=None` (the FVG bar and — with
   `require_killzone_members` forced off — the sweep/MSS members may sit outside every SB window);
   events keep their `killzone` name ("" outside). New eval module `src/sbdrl/eval/kz_control.py`
   (`in_sb_window_mask` — NY time-of-day 03-04/10-11/14-15, IANA tz per ADR-0003; `run_kz_control`) +
   Modal CPU job `--job kz-control --run-id X --symbol Y [--labels-file labels_<SYM>_kzall.parquet]`:
   joins the all-day label file to the run's `oos_predictions.parquet` by `event_time`, splits the acts
   into **inside-window** vs **outside-window** arms, and computes gate-style metrics per arm (the
   `--oos` machinery: cost sweep at the run's per-killzone realistic cost + day-block bootstrap CIs).
   Writes gate-compatible `artifacts/oos_predictions_kz_{inside,outside}.parquet`,
   `artifacts/kz_control_summary.json` and a `kz_control` section merged into `metrics.json`
   (existing keys untouched). Falsifiability: if the inside arm clears and the outside does not, the
   time constraint adds genuine edge.
2. **9:30-gap claim (spec Part A/B-3/C-1)** — new module `src/sbdrl/eval/gap930.py` + Modal CPU job
   `--job gap930 --symbol ES [--dataset …] [--gap-years …]`: per NY session (2016-2026 on the syncster
   futures frames), `open930` = open of the first bar with NY time >= 09:30; `gap = open930 -
   prev_close` where **prev_close = the prior NY session's last 1m bar close** (documented choice — it
   covers both the "prior day 16:00 close" and the "17:00 settle" readings, which are the same last
   bar on the 1m frame). The gap's 50% CE is `prev_close + 0.5*gap`; "touched by 10:00" = any bar with NY
   time in [09:30, 10:00] touches the CE. "Large" gap sweep: top-quartile |gap| and |gap| >= k·ATR(14) at
   the 09:30 bar for k in {0.25, 0.5, 1.0}; per threshold hit-rate with a Wilson 95% CI and the
   ~70%-by-10:00 claim verdict. Writes `runs/gap930_<SYM>.json`. **Pure claim validation — no trading,
   no labels, no model.**
3. **`dolrange` label axis (spec 2.2)** — `ConfluenceConfig.min_dol_range_pts` (default 0 = off) +
   `dol_range_pool` ("day" = prior NY session H-L, "week" = prior ISO week H-L); new causal feature
   columns `dol_range_day_pts` / `dol_range_week_pts` in `features/ict_ext.add_dol_map`
   (`shift(1)` on the period frame — completed periods only). `find_confluence_events` drops events
   whose pool range at the entry bar < threshold (NaN = no completed prior period -> kept, same rule as
   `mindol`'s NaN). Suffix tokens `dr<pts>` (day) / `drw<pts>` (week); standalone cells
   (`VariantsConfig.dol_range_pts=(10.0,)` x `dol_range_pools=("day","week")`) under the **filter**
   lever, plus the two pre-registered extra_combos `w45_slsweep_tpdol_dr10` /
   `w60_slsweep_tpdol_dr10` (ICT minimum: >= 10 pts / 40 ticks on index futures; ES 1 pt = 4 ticks).
   Emitted via `--job features --variants` like the other axes.
4. **FVG invalidation + entry mechanics (spec 2.3 / Part A)** — `ConfluenceConfig.fvg_invalidate`
   ("none" default = current behaviour | "wick" | "bodyclose"): for retrace-style entries, any bar in
   (FVG bar, entry] with a wick ("wick") or a **body close** ("bodyclose") beyond the FVG far edge
   invalidates the event; suffix tokens `fvgwick` / `fvgbody`, emitted under the entry lever from
   `VariantsConfig.fvg_invalidations`. Entry modes: `tick<n>` (suffix `etick<n>`) — limit entry at the
   FVG edge + n·`ConfluenceConfig.tick_size_pts` (default 0.25 pt = 1 ES tick) toward price, fill
   `min(Close, trigger)` bull / `max(Close, trigger)` bear; `ote62`/`ote705`/`ote79` (suffixes
   `ote62`/`ote705`/`ote79`) — entry at the 62%/70.5%/79% fib retracement of the displacement swing
   (bull: swing_lo = min(Low[sweep], Low[mss]), swing_hi = High[fvg]; bear mirrored), fill at the fib
   level, and events whose FVG bar is outside the OTE window (`ConfluenceConfig.ote_window_ny` =
   08:30-11:00 NY, minutes-of-day, IANA tz) are masked. All entry-time/causal.
5. **Fill-probability haircut (spec Part B-7)** — `p_fill` in `sbdrl.eval.costs` (`apply_cost_R`,
   `cost_sweep`, `cost_sweep_with_ci`): an EV haircut `strat = p_fill * (ret.where(acted) -
   cost*|dpos|)` on retrace/limit fills (a limit order that fills with probability p realizes p x
   net; the spread cost is paid only on a fill). Scalar in (0,1] or per-event Series (NaN -> 1.0).
   **Default None/1.0 = byte-identical.** Gate: `scripts/eval_gate.py --fill-prob P` (default 1.0)
   applies it on the `--oos` recompute path (sweep rows, per-kz CIs, sized advisory, per_year/
   oos_trading gross) and stamps `fill_prob` in the filtered metrics.
6. **Modal wiring** — two new CPU jobs in `modal_app/app.py` (`kz_control`, `gap930`, both BASE_IMAGE,
   1800 s caps), entrypoint branches `kz-control` / `gap930` (all-lowercase params), docstring usage.
   No existing job is modified; **no Modal job is run by this PR** — wiring is tested locally.

## Alternatives considered
- **Reuse `mindol` (distance) for the 10-handle framework** — REJECTED by the owner spec: W16 `mindol`
  measured entry-to-DoL distance and failed; the spec's framework is the pool's RANGE. `mindol` stays
  in the code (off by default) for comparability; `dolrange` is the corrected quantity.
- **Wick-based FVG invalidation as the default** — REJECTED: changes the default label set (not
  byte-identical); `fvg_invalidate="none"` stays the default, `bodyclose`/`wick` are opt-in variants.
- **Fill-prob as a cost multiplier (cost/p)** — DEFERRED: the EV haircut on net (`p*(ret-cost)`) is the
  more conservative and economically exact form for limit orders (cost paid only on fill); a cost
  multiplier can be added later behind the same flag if the owner prefers.
- **gap930 on the 16:00 close vs 17:00 settle** — resolved by using the prior session's last 1m bar
  close, which is both readings on the 1m frame (documented in `runs/gap930_<SYM>.json`).

## Consequences
- Positive: the spec's falsifiable claims (killzone window edge, 9:30-gap 70% CE-by-10:00, DOL-range
  framework, body-close invalidation, tick/OTE entries, fill realism) all become runnable, gated
  experiments with decodable suffixes; default behaviour is byte-identical (all new axes off).
- Risks: the new entry modes (tick/ote) and kzall change event counts when enabled — they are variant
  cells only, never the default `labels_<sym>.parquet`; the OTE window mask is on the FVG bar (event
  anchor) — documented; `p_fill` on the gate scales `per_year`/`oos_trading` gross series too.
- Tests (tests/test_w20.py, 20 tests + updated tests/test_labels.py constants): suffix round-trips for
  every W20 token, known answers for tick/OTE/body-close/dolrange/kzall, filter-lever gating of the dr
  cells, future-mutation no-lookahead over all W20 axes, `p_fill` byte-identical default + known
  haircuts, gate `--fill-prob` recompute (1.0 identical / 0.5 halved / invalid rejected), kz_control arms
  + parquets + metrics merge, gap930 table/thresholds/Wilson CI/JSON, dol_range feature columns causal,
  Modal wiring.
