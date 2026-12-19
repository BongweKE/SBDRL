# OTE / session / dealing-range features — design, rationale, leakage argument (W41, 2026-12-19)

Implements the ICT Silver Bullet "dealing range" context of the owner spec
(`docs/research/inbox/ict-sb-validation-spec-2026-12-17.md` §2.2/2.4, `docs/strategy.md`)
as a NEW ablatable feature group in `src/sbdrl/features/ote.py`, wired in
`pipeline.build_features` after the week-5 layer, registered as `FEATURE_GROUPS["ote_"]`
and `FEATURE_GROUPS["sess_"]` so `--extra-drop-cols ote_` / `sess_` ablate each group
train-side (prefix match in `train.select_feature_cols`).

## What is emitted

`ote_` (entry-relative, ATR-normalized):
- `ote_dist_to_fvg_ce` — signed `(CE − close)/ATR` to the consequent encroachment (50%
  midpoint) of the most recent valid FVG (age ≤ 200 bars), reusing the causal
  `detect_fvg` zone columns; `ote_has_fvg`, `ote_fvg_dir`.
- `ote_dist_to_dol` — signed distance to the nearest draw-on-liquidity candidate
  (enriched `dol_buy`/`dol_sell`: PDH/PDL, prev-week, session-so-far, equal-H/L, HTF FVG),
  `ote_dol_side`, `ote_has_dol`.
- `ote_fib_pos` — fib fraction of close within the last impulse leg (last two CONFIRMED
  swing pivots), 0..1+; `ote_fib_62/705/79` band flags (±0.03) at the OTE retracements;
  `ote_leg_dir`, `ote_has_leg`.

`sess_` (session-level reference distances, signed `(level − price)/ATR`, from close and
from open): previous NY day high/low/mid (PDH/PDL), previous NY/London/Asia session
high/low/mid, current ISO-week open, each with a `sess_has_*` existence flag.

Zero-NaN policy: absent reference / undefined ATR / stale FVG / degenerate leg → value 0
with flag 0; flag 1 marks a genuine value. Every emitted column is finite everywhere.

## Why these differ from the dropped `htf_` group

The `htf_` group (W16, ADR-0013) that every eval arm drops (`--extra-drop-cols htf_`,
docs/council/ROUND17+) consists of **resampled HTF bars** (15min/1h/4h/1D OHLC levels,
weekly/monthly levels, last-3-sessions OHLC) — absolute price levels and slopes of
aggregated bars. On a trending instrument those absolute levels dominate GBM splits and
generalize poorly (they encode "where price is" rather than "where price sits relative to
the setup's own reference points").

The W41 groups are different in kind, not just in prefix:
1. **No resampling anywhere.** Sessions are a partition of the 1-min bars themselves
   (NY-hour assignment via IANA tz), not `resample()` bins; the current session's
   running extremes were already used causally by `draw_on_liquidity_levels`, but the
   *previous completed* session/day levels as *distances* were missing.
2. **Entry-relative and scale-free.** Every column is a distance from the current bar to
   a dealing-range reference (FVG CE, nearest DoL, prior session/day extreme, week open,
   fib position within the impulse leg), normalized by ATR — exactly the quantities the
   Silver Bullet spec judges entries by ("distance to CE", "distance to the Draw on
   Liquidity", "62/70.5/79% of the impulse", "position vs prior session high/low/mid").
   ATR normalization makes them comparable across volatility regimes and across symbols
   (POOL training).
3. **Session-level, not HTF-level.** The spec's dealing range is built from *sessions*
   (Asia/London/NY, prior day) — ICT's own vocabulary — not from 4h/1D bars.

## Leakage argument (causality)

- Session assignment is a function of the bar's OWN timestamp (NY hour via IANA
  `America/New_York`, DST-safe; ADR-0003). Session order ids are the chronological order
  of first appearance of `(NY date, session)`.
- Previous-session references: per bar, the last session **of the same name with a
  strictly smaller session id** (`searchsorted(sids_X, cur_sid, 'left') − 1`). A session
  with a smaller id has fully completed before the current bar, so its aggregate uses
  only bars `< t`; the current session's own aggregate is never visible (its id is not
  `< cur_sid`). Same pattern for the previous NY day (last date strictly `<` current
  date on the daily frame) — mirrors the `shift(1)`-on-period-frame pattern used by
  `liquidity_pool_levels` / `add_dol_map` / `htf.py`.
- Current-week open = first Open of the bar's own ISO week — known from the week's first
  bar (≤ t).
- FVG CE reuses `detect_fvg` output (3-candle, causal by construction) with an age cap;
  the impulse leg uses `detect_swings` CONFIRMED pivots (centered fractal shifted by
  `swing_n` — usable only at `t ≥ i + swing_n`, ADR-0009).
- DoL reuses the enriched causal `dol_buy`/`dol_sell` already in the frame (or recomputes
  the base causal `draw_on_liquidity_levels`).
- No `shift(-1)`, no `resample` without `shift`, no same-period aggregates: enforced by
  future-mutation tests (mutate all bars after T → every `ote_`/`sess_` value at bars
  `≤ T` bit-identical), standalone and through `pipeline.build_features`
  (`tests/test_ote_features.py`), plus a Modal-side spot-check on the ES features run.

## Ablation plan

Train-side prefix drops (no second features run — the W15c lesson: features and
train-days must not be confounded):
- `--extra-drop-cols ote_` — off arm for the entry-relative group (FVG CE / DoL / fib).
- `--extra-drop-cols sess_` — off arm for the session-reference group.
- `--extra-drop-cols ote_,sess_` — both off.
Compare against the full-features arm on the same label cells (default + the pre-registered
w45_slsweep_tpdol etc.) with gate v3; report per-group Δ PR-AUC / Δ net R per killzone.
Because the columns are ATR-normalized distances (not raw levels), they should not suffer
the `htf_` failure mode; if `sess_` hurts, drop it alone and keep `ote_`.

## Verification

- Local: `tests/test_ote_features.py` — 14 tests (known answers for fib/CE/DoL/prev
  session/week open, DST spring-forward + fall-back session assignment, zero-NaN policy,
  future-mutation leak tests standalone + through the pipeline, FEATURE_GROUPS
  registration + prefix ablation). Gates: ruff / mypy / pytest `-m 'not slow'`.
- Modal: `--job features --dataset syncster-data/historical-market-data --symbol ES`
  writes `features_ES.parquet`; the job verifies the `ote_`/`sess_` columns exist and are
  finite (sampled row groups) and re-runs a truncated-frame future-mutation spot-check
  (results in the run summary under `ote_sess_verify`).
