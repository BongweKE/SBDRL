# ADR-0017: Gate profile v5 — v4 checks re-run on SIZED returns (`ret_R*size`)
- **Status:** accepted
- **Date:** 2026-12-21

## Context
The W15-a3 eval-side sizing (ADR-0011) already writes a causal `size` column into
`oos_predictions.parquet` (equity path up to t−1) when a run is trained with `--sizing`, and the
`--oos` recompute in `scripts/eval_gate.py` already emits the sized advisory series
(`cost_sweep_sized` / `oos_trading_sized`, `pos*size`) — but the **gated** `cost_sweep` rows stayed
unit-size by design, so sizing could never affect any gate. W44 (DO-NEXT #2 in
`docs/research/sizing-risk-news-2026-12-19.md` §1.2, "Gate contract note (NEEDS-ADR)") requires a
profile that gates the sized rows: **v5 = the v4 check set re-run on `cost_sweep_sized[1.0]` +
`oos_trading_sized` (+ the sized `trading_metrics_ext`)**, as a NEW profile with v1–v4
byte-untouched — exactly the ADR-0016 precedent.

Motivation: W40's `kelly_p` sizing shrank because the **pooled** val payoff `b = 0.557` mixes TP
hits (up to `tp_r = 2.0`) with SL hits (−1) — sized cum_R was +9.3R vs unit +77.1R excl-London
(`docs/research/sizing-risk-news-2026-12-19.md` §1.0). The per-event structural payoff
`b_e = min(dist_dol_R, 2.0)` (entry-time causal, `docs/research/sizing-risk-news-2026-12-19.md`
§1.0) may fix the Kelly sign per event — but that hypothesis is testable only post-hoc on the
frozen OOS, and any sizing rule must be **gateable** before it can affect promotion.

This is an eval-threshold/contract change (new gate profile reading new metrics keys) → ADR
mandatory per AGENTS.md §4.

## Decision
Add **`--profile v5`** to `scripts/eval_gate.py` (the only code file changed):

1. The `--oos` recompute (`_recompute_from_oos`), when the oos parquet carries a `size` column,
   additionally emits the v5-sized keys, all computed on `ret_R*size` (sized rows):
   `trading_metrics_ext_sized`, `per_year_sized`, `positive_year_fraction_sized`,
   `acted_rule_sized` (adds `n_trades_sized` = acted rows with size > 0, `size_mean`,
   `size_max`) — alongside the existing W15-a3 `cost_sweep_sized` / `oos_trading_sized` — and
   keeps the unit rows under `cost_sweep_unit` / `oos_trading_unit` /
   `trading_metrics_ext_unit` / `per_year_unit` / `positive_year_fraction_unit` /
   `acted_rule_unit` for reporting. The sized per-year uses the `event_time` axis when present
   (pooled parquets are `reset_index`'d, so a RangeIndex would collapse every year to 1970); the
   unit path is untouched.
2. **W44 bug fix in the sized path:** the sized `cost_sweep_with_ci` call now passes `dates=`
   (the W33 day-block fix was only applied to the unit call) — without it the sized pooled
   bootstrap CI degenerated to the point estimate on pooled (RangeIndex) parquets. This changes
   only the sized advisory keys, never the gated unit rows.
3. New helper `_sized_view(metrics) -> (view, mode)`: when `cost_sweep_sized` is present it
   returns a shallow copy with the trading keys re-pointed at the sized blocks
   (`cost_sweep` ← `cost_sweep_sized`, `oos_trading` ← `oos_trading_sized`,
   `trading_metrics_ext` ← `trading_metrics_ext_sized`, `per_year`/`positive_year_fraction`/
   `acted_rule` ← sized counterparts, `breakeven_cost_R` ← the sized sweep's own breakeven
   multiplier, unit rows under `*_unit`, `sizing_mode="sized"`). When no sized recompute is
   present (no `size` column — the unit champion — or no `--oos`), **size is treated as 1**:
   the view is the metrics unchanged (mode `"unit"`).
4. `evaluate(metrics, profile="v5")` = `_evaluate_v2(_sized_view(metrics), cost_model,
   three_valued=True)` **+ `_evaluate_v3_trading_ext(_sized_view(metrics))`** — i.e. the v4
   check set (v2 checks + ADR-0016 three-valued per-kz verdict) with every trading quantity read
   from the sized rows, plus the W40 trading-ext gates (profit_factor ≥ 1.5, calmar ≥ 0.3,
   sortino_annualized > 0, kelly_f > 0) evaluated on the **sized** ext block. Classification
   checks (PR-AUC/MCC/ECE/Brier/coverage) are unchanged — sizing does not touch `y`/`proba_cal`.
5. `v5` is accepted everywhere profiles are parsed: `evaluate()`, `run_p_value` (gated row =
   the sized view's `cost_sweep[1.0]`), `--matrix` (DSR N=M check + per-run lines), `--profile`
   choices, `render()` title (`EVAL GATE v5 …`) and the INSUFFICIENT RESULT tag (`ADR-0017`).
   `main()` prints a `[note]` stating whether v5 gates the SIZED rows or (size absent) the unit
   rows.

## What does NOT change
- **v1, v2, v3, v4 are byte-identical**: same checks, names, thresholds, details, RESULT format,
  exit codes. Regression-tested by golden-output tests
  (`tests/test_eval_gate.py::test_v1_v2_v3_golden_output_unchanged_by_v4`,
  `test_v1_v2_v3_v4_golden_output_unchanged_by_v5`). The unit-size recompute path (gated rows,
  notes, `killzone_filter`) is untouched; the only behavioral edit inside `_recompute_from_oos`
  is the sized-only `dates=` fix (item 2) and the new sized keys, all emitted only when a `size`
  column is present.
- **Promotion policy is unchanged**: `evals/baseline.json` is still gated by the CI
  `model-eval-gate` job at the default profile (v1), and promotion of a run still requires the
  **v2** gate (ROUND31 §5; `evals/README.md`, `docs/evaluation.md`). **v5 is reported alongside
  v4/v2, never instead of them.** (The W44 research spec §1.2 draft suggested "promotion requires
  v4 PASS on unit AND v5 PASS on sized" — considered and deferred: v5 is a reporting/diagnostic
  profile this wave; making it a promotion gate is a separate decision once a sizing arm actually
  beats unit on the sized CI lower bound. See Consequences.)
- All v4 semantics carry over unchanged: three-valued per-kz verdict with `V4_MIN_N_KZ = 40`,
  INSUFFICIENT reported but not gating, summary `#PASS/(#PASS+#FAIL) ≥ 2/3` with `#PASS ≥ 1`,
  `n_trades>=300` pooled still gating (on the sized sweep it counts acted rows with size > 0 —
  a size-0 row is not a trade).
- The metrics.json key contract gains only **additive** keys (`*_sized`, `*_unit`,
  `sizing_mode`); no existing key changes meaning (docs/evaluation.md).

## Alternatives considered
- **Re-point v4 itself at sized rows** — REJECTED: moves the goalposts of an existing profile;
  the ADR-0016 precedent (new profile, old ones byte-identical) is the auditable pattern.
- **v5 without the trading-ext gates** (v4 checks only, sized rows) — REJECTED: "trading_metrics
  computed on ret_R*size" (W44 task) means the W40 ext block must be gated on the sized ext too —
  kelly_f on sized returns is exactly the number W40 got wrong with the pooled b.
- **Sizing-aware n_trades floor (allow n_trades < 300 when sizes are small)** — REJECTED for v5:
  that is a threshold change on top of a profile change; keep `n_trades>=300` on the sized
  sweep (size>0 rows) so a sizing arm cannot hide behind tiny sizes.
- **Making v5 a promotion gate now (spec §1.2 draft)** — DEFERRED (see What does NOT change):
  promotion still requires v2; v5 reported alongside.

## Consequences
- Positive: the first gate profile that can actually gate SIZED returns; the W44 post-hoc arms
  (S1–S5 on the frozen champion OOS, `docs/analysis/w44-sizing/`) are gateable with
  `--profile v5 --oos <sized.parquet>`; the sized pooled CI is no longer degenerate (dates fix).
- **Risks (documented per the ADR rule)**: (1) **sizing cannot create edge, only scale it** — a
  uniform size s scales cum_R and its CI by s, so any arm with mean size < 1 mechanically lowers
  both; an arm can only beat unit on the sized CI lower bound by concentrating size on the
  highest-edge events, not by shrinking everything. (2) **Cost-model red flag**: if a sized run
  shows `ci_lo > 0` while the unit run shows `ci_lo < 0` on the same events, the sizing is
  manufacturing significance via the cost/size scaling, not finding edge — treat as a red flag
  and audit the cost model before believing it (W44 arms: see `docs/analysis/w44-sizing/` — no
  arm produced sized ci_lo > unit ci_lo). (3) Goalpost-moving accusation — mitigated by this
  ADR + v1–v4 byte-identical golden tests + v5 not being the promotion gate + v5 reported
  alongside v2/v4 in every wave. (4) Cherry-picking across profiles — mitigated by the standing
  rule that v2 (promotion), v4 and v5 are always reported together.
- Rollout: v5 available now (`--profile v5 [--oos …]`); on a unit parquet (no `size` column) it
  equals v4 + the unit trading ext (size treated as 1), so it is safe to add to wave reports
  unconditionally.
- Tests: `tests/test_eval_gate.py` — synthetic sized oos fixture (sized keys emitted, unit keys
  kept, uniform size=2 doubles the gated expectancy and v5 reads the sized row while v4 reads
  unit; size=0.01 makes v5 FAIL where v4 passes); size absent → unit fallback
  (`_sized_view` mode `"unit"`, v5 expectancy == v4); v5 accepted in `evaluate` / `run_p_value` /
  CLI / matrix; golden v1/v2/v3/v4 byte-identical. Docs: `docs/evaluation.md` (profile v5
  section), `docs/analysis/w44-sizing/` (arm results).
