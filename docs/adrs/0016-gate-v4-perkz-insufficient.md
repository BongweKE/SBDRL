# ADR-0016: Gate profile v4 — three-valued per-killzone expectancy verdict (PASS / FAIL / INSUFFICIENT)
- **Status:** accepted
- **Date:** 2026-12-19

## Context
Gate v2 (`scripts/eval_gate.py --profile v2 --exclude-killzones SB_London --oos …`) scores the W37/W40/W41
champion `pool-w37-5sym-shrink-mon-s15-375a56f-…` (and its W41 ablation arms) **18/21**, failing exactly:
`n_trades>=300` (277 acted excl-London), `per_kz_expectancy.SB_PM@1.0R` (point **+0.069R ≥ 0.05R** but
`expectancy_ci_lower = −0.612` over **n=30** acted PM trades at the realistic PM cost 0.125R), and the
summary `per_kz_expectancy>=2/3` (1/2 — with London excluded the ≥2/3 rule degenerates to "both AM and PM
must pass"). Evidence: `docs/council/ROUND31-w40.md`, `docs/research/council-critique-2026-12-19.md` §1
(Bailey & López de Prado, *Pseudo-mathematics and financial charlatanism*, AMS Notices 2014 / SSRN 2308659;
SSRN 2507040 — MinTRL / small-n CI undercoverage: with n≈30 autocorrelated trade outcomes the day-block
bootstrap 95% CI half-width is ~0.6–0.8R, 2–10× the point estimate, so `ci>0` **cannot** clear at that n
unless the true Sharpe is implausibly high; the block bootstrap also undercovers at small n). This is a
**statistical-power wall, not evidence of no edge** — AM clears solidly at n=247 (ci_lo +0.014). The critique
recommends option A (three-valued per-kz verdict, pre-registered `n_min`) as a NEW profile, never an edit of
v1/v2/v3 — an eval-threshold change, which AGENTS.md §4 makes ADR-mandatory.

## Decision
Add **`--profile v4`** to `scripts/eval_gate.py` (only file changed in code): **v4 = the v2 check set with the
W13 per-killzone expectancy block switched to a three-valued verdict**:

1. `per_kz_expectancy.<kz>@1.0R` emits **PASS / FAIL / INSUFFICIENT**. INSUFFICIENT iff the killzone's acted
   `n_kz` on the (filtered) OOS set — `cost_sweep[1.0].per_killzone.<kz>.n_trades` — is **< `V4_MIN_N_KZ = 40`**
   AND both `expectancy_R` and `expectancy_ci_lower` are present. Missing values stay an explicit FAIL (never
   a pass, never INSUFFICIENT) — "missing key = FAIL" is unchanged.
2. INSUFFICIENT is **reported but NOT gating**: printed as `[INSUFFICIENT] …`, excluded from the exit code.
3. Summary `per_kz_expectancy>=2/3` in v4 = **`#PASS / (#PASS + #FAIL) ≥ 2/3` AND `#PASS ≥ 1`** — INSUFFICIENT
   killzones are excluded from **both** terms. With 2 killzones and PM INSUFFICIENT, AM PASS ⇒ 1/1 = 100% ≥ 2/3
   ⇒ PASS: a low-n killzone is **"not gating", not "passing"**. If every killzone is INSUFFICIENT (#PASS = 0)
   the summary FAILs.
4. RESULT line for v4 counts only PASS/FAIL checks (`x/y checks passed`) and appends
   `; k INSUFFICIENT reported separately (not gating, ADR-0016)`.
5. `v4` is accepted everywhere profiles are parsed: `evaluate()`, `run_p_value` (gated row = `cost_R == 1.0`
   like v3), `--matrix` (DSR N=M check + per-run INSUFFICIENT line), `--profile` choices.

**`V4_MIN_N_KZ = 40` — rationale (pre-registered).** The critique pre-registered `n_min = 50`; we adopt **40**:
(i) the repo already refuses to compute a per-killzone *classification* CI at n ≤ 30
(`_recompute_from_oos`: `if int(mk.sum()) <= 30: continue`) — 40 is the smallest floor above it, so the trading
verdict abstains on samples comparable to where the classification verdict already abstains; (ii) with ~1
acted trade per day per killzone, n_kz ≈ number of day-blocks — below ~40 blocks the percentile block
bootstrap undercovers (SSRN 2507040) and its CI cannot resolve the point estimate in **either** direction
(champion PM: n=30, half-width ~0.68R vs point +0.069R), so a FAIL there is as unreliable as a PASS;
(iii) 40 is far below the champion AM n=247, which is known to resolve (ci_lo +0.014). The exact value is a
judgment call — which is why it is pre-registered here, in a new profile, with v1/v2/v3 untouched.

## What does NOT change
- **v1, v2, v3 are byte-identical**: same checks, names, thresholds, details, RESULT format, exit codes.
  Regression-tested by golden-output tests (`tests/test_eval_gate.py::test_v1_v2_v3_golden_output_unchanged_by_v4`)
  and by diffing old-vs-new module output on multiple fixtures. No goalpost move for the existing profiles.
- All other v2 checks are identical in v4: `n_trades>=300` (pooled, still gating), pooled expectancy
  `exp>=0.05R AND ci_lower>0 @per-kz cost`, per-kz PR-AUC CI ≥2/3, PBO, DSR≥0.90 with N=M, MCC, ECE, Brier,
  coverage pooled+per-kz, `positive_year_fraction>=0.60`, `breakeven_cost_R>=0.20R`, constant folds <50%.
- The v3 additive W40 trading-metric block is unchanged (v4 = v2 + three-valued per-kz; v3 = v2 + trading ext).
- **Promotion policy is unchanged**: `evals/baseline.json` is still gated by the CI `model-eval-gate` job at the
  default profile (v1) and promotion of a run still requires the **v2** gate (ROUND31 §5: "v2 stays the
  promotion gate; v3 is additive only"; `evals/README.md`, `docs/evaluation.md`). v4 is **reported alongside v2**
  in future waves — it is not a promotion gate yet.

## Alternatives considered
- **Min-n waiver with a wider CI at low n (critique option B)** — REJECTED: self-defeating, a wider CI makes
  `ci>0` harder; the CI is already honest, the problem is power.
- **Pooled-only expectancy gating (option C)** — REJECTED for v4: removes the only per-kz *trading* evidence;
  that is the silent goalpost move the ADR rule exists to prevent.
- **Asymmetric Mondrian α to "fix" PM (option D)** — REJECTED: wrong direction (wider PM sets ⇒ fewer PM acts
  ⇒ lower n ⇒ wider CI).
- **Doc-only "insufficient evidence" convention (option E)** — adopted as the interim convention; superseded by
  this mechanical v4.
- **`n_min = 50` (the critique's pre-registered value)** — considered; 40 adopted per the rationale above
  (just above the repo's existing n>30 classification-CI floor). Both values are recorded here so the choice
  is auditable.

## Consequences
- Positive: the 18/21 ceiling stops being misread as "PM fails" — at n≈30 the PM verdict is now honestly
  INSUFFICIENT ("cannot resolve +0.07…+0.39R yet") instead of a powerless FAIL; the gate can reach a full
  pass on runs whose only per-kz gap is a low-n cell, while `n_trades>=300` and every other check still gate.
- **Risks**: (1) a low-n killzone can no longer FAIL the gate — mitigations: INSUFFICIENT is still printed
  and counted separately in the RESULT line (never silent), the summary still requires ≥1 PASS, `n_trades>=300`
  pooled is still gating (a run cannot hide behind per-kz abstention — the champion still fails it at 277),
  and pooled expectancy CI>0, PBO/DSR, coverage, ECE/Brier, positive-year and breakeven checks are unchanged;
  (2) goalpost-moving accusation — mitigated by this ADR + pre-registered `V4_MIN_N_KZ` + v1/v2/v3
  byte-identical (golden tests) + v4 not being the promotion gate; (3) cherry-picking across profiles —
  mitigated by reporting v4 alongside v2 in every future wave, never instead of it.
- Rollout: v4 is available now (`--profile v4`); future waves report `v2` **and** `v4` (and `v3` where
  `trading_metrics_ext` is present); promotion still requires v2 per the `evals/baseline.json` policy.
- Tests: `tests/test_eval_gate.py` — PM n=30 ⇒ INSUFFICIENT and the gate can reach a full pass; PM n=100
  with ci_lo<0 ⇒ real FAIL; MIN_N_KZ boundary (40 binary / 39 INSUFFICIENT); missing values ⇒ FAIL not
  INSUFFICIENT; all-INSUFFICIENT ⇒ summary FAIL; v4 accepted in `evaluate`/`run_p_value`/CLI/matrix; golden
  v1/v2/v3 outputs unchanged. Docs: `docs/evaluation.md` (profile v4 section), `docs/changes.md`.
