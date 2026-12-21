# W44 part C — gate profile v5 (ADR-0017) + post-hoc sizing arms on the frozen champion OOS — 2026-12-21

Branch `feat/w44-sizing-v5` on main @ `61b70d2`. Part 1: `--profile v5` in `scripts/eval_gate.py`
(ADR-0017: v4 checks + W40 trading ext re-run on the SIZED rows `ret_R*size`; size absent → unit;
v1–v4 byte-identical, golden-tested). Part 2: five post-hoc sizing arms (S1–S5) on the frozen
champion OOS parquet — **zero retraining** — each written as a sized oos parquet (`size` column
added) and gated with `--profile v5 --exclude-killzones SB_London --oos <sized.parquet>` (N=95
inside metrics.json). Machine-readable: `docs/analysis/w44-sizing/w44-sizing-arms.json`.

```bash
PYTHONPATH=src .venv/bin/python scripts/eval_gate.py <champion-metrics.json> --profile v5 \
  --exclude-killzones SB_London --oos <arm>-oos-sized.parquet     # per arm
PYTHONPATH=src .venv/bin/python scripts/eval_gate.py <champion-metrics.json> --profile v5 \
  --exclude-killzones SB_London --oos <champion-oos.parquet>      # unit reference (size absent)
```

## 0. Setup

- **Champion (frozen):** `pool-w41-5sym-s15-a4dropall-f427791-20261219-144258` —
  oos parquet `/home/pro-g/w41-wt/runs/...-oos.parquet` (2336 events × 5 symbols, 408 acted,
  1717 kept excl-London, 277 acted excl-London), metrics
  `/home/pro-g/w41-wt/runs/...-metrics.json` (pooled cost model ADR-0014, N=95 logged).
  Baseline gates: **v4 19/20** (only `n_trades 277<300` gating; PM INSUFFICIENT n=30 ci_lo −0.612),
  pooled +0.2787R ci_lo **+0.0124**; **v5 on the unit parquet 23/24 gating** (v4's 20 + 4 trading-ext,
  all ext PASS; same single `n_trades` FAIL) — size absent → v5 gates unit rows, as designed.
- **Sizing inputs:** the oos parquet has **no** `dist_dol_R`/`cost_R`/`p_cal` columns, so
  `dist_dol_R` and `ATR`(14) were joined from
  `features_pool_ES-NAS100USD-NQ-GC-SI_w45_slsweep_tpdol_v2.parquet` (sbdrl-data volume) on
  `(utc=event_time, symbol)` — **0/2336 NaN**; `p_cal` = `proba_cal` (already in the oos parquet);
  per-row `cost_R` = `cost_model_pool[symbol][killzone]` from metrics.json.
- **Arms (task formulas, cap 5R):**
  - **S1** `b_e = min(dist_dol_R, 2.0)`; `size = clip(0.5*(p_cal − (1−p_cal)/b_e), 0, 5)` — half-Kelly per-event
  - **S2** S1 without the 0.5 (full Kelly) — diagnostic
  - **S3** `S1 * clip(sigma_ref/ATR14, 0.5, 2)` — vol scaling; `sigma_ref[sym]` = median ATR over that
    symbol's own pre-OOS rows (causal per symbol; `{ES 0.446, NQ 0.786, GC 1.214, NAS100USD 6.199, SI 0.020}`)
  - **S4** `S1 * max(0, 1 − DD/(0.2·equity))` — CPPI-style running drawdown cushion; equity = causal
    cumsum of unit net (`ret_R − cost_R·|pos|` on acted rows) up to t−1
  - **S5** uniform 0.5 — control
- Sized cum_R CI: day-block bootstrap (seed 42, 2000) of the **sum** of the sized net series
  (`ret_R·size − cost_R·|pos|·size`, excl-London acted) — same block structure as the gate.

## 1. Results — v5 gate + sized cum_R CI per arm (excl-London, realistic pooled cost)

| arm | size mean/max | n (size>0) | sized cum_R (net) | cum_R CI | sized expectancy | **sized ci_lo** | v5 gate (gating) | failing |
|---|---|---|---|---|---|---|---|---|
| **unit** (size=1) | 1.0 / 1.0 | 277 | **+77.19R** | [+3.33, +192.6] | +0.2787 | **+0.0124** | FAIL 19/20 (v4) / 23/24 (v5) | `n_trades 277<300` only; PM INSUFFICIENT |
| S1 half-Kelly `b_e` | 0.239 / 0.46 | 253 | +7.48R | [−5.24, +23.6] | +0.0296 | **−0.0215** | FAIL 19/24 | exp<0.05, ci_lo≤0, AM per-kz, summary, n_trades |
| S2 full Kelly | 0.479 / 0.92 | 253 | +14.97R | [−10.5, +47.2] | +0.0592 | **−0.0430** | FAIL 20/24 | ci_lo≤0, AM per-kz, summary, n_trades |
| S3 S1×vol | 0.133 / 0.52 | 253 | +5.99R | [−1.76, +16.8] | +0.0237 | **−0.0077** | FAIL 19/24 | exp<0.05, ci_lo≤0, AM per-kz, summary, n_trades |
| S4 S1×DD cushion | 0.021 / 0.40 | 29 | +0.08R | [−1.27, +1.55] | +0.0029 | **−0.0487** | FAIL 17/23 | exp, ci_lo, summary, n_trades 29, positive_year_fraction, profit_factor; AM+PM INSUFFICIENT |
| S5 uniform 0.5 | 0.500 / 0.50 | 277 | +38.60R | [+1.66, +96.3] | +0.1393 | **+0.0062** | FAIL 23/24 | `n_trades 277<300` only; PM INSUFFICIENT |

Per-killzone sized cells (exp / ci_lo / n), vs unit:
- **S5:** AM +0.152 / **+0.0077** / 247 (PASS) — unit AM +0.304 / +0.0154 / 247 (PASS); PM +0.034 / −0.306 / 30 (INSUFFICIENT) — unit PM +0.0686 / −0.612 / 30 (INSUFFICIENT).
- **S1:** AM +0.0338 / **−0.0190** / 227 — the unit-PASS AM cell turns **FAIL** under S1; PM −0.0070 / −0.159 / 26 (INSUFFICIENT).

## 2. Verdict

- **Does any sizing arm beat unit on the sized CI lower bound? NO.** Unit pooled sized-equivalent
  ci_lo = **+0.0124** (cum_R CI lo +3.33R). Best arm = S5 (uniform 0.5): ci_lo +0.0062, cum_R CI lo
  +1.66R — exactly half of unit, as it must be (uniform s scales mean and CI by s). S1–S4 all have
  ci_lo < 0. The per-event `b_e = min(dist_dol_R, 2)` does **not** rescue Kelly sizing on this
  champion: most events have `dist_dol_R < 1` ⇒ `b_e < 1` ⇒ `p_cal − (1−p_cal)/b_e < 0` ⇒ size 0
  (mean size 0.24, max 0.46), and it zeroes out precisely the high-expectancy AM events, cutting AM
  expectancy from +0.304 to +0.034 and flipping the AM per-kz cell from PASS to FAIL. Same direction
  as W40's `kelly_p` (+9.3R vs unit +77.1R). **Sizing cannot create edge, only scale it** — every
  arm here has mean size < 1, so sized cum_R and sized ci_lo are mechanically ≤ unit's.
- **Red-flag check (ADR-0017):** no arm produced sized ci_lo > unit ci_lo on the same events, so the
  cost-model red flag did not trigger; the reverse (sized ci_lo < unit everywhere) is the expected
  shrink, not manufactured significance.
- **Does v5 change the promotion picture? NO.** Promotion still requires **v2** (unchanged policy).
  On the unit parquet v5 = v4 + trading ext: 23/24 gating, only `n_trades 277<300` fails, PM
  INSUFFICIENT — the same picture as v4's 19/20. On every sized arm v5 fails `n_trades` plus
  (S1–S4) expectancy/CI/per-kz checks; **no arm passes v5**. v5 is reported alongside v2/v4, never
  instead of them.
- **Follow-ups:** (a) the interesting quantity is a size rule with mean ≥ 1 on the *high-edge*
  events only (e.g. Kelly restricted to `dist_dol_R ≥ 1.5`, or size ∝ `p_cal` rank within day) —
  anything with mean size < 1 cannot beat unit on the CI lower bound by construction; (b) S4's
  cushion is too harsh at small equity (mean size 0.02, n_sized 29) — a floor (e.g. cushion ≥ 0.25)
  would keep n_trades up; (c) v5 is now the profile to run for any future `--sizing` training run.

## 3. Reproduction

- Sized parquets + gate outputs: agent scratch `/home/pro-g/w44c-scratch/arms/` (`<arm>-oos-sized.parquet`,
  `<arm>-v5-gate.txt`, `unit-v5-gate.txt`, `unit-v4-gate.txt`); rerun with the commands above.
- Arm computation script: scratch `arms.py` (join + formulas + direct sized cum_R bootstrap CI).
- Tests: `tests/test_eval_gate.py` — `test_v5_sized_parquet_emits_sized_keys_and_gates_sized_rows`,
  `test_v5_size_absent_is_unit`, `test_v5_sized_gate_bites_when_sizing_shrinks_edge`,
  `test_v5_accepted_everywhere_profiles_are_parsed`, `test_v1_v2_v3_v4_golden_output_unchanged_by_v5`.
