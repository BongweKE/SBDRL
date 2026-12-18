# Council ROUND 22 — W25+W26 pooled waves readout, gate v2 now blocked on exactly two checks (n≥300, ECE≤0.05), PR #58 `--cal-method` ECE arm, W27 in flight (2026-12-18)

Branch `fix/round22` on main @ `c5b49cb` (PR **#58** merged this round: `--cal-method
{isotonic,platt,auto}` passthrough on the Modal train entrypoint — see §3). This round
compiles the **W25 and W26 pooled waves** (7 runs); **W27 is still training and is noted as
in-flight in §6**. All gate numbers are gate v2 = `scripts/eval_gate.py <metrics.json>
--profile v2 --exclude-killzones SB_London --oos <oos.parquet>`, re-run 2026-12-18 on this
branch in this worktree after read-only copying the artifacts from the main checkout (the
row-based variants without `--oos` are in `docs/analysis/run-metrics.csv`). "Net" below =
acted expectancy in R at the realistic per-(symbol, killzone) cost, excl-London, from the
`--oos` recompute. New this round: **7 W25–W26 run rows appended to
`docs/analysis/run-metrics.csv` (88 → 95 data rows)** and **7 metrics files copied verbatim
into `evals/` as `<run_id>-metrics.json`** (`evals/*.json` **94 → 101 files**); the matching
`-oos.parquet` frames are copied into `runs/` in this worktree for gate re-runs. The runs
log `n_configs_effective` = **95** — the Holm matrix N. Run artifacts: `runs/<run_id>-metrics.json`
+ `-oos.parquet` (main checkout / volume `sbdrl-runs`); configs `runs/<run_id>/config.json`
on the volume. Dataset for all trains: `syncster-data/historical-market-data@eff0dac5`,
`--train-days 365 --min-train-events 30`, embargo 60 bars (ADR-0007), pooled cost model
`cost_model_kind = "pooled_by_symbol"` (ADR-0014; ES AM 0.112R / PM 0.125R / London 1.2R,
NAS100USD AM 0.029R / PM 0.035R / London 0.193R, NQ priced by the same pooled map).

---

## 1. W25 + W26 pooled pool runs (gate v2, excl-London `--oos`, 21 checks)

Symbol set: 2sym = ES+NAS100USD, 3sym = ES+NAS100USD+NQ. Config tokens (from run name +
`metrics.json["tuning"]`): `plain` = no dolrange filter, `dr10` = `dolrange` label axis
(pool DOL range ≥ 10 pts, ADR-0015 §2.2); all drop `htf_` (105/106 feats); `m08/m10/m12` =
`alpha_margin` 0.08/0.10/0.12; `vf8` = `val_folds=8` (default 5); `s15/s20/s30` =
`step_days`; `min-act` = `min_act_rate` from the tuning block. All `tune_mode=pooled`,
Mondrian conformal, window w45, horizon v60, `tp_dol`/`sl_sweep`/`next_bar`/`sep10`.

| run | config | gate v2 | net expR | AM expR | PM expR | n | PBO | DSR (N) | ECE | breakeven | remaining fails |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `pool-w25-3sym-plain-m10-cd6b9e1-20261217-155311` | 3sym plain 106f, m10, s30, vf5, min-act 0.25 | **18/21** | **+0.232** | **+0.252** | +0.036 | **300** | **0.050** | **0.991 (95)** | 0.0557 | 4.95R | PM exp 0.0356 < 0.05 (+derived ≥2/3), ECE |
| `pool-w25-2sym-dr10-vf8-cd6b9e1-20261217-155725` | 2sym dr10 105f, m08, s30, **vf8**, min-act 0.3 | 16/21 | +0.239 | +0.266 | +0.094 | 211 | 0.099 | 0.945 (95) | 0.0852 | 4.09R | n, ECE, coverage pooled 0.840 / AM 0.836 / PM 0.827 |
| `pool-w25-3sym-dr10-s20-cd6b9e1-20261217-160102` | 3sym dr10 106f, m08, **s20**, min-act 0.3 | 13/21 | +0.084 | +0.140 | **−0.421** | 370 | 0.176 | 0.591 (95) | 0.0545 | 2.40R | PM, ≥2/3, PBO, DSR, ECE, coverage pooled 0.842 / AM 0.843 / London 0.829 |
| `pool-w26-3sym-plain-m12-c098b15-20261217-161141` | 3sym plain 106f, **m12**, s30, vf5, min-act 0.3 | **19/21** | +0.259 | **+0.277** | **+0.075** | 276 | **0.042** | **0.992 (95)** | 0.0557 | 5.42R | **n=276, ECE only** |
| `pool-w26-3sym-plain-m12-vf8-s20-c098b15-20261217-162035` ★best | 3sym plain 106f, m12, **vf8 + s20**, min-act 0.25 | **19/21** | **+0.313** | **+0.293** | **+0.571** | 281 | **0.007** | **0.9998 (95)** | 0.0654 | **6.07R** | **n=281, ECE only**; pr_auc_ci_lo **0.631** |
| `pool-w26-3sym-plain-m10-s20-c098b15-20261217-161531` | 3sym plain 106f, m10, s20, vf5, min-act 0.25 | 16/21 | +0.124 | +0.162 | **−0.265** | 333 | 0.103 | 0.888 (95) | 0.0594 | 2.97R | PM, ≥2/3, PBO 0.103, DSR, ECE |
| `pool-w26-2sym-dr10-m12-s15-c098b15-20261217-162608` | 2sym dr10 105f, m12, **s15**, min-act 0.3 | 17/21 | +0.328 | +0.355 | +0.162 | 128 | 0.170 | 0.697 (95) | 0.0699 | 5.32R | n, PBO, DSR, ECE (both kz positive) |

All 7 runs pass: pooled pr_auc_ci_lo > base (0.554–0.631 vs base 0.466–0.467), per-kz
pr_auc_ci_lo in ≥ 2/2 kz, net expectancy ≥ 0.05R, both per-kz expectancies ≥ 0.05R **where
PM is positive**, MCC ≥ 0.05, Brier < base, positive-year fraction ≥ 0.6, breakeven ≥ 0.2R,
constant-model folds < 50%.

## 2. Analysis — the gate is now blocked on exactly TWO checks: `n_trades>=300` and `ece<=0.05`

- **The two 19/21 runs fail only those two.** `pool-w26-3sym-plain-m12` (276 trades) and
  `pool-w26-3sym-plain-m12-vf8-s20` (281 trades) pass every expectancy, PBO, DSR, coverage
  and ranking check — `n>=300` and `ECE<=0.05` are the entire remaining distance to a
  clean 21/21.
- **`alpha_margin` 0.12 + `vf8` fixed PM expectancy and crushed PBO, at the cost of n.** m12
  lifts PM from +0.036 (m10, n=300 cell) to **+0.075** (m12, n=276) and the vf8+s20 arm to
  **+0.571** (n=281); PBO drops 0.050 → **0.042** → **0.007**, DSR → 0.992 / 0.9998,
  breakeven → 5.42R / 6.07R, and the vf8+s20 arm's pr_auc_ci_lo is the best in the ledger
  (0.631). But higher margin + vf8 act on fewer setups: n 300 → 276 → 281, all short of 300.
  The n=300 cell (`pool-w25-3sym-plain-m10`) has PM +0.0356, just under the 0.05R bar.
- **Step-20 hurt PM on the plain 3sym cell**: `pool-w26-3sym-plain-m10-s20` PM **−0.265**
  (n=333, PBO 0.103, DSR 0.888 — 16/21) vs `pool-w25-3sym-plain-m10` s30 PM +0.036;
  `pool-w25-3sym-dr10-s20` PM **−0.421** (13/21). The vf8+s20+m12 arm recovered PM to
  +0.571, so step-20 is not toxic per se — it interacts with margin and val_folds.
- **The 2sym dr10 axis cannot reach n=300 at these margins**: n=211 (`vf8` m08 s30,
  16/21, both kz positive +0.266/+0.094, PBO 0.099, DSR 0.945) and n=128 (m12 s15, 17/21,
  both kz positive +0.355/+0.162, net +0.328 — the highest net of the wave — but PBO 0.170
  / DSR 0.697 fail). 2sym stays a both-kz-positive lever, not an n≥300 lever.
- **plain beats dr10 on the 3sym w45 cell this wave**: dr10-s20 13/21 vs plain-m10-s20 16/21
  vs plain-m10-s30 18/21 / plain-m12 19/21.
- **ECE fails on all 7 new runs** (0.0545–0.0852) — the binding calibration block from
  ROUND21 §5 is unchanged, and it is now one of only two remaining fails. That is exactly the
  arm PR #58 opens (§3).

## 3. PR #58 — `--cal-method {isotonic,platt,auto}` passthrough on the Modal entrypoint (ECE arm)

Main @ `c5b49cb`: `modal_app/app.py` +4 lines — a `cal_method: str = "isotonic"` parameter
on the train entrypoint, passed through to `train()` (both the single-job and batch paths).
The trainer already supports all three methods (`src/sbdrl/train.py`: `platt` = logistic on
the logit, `auto` = fits isotonic AND platt per fold on the expanding val tail and picks by
**val Brier only**, recorded in `metrics.json["calibration"]["selected_counts"]`); the
Modal surface just never exposed it. All W25/W26 runs ran `cal_method=isotonic`
(`selected_counts: {isotonic: 112/167/223}`). Regression test green:
`tests/test_train.py` (`w7-platt` / `w7-auto` cases — per-fold `cal_method` recorded,
`auto` picks the val-Brier minimiser per fold).

**W27 plan (in flight at doc time)**: on the 3sym plain w45 cell — `alpha_margin` {m11,
m12} × `val_folds` {vf8} × `step_days` {s15, s20} × `cal_method` {**platt**, **auto**}, plus
`min_act_rate` 0.20 arms to lift n toward/above 300. Target: a run that keeps PM ≥ 0.05R and
PBO ≤ 0.10 while reaching n ≥ 300 **and** ECE ≤ 0.05 — i.e. closes the last two checks.

## 4. Honesty note — degenerate per-kz bootstrap CI on pooled `--oos` recompute (carried from ROUND21 §1)

The pooled oos parquet has a duplicated `event_time` index; PR #53 resets it to a
RangeIndex and the day-block bootstrap then collapses to a single block, so the gate's
per-kz `ci_lo` prints **equal to the point estimate** on pooled `--oos` runs (visible above:
e.g. AM ci_lo = 0.2767 = the AM point estimate). The `ci>0` arms of `per_kz_expectancy` and
the `per_kz_ci_lower` check therefore reduce to `exp>0` on pooled runs and are
**indicative only** until fixed. **TODO (explicit): fix the per-kz day-block bootstrap CI
on the pooled `--oos` recompute** — carry the original `event_time` date index through the
#53 reset (or group the bootstrap by the pre-reset dates) so per-kz CIs are non-degenerate
again. Do not read significance into the current pooled per-kz CI arms.

## 5. Best-so-far ranking (gate v2 `--oos` excl-London), ties broken by PBO

Top 6 by pass count:

| # | run | gate v2 | PBO | net expR | n | DSR (N) | aucCI-lo | both-kz pos? |
|---|---|---|---|---|---|---|---|---|
| 1 | `pool-w26-3sym-plain-m12-vf8-s20` ★ | **19/21** | **0.007** | **+0.313** | 281 | **0.9998 (95)** | **0.631** | yes (AM +0.293 / PM +0.571) |
| 2 | `pool-w26-3sym-plain-m12` | **19/21** | 0.042 | +0.259 | 276 | 0.992 (95) | 0.609 | yes (AM +0.277 / PM +0.075) |
| 3 | `pool-w25-3sym-plain-m10` | 18/21 | 0.050 | +0.232 | **300** | 0.991 (95) | 0.609 | PM +0.036 < 0.05 (fail) |
| 4 | `pool-w24-3sym-dr10-m10` | 17/21 | 0.071 | +0.203 | 276 | 0.996 (92) | 0.602 | no (PM −0.163) |
| 5 | `pool-w23-w60-s30-3sym` | 17/21 | 0.143 | +0.094 | 310 | 0.688 (88) | 0.604 | no (PM −0.482) |
| 6 | `pool-w26-2sym-dr10-m12-s15` | 17/21 | 0.170 | +0.328 | 128 | 0.697 (95) | 0.554 | yes (AM +0.355 / PM +0.162) |

(Next: `pool-w24-2sym-dr10-m12` 17/21 PBO 0.252 both-kz yes; `pool-w25-2sym-dr10-vf8`
16/21 PBO 0.099 both-kz yes n=211; `pool-w26-3sym-plain-m10-s20` 16/21 PBO 0.103;
`pool-w24-3sym-plain-m08` 16/21 PBO 0.049 n=324; then `pool-w22-w45-dr10-s20` 16/21.)

**No run passes gate v2 individually yet — best is 19/21, and the two missing checks are
the same two for both leaders: `n_trades>=300` and `ece<=0.05`.** The n≥300 ↔ PM≥0.05R
tradeoff from ROUND21 §5 is now resolved in m12's favour (PM +0.075 at n=276), leaving only
the n and ECE pair.

## 6. Next-phase plan (W27 in flight; then)

**W27 is still training** (launched after the W26 batch; results land in ROUND23). Queued
behind it:

1. **W27 (in flight)**: §3 — m11/m12 × vf8 × s15/s20 × cal {platt, auto} + min-act 0.20
   arms on the 3sym plain w45 cell; goal = n ≥ 300 with ECE ≤ 0.05 and PM ≥ 0.05R.
2. **Fill-probability haircut**: gate `--fill-prob 0.8` (ADR-0015 spec B-7) on the frozen
   W21–W26 runs — cheap, no retrain; limit/OTE fills are touch-sensitive.
3. **OTE/tick entry variants**: `ote62`/`ote705`/`ote79` + `etick1` + `fvgbody` invalidation
   on the pooled plain/dr10 label variants (first pooled test of the W20 entry levers).
4. **GC 730d**: `train_size_days=730` on the champion cells (`pool-w26-3sym-plain-m12-vf8-s20`,
   `pool-w26-3sym-plain-m12`, `pool-w25-3sym-plain-m10`) — more folds, watch PBO/DSR.
5. **Fix the per-kz bootstrap CI** on the pooled `--oos` recompute (§4 TODO) so the
   `ci>0` gate arms become meaningful again on pooled runs.
6. **NotebookLM playlist summaries** (MMXM etc.) still pending from the owner.
7. **Promotion rule (unchanged, ROUND19 §5.4 / ROUND20 §6)**: the first run that passes
   gate v2 individually (`--profile v2 --exclude-killzones SB_London --oos …`, all 21
   checks) **and** is Holm-rejected at α = 0.05 over the full ledger (N =
   `n_configs_effective`, now 95, `eval_gate.py --matrix`) is promoted: copy metrics to
   `evals/baseline.json`, push to HF `h0d4r1/sbdrl-models`, advisor packaging per ADR-0010
   (London excluded, `ES_RECOMMENDED_KILLZONES = ("SB_AM","SB_PM")`). `evals/baseline.json`
   stays PRE-FIX until then.

**Files cited:** `runs/{pool-w25-3sym-plain-m10-cd6b9e1-20261217-155311, pool-w25-2sym-dr10-vf8-cd6b9e1-20261217-155725, pool-w25-3sym-dr10-s20-cd6b9e1-20261217-160102, pool-w26-3sym-plain-m12-c098b15-20261217-161141, pool-w26-3sym-plain-m12-vf8-s20-c098b15-20261217-162035, pool-w26-3sym-plain-m10-s20-c098b15-20261217-161531, pool-w26-2sym-dr10-m12-s15-c098b15-20261217-162608}-metrics.json` + `-oos.parquet` (copied read-only from the main checkout into this worktree's `runs/`; originals on volume `sbdrl-runs`), `evals/pool-w2[56]*-metrics.json` (7 new verbatim copies, 101 total), gate outputs of `scripts/eval_gate.py --profile v2 --exclude-killzones SB_London --oos …` (7 runs re-run 2026-12-18 on this branch; v1 / v2 / row-based variants also re-run for the CSV), `docs/analysis/run-metrics.csv` (95 data rows), `docs/council/ROUND21_W22-W25.md`, `docs/council/RESEARCH_PAPER_2026-12-17.md`, `docs/adrs/0014-pooled-multisymbol.md`, `docs/adrs/0010-advisor-packaging.md`, `docs/adrs/0015-w20-spec-driven-levers.md`, `modal_app/app.py` + `src/sbdrl/train.py` + `tests/test_train.py` (PR #58), `scripts/eval_gate.py`, PRs #56, #58. Date: 2026-12-18.
