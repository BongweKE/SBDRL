# Council ROUND 21 — W22–W24 pooled waves readout, pool-filename fix (#56), pure-SB verdict, gap930 falsification, W25 in flight (2026-12-17)

Branch `fix/round21` on main @ `cd6b9e1` (PR **#56** merged this round: pool feature/label
filenames now carry the symbol-set token). This round compiles the **W21–W24 pooled waves**
(W21 `dr10` cells are included in the tables because they are the baseline the W22–W24
variants change one knob against); **W25 is still training and is noted as in-flight in §6**.
All gate numbers are gate v2 = `scripts/eval_gate.py <metrics.json> --profile v2
--exclude-killzones SB_London --oos <oos.parquet>`, re-run 2026-12-17 on this branch
(row-based variants without `--oos` are in `docs/analysis/run-metrics.csv`). "Net" below =
acted expectancy in R at the realistic per-(symbol, killzone) cost, excl-London, from the
`--oos` recompute; AM/PM CIs are day-block bootstrap 95% CIs recomputed from the
`event_time` column (see the caveat at the end of §1). New this round: **13 W21–W24 run rows
appended to `docs/analysis/run-metrics.csv` (75 → 88 data rows)** and **13 metrics files
copied verbatim into `evals/` as `<run_id>-metrics.json`** (`evals/*.json` **81 → 94 files**).
The runs log `n_configs_effective` = 82 (W21) / 85 (W22) / 88 (W23) / 92 (W24) — the Holm
matrix N. Run artifacts: `runs/<run_id>-metrics.json` + `-oos.parquet` (main worktree,
volume `sbdrl-runs`); configs `runs/<run_id>/config.json` on the volume (pulled with
`modal volume get …`). Dataset for all trains: `syncster-data/historical-market-data@eff0dac5`,
`--train-days 365 --min-train-events 30`, embargo 60 bars (ADR-0007), pooled cost model
`cost_model_kind = "pooled_by_symbol"` (ADR-0014; ES AM 0.112R / PM 0.125R / London 1.2R,
NAS100USD AM 0.029R / PM 0.035R / London 0.193R, NQ priced by the same pooled map).

---

## 1. W21–W24 pooled pool runs (gate v2, excl-London `--oos`)

Symbol set: 2sym = ES+NAS100USD, 3sym = ES+NAS100USD+NQ. Label/feature config from
`runs/<run_id>/config.json`: `dr10` = `dolrange` label axis (pool DOL range ≥ 10 pts,
ADR-0015 §2.2), `plain` = no dolrange filter; all drop `htf_` (105/106 feats; the `puresb`
cell also drops `vol_,ofi,poc_,signed_vol` → 98 feats); `m08/m10/m12` = `alpha_margin`
0.08/0.10/0.12; `kelly` = half-Kelly sizing; `loose` = `min_act_rate` 0.2; `s15/s20/s30` =
`step_days`. All `tune_mode=pooled`, Mondrian conformal, `val_folds=5`.

| run | symbols | label/feats | gate v2 | net expR [CI] | AM expR [CI] | PM expR [CI] | n | PBO | DSR (N) | aucCI-lo (base) |
|---|---|---|---|---|---|---|---|---|---|---|
| `pool-w21-w45-dr10-s30` ★2sym-best | 2sym | dr10, 105f, s30 | 15/21 | **+0.276** [−0.046, 0.759] | +0.244 [−0.109, 0.788] | +0.425 [−0.093, 1.040] | 248 | **0.094** | **0.911 (82)** | 0.549 > 0.471 |
| `pool-w21-w60-dr10-s15` | 2sym | dr10, 105f, s15 | 11/21 | +0.103 [−0.242, 0.628] | +0.150 [−0.269, 0.897] | −0.047 [−0.449, 0.434] | 190 | 0.235 | 0.421 (82) | 0.546 > 0.463 |
| `pool-w21-w60-dr10-s30-puresb` | 2sym | dr10 **puresb**, 98f, s30 | 12/21 | +0.083 [−0.187, 0.502] | +0.102 [−0.205, 0.627] | +0.013 [−0.379, 0.486] | 270 | 0.184 | 0.621 (82) | 0.539 > 0.463 |
| `pool-w22-w45-dr10-s20` | 2sym | dr10, 105f, s20 | 16/21 | +0.208 [−0.113, 0.708] | +0.209 [−0.131, 0.756] | +0.204 [−0.384, 0.878] | 214 | 0.109 | 0.929 (85) | 0.556 > 0.471 |
| `pool-w22-w45-dr10-s30-kelly` | 2sym | dr10, 105f, s30, half-Kelly | 13/21 | +0.223 [−0.066, 0.674] | +0.180 [−0.136, 0.706] | +0.425 [−0.093, 1.040] | 247 | 0.115 | 0.832 (85) | 0.548 > 0.471 |
| `pool-w22-w45-dr10-s30-loose` | 2sym | dr10, 105f, s30, min_act 0.2 | 13/21 | +0.228 [−0.069, 0.653] | +0.186 [−0.152, 0.705] | +0.425 [−0.093, 1.040] | 243 | 0.113 | 0.870 (85) | 0.548 > 0.471 |
| `pool-w23-w45-dr10-s20-3sym` | **3sym** | dr10, 106f, s20 | 13/21 | +0.084 [−0.102, 0.354] | +0.140 [−0.056, 0.425] | **−0.421** [−0.771, 0.081] | **370** | 0.176 | 0.591 (88) | 0.606 > 0.468 |
| `pool-w23-w45-dr10-s30-3sym` | **3sym** | dr10, 106f, s30 | 15/21 | +0.212 [−0.008, 0.507] | **+0.270 [+0.021, 0.657]** | −0.145 [−0.507, 0.247] | **337** | **0.033** | **0.996 (88)** | 0.602 > 0.468 |
| `pool-w23-w60-s30-3sym` | **3sym** | plain w60 labels, 106f, s30 | 17/21 | +0.094 [−0.114, 0.421] | +0.147 [−0.071, 0.495] | **−0.482** [−0.796, −0.128] | **310** | 0.143 | 0.688 (88) | 0.604 > 0.459 |
| `pool-w24-2sym-dr10-m10` | 2sym | dr10, 105f, s30, margin 0.10 | 15/21 | +0.228 [−0.120, 0.745] | +0.168 [−0.213, 0.803] | +0.514 [−0.157, 1.323] | 203 | 0.179 | 0.618 (92) | 0.548 > 0.471 |
| `pool-w24-2sym-dr10-m12` | 2sym | dr10, 105f, s30, margin 0.12 | 17/21 | **+0.280** [−0.166, 0.983] | +0.286 [−0.205, 1.086] | +0.247 [−0.399, 1.139] | 148 | 0.252 | 0.458 (92) | 0.549 > 0.471 |
| `pool-w24-3sym-dr10-m10` ★best-so-far | **3sym** | dr10, 106f, s30, margin 0.10 | **17/21** | +0.203 [−0.040, 0.570] | +0.245 [−0.009, 0.644] | −0.163 [−0.645, 0.436] | 276 | **0.071** | **0.996 (92)** | 0.602 > 0.468 |
| `pool-w24-3sym-plain-m08` | **3sym** | plain, 106f, s30, margin 0.08 | 16/21 | +0.204 [−0.025, 0.540] | +0.234 [−0.013, 0.591] | −0.068 [−0.521, 0.473] | **324** | **0.049** | **0.989 (92)** | 0.609 > 0.470 |

- **The `dr10` (DOL-range ≥ 10 pts) label axis is the strongest lever so far**: the W21
  `pool-w21-w45-dr10-s30` cell lifts the 2sym pool from +0.173R (pool-w19-w45-s30, plain
  labels) to **+0.276R net**, PBO 0.094, DSR 0.911, both AM and PM positive — 15/21, the best
  2sym cell in the ledger. Step 20 (`pool-w22-w45-dr10-s20`) keeps both killzones positive
  (+0.209/+0.204) with DSR 0.929 at 16/21 but n=214.
- **3sym pools raise n (310–370, the only cells clearing n ≥ 300) and aucCI-lo (0.60+) but PM
  goes negative in every 3sym cell** (−0.068 to −0.482) — NQ's PM session dilutes the pooled
  PM arm. 3sym is a sample-size win, not yet an expectancy win per killzone.
- **Step-15 and loose/min-act tweaks did not help the pools** (s15: 11/21, PBO 0.235; loose:
  13/21; kelly sizing changed nothing at the unit-cost gate: 13/21 — sizing is off the gate
  path by design, ADR-0011 sized series lives under `oos_trading_sized`).
- **Caveat on per-kz CIs in the gate's `--oos` recompute for pooled runs**: the pooled oos
  parquet has a duplicated `event_time` index, so #53 resets it to a RangeIndex and the
  day-block bootstrap then collapses to a single block — the gate's per-kz `ci_lo` prints
  equal to the point estimate (its `ci>0` check reduces to `exp>0` on pooled runs). The CIs
  in this table are the proper day-block bootstrap CIs recomputed with `event_time` as the
  date index. The pooled net CI from the run's own `cost_sweep@1.0` row (unfiltered) is the
  non-degenerate one.

## 2. Pool filename collision fix (PR #56, main @ `cd6b9e1`)

`features_pool_<suffix>.parquet` / `labels_pool_<suffix>.parquet` were **shared across symbol
sets** — the 3-symbol pool silently overwrote the 2-symbol one. PR #56 puts the symbol-set
token in the name: `features_pool_ES-NAS100USD_w45_….parquet` vs
`features_pool_ES-NAS100USD-NQ_w45_….parquet`.

- Evidence in the configs: every W21–W23 run (2sym **and** 3sym) references the *same*
  `features_pool_w45_slsweep_tpdol_dr10.parquet` (and `..._w60_slsweep_tpdol.parquet`), while
  the W24 runs (after #56, merged 2026-12-17 15:37Z) reference the tokenized names. The W23
  3sym trains (15:16–15:29) overwrote the file the W21/W22 2sym trains (14:40–15:03) had
  written.
- **Consequence**: the W21/W22 2sym feature/label files on the volume no longer hold the 2sym
  content, so any earlier 2sym-vs-3sym comparison that re-read the shared filename (instead
  of the per-run `data_hash`) may have mixed 2sym and 3sym frames. The W24 runs are the first
  clean 2sym-vs-3sym comparison (distinct files, distinct `data_hash` in each config). Treat
  pre-#56 cross-symbol-set feature-file comparisons as suspect; the per-run metrics/oos
  parquets under `runs/<run_id>-*` are unaffected (they are per-run).

## 3. Pure-SB ablation verdict (owner's first-principles question: is volume needed?)

Question (ROUND20 §1, owner inbox): the canonical ICT Silver Bullet entry is price + time
only — do the volume features carry the edge, or does the SB geometry? Verdict, now with a
pooled datapoint:

- **ES single-symbol** (`es-w19-puresb-w45tpdol-s30`, `es-w19-puresb-w60tpdol-s30`, 94 feats):
  dropping all volume features **keeps the ranking edge** (aucCI-lo 0.538 / 0.527 > base
  0.483 / 0.474 PASS) but **net expR ≈ 0 on ES** (−0.018 / −0.001, PBO 0.15–0.17) vs the
  volume-featured ES champion `es-w17-w45tpdol-htfoff` at **+0.146R net, PBO 0.075**.
- **NAS single-symbol** (`nas-w19-puresb-w60tpdol-s15`): pure-SB alone nets **+1.005R**
  (AM +0.987 / PM +1.261), gate 11/21 — statistically the same as the volume-featured NAS
  champion (+1.088R). NAS100USD volume is synthetic (CFD), so this is the clean read.
- **Pooled** (`pool-w21-w60-dr10-s30-puresb`, 98 feats vs 105): net +0.083R, aucCI-lo
  0.539 > 0.463 PASS, gate 12/21 — the pooled pure-SB cell keeps the ranking edge but nets
  less than the volume-featured 2sym cells (+0.276R).
- **Verdict**: SB price+time geometry is what **ranks** setups (aucCI-lo passes everywhere,
  both symbols, single and pooled). The **real-volume confluence features are what pay on ES**
  (net expR net of cost); on synthetic-volume symbols they add nothing. Keep both layers:
  pure-SB core + volume as confluence (consistent with the MMXM playlist, volume only as
  confluence). Run ids: `es-w19-puresb-{w45tpdol,w60tpdol}-s30-*`, `nas-w19-puresb-w60tpdol-s15-*`,
  `pool-w21-w60-dr10-s30-puresb-*` vs `es-w17-w45tpdol-htfoff-*`, `nas-w18-w60tpdol-s15-*`,
  `pool-w21-w45-dr10-s30-*`.

## 4. 9:30-gap falsification (standalone, OOS; artifacts `runs/gap930_{ES,NAS100USD}.json`)

`--job gap930` (ADR-0015) on the raw 1m frames, ES + NAS100USD **2016–2026** (NY sessions,
IANA tz ADR-0003; gap = open of first bar ≥ 09:30 NY − prior session's last 1m bar close;
CE = prev_close + 0.5·gap; "hit" = any bar in [09:30, 10:00] NY touches the CE; Wilson 95% CI):

| symbol | sessions | all-session CE-by-10:00 | top-quartile \|gap\| (n, mean \|gap\|) | ≥1·ATR \|gap\| |
|---|---|---|---|---|
| ES | **3232** | **48.8%** | **31.6% [28.5, 34.8]** (817, 33.0 pts) — larger gaps hit *less* | 47.9% |
| NAS100USD | 990 | 51.2% | **21.8% [17.1, 27.3]** (248, 246 pts) | 48.0% |

The ICT claim ("large 09:30 gap → 50% CE hit within 30 min ~70% of the time") is
**falsified out-of-sample on 1-minute data**: all-session ≈ 49–51% (coin flip), and the
top-quartile "large" gaps hit only 31.6% (ES) / 21.8% (NAS) — the upper Wilson bound is below
35%, nowhere near 70%. Every threshold (top-quartile, ≥0.25/0.5/1·ATR) is marked
`consistent_with_70pct: false` in the artifacts. **The 9:30 gap is not a usable standalone
edge — do not build on it.** (First run in ROUND20 §3; restated here because the W25 plan
still sees it quoted in the owner's playlists.)

## 5. Best-so-far ranking and the remaining gate-v2 gaps

Top 6 runs by gate-v2 pass count (excl-London `--oos`), ties broken by PBO:

| # | run | gate v2 | PBO | net expR | n | DSR (N) | aucCI-lo | both-kz pos? |
|---|---|---|---|---|---|---|---|---|
| 1 | `pool-w24-3sym-dr10-m10` | **17/21** | 0.071 | +0.203 | 276 | 0.996 (92) | 0.602 | no (PM −0.163) |
| 2 | `pool-w23-w60-s30-3sym` | **17/21** | 0.143 | +0.094 | 310 | 0.688 (88) | 0.604 | no (PM −0.482) |
| 3 | `pool-w24-2sym-dr10-m12` | **17/21** | 0.252 | +0.280 | 148 | 0.458 (92) | 0.549 | yes (AM +0.286 / PM +0.247) |
| 4 | `pool-w24-3sym-plain-m08` | 16/21 | **0.049** | +0.204 | **324** | **0.989 (92)** | 0.609 | no (PM −0.068) |
| 5 | `pool-w22-w45-dr10-s20` | 16/21 | 0.109 | +0.208 | 214 | 0.929 (85) | 0.556 | yes (AM +0.209 / PM +0.204) |
| 6 | `pool-w23-w45-dr10-s30-3sym` | 15/21 | **0.033** | +0.212 | **337** | **0.996 (88)** | 0.602 | no (AM CI>0, PM −0.145) |

(Next: `pool-w21-w45-dr10-s30` 15/21 PBO 0.094 both-kz positive n=248; `pool-w24-2sym-dr10-m10`
15/21 PBO 0.179; then the ROUND20 champions `pool-w19-puresb-w60-s15` 14/21,
`pool-w19-w45-s30` 13/21.)

**No run yet passes gate v2 individually.** The remaining gaps, concretely — no run has
*simultaneously*:
1. **n ≥ 300** — reached only by 3sym cells (310–370); all 2sym cells are ≤ 270. Every 3sym
   cell has **PM negative**, so n ≥ 300 and both-kz-positive do not co-occur yet.
2. **PBO ≤ 0.10 + DSR ≥ 0.90 together** — reached by `pool-w21-w45-dr10-s30` (0.094 / 0.911,
   but n=248), `pool-w23-w45-dr10-s30-3sym` (0.033 / 0.996), `pool-w24-3sym-dr10-m10`
   (0.071 / 0.996), `pool-w24-3sym-plain-m08` (0.049 / 0.989).
3. **both-kz exp ≥ 0.05R with CI > 0** — reached by the 2sym dr10 cells (`pool-w21-w45-dr10-s30`
   AM +0.244 / PM +0.425; `pool-w22-w45-dr10-s20`; `pool-w24-2sym-dr10-m12`), all with n < 300.
4. **calibration block** — the binding constraint everywhere: ECE ≤ 0.05 fails on 12/13 new
   runs (only `pool-w23-w60-s30-3sym` at 0.0474 passes; rest 0.052–0.101), and conformal
   coverage pooled + per-kz in [0.85, 0.95] fails on almost all (pooled 0.824–0.873;
   `pool-w24-3sym-plain-m08` pooled 0.8507 just passes but its AM per-kz 0.8468 fails).

So the scoreboard: **expectancy/ranking/PBO/DSR are close; calibration (ECE + coverage) is the
hardest remaining block**, and the n ≥ 300 ↔ both-kz-positive tradeoff is the second.

## 6. Next-phase plan (W25+, in flight)

**W25 is still training** (launched after the W24 batch; results land in ROUND22). Queued
behind it:

1. **Density knobs on the dr10 pools**: `step_days` {15, 20} × `min_act_rate` {0.2, 0.25, 0.3}
   on the 2sym dr10 w45 cell and the 3sym dr10 cell (the n ≥ 300 cells), plus a `val_folds=8`
   arm — goal: n ≥ 300 with both AM and PM positive.
2. **Fill-probability haircut**: gate `--fill-prob 0.8` (ADR-0015 spec B-7) on the frozen
   W21–W24 runs — cheap, no retrain; limit/OTE fills are touch-sensitive.
3. **OTE/tick entry variants**: `ote62`/`ote705`/`ote79` + `etick1` + `fvgbody` invalidation
   on the pooled dr10 label variants (first pooled test of the W20 entry levers).
4. **GC 730d**: `train_size_days=730` on the champion cells (pool-w21-w45-dr10-s30,
   pool-w24-3sym-dr10-m10) — more folds, watch PBO/DSR.
5. **Calibration block**: isotonic recalibration on the pooled val tails + coverage-band
   tuning per killzone to get ECE ≤ 0.05 and coverage into [0.85, 0.95] pooled and per-kz —
   the binding gate block in §5.
6. **NotebookLM playlist summaries** (MMXM etc.) still pending from the owner — needed to
   finalize the confluence-vs-entry feature split in §3.
7. **Promotion rule (unchanged, ROUND19 §5.4 / ROUND20 §6)**: the first run that passes gate v2
   individually (`--profile v2 --exclude-killzones SB_London --oos …`, all 21 checks) **and**
   is Holm-rejected at α = 0.05 over the full ledger (N = `n_configs_effective`, now 92,
   `eval_gate.py --matrix`) is promoted: copy metrics to `evals/baseline.json`, push to HF
   `h0d4r1/sbdrl-models`, advisor packaging per ADR-0010 (London excluded,
   `ES_RECOMMENDED_KILLZONES = ("SB_AM","SB_PM")`). `evals/baseline.json` stays PRE-FIX until
   then.

**Files cited:** `runs/{pool-w21-w45-dr10-s30-915fdd7-20261217-144053, pool-w21-w60-dr10-s15-915fdd7-20261217-144355, pool-w21-w60-dr10-s30-puresb-915fdd7-20261217-144955, pool-w22-w45-dr10-s20-915fdd7-20261217-145859, pool-w22-w45-dr10-s30-kelly-915fdd7-20261217-150348, pool-w22-w45-dr10-s30-loose-915fdd7-20261217-145554, pool-w23-w45-dr10-s20-3sym-915fdd7-20261217-152401, pool-w23-w45-dr10-s30-3sym-915fdd7-20261217-151635, pool-w23-w60-s30-3sym-915fdd7-20261217-152939, pool-w24-2sym-dr10-m10-cd6b9e1-20261217-154145, pool-w24-2sym-dr10-m12-cd6b9e1-20261217-154456, pool-w24-3sym-dr10-m10-cd6b9e1-20261217-154146, pool-w24-3sym-plain-m08-cd6b9e1-20261217-154528}-metrics.json` + `-oos.parquet` (main worktree / volume `sbdrl-runs`), `runs/<run_id>/config.json` (volume), `runs/gap930_{ES,NAS100USD}.json` (volume), gate outputs of `scripts/eval_gate.py --profile v2 --exclude-killzones SB_London --oos …` (13 runs re-run 2026-12-17 this branch; v1 / v2 / row-based variants also re-run for the CSV), `evals/pool-w2[1-4]*-metrics.json` (13 new verbatim copies, 94 total), `docs/analysis/run-metrics.csv` (88 data rows), `docs/council/ROUND20_W19-W20.md`, `docs/council/ROUND19_W18.md`, `docs/council/RESEARCH_PAPER_2026-12-17.md`, `docs/research/inbox/ict-sb-validation-spec-2026-12-17.md`, `docs/adrs/0014-pooled-multisymbol.md`, `docs/adrs/0015-w20-spec-driven-levers.md`, `scripts/eval_gate.py`, PR #56. Date: 2026-12-17.
