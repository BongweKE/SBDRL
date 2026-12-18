# Council ROUND 25 — W33–W34 FINAL readout: `--mondrian-pthresh` (PR #63) + min-act 0.10 wave; final honest re-gate (PR #62+#65) of the top-5 — all 18/21; Holm matrix over the 44-run ledger 0/44 rejected; PROMOTION DECISION: `pool-w30-3sym-mon-auto-ma20` promoted as the working baseline (2026-12-18)

Branch `fix/round25` on main @ `1bda87b` (PR **#65** merged this round: event_time dates
passed into `cost_sweep_with_ci`, so the **pooled** expectancy CI is now a real day-block CI
too — before #65 the pooled `expectancy_ci_lower` was degenerate and the pooled ci>0 arm
reduced to exp>0; PR #62 had already fixed the per-kz CIs). This round compiles the **W33 and
W34 pooled waves (8 runs, all with `--mondrian-pthresh`)**, the **final honest re-gate of the
top-5 runs** with the fully fixed gate, the **Holm matrix over the 44-run W21–W32 ledger**, and
the **promotion decision (§5, owner-delegated)**. All gate numbers below are gate v2 =
`scripts/eval_gate.py <metrics.json> --profile v2 --exclude-killzones SB_London --oos <oos.parquet>`,
re-run 2026-12-18 on this branch in this worktree after read-only copying the artifacts from
the main checkout. "Net" = acted expectancy in R at the realistic per-(symbol, killzone) cost,
excl-London, from the `--oos` recompute; per-kz values show `exp (ci_lo)`. The row-based
variants without `--oos` are in `docs/analysis/run-metrics.csv`. New this round: **8 W33–W34
run rows appended to `docs/analysis/run-metrics.csv` (119 → 127 data rows)** and **8 metrics
files copied verbatim into `evals/`** (`evals/*.json` **126 → 134 files**); the matching
`-oos.parquet` frames are copied into `runs/` in this worktree (gitignored) for gate re-runs.
The runs log `n_configs_effective` = **95** — the Holm matrix N. Run artifacts:
`runs/<run_id>-metrics.json` + `-oos.parquet` (main checkout / volume `sbdrl-runs`). Dataset
for all trains: `syncster-data/historical-market-data@eff0dac5`, `--train-days 365
--min-train-events 30`, embargo 60 bars (ADR-0007), pooled cost model `cost_model_kind =
"pooled_by_symbol"` (ADR-0014; ES AM 0.112R / PM 0.125R / London 1.2R, NAS100USD AM 0.029R /
PM 0.035R / London 0.193R, NQ AM 0.027R / PM 0.039R / London 0.353R, GC AM 0.068R / PM
0.190R / London 0.722R, **SI AM 3.56R / PM 5.03R / London 27.8R** — silver's tiny point value
makes its realistic cost prohibitive; that is why the 5sym arms fail the pooled CI).

---

## 1. W33 pooled wave — PR #63 `--mondrian-pthresh` at min-act 0.20 (gate v2, excl-London `--oos`, re-run post-#62+#65, 21 checks)

Symbol set: 4sym = ES+NAS100USD+NQ+GC (107 feats, 2457 events), 5sym = +SI (108 feats, 2531
events). All runs: m12 vf8 s20, `ma20` = min_act_rate 0.20, `mp` = `--mondrian-pthresh` (per-kz
act threshold refined on the pooled val tail, PR #63). Config tokens as in ROUND24.

| run (short) | cal | gate | net expR (CIlo) | AM expR (ci_lo) | PM expR (ci_lo) | n | PBO | DSR (N) | ECE | breakeven | remaining fails |
|---|---|---|---|---|---|---|---|---|---|---|---|
| w33 `4sym-monauto-ma20-mp` ★ | auto + mondrian + mp | **18/21** | +0.269 (**+0.044**) | +0.261 (**+0.027**) | +0.365 (−0.550) | 305 | **0.006** | 0.9994 (95) | 0.0690 FAIL | 5.44R | PM ci>0, ≥2/3, ECE |
| w33 `4sym-monplatt-ma20-mp` | platt + mondrian + mp | 16/21 | +0.201 (−0.013) | +0.216 (−0.004) | ~0.000 (−0.633) | 332 | 0.011 | 0.9993 (95) | 0.0530 FAIL | 4.27R | pooled ci>0, AM ci, PM ci, ≥2/3, ECE |
| w33 `4sym-platt-ma20-mp` | platt + mp | 16/21 | +0.193 (−0.031) | +0.238 (−0.009) | −0.164 (−0.633) | 289 FAIL | 0.034 | 0.9994 (95) | **0.0476 PASS** | 4.14R | pooled ci>0, n, AM ci, PM ci, ≥2/3 |
| w33 `5sym-monauto-ma20-mp` | 5sym auto + mp | 15/21 | +0.222 (−0.032) | +0.210 (−0.056) | +0.361 (−0.550) | 296 FAIL | 0.005 | 0.9997 (95) | 0.0632 FAIL | 2.84R | pooled ci>0, n, AM ci, PM ci, ≥2/3, ECE |

Full run ids: `runs/pool-w33-{4sym-m12-vf8-s20-monauto-ma20-mp-fb0e0af-20261218-075808,
4sym-m12-vf8-s20-monplatt-ma20-mp-fb0e0af-20261218-081542,
4sym-m12-vf8-s20-platt-ma20-mp-fb0e0af-20261218-080342,
5sym-m12-vf8-s20-monauto-ma20-mp-fb0e0af-20261218-081043}-*`. Note vs the as-run scores:
PR #65 made the pooled CI real, and the three non-monauto W33 arms have pooled CIlo < 0, so
each drops exactly one check versus the pre-#65 gate (17/21 → 16/21, 16/21, 16/21 as-run →
16/21, 16/21, 15/21 re-run). The monauto arm keeps pooled CIlo +0.044 PASS.

## 2. W34 pooled wave — min-act 0.10 + `--mondrian-pthresh` (same gate, 21 checks)

Hypothesis: lowering min-act 0.20 → 0.10 raises the act rate (more trades → n≥300 PASS, more
PM trades → narrower PM day-block CI), at the price of lower per-trade quality.

| run (short) | config | gate | net expR (CIlo) | AM expR (ci_lo) | PM expR (ci_lo) | n | PBO | DSR (N) | ECE | breakeven | remaining fails |
|---|---|---|---|---|---|---|---|---|---|---|---|
| w34 `4sym-platt-ma10-mp` ★ | 4sym m12 s20 platt ma10 mp | **18/21** | +0.160 (**+0.006**) | +0.166 (**+0.012**) | +0.090 (−0.670) | 162 FAIL | 0.016 | 0.9920 (95) | **0.0476 PASS** | 3.81R | n, PM ci, ≥2/3 |
| w34 `4sym-monauto-ma10-mp` | 4sym m12 s20 mon auto ma10 mp | 17/21 | +0.215 (**+0.064**) | +0.142 (**+0.018**) | **+1.651 (−0.206)** | 207 FAIL | 0.009 | 0.9953 (95) | 0.0690 FAIL | 4.72R | n, PM ci, ≥2/3, ECE |
| w34 `5sym-monauto-ma10-mp` | 5sym mon auto ma10 mp | 15/21 | +0.160 (−0.008) | +0.084 (−0.064) | +1.642 (−0.185) | 206 FAIL | 0.009 | 0.9959 (95) | 0.0632 FAIL | 2.44R | pooled ci>0, n, AM ci, PM ci, ≥2/3, ECE |
| w34 `4sym-s15-monplatt-ma10-mp` | 4sym m12 **s15** mon platt ma10 mp | 12/21 | +0.094 (−0.059) | +0.102 (−0.049) | −0.463 (−1.125) | 146 FAIL | **0.121 FAIL** | **0.6235 FAIL** (95) | 0.0513 FAIL | 2.67R | pooled ci, n, AM ci, PM ci, ≥2/3, PBO, DSR, ECE, cov PM |

Full run ids: `runs/pool-w34-{4sym-m12-vf8-s20-platt-ma10-mp-1bda87b-20261218-084113,
4sym-m12-vf8-s20-monauto-ma10-mp-1bda87b-20261218-082925,
4sym-m12-vf8-s15-monplatt-ma10-mp-1bda87b-20261218-083422,
5sym-m12-vf8-s20-monauto-ma10-mp-1bda87b-20261218-084642}-*.

## 3. W33/W34 verdicts

- **`--mondrian-pthresh` works as designed but does not move the gate.** w33
  `4sym-monauto-ma20-mp` ties the honest best at **18/21** with the best PBO seen anywhere
  (**0.006**), n=305 PASS, pooled CIlo **+0.044**, AM +0.261 (ci_lo **+0.027**) — but PM is
  still +0.365 (ci_lo −0.550): the per-kz threshold raised the PM act rate without closing the
  PM day-block CI. The PM ci>0 blocker is statistically hard at ~150 PM trades, not a knob
  problem (§5).
- **min-act 0.10 buys a huge PM point at the price of n.** w34 `4sym-monauto-ma10-mp`:
  PM point **+1.651R** (ci_lo −0.206, the narrowest PM CI yet) and pooled CIlo +0.064 — but
  n=207 FAIL and ECE 0.0690 still FAIL: 17/21. The trade is real (ma20→ma10: PM +0.365→+1.651,
  n 305→207) but neither arm clears both n≥300 and PM ci>0.
- **platt at ma10 reaches ECE PASS with an AM ci>0 — but n collapses.** w34
  `4sym-platt-ma10-mp`: **18/21**, ECE **0.0476 PASS**, AM +0.166 (ci_lo +0.012), pooled CIlo
  +0.006, PM +0.090 (ci_lo −0.670) — fails only n=162, PM ci, ≥2/3. Same family as the w32
  m00 global platt (ECE 0.0474 PASS, PM −0.236): platt reaches ECE≤0.05 by compressing the
  mid-range where the PM edge lives.
- **s15 + ma10 collapses** (12/21, PBO 0.121, DSR 0.62): more folds (223) × lower act rate
  starves the val tail; not a direction.
- **5sym (add SI) is a cost trap**: SI's realistic cost is AM 3.56R / PM 5.03R / London 27.8R,
  so the pooled CIlo goes negative even at a positive point (w33-5sym −0.032, w34-5sym −0.008)
  — 15/21. The 5sym pool adds events but the SI rows dominate the cost model. Drop SI; keep
  4sym.
- **Null crosses confirmed again**: margin 0.11/0.12 × min-act 0.15/0.20 produced byte-identical
  runs in W28 and W31; mdl100 collapsed in W32 (11/21, 80% constant folds); none of the ten waves
  of knobs moved the PM ci>0 / ECE pair.

## 4. Final honest re-gate of the top-5 (gate v2 excl-London `--oos`, post-#62 **and** post-#65, 2026-12-18)

| run | gate | net expR (CIlo) | n | AM (ci_lo) | PM (ci_lo) | PBO | DSR (N) | ECE | breakeven | fails |
|---|---|---|---|---|---|---|---|---|---|---|
| w30 `3sym-mon-auto-ma20` ★★ PROMOTED | **18/21** | +0.264 (**+0.045**) | 318 | +0.256 (**+0.042**) | +0.361 (−0.512) | 0.011 | 0.9996 (95) | 0.0698 FAIL | 5.36R | PM ci, ≥2/3, ECE |
| w30 `4sym-mon-auto-ma20` | **18/21** | +0.236 (**+0.017**) | 330 | +0.226 (**+0.012**) | +0.365 (−0.550) | 0.019 | 0.9983 (95) | 0.0690 FAIL | 4.94R | PM ci, ≥2/3, ECE |
| w32 `4sym-s15-monauto-ma20` | **18/21** | +0.249 (**+0.012**) | 325 | +0.249 (**+0.011**) | +0.257 (−0.847) | 0.013 | 0.9997 (95) | 0.0835 FAIL | 5.36R | PM ci, ≥2/3, ECE |
| w33 `4sym-monauto-ma20-mp` | **18/21** | +0.269 (**+0.044**) | 305 | +0.261 (**+0.027**) | +0.365 (−0.550) | **0.006** | 0.9994 (95) | 0.0690 FAIL | 5.44R | PM ci, ≥2/3, ECE |
| w34 `4sym-platt-ma10-mp` | **18/21** | +0.160 (**+0.006**) | 162 FAIL | +0.166 (**+0.012**) | +0.090 (−0.670) | 0.016 | 0.9920 (95) | **0.0476 PASS** | 3.81R | n, PM ci, ≥2/3 |

Full ids: `runs/pool-w30-3sym-m12-vf8-s20-mon-auto-ma20-9bf6dd1-20261218-062000`,
`pool-w30-4sym-m12-vf8-s20-mon-auto-ma20-9bf6dd1-20261218-062456`,
`pool-w32-4sym-m12-vf8-s15-monauto-ma20-9bf6dd1-20261218-071908`,
`pool-w33-4sym-m12-vf8-s20-monauto-ma20-mp-fb0e0af-20261218-075808`,
`pool-w34-4sym-m12-vf8-s20-platt-ma10-mp-1bda87b-20261218-084113` (each `-metrics.json` +
`-oos.parquet`). **Five runs sit at the honest ceiling 18/21**; the two remaining checks in the
four mon-auto runs are always the same pair: PM per-kz ci>0 and ECE≤0.05 (plus the ≥2/3
consequence). AM ci_lo>0 in all five (three at pre-#62 too: w30-3sym +0.042, w32-s15 +0.011,
w26 +0.052). PR #65 changed the pooled CI only: w30-3sym pooled CIlo is now **+0.045** (was
degenerate).

## 5. Holm matrix over the ledger + PROMOTION DECISION (owner-delegated)

**Holm matrix** (`scripts/eval_gate.py --matrix /tmp/matrix44.json --profile v2`, matrix =
the **44 pool runs W21–W32** in `evals/`, α=0.05, **no `--oos` recompute → London INCLUDED →
conservative** — the per-run p-values come from each run's own `cost_sweep[1.0R]` bootstrap CI
computed with London's 1.2R cost inside, which drags expectancy down):

- **FAMILY-WISE (Holm): 0/44 hypotheses rejected at α=0.05.** Smallest p = **0.2281**
  (`pool-w32-4sym-m12-vf8-s15-monauto-ma20-9bf6dd1-20261218-071908`), then 0.3013 (w31 mdl50),
  0.361 (w30 mon-platt-m05) — every Holm-adjusted p = 1. No run in the ledger is
  family-wise significant at 5%.
- Matrix PBO note OK: max per-run PBO 0.287 (mdl100) vs the 0.35 matrix bar.
- **DSR N=M consistency**: all 31 runs from W25 onward log `n_configs_effective=95` = the
  current matrix size M (consistent); the 13 older runs (W21–W24) log 82–92 — the matrix grew
  after they ran, so the matrix-mode N=M check flags them (expected, documented; the per-run
  gates re-run with `--oos` are the ones in §1–§4).
- **Matrix-mode caveat (explicit)**: without `--oos`, the matrix p-values are computed on the
  all-killzone event set (London included at 1.2R on ES), so they are *conservative* (harder to
  reject). The `--oos` excl-London re-gates in §1–§4 are the primary numbers; the matrix is
  the family-wise multiplicity control. Conclusion: across 95 searched configs, **no run's
  acted expectancy is statistically distinguishable from zero at family α=0.05** — the point
  estimates are positive and stable (PBO ≤ 0.03 for all top runs, DSR ≥ 0.998), but the ledger
  does not prove an edge at 5% family-wise.

**PROMOTION DECISION (owner delegated to this council, 2026-12-18):** promote
**`pool-w30-3sym-m12-vf8-s20-mon-auto-ma20-9bf6dd1-20261218-062000`** as the **working
baseline** — the AM/PM-only ES advisor (`ES_RECOMMENDED_KILLZONES = ("SB_AM","SB_PM")`, London
no-trade, per ADR-0010). Rationale: highest pooled CI lower bound (**+0.045R**), n=318 PASS,
PBO 0.011, DSR 0.9996 (N=95 logged), breakeven 5.36R vs ~0.11–0.13R realistic RTH cost, AM
per-kz ci>0 (+0.042), 0/167 constant folds, positive-year fraction 1.0. w33-monauto-mp is the
runner-up (CIlo +0.044, PBO 0.006) and is kept as the challenger; w34-platt-ma10-mp is the ECE
family representative (ECE 0.0476 PASS) but n=162.

**Honest caveats attached to the promotion** (gate v2 status **18/21**, documented, not hidden):
1. **PM per-kz ci>0 FAILs** — PM point +0.361R but day-block CI [−0.512, +1.23] with only ~150
   PM trades; the PM edge is plausible, not proven. This is statistically hard, not a tuning
   problem: ten waves of knobs never moved it (null crosses: margin 0.11/0.12 × min-act
   0.15/0.20 byte-identical in W28/W31; mdl100 collapsed; 5sym SI costs 3.6–27.8R; mp raised
   the PM act rate; ma10 raised the PM point to +1.65R but halved n).
2. **ECE 0.0698 > 0.05 bar** — the top probability bin is over-confident (conf 0.97 vs acc
   ~0.80); only the platt family passes ECE (0.0474–0.0476) and it flips the PM point
   negative or collapses n. Blending calibrators offline does not help (within-bin dispersion).
3. **Holm family-wise: 0/44 rejected** (§5) — the working baseline is the best point estimate
   under PBO/DSR control, not a 5%-significant proof. `evals/baseline.json` stays PRE-FIX for
   the formal gate-passing promotion rule (ROUND19 §5.4); the working baseline is recorded here
   and in `docs/PROGRESS_BRIEF_2026-12-18.md`.

## 6. Remaining research directions (carried, updated)

1. **PM statistical power** — the only lever left on PM ci>0: more PM trades (longer history
   via GC-730d-style extensions for ES/NQ/NAS, or lower costs via better entries) and/or a
   structurally higher PM expectancy; ~150 PM trades cannot clear a day-block CI at +0.36R.
2. **ECE calibration** — top-bin overconfidence persists across auto/mondrian/s15/mdl50/mp;
   per-kz base rates AM 0.56 / London 0.51 / PM 0.245 make one global curve miscalibrated at
   both ends; blending does not fix within-bin dispersion. Try per-kz *calibration curves*
   (not just thresholds) or temperature scaling per killzone.
3. **Fill-probability haircut** `--fill-prob 0.8` on the frozen W21–W34 runs (cheap, no
   retrain; limit/OTE fills are touch-sensitive).
4. **OTE/tick entry variants** (W20 `ote62/ote705/ote79`, `etick<n>`) on the promoted cell.
5. **1h-bias under the pool regime** — the W15c 1h arms ran single-symbol; re-test under the
   pooled multi-symbol setup.
6. **NotebookLM summaries** of the council docs — pending owner-side.
7. Promotion mechanics for a future full pass: first run passing all 21 gate-v2 checks
   `--oos` excl-London **and** Holm-rejected at α=0.05 over the ledger (N=95, `--matrix`)
   goes to `evals/baseline.json` + HF `h0d4r1/sbdrl-models` per ADR-0010.

## 7. Files cited

`runs/pool-w33-{4sym-m12-vf8-s20-monauto-ma20-mp-20261218-075808,
4sym-m12-vf8-s20-monplatt-ma20-mp-20261218-081542,
4sym-m12-vf8-s20-platt-ma20-mp-20261218-080342,
5sym-m12-vf8-s20-monauto-ma20-mp-20261218-081043}-fb0e0af-*`,
`runs/pool-w34-{4sym-m12-vf8-s20-monauto-ma10-mp-20261218-082925,
4sym-m12-vf8-s15-monplatt-ma10-mp-20261218-083422,
4sym-m12-vf8-s20-platt-ma10-mp-20261218-084113,
5sym-m12-vf8-s20-monauto-ma10-mp-20261218-084642}-1bda87b-*`,
`runs/pool-w30-{3sym-m12-vf8-s20-mon-auto-ma20-20261218-062000,
4sym-m12-vf8-s20-mon-auto-ma20-20261218-062456}-9bf6dd1-*`,
`runs/pool-w32-4sym-m12-vf8-s15-monauto-ma20-20261218-071908-9bf6dd1-*` — each `-metrics.json` +
`-oos.parquet` (copied read-only from the main checkout into this worktree's `runs/`;
originals on volume `sbdrl-runs`), `evals/pool-w3[34]*-metrics.json` (8 new verbatim copies,
134 total), gate outputs of `scripts/eval_gate.py --profile v2 --exclude-killzones SB_London
--oos …` (8 W33/W34 runs + 3 top-5 re-gates, all post-#62+#65, plus v1 / v2 / row-based
v2-excl-London variants for the CSV), Holm matrix report `eval_gate.py --matrix` over the 44
W21–W32 `evals/pool-*.json` (α=0.05, no `--oos`), `docs/analysis/run-metrics.csv` (127 data
rows), `docs/council/ROUND24_W31-W33.md`, `docs/PROGRESS_BRIEF_2026-12-18.md`,
`scripts/eval_gate.py` (PRs #62, #65), `modal_app/app.py` + `src/sbdrl/train.py` (PR #63),
PRs #58, #60, #62, #63, #65. Date: 2026-12-18.
