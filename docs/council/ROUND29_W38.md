# Council ROUND 29 — W38 readout: longer-OOS-span hypothesis REJECTED; fill-prob haircut is scale-only; looser margin buys n at the cost of PM; ceiling 18/21 holds across W21–W38 (70 pool runs) — 2026-12-19

Branch `fix/round29` on main @ `c44fb4e`, PR **#82**. Docs-only round: no code changed; this round
compiles the **W38 pooled wave (3 runs + 1 gate-side variant)** and its verdicts. All gate numbers
below are gate v2 = `scripts/eval_gate.py <metrics.json> --profile v2 --exclude-killzones SB_London --oos <oos.parquet>`,
**re-run in this worktree** on read-only copies of the artifacts (from the `sbdrl-runs` volume staging
`/tmp/w38/runs` into this worktree's `runs/`, gitignored); the re-run is **byte-identical on every
check value to the wave-time gate outputs** (`/tmp/w38/logs/gate-td300.txt`, `gate-td330.txt`,
`gate-td300-m10.txt`, `gate-td300-fp08-fp0.8.txt` — diffed `[PASS]/[FAIL]` + `value=` lines on all 3
runs + the fp08 variant). "Net" = acted expectancy in R at the realistic per-(symbol, killzone) cost
(ADR-0014), excl-London, from the `--oos` recompute; per-kz values show `exp (ci_lo)`. The row-based
variants (no `--oos`) are in `docs/analysis/run-metrics.csv`. New this round: **3 W38 run rows
appended to `docs/analysis/run-metrics.csv` (139 → 142 data rows)** (generator validated byte-for-byte
against the existing W37 5sym-s15 row first) and **3 metrics files copied verbatim into `evals/`
(146 → 149 files)**; the matching `-oos.parquet` frames are in `runs/` (gitignored) with the re-run
gate outputs (`*-gate-regate.txt`, the fp08 variant `*-gate-fp08.txt`, plus `-gate-v1.txt` /
`-gate-v2.txt` / `-gate-v2excl.txt` row-based for the CSV). Dashboard
`dashboard/public/data/metrics.json` extended: 3 W38 rows appended to `ledger` (71 → 74) and a `W38`
entry appended to `waves` (17 → 18), schema unchanged (verified against `dashboard/lib/metrics.ts`
`LedgerRow`/`WaveRow`; JSON re-serialized at the file's native indent=1, diff = 42 insertions /
1 deletion). The fp08 variant is gate-side only (same run id, `--fill-prob 0.8`), so it gets **no CSV
row** — the csv schema has no note column; it is documented here and in `docs/changes.md`. All W38
runs: 5sym pool = ES+GC+NAS100USD+NQ+SI (2531 events, 108 feats), `shrink`+`cal_mondrian`, s15
(step-days 15), val_folds 8, embargo 60 bars, dataset
`syncster-data/historical-market-data@eff0dac`, `n_configs_effective` = 95 — parents are the W37
`pool-w37-5sym-shrink-mon-s15-375a56f-20261218-212115` 18/21 (n=277, PM +0.069 ci −0.612, ECE 0.0487).
W38 grid: train-days 365→300 (`td300`), 365→330 (`td330`), and td300 with looser
`alpha_margin` 0.12→0.10 (`td300-m10`); plus a gate-side `--fill-prob 0.8` haircut on td300 (`fp08`,
no retrain).

---

## 1. W38 pooled wave — gate v2, excl-London `--oos`, re-run in this worktree, 21 checks

Hypotheses (from ROUND28 §2.5 and the W38 plan): (a) does a **longer OOS span** (shorter train window
→ older test events) add acted trades and lift the pooled CI / ECE / DSR? (b) can a **gate-side
fill-probability haircut** (`--fill-prob 0.8`, spec B-7 / ADR-0015) rescue td300's ci>0? (c) does a
**looser alpha margin** (0.12→0.10) buy n≥300 without poisoning PM?

| run (short) | lever | gate | net expR (CIlo) | AM expR (ci_lo) | PM expR (ci_lo) | n | PBO | DSR (N) | ECE | breakeven | remaining fails |
|---|---|---|---|---|---|---|---|---|---|---|---|
| w38 `td300` | train 300d | **13/21** | +0.004 (**−0.144**) FAIL | −0.0002 (−0.149) FAIL | +0.046 (−0.431) FAIL | 289 FAIL | 0.076 | **0.742 FAIL** (95) | **0.0505 FAIL** | 1.03R | exp≥0.05, pooled ci, n, AM, PM ci, ≥2/3, DSR, ECE |
| w38 `td330` | train 330d | **15/21** | +0.174 (**−0.091**) FAIL | +0.185 (−0.098) FAIL | +0.068 (−0.632) FAIL | 294 FAIL | 0.042 | 0.987 (95) | **0.0658 FAIL** | 2.47R | pooled ci, n, AM ci, PM ci, ≥2/3, ECE |
| w38 `td300-m10` | margin 0.10 | **15/21** | +0.128 (**−0.112**) FAIL | +0.161 (−0.091) FAIL | **−0.159** (−0.584) FAIL | **327 PASS** | 0.071 | 0.950 (95) | 0.0505 FAIL | 2.15R | pooled ci, AM ci, PM exp+ci, ≥2/3, ECE, PM coverage 0.842 |
| w38 `td300` + fp08 (gate-side) | `--fill-prob 0.8` | **13/21** | +0.003 (**−0.115**) FAIL | −0.0002 (−0.120) | +0.037 (−0.345) | 289 FAIL | 0.076 | 0.742 FAIL | 0.0505 FAIL | ~0.83R | same 8 fails — every value = 0.8 × td300 |

Full run ids: `runs/pool-w38-5sym-shrink-mon-s15-{td300-8e2347d-20261219-035319,
td330-8e2347d-20261219-035320, td300-m10-8e2347d-20261219-035321}-*` (each `-metrics.json` +
`-oos.parquet` + `-config.json`). Row-based gate variants for the CSV: 8/14, 13/22, 10/20 (td300);
10/14, 15/22, 13/20 (td330); 10/14, 14/22, 13/20 (td300-m10). Excl-London `--oos` event counts:
1734/2358 (td300, 227 folds), 1729/2351 (td330, 225 folds), 1734/2358 (td300-m10) — vs W37 parent
1717/2336 (223 folds). Acted PM trades (excl-London, from the `--oos` parquet): **27 (td300, PM base
0.2452), 26 (td330, base 0.2443), 33 (td300-m10, base 0.2452) — vs 30 at the W37 parent (base 0.2459)**.
Per-kz PR-AUC ci_lo (PASS in all arms): td300 AM 0.684 / PM 0.355; td330 AM 0.688 / PM 0.341; td300-m10
AM 0.684 / PM 0.355 (m10 shares td300's model — only the act margin moved). Pooled PR-AUC ci_lo:
0.6037 > base 0.4584 (td300/m10), 0.6042 > 0.4577 (td330). Coverage OOS: 0.874 / 0.871 / 0.852 (m10's
PM coverage 0.842 FAILs the [0.85, 0.95] band).

## 2. Verdicts

1. **Longer-OOS-span hypothesis REJECTED.** Shortening the train window 365→300d (227 folds, OOS span
   extended to 2358 events, oldest events included) does **not** add usable signal: td300 lands at
   **13/21** — worse than the W37 parent 18/21 — with pooled CI −0.144 FAIL, ECE 0.0505 FAIL (just over
   the 0.05 bar), and DSR 0.742 FAIL; td330 (15/21) keeps ECE 0.0658 FAIL and pooled CI −0.091. Older
   OOS events **degrade** CI/ECE/DSR, and the acted PM count does **not** rise (27/26 vs 30 at W37) —
   the extra span adds mostly AM trades (262/268 acted AM) at near-zero expectancy. The W37 18/21 config
   (train 365d, s15) remains the best arm of the wave.
2. **The `--fill-prob 0.8` haircut is a pure linear scale and can never fix ci>0.** Every fp08 value is
   exactly 0.8 × the td300 value (pooled ci −0.11486 = 0.8 × −0.14357; PM +0.0367 ci −0.3449 =
   0.8 × (+0.0459, −0.4311); breakeven 1.03R → ~0.83R). Scaling a negative CI lower by a positive
   constant leaves it negative — the haircut can only *shrink* magnitudes, so it is structurally
   incapable of lifting ci_lo>0. Gate-side pessimism adjustments are rejected as a lever; recorded as a
   no-op variant (13/21, same 8 fails).
3. **Looser margin (0.12→0.10) buys n at the cost of PM expectancy.** td300-m10 reaches **n=327 PASS**
   (the only W38 arm over 300) with DSR 0.950 PASS, but PM flips **negative** (−0.159, ci −0.584) and PM
   conformal coverage drops out of band (0.842 FAIL), pooled ci −0.112. The extra acted trades are
   precisely the thin PM tail the margin was filtering. 15/21 — no better than td330, and it breaks a
   previously-passing check class (coverage) while failing the one it targeted (PM ci still <0).
4. **Ceiling 18/21 holds across W21–W38 (70 pool runs).** No W38 arm exceeds 15/21; the W37
   `5sym-shrink-mon-s15` 18/21 (ECE 0.0487 PASS + pooled CI +0.012 + AM ci +0.014, n=277) stands as the
   wave champion and the calibrated variant of record (`evals/baseline.json` `variants`, HF `e2472658`).
5. **PM per-kz ci>0 remains unsolved in every wave ever** — acted PM trades per wave sit at ~26–33
   (W36: 26, W37: 30, W38: 27/26/33) against a PM base of ~0.245; a day-block bootstrap CI on ~30 trades
   cannot clear zero. This is the hard statistical blocker; no train-window, margin, or gate-side lever
   in W36–W38 touches it.
6. **W39 plan (in flight):** the lit-review (PR #81, `docs/research/lit-review-2026-12-18.md`) top
   recommendations, which attack the blockers structurally rather than by density: **#1 AFML
   meta-labeling act rule v2** (AFML ch.3 §3.6–3.7 — secondary model on the frozen primary's OOS outputs
   decides *whether to act*, `label_mode="meta"`, `min_act_rate=0.30`, tuned on pooled purged val tails;
   targets PM ci>0 + n≥300 by raising precision at acted) and **#3 beta calibration + GETS ensemble
   temperature scaling with per-killzone calibration groups** (targets ECE≤0.05 and PM's miscalibrated
   tail; #2 APS/RAPS + ACI per killzone is the coverage-band complement). Both run on the W37 5sym-s15
   pool, gated v2 excl-London `--oos`.

## 3. Files cited

`runs/pool-w38-5sym-shrink-mon-s15-{td300-8e2347d-20261219-035319,
td330-8e2347d-20261219-035320, td300-m10-8e2347d-20261219-035321}-*`
(each `-metrics.json` + `-oos.parquet` + `-config.json`, copied read-only from the `sbdrl-runs`
volume staging `/tmp/w38/runs` into this worktree's `runs/`; gate outputs re-run here:
`*-gate-regate.txt` (v2 excl-London `--oos`, byte-identical check values to wave-time
`/tmp/w38/logs/gate-td300.txt` / `gate-td330.txt` / `gate-td300-m10.txt`),
`pool-w38-5sym-shrink-mon-s15-td300-8e2347d-20261219-035319-gate-fp08.txt` (`--fill-prob 0.8`,
byte-identical to `/tmp/w38/logs/gate-td300-fp08-fp0.8.txt`), plus `-gate-v1.txt` / `-gate-v2.txt` /
`-gate-v2excl.txt` row-based for the CSV),
`evals/pool-w38-*-metrics.json` (3 new verbatim copies, 149 total),
`docs/analysis/run-metrics.csv` (142 data rows),
`dashboard/public/data/metrics.json` (ledger 74 rows, waves 18 incl. W38),
`dashboard/lib/metrics.ts` (schema contract), `docs/council/ROUND28_W37_FINAL.md`,
`docs/research/lit-review-2026-12-18.md`, `scripts/eval_gate.py`, PR #82. Date: 2026-12-19.
