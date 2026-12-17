# Council ROUND 19 — W18 fold-density + same_soft wave results (2026-12-17)

Branch `fix/round19` on main @ `3bd6068` (PRs #42–#48 merged this wave: `same_soft` ts-arm code
#42 + test/fix PRs #43/#44/#45, `--step-days` passthrough #46, W18 plan #47, research paper #48).
This round compiles the **W18 wave** (`docs/plans/W18.md`): step-days-15 fold-density trains on the
NAS/ES champions, an SPX500USD cell, and the `same_soft` 1h-bias arms on the ES champion. All gate
numbers are gate v2 = `scripts/eval_gate.py <metrics.json> --profile v2 --exclude-killzones SB_London
--oos <oos.parquet>`, re-run 2026-12-17 on this branch (row-based variants without `--oos` are in
`docs/analysis/run-metrics.csv`). New this round: 4 W18 run rows appended to
`docs/analysis/run-metrics.csv` (59 → 63 rows) and 4 new metrics files copied verbatim into
`evals/` per the `evals/README.md` convention (`nas-w18-*` ×2, `es-w18-*` ×1, `spx500-w18-*` ×1;
`evals/*.json` 65 → 69 files, matching the `n_configs_effective = 69` logged in the W18 metrics —
the Holm matrix N). "Net" below = acted expectancy in R at the realistic per-killzone cost,
excl-London, from the `--oos` recompute. Run artifacts: `runs/<run_id>-metrics.json` +
`-oos.parquet` + `-bias_<arm>.parquet` (main worktree, volume `sbdrl-runs`); configs
`runs/<run_id>/config.json` on the volume (pulled with `modal volume get … --force`). Note on
the ledger: the W18 rows fill `expectancy_R@realistic1.0x` / `exp_ci_lower@1.0x` from the
`cost_sweep` row `cost_R == 1.0` (the gate's realistic-cost row, per the column header); the six W17
rows appended in ROUND18 had used the `cost_R == 0.5` row for those two columns — flagged here as a
ledger-hygiene note, not re-edited retroactively.

---

## 1. W18 fold-density wave (`--step-days 15`, #46) — NAS and ES champions

All trains `--train-days 365 --min-train-events 30`, dataset
`syncster-data/historical-market-data@eff0dac5`, `--extra-drop-cols htf_`, gate v2 excl-London
`--oos`. Flags are **as-run from `runs/<run_id>/config.json`** (two cells deviated from the W18
plan §1 commands: `nas-w18-w45tpdol-s15` ran v4 flags 0.30/0.08, not loose; `spx500-w18-w60tpdol`
ran 0.35/0.10 at step 30, not loose — recorded here as-launched):

| run | folds (vs s30) | aucCI-lo (base) | net expR excl-London (AM/PM) | n excl-Lon | PBO | DSR (N=69) | gate v2 |
|---|---|---|---|---|---|---|---|
| **`nas-w18-w60tpdol-s15`** ★ | 58 (vs 29) | **0.533 > 0.410 PASS** | **+1.088 (+1.122 / +0.687) — BOTH positive** | 50 (51 row-based) | **0.167** (vs 0.392 at s30) | 0.688 | **11/21 — best gate count in the ledger** |
| `nas-w18-w45tpdol-s15` (v4 flags as-run) | 58 (vs 29) | 0.521 > 0.417 PASS | **+0.920 (+0.862 / +4.069)** | 55 | **0.136** | 0.578 | 10/21 |
| `es-w18-w45tpdol-s15` | 223 (vs 112) | 0.528 > 0.483 PASS | **+0.013 (−0.024 / +0.124)** | 175 (261 gross) | **0.187 (vs 0.075 at s30)** | 0.364 | 6/21 |
| `spx500-w18-w60tpdol` | 29 (s30) | 0.395 > 0.379 PASS | **−0.179 (−0.101 / −0.367)** | 41 | 0.563 | 0.003 | 4/21 |

- **Step-15 fold density works on NAS**: folds doubled 29 → 58, PBO dropped 0.392 → 0.167 on the
  w60 loose champion and the PM killzone flipped sign (**PM −0.159 → +0.687**), so
  `nas-w18-w60tpdol-s15` is the first run with **both killzones positive** net of realistic cost:
  net **+1.088R**, AM +1.122R / PM +0.687R, aucCI-lo PASS, gate **11/21** (best in the ledger; the
  W17 best was 10/21). `nas-w18-w45tpdol-s15` reaches 10/21 with PBO 0.136 and net +0.920R
  (PM +4.069R on n small — variance, but direction consistent).
- **Step-15 HURTS the ES champion**: `es-w18-w45tpdol-s15` vs `es-w17-w45tpdol-htfoff` (same config,
  step 30): net +0.146 → **+0.013R**, PBO 0.075 → **0.187**, DSR 0.745 → 0.364, constant folds
  9/112 → 28/223 (12.6%), gate 8/21 → 6/21. n excl-London rose 154 → 175 but the edge thinned.
  → **ES champion stays step-30 htfoff**; step-15 is adopted for NAS only (per-market config, same
  mechanism as sizing: the fold grid is part of the config).
- **SPX500USD still has no trading edge**: ranking edge persists (aucCI-lo 0.395 > base 0.379,
  MCC 0.166 PASS) but net −0.179R, PBO 0.563, DSR 0.003, gate 4/21 — loose flags were not even
  reached (as-run 0.35/0.10); the ranking→trading conversion fails on this symbol so far.
- Kill-criteria check (W18 §5.3): no W18 train hit constant folds ≥ 50% (max 12.6% ES-s15); PBO
  > 0.35 hit only on spx500 (0.563, a no-edge cell) — NAS s15 cells are at 0.136–0.167, under the
  0.35 matrix bar.

## 2. `same_soft` 1h-bias arms on the ES champion (`es-w17-w45tpdol-htfoff`)

Gate v2 excl-London `--oos` on each arm parquet (`runs/es-w17-…-101719-bias_{none,same,opp,same_soft}.parquet`):

| arm | n excl-Lon | net expR (AM/PM) | gate v2 |
|---|---|---|---|
| `none` | 154 | **+0.146 (+0.139 / +0.169)** | 8/21 |
| `same` (hard sign) | 27 | **−0.024 (−0.171 / +0.324)** | 7/21 |
| `same_soft` (sign ∧ \|conf\| ≥ event-median) | 27 | **−0.024 — byte-identical to `same`** (md5 equal; the conf threshold did not bind — degenerate case of #45) | 7/21 |
| `opp` (contrarian) | 32 | +0.124 (+0.195 / −0.032) | 8/21 |

- On the **older** w15c champion (`es-w15c-w45tpdol-f365`, ROUND17 §4) the hard `same` arm was
  **+0.221R vs +0.173R `none`** (n=16 vs 94, ≈ +28% per-trade); on this w17 champion the same arm is
  **−0.024R vs +0.146R** — the bias arms are **unstable across runs** (sign flips), and `same_soft`
  degenerated to `same` because `h1_bias_conf` did not separate events here.
- **Decision: do NOT ship the 1h-bias arm.** The advisor keeps the plain act rule; ts-arms stay
  diagnostic-only in `ts_bias.py` (W18 §2.2 M4 kill-criteria #2 triggered: `same_soft` =
  `same` < 50% of `none`'s n and no per-trade gain).

## 3. Infra merged this wave (main @ `3bd6068`)

- **#42 + fixes #43/#44/#45** — `same_soft` ts-bias arm in `src/sbdrl/eval/ts_bias.py`
  (`sign==direction ∧ |h1_bias_conf| ≥ event-median conf`), with the degenerate case (no conf column
  → identical to `same`) fixed and test counts corrected.
- **#46** — `--step-days` passthrough end-to-end (`modal_app/app.py` → `train.py`), WFO fold
  density; embargo unchanged (60 bars, ADR-0007).
- **#47** — `docs/plans/W18.md` merged (this wave's pre-registered plan).
- **#48** — `docs/council/RESEARCH_PAPER_2026-12-17.md` merged (18-wave paper; W18 §6.6 written as
  "in flight at paper time", now resolved by this readout).

## 4. Verdict

**Champions (carry into W19):**

| champion | net expR excl-London (AM/PM) | aucCI-lo (base) | n | PBO | DSR | gate v2 |
|---|---|---|---|---|---|---|
| **`nas-w18-w60tpdol-s15`** ★ (step-15, loose, htfoff) | **+1.088R (+1.122 / +0.687 — both kz positive)** | 0.533 > 0.410 PASS | 50 | 0.167 | 0.688 (N=69) | **11/21** |
| **`es-w17-w45tpdol-htfoff`** ★ (step-30, v4, htfoff — unchanged) | **+0.146R (+0.139 / +0.169 — both kz positive)** | 0.534 > 0.483 PASS | 154 | **0.075 PASS** | 0.745 | 8/21 |

No run passes gate v2 individually yet. **Remaining gate gaps:** `n_trades ≥ 300` excl-London
(best 175 ES-s15 / 154 ES-champion / 55 NAS), **DSR ≥ 0.90** (best 0.898 on
`es-w15c-w45tpdol-f365` N=22; 0.745 ES champion; 0.688 on the new NAS champion at N=69), and the
calibration band **ECE ≤ 0.05 / Brier < base / coverage ∈ [0.85, 0.95]** (ECE 0.09–0.14, Brier
≈ base on ES, coverage 0.80–0.86 — nas-w18-w60tpdol-s15 passes pooled coverage 0.856 but misses
per-kz AM 0.836). Expectancy CI-lo > 0 still fails everywhere (n < 300 → underpowered, ROUND11
power analysis n ≥ 645).

## 5. W19 priorities

1. **Pooled multi-symbol training (ES + NAS100USD)** — one pooled GBM with a symbol one-hot + pooled
   Mondrian conformal, per-symbol cost model already per-run; pools excl-London events
   (154 + 50 ≈ 204 today, higher at NAS step-15) toward the n ≥ 300 bar for free. Needs **ADR-0014**
   + code (`pipeline.build_features` concat with a `symbol` column, `--symbols ES,NAS100USD`
   passthrough in `modal_app/app.py`, labels merged on `(symbol, event_time)`, entry-time-only
   metadata — ADR-0009 tests extended). Pre-registered as W18 §4.1.
2. **GC probe at longer train windows** — `gc-w19-w45tpdol` at `--train-days 730/1095` (GC failed
   at 365 d, ROUND17 §3; 730 d was the W15a regression driver on ES, so GC-only probe, not a global
   change; W18 §4.2).
3. **Sizing per market** — half-Kelly **ES only**: W17 sized champions show ES sized cumR +202.6
   vs +59.1 unit (≈3.4×) while NAS sized worse than unit (−7.34 vs +42.0) → per-market sizing rule
   (W18 §2.2 M3), never global.
4. **Promotion rule (W18 §3, unchanged)** — the first run that passes gate v2 individually
   (`--profile v2 --exclude-killzones SB_London --oos …`, all 21 checks) **and** is Holm-rejected at
   α = 0.05 over the full ledger (N = 69+, `eval_gate.py --matrix`) is promoted: copy metrics to
   `evals/baseline.json`, re-train/reuse with `--push` to HF `h0d4r1/sbdrl-models`, advisor
   packaging per ADR-0010 (`{direction, p_cal, conformal_set, tier, size}`, London excluded,
   `ES_RECOMMENDED_KILLZONES = ("SB_AM","SB_PM")`). `evals/baseline.json` stays PRE-FIX until then.
5. Optional if 1–3 fail to reach n ≥ 300: MarketParquet ES 2008–2016 (~2.5× events, $79,
   `docs/research/inbox/data-options-es.md:53`) — owner decision, still open.

**Files cited:** `runs/{nas-w18-w60tpdol-s15-3f7f5c7-20261217-113102, nas-w18-w45tpdol-s15-3f7f5c7-20261217-112923, es-w18-w45tpdol-s15-3f7f5c7-20261217-113019, spx500-w18-w60tpdol-3f7f5c7-20261217-112923}-metrics.json` + `-oos.parquet` (main worktree / volume `sbdrl-runs`), `runs/<run_id>/config.json` (volume), `runs/es-w17-w45tpdol-htfoff-568ffec-20261217-101719-bias_{none,same,opp,same_soft}.parquet` (same_soft byte-identical to same), gate outputs of `scripts/eval_gate.py --profile v2 --exclude-killzones SB_London --oos …` (4 trains + 4 arms, 2026-12-17, this branch), `evals/{nas,es,spx500}-w18-*.json` (4 new verbatim copies, 69 total), `docs/analysis/run-metrics.csv` (63 rows), `docs/plans/W18.md`, `docs/council/ROUND18_W17.md`, `docs/council/RESEARCH_PAPER_2026-12-17.md` (§6.6, §9, §11), `src/sbdrl/eval/ts_bias.py`, `modal_app/app.py`, `scripts/eval_gate.py`, `docs/adrs/0010-advisor-packaging.md`, `docs/adrs/0011-w15a-dolr-sweep-sizing-features.md`, `docs/adrs/0013-w16-1h-ts-bias-htf-ref-mindol.md`. Date: 2026-12-17.
