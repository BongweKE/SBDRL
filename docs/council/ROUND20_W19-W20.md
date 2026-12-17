# Council ROUND 20 — W19 pure-SB ablation + pooled multi-symbol, W20 owner-spec levers (2026-12-17)

Branch `fix/round20` on main @ `915fdd7` (PRs #49–#54 merged this wave: ROUND19 readout #49,
ICT playlist gist + pure-SB ablation definition #50, **W19 pooled multi-symbol training +
pooled gate cost model (ADR-0014) #51**, owner ICT SB validation spec #52, pooled-oos gate fix #53,
**W20 owner-spec validation levers (ADR-0015) #54**). This round compiles the **W19 + W20 waves**:
the pure-SB (price+time only) ablation on the ES/NAS champions, the first pooled ES+NAS100USD
trains under ADR-0014, the standalone falsification of the ICT "9:30 gap 70% CE-by-10:00" claim,
the killzone inside-vs-outside control on the ES champion, and the W20 lever merge. All gate
numbers are gate v2 = `scripts/eval_gate.py <metrics.json> --profile v2 --exclude-killzones SB_London
--oos <oos.parquet>`, re-run 2026-12-17 on this branch (row-based variants without `--oos` are in
`docs/analysis/run-metrics.csv`). "Net" below = acted expectancy in R at the realistic per-(symbol,
killzone) cost, excl-London, from the `--oos` recompute. New this round: **12 W19/W20 run rows
appended to `docs/analysis/run-metrics.csv` (63 → 75 rows)** and **12 new metrics files copied
verbatim into `evals/`** per the `evals/README.md` convention (`es-w19-puresb-*` ×2,
`nas-w19-puresb-*` ×2, `nas-w19-w60tpdol-s30` ×1, `pool-w19-*` ×4, `pool-w20-*` ×3; `evals/*.json`
**69 → 81 files**; the runs log `n_configs_effective` = 73 (puresb) / 76 (W19 pools) / 79 (W20
pools) — the Holm matrix N, ~79 at W20). Run artifacts: `runs/<run_id>-metrics.json` +
`-oos.parquet` (main worktree, volume `sbdrl-runs`); configs `runs/<run_id>/config.json` on the
volume (pulled with `modal volume get …`); claim artifacts `runs/gap930_{ES,NAS100USD}.json`
(volume) and `runs/es-w17-w45tpdol-htfoff-568ffec-20261217-101719/artifacts/kz_control_summary.json`
(volume). Dataset for all trains: `syncster-data/historical-market-data@eff0dac5`,
`--train-days 365 --min-train-events 30`, embargo 60 bars (ADR-0007).

---

## 1. W19 pure-SB ablation — is the edge the SB price+time model, or the volume features? (owner question, `docs/research/inbox/ict-playlists-2026-12-17.md`)

The canonical ICT Silver Bullet entry is **price + time only**; volume appears in the MMXM
playlist only as confluence ("orderflow & volume imbalances"), never as an entry trigger. W19
re-trains the champion cells with `--extra-drop-cols htf_,vol_,ofi,poc_,signed_vol` (every
volume-derived column dropped; all ICT geometry kept: sweep/MSS/FVG/OB/DoL/premium-discount/
HTF-align/killzone-time + price-range volatility — 101/103 → **94 features**). Gate v2 excl-London
`--oos`, 2026-12-17:

| run | feats | aucCI-lo (base) | net expR excl-Lon (AM/PM) | n excl-Lon | PBO | DSR | gate v2 |
|---|---|---|---|---|---|---|---|
| `es-w19-puresb-w45tpdol-s30` | 94 | **0.538 > 0.483 PASS** | **−0.018 (−0.006 / −0.056)** | 165 | 0.149 | 0.319 | 7/21 |
| `es-w19-puresb-w60tpdol-s30` | 94 | **0.527 > 0.474 PASS** | **−0.001 (+0.001 / −0.005)** | 153 | 0.168 | 0.349 | 7/21 |
| `nas-w19-puresb-w45tpdol-s15` | 94 | **0.486 > 0.417 PASS** | **+0.817 (+0.757 / +4.069)** | 55 | 0.291 | 0.326 | 10/21 |
| **`nas-w19-puresb-w60tpdol-s15`** ★ | 94 | **0.507 > 0.410 PASS** | **+1.005 (+0.987 / +1.261)** | 48 | 0.217 | 0.488 | **11/21** |
| control `nas-w19-w60tpdol-s30` (volume feats, step 30) | 101 | 0.507-ish row-based | −0.166 excl-Lon | 51 | — | — | 6/22 |

vs the volume-featured champions (`es-w17-w45tpdol-htfoff`: +0.146R, PBO 0.075, gate 8/21;
`nas-w18-w60tpdol-s15`: +1.088R, PBO 0.167, gate 11/21, DSR 0.688 at N=69).

- **On ES the pure-SB model keeps the ranking edge but loses the net edge**: aucCI-lo still clears
  base (0.538/0.527 > 0.483/0.474) but net expR ≈ 0 (−0.018 / −0.001) with PBO 0.15–0.17, vs the
  volume-featured ES champion at **+0.146R net, PBO 0.075**. On ES the volume/microstructure
  features are what convert ranking into net expectancy — they are a **confluence/quality
  layer**, not the entry (consistent with MMXM: volume imbalances as confluence).
- **On NAS the pure-SB price+time model alone carries the edge**: `nas-w19-puresb-w60tpdol-s15`
  nets **+1.005R** (AM +0.987 strong; PM +1.261), gate 11/21 — statistically indistinguishable
  from the volume-featured NAS champion (+1.088R, 11/21). NAS100USD is a CFD whose volume column
  is synthetic, so this is the clean read: **the SB geometry ranks on both symbols; volume adds
  net expectancy only where volume is real (ES futures)**.
- **Verdict (owner first-principles question)**: SB geometry (price+time) is the ranking signal;
  volume/microstructure features are a documented confluence layer that improves trade quality
  (expectancy net of cost) on real-volume data. Keep both: pure-SB features as the core, volume
  features as confluence — cite the MMXM playlist for the distinction.

## 2. W19 pooled multi-symbol ES+NAS100USD (ADR-0014, PR #51) — the strongest family

One pooled GBM with `symbol` one-hots (`sym_ES`/`sym_NAS100USD` kept, raw `symbol` dropped),
pooled Mondrian conformal keyed by killzone, pooled per-(symbol, killzone) cost model at the
gate (`cost_model_kind = "pooled_by_symbol"`; ES AM 0.112R / PM 0.125R / London 1.2R, NAS AM
0.029R / PM 0.035R / London 0.193R). Pooling roughly **triples events** (n_events 1297–1450 vs
861/973 ES and 436/477 NAS single-symbol). Gate v2 excl-London `--oos`:

| run | n_events (folds) | aucCI-lo (base) | net expR (AM/PM) | n excl-Lon | PBO | DSR (N) | gate v2 |
|---|---|---|---|---|---|---|---|
| **`pool-w19-w45-s30`** ★ | 1297 (112) | **0.551 > 0.472** | **+0.173 (+0.159 / +0.243 — BOTH positive w/ CI)** | 269 | **0.11** (just miss) | **0.896 (76)** (just miss) | **13/21** |
| **`pool-w19-puresb-w60-s15`** ★ | 1450 (223) | 0.550 > 0.461 | +0.131 (+0.166 / −0.032) | 265 | 0.144 | 0.744 (79) | **14/21 — best gate count in the ledger** |
| `pool-w19-w60-s15` | 1450 (223) | 0.558 > 0.461 | +0.061 (+0.110 / −0.167) | 234 | 0.369 | 0.163 | 12/21 |
| `pool-w19-w60-s30` | 1450 (112) | 0.553 > 0.461 | +0.101 (+0.128 / −0.003) | **300 PASS** | 0.138 | 0.755 | 12/21 |
| `pool-w20-w45-s20` | 1297 (167) | 0.558 > 0.473 | **+0.189 (+0.142 / +0.499)** | 254 | 0.163 | 0.846 (79) | 13/21 |
| `pool-w20-w45-s30-loose` | 1297 (112) | 0.551 > 0.472 | +0.173 (AM +0.159 / PM +0.243) | 269 | 0.11 | 0.896 | 13/21 (identical to pool-w19-w45-s30 — loose min_act 0.2 did not bind) |
| `pool-w20-w60-s30-loose` | 1450 (112) | 0.553 > 0.461 | +0.101 | **300 PASS** | 0.138 | 0.755 | 12/21 (identical to pool-w19-w60-s30) |

- **`pool-w19-w45-s30`**: per-kz CI **2/2**, positive-years **1.0**, breakeven **3.18R**, PBO 0.11
  and DSR 0.896 and n=269 each *just miss* their bars (0.10 / 0.90 / 300) — the closest any run has
  come to a full gate pass.
- **`pool-w19-puresb-w60-s15`** reaches **14/21**, the best gate count in the ledger (W18 best was
  11/21): pooled pure-SB keeps the edge too (net +0.131R, AM +0.166R, PM −0.032R).
- **Pooling works**: n excl-London jumped 154/50 (single) → 234–300 (pooled), the n ≥ 300 bar is
  reached by the w60-s30 cells, and both AM and PM are simultaneously positive with CI on the
  w45-s30 and w20-w45-s20 cells. This is now the strongest family; single-symbol champions stay
  as per-market fallbacks.

## 3. W20 standalone claim: the 9:30-gap "70% CE-by-10:00" claim is FALSIFIED OOS (`runs/gap930_*.json`)

`--job gap930` on the syncster futures frames, ES + NAS100USD **2016–2026** (per NY session,
IANA tz ADR-0003; gap = open of first bar ≥ 09:30 NY − prior session's last 1m bar close; CE =
prev_close + 0.5·gap; "hit" = any bar in [09:30, 10:00] NY touches the CE; Wilson 95% CIs):

| symbol | sessions | all-session CE-by-10:00 hit rate | top-quartile \|gap\| hit rate (n, mean \|gap\|) | ≥1·ATR \|gap\| |
|---|---|---|---|---|
| ES | **3232** | **48.8%** | **31.6% [28.5, 34.8]** (817, 33.0 pts) — larger gaps hit LESS | 47.9% |
| NAS100USD | 990 | 51.2% | **21.8% [17.1, 27.3]** (248, 246 pts) | 48.0% |

- The ICT claim ("large 09:30 gap → its 50% CE is hit within the first 30 min ~70% of the time")
  **does not hold out-of-sample on 1-minute data**: all-session hit rate ≈ 49–51% (coin flip), and
  the top-quartile "large" gaps hit only **31.6% (ES) / 21.8% (NAS)** — the *upper* Wilson CI is
  below 35%, far from 70%. Recorded in `runs/gap930_ES.json` / `runs/gap930_NAS100USD.json`
  (volume `sbdrl-runs`). The 9:30 gap is **not** a usable standalone edge; do not build on it.

## 4. W20 killzone control — inside vs outside the SB windows (ES champion, spec Part C-2)

`--job kz-control --run-id es-w17-w45tpdol-htfoff-568ffec-20261217-101719` joined the all-day
(`kzall`) label file to the run's OOS predictions and split the acts by NY time-of-day
(`artifacts/kz_control_summary.json`):

| arm | n_events | n_acted | gross (cost 0) n_trades / expR | realistic 1.0× expR |
|---|---|---|---|---|
| **inside** SB windows | 762 | 240 | **227 / +0.233R (CI 0.025–0.465)** | −0.312R (incl. London at 1.2R) |
| outside SB windows | 41 | **8** | 6 / +1.038R (CI −0.55–+3.53) | +0.392R (CI −1.06–+2.41) |

- The model **rarely acts outside the windows** (8 acts vs 240 inside) — the time constraint is
  doing real work as a filter, and the inside arm carries the gross edge (+0.233R). The outside
  arm is **underpowered (n = 6–8)** — noted as a control limitation, not evidence of an
  outside-window edge.

## 5. Infra merged this wave (main @ `915fdd7`)

- **#51 (ADR-0014)** — pooled multi-symbol training: `src/sbdrl/pool.py::build_pool`,
  `--job features-pool --symbols ES,NAS100USD`, `--symbol POOL` passthrough, pooled cost model
  (`merge_cost_models`, `pooled_cost_R_map`, gate `--oos` per-row (symbol, killzone) pricing),
  `tests/test_pool.py` incl. a future-mutation leak test on the pooled frame.
- **#53** — gate fix: pooled oos parquet has duplicate `event_time` index → reset to RangeIndex,
  bootstrap reads the `event_time` column.
- **#52** — owner ICT SB validation spec merged verbatim (`docs/research/inbox/ict-sb-validation-spec-2026-12-17.md`)
  + repo mapping; **#50** — ICT playlist gist + pure-SB ablation definition.
- **#54 (ADR-0015)** — W20 owner-spec levers, all OFF by default (byte-identical defaults,
  regression-tested, 299 tests green): `kzall` + `kz_control.py` + `--job kz-control` (§4);
  `gap930.py` + `--job gap930` (§3); **`dolrange`** label axis (`min_dol_range_pts`, pool = prior
  day/week H-L range ≥ 10 pts — the corrected "minimum trade framework"; W16 `mindol` tested the
  wrong quantity, distance-to-DoL, and failed); FVG **body-close** invalidation (`fvgbody`/`fvgwick`)
  + **tick1** limit entry (`etick1`) + **OTE 62/70.5/79** fib entries (`ote62`/`ote705`/`ote79`,
  08:30–11:00 NY window mask); **fill-probability haircut** `p_fill` in the cost sweep + gate
  `--fill-prob P`. `tests/test_w20.py` (20 tests).

## 6. Verdict + W21

**Champions (carry into W21):**

| champion | net expR excl-Lon (AM/PM) | aucCI-lo (base) | n excl-Lon | PBO | DSR (N) | gate v2 |
|---|---|---|---|---|---|---|
| **`pool-w19-puresb-w60-s15`** ★ (pooled pure-SB, w60, step 15) | +0.131R (+0.166 / −0.032) | 0.550 > 0.461 | 265 | 0.144 | 0.744 (79) | **14/21** |
| **`pool-w19-w45-s30`** ★ (pooled, w45, step 30 — both kz positive) | **+0.173R (+0.159 / +0.243)** | 0.551 > 0.472 | 269 | 0.11 | 0.896 (76) | **13/21** |
| `nas-w18-w60tpdol-s15` (single-symbol NAS fallback) | +1.088R (+1.122 / +0.687) | 0.533 > 0.410 | 50 | 0.167 | 0.688 (69) | 11/21 |
| `es-w17-w45tpdol-htfoff` (single-symbol ES fallback) | +0.146R (+0.139 / +0.169) | 0.534 > 0.483 | 154 | 0.075 | 0.745 | 8/21 |

No run passes gate v2 individually yet. Closest misses on the pooled champions: **n ≥ 300**
(pool-w19-w60-s30 / pool-w20-w60-s30-loose hit exactly 300), **PBO ≤ 0.10** (0.11),
**DSR ≥ 0.90** (0.896), plus the calibration band (ECE ≤ 0.05, coverage 0.85–0.95 pooled+per-kz).

**W21 priorities:**
1. **Pooled trains on the W20 suffixes** (pools are being rebuilt): `dr10` (DOL pool range ≥ 10
   pts), `ote62`/`ote705`/`ote79` + `etick1` entry variants, `fvgbody` invalidation, on the
   `pool-w19-*` label variants — pooled n makes these cells viable for the first time.
2. **Fill-probability 0.8 arm**: gate `--fill-prob 0.8` on the frozen pooled runs (limit/OTE
   fills are touch-sensitive) — cheap, no retrain.
3. **Step × min-act grid on the pools** to push n ≥ 300 + PBO ≤ 0.10 + DSR ≥ 0.90 simultaneously:
   step {20, 30} × min_act_rate {0.2, 0.25, 0.3} on w45/w60 (pool-w20-w45-s20 is the step-20
   datapoint: 13/21, +0.189R, PM +0.499).
4. **Promotion rule (unchanged, ROUND19 §5.4)**: the first run that passes gate v2 individually
   (`--profile v2 --exclude-killzones SB_London --oos …`, all checks) **and** is Holm-rejected at
   α = 0.05 over the full ledger (N ≈ 79, `eval_gate.py --matrix`) is promoted: copy metrics to
   `evals/baseline.json`, re-train/reuse with `--push` to HF `h0d4r1/sbdrl-models`, advisor
   packaging per ADR-0010 (`{direction, p_cal, conformal_set, tier, size}`, London excluded,
   `ES_RECOMMENDED_KILLZONES = ("SB_AM","SB_PM")`). `evals/baseline.json` stays PRE-FIX until then.

**Files cited:** `runs/{es-w19-puresb-w45tpdol-s30-ef2fd88-20261217-123332, es-w19-puresb-w60tpdol-s30-419cbb4-20261217-123608, nas-w19-puresb-w45tpdol-s15-419cbb4-20261217-123516, nas-w19-puresb-w60tpdol-s15-ef2fd88-20261217-123334, nas-w19-w60tpdol-s30-ef2fd88-20261217-120132, pool-w19-w45-s30-b222c5a-20261217-124845, pool-w19-w60-s15-b222c5a-20261217-124847, pool-w19-w60-s30-b222c5a-20261217-125133, pool-w19-puresb-w60-s15-3fcc0c9-20261217-125404, pool-w20-w45-s30-loose-64e98e1-20261217-125911, pool-w20-w45-s20-64e98e1-20261217-130212, pool-w20-w60-s30-loose-64e98e1-20261217-130629}-metrics.json` + `-oos.parquet` (main worktree / volume `sbdrl-runs`), `runs/<run_id>/config.json` (volume), `runs/gap930_{ES,NAS100USD}.json`, `runs/es-w17-w45tpdol-htfoff-568ffec-20261217-101719/artifacts/kz_control_summary.json` (volume), gate outputs of `scripts/eval_gate.py --profile v2 --exclude-killzones SB_London --oos …` (12 runs, v1/v2/row-based variants also re-run, 2026-12-17, this branch), `evals/{es,nas}-w19-*.json` + `evals/pool-w19,w20-*.json` (12 new verbatim copies, 81 total), `docs/analysis/run-metrics.csv` (75 rows), `docs/research/inbox/ict-sb-validation-spec-2026-12-17.md`, `docs/research/inbox/ict-playlists-2026-12-17.md`, `docs/adrs/0014-pooled-multisymbol.md`, `docs/adrs/0015-w20-spec-driven-levers.md`, `docs/council/ROUND19_W18.md`, `docs/council/RESEARCH_PAPER_2026-12-17.md` (§5.6 gate v2, §6.6, §7, §11), `src/sbdrl/pool.py`, `src/sbdrl/eval/{kz_control,gap930,costs}.py`, `tests/test_pool.py`, `tests/test_w20.py`, `scripts/eval_gate.py`, `modal_app/app.py`, `docs/adrs/0010-advisor-packaging.md`. Date: 2026-12-17.
