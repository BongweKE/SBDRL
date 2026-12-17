# Council ROUND 17 — W16 wave results + market expansion (2026-12-17)

Branch `fix/round17` on main @ `568ffec` (PRs #31–#37 merged, main green, 257 tests). This round
compiles the **W15b readout** (ts-eval filters + RL meta-labeler), the **W16 feature/label arms on
ES** (HTF reference features, `mindol`), the **market expansion** to the newly registered symbols, and
the **1h ARIMA-bias arms** on the ES champion. All gate numbers are gate v2 =
`scripts/eval_gate.py <metrics.json> --profile v2 --exclude-killzones SB_London --oos <oos.parquet>`,
run 2026-12-17 (row-based variants without `--oos` are in `docs/analysis/run-metrics.csv`).
New this round: 15 W16 run rows appended to `docs/analysis/run-metrics.csv` (38 → 53 rows) and 21 new
metrics files copied verbatim into `evals/` per the `evals/README.md` convention (6 `es-w15c-*` +
15 W16-wave runs: `es-w16-*` ×4, `nas-w16-*` ×9, `us30-w16-*`, `spx500-w16-*`).
"Net" below = acted expectancy in R at the realistic per-killzone cost, excl-London, from the `--oos`
recompute. Run artifacts: `runs/<run_id>-metrics.json` + `-oos.parquet` (main worktree, volume
`sbdrl-runs`, re-pulled with `modal volume get … --force`); configs `runs/<run_id>/config.json` on the
volume.

---

## 1. W15b readout — ts-eval filters + RL meta-labeler (on 3 runs)

Source: `ts_eval` / `meta_metrics` / `ts_arms` sections of
`runs/es-w15c-w45tpdol-f365-c9d4803-20261217-073613-metrics.json` (+ the other 2 ts-eval runs on the
volume) and `runs/…-meta-ppo/metrics.json`, `runs/…-meta-sac/metrics.json` (volume).

| filter (ts-eval, on the frozen GBM act rule) | pooled precision (vs 0.650 act-only) | n | pooled expR | read |
|---|---|---|---|---|
| `car_agree` (1h ARIMA sign agrees) | 0.725 (per-kz 0.71–0.82) | 51 (from 163) | −0.280 | precision up, **n shrinks 3×** |
| `hmm_highvol` | 0.595 | 111 | −0.191 | **lifts PM: +0.530 → +0.675** (PM n 24→20) |
| `garch_highvol` | 0.707 | 41 | −0.490 | mixed — PM −0.551, pooled negative |
| `all_three` | 0.800 | **5** | −1.010 | inconclusive (n ≤ 8) |

| meta-labeler (meta-train on frozen GBM) | OOS action dist | acted n | expR (CI-lo) | read |
|---|---|---|---|---|
| PPO | 803/803 chose size 0 | **0** | — | **abstain-collapse** — dead |
| SAC | 800 size-0, **3** size-0.5 | 3 | **+0.575 (+0.444)** | positive but n=3 — not shippable |

**Verdict (A):** RL meta-labeling is **deprioritized** (PPO abstains entirely; SAC's n=3 is
variance). The sizing path is **fractional-Kelly sizing** (`eval/sizing.py`, `oos_trading_sized`),
not an RL policy.

## 2. W16 features/labels on ES (htf on/off, mindol, w60tpdolr)

Cells per `docs/plans/W16.md` §4.2, all `--train-days 365`, gate v2 excl-London `--oos`:

| run | PR-AUC (base) | net expR @1.0x (AM/PM) | n (gross) | PBO | gate v2 |
|---|---|---|---|---|---|
| `es-w16-w45tpdol-htfon` | 0.570 (0.488) | **+0.004** (−, PM −0.253) | 263 | **0.191** | 6/21 |
| **`es-w16-w45tpdol-htfoff`** ★ | 0.590 (0.488) | **+0.146 (+0.139/+0.169)** | 248 | **0.075** | **8/21** |
| `es-w16-w45tpdol-mdol20` | 0.230 (0.230) | −0.377 gross, −1.071 net | **15** | 0.673 | 4/22 |
| `es-w16-w60tpdolr-htfon` | 0.615 (0.525) | **−0.115** (AM −0.082/PM −0.184) | **334** | 0.331 | 5/21 |

- **HTF/session/week/month reference features HURT on ES** (htfon exp +0.004 / PBO 0.191 vs htfoff
  exp +0.146 / PBO 0.075; htfoff is AM+PM positive net of cost and passes 8/21). → keep
  `enable_htf_ref_features=False` as the ES default; the `htf_` columns stay in the feature frame
  but dropped via `--extra-drop-cols htf_` (ADR-0013 §5).
- **`mdol20` (min-DoL 2R filter) destroys the signal** — n collapses to 15 on ES (5 on NAS), exp
  negative, PBO 0.67. → **drop the mindol axis** (the label-variant machinery in `labels.py` stays
  for reproducibility, off by default).
- `w60tpdolr-htfon` reached **n = 334 gross (the n≥300 bar!) but expR is −0.115 net** — density alone
  does not fix the payoff truncation on tpdolr cells (ROUND15 §3.1 mechanism confirmed again).

## 3. Market expansion (PR #31 — GC/SI/NAS100USD/US30USD/SPX500USD/WTICO_USD registered from the pinned syncster mirror)

Gate v2 excl-London `--oos`, all `--train-days 365`, w45 slsweep tpdol unless noted:

| symbol / run | PR-AUC (base) | net expR @1.0x (AM/PM) | n | PBO | gate v2 | read |
|---|---|---|---|---|---|---|
| **NAS100USD `nas-w16-w45tpdol`** ★ | aucCI-lo 0.476 > base 0.421 **PASS** | **+0.716 (+0.670/+2.017)**, breakeven ≈ 25R (λ*) | 56–59 | 0.42–0.43 | 8/21 → **11/21** on loose flags (`-loose`: min-act-rate 0.1, alpha-margin 0.05) | **strongest net expectancy so far** |
| NAS100USD `nas-w16-w45tpdol-htfon` | 0.638 (0.421) | **+0.904 (+0.945/+0.491)** | 56 | 0.345 | 8/21 | htfon helps ranking on NAS, PBO still high |
| NAS100USD `nas-w16-w60tp15tpdolr(-m30)` | — | −0.058 net | 86 gross | — | 6/22, 3/19 | denser window raises n, no edge |
| US30USD `us30-w16-w45tpdol` | 0.463 (0.405) | **−0.23** | 23 | 0.72 | 3/21 | **no edge** |
| SPX500USD `spx500-w16-w45tpdol` | **0.539 (0.379)** | +0.004 gross, −0.13 net | 40 | 0.49 | 5/21 | **ranking edge, no trading edge yet** |
| GC | — | train **failed: "no usable WFO fold"** at 365d | — | — | — | too few events; needs longer train window or skip |

SI and WTICO_USD are registered but not yet run. London stays excluded everywhere
(`--exclude-killzones SB_London`); note NAS/US30/SPX500 have their own (much cheaper) per-killzone
cost models in each run's `cost_model`.

## 4. 1h ARIMA-bias arms on the ES champion (`es-w15c-w45tpdol-f365`, ts-arms job)

Arms = deterministic post-hoc filters on the frozen GBM act rule (ADR-0013 §4): `act ∧ sign(bias)`
(`same`), `act ∧ −sign` (`opp`), plus `mindol20_*` variants. Gate v2 excl-London `--oos` on
`oos_predictions_bias_<arm>.parquet` / `oos_predictions_mindol20_bias_none.parquet`:

| arm | n (excl-London realistic row) | net expR | AM / PM | read |
|---|---|---|---|---|
| `none` (champion base) | 94 | **+0.173** | +0.051 / +0.530 | 8/21 |
| **`same`** | **16** | **+0.221** | +0.118 / +0.324 | **+28% per-trade expectancy, n collapses 94→16** |
| `opp` | 13 | +0.036 | +0.035 / +0.051 | contrarian dead — 1h bias agrees with SB direction |
| `mindol20_none` | 30 | +0.261 | +0.174 / +0.348 | same direction as `same`, also n-shrinking |

**Conclusion (D):** same-direction 1h bias raises per-trade expectancy ~28% but n collapses; the
hard sign filter is too strict. **W17 should soften the bias threshold (`bias_conf`) instead of a
hard sign filter.**

## 5. Infra (E)

- **HF write token RESOLVED 2026-12-17**: `whoami` = `h0d4r1`, repo `h0d4r1/sbdrl-models` created,
  Modal secret **`sbdrl-hf-write`** updated, smoke push succeeded (commit `9ad6990`).
- **`--push` dir bug fixed** (PR #36 — uploads `/models/<exp>` bundle dir, not the nonexistent
  `/models/<exp>/<run_id>`); **ts-arms image fixed** (PR #37 — runs on TRAIN_IMAGE where
  statsmodels is pinned); **entrypoint lowercase-param bug** (PR #28) + regression test (PR #35).
- **PRs #31–#37 all merged**; main green, **257 tests**.

---

## 6. Verdict + W17 priorities

**Champions:** `NAS100USD w45tpdol` (**htf off**; loose flags raise the gate to 11/21) and
`ES w45tpdol htfoff` (8/21, PBO 0.075, AM+PM positive net of cost). On NAS both AM and PM are
positive net of cost (AM +0.670 / PM +2.017).

**W17 priorities:**
1. **Raise n on NAS** (denser windows — `w60tp15tpdolr` already n=86 gross — loose act-rate, full
   2016–2026 history) **and PBO** via more WFO folds / larger matrix N.
2. **Soft 1h-bias arm**: replace the hard `sign(bias)` filter with a confidence threshold
   (`bias_conf`) on the ES/NAS champions.
3. **Sizing layer eval on the champions**: fractional-Kelly (`eval/sizing.py`) on top of the frozen
   GBM signal — RL meta is deprioritized (§1).
4. **Promotion path**: promote to `evals/baseline.json` + `--push` the champion model to the HF
   registry (`h0d4r1/sbdrl-models`, token now works) **when a run passes gate v2 individually**
   (pre-registered rule, `docs/plans/W15.md:449`). Keep London excluded.

**Files cited:** `runs/es-w16-*-metrics.json` + `-oos.parquet` (4), `runs/nas-w16-*-metrics.json` (9),
`runs/us30-w16-w45tpdol-…-metrics.json`, `runs/spx500-w16-w45tpdol-…-metrics.json`,
`runs/es-w15c-*-metrics.json` (6, incl. `ts_eval`/`meta_metrics`/`ts_arms`) + bias-arm parquets,
`runs/…-meta-{ppo,sac}/metrics.json` (volume `sbdrl-runs`), `evals/*.json` (21 new verbatim copies),
`docs/analysis/run-metrics.csv` (53 rows), `docs/plans/W16.md`, `docs/adrs/0013-*.md`,
`docs/council/ROUND15_W15A.md`, `docs/council/ROUND16_PROGRESS_BRIEF.md`,
`docs/analysis/factor-attribution.md`, `scripts/eval_gate.py` (`--profile v2 --exclude-killzones
SB_London --oos …`), `src/sbdrl/eval/costs.py`, `src/sbdrl/eval/ts_bias.py`,
`src/sbdrl/features/htf.py`, `src/sbdrl/eval/sizing.py`, `modal_app/app.py`. Date: 2026-12-17.
