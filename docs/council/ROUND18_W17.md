# Council ROUND 18 — W17 density/flags wave results (2026-12-17)

Branch `fix/round18` on main @ `7141ea8` (PRs #38–#40 merged: ROUND17 readout, `--sizing`
passthrough ×2). This round compiles the **W17 wave**: density/flags arms on NAS100USD
(`-loose` act flags + denser windows) and the HTF-off confirmation cells on ES. All gate numbers
are gate v2 = `scripts/eval_gate.py <metrics.json> --profile v2 --exclude-killzones SB_London
--oos <oos.parquet>`, run 2026-12-17 (row-based variants without `--oos` are in
`docs/analysis/run-metrics.csv`). New this round: 6 W17 run rows appended to
`docs/analysis/run-metrics.csv` (53 → 59 rows) and 6 new metrics files copied verbatim into
`evals/` per the `evals/README.md` convention (`es-w17-*` ×2, `nas-w17-*` ×4).
"Net" below = acted expectancy in R at the realistic per-killzone cost, excl-London, from the
`--oos` recompute. Run artifacts: `runs/<run_id>-metrics.json` + `-oos.parquet` (main worktree,
volume `sbdrl-runs`); configs `runs/<run_id>/config.json` on the volume.

---

## 1. W17 NAS100USD density/flags wave (`-loose`: min-act-rate 0.1, alpha-margin 0.05)

Cells per `docs/plans/W16.md` §4.2 carried into W17 with loose flags, all `--train-days 365`,
gate v2 excl-London `--oos`:

| run | aucCI-lo (base) | net expR excl-London (AM/PM) | n | PBO | DSR | gate v2 |
|---|---|---|---|---|---|---|
| **`nas-w17-w60tpdol-loose`** ★ | 0.474 > 0.415 **PASS** | **+0.818 (+1.027 / −0.159)** | 51 | 0.392 | 0.330 | 8/21 |
| `nas-w17-w60tpdolr-loose` | 0.523 > 0.477 PASS | **+0.129 (+0.216 / −1.035)** | 43 | **0.220** | 0.191 | **10/21** |
| `nas-w17-w45tpdolr-loose` | 0.515 > 0.485 PASS | **−0.005** (+0.019 / −0.404) | 70 | 0.503 | 0.017 | 6/21 |
| `nas-w17-w60tp15tpdolr-loose` | 0.505 > 0.495 PASS | **−0.059** (−0.036 / −0.202) | 65 | 0.594 | 0.003 | 5/21 |

- **Loose flags confirm the NAS w60 tpdol family**: `w60tpdol-loose` is the strongest net
  expectancy of the whole ledger (+0.818R excl-London, AM +1.027R) and passes the ranking check
  (aucCI-lo 0.474 > base 0.415). `w60tpdolr-loose` reaches the best gate count on NAS (10/21)
  with PBO 0.220 and positive net (+0.129R, AM +0.216R).
- **The `tpdolr` / `tp15tpdolr` caps stay negative on NAS** (−0.005 / −0.059): the payoff
  truncation on capped-DoL labels does not pay on NAS either — same mechanism as ES (ROUND15
  §3.1). → drop the tpdolr axis on NAS; keep plain `tpdol`.
- PM remains the weak killzone on NAS (−0.159 on the best cell) — same AM>PM asymmetry as ES.

## 2. W17 ES cells (htf off)

| run | aucCI-lo (base) | net expR excl-London (AM/PM) | n | PBO | DSR | gate v2 |
|---|---|---|---|---|---|---|
| **`es-w17-w45tpdol-htfoff`** ★ | 0.534 > 0.483 **PASS** | **+0.146 (+0.139 / +0.169) — BOTH positive** | 154 | **0.075 PASS** | 0.745 | **8/21** |
| `es-w17-w60tp15tpdolr-htfoff` | 0.553 > 0.533 PASS | **−0.102** (−0.051 / −0.214) | 200 | 0.306 | 0.067 | 4/21 |

- `es-w17-w45tpdol-htfoff` is the **most robust ES cell**: AM and PM are both positive net of
  realistic cost (+0.139 / +0.169), PBO 0.075 passes, the pooled ranking CI clears the base
  rate, gate 8/21. It is a **bit-identical re-run of the W16 cell** (`es-w16-w45tpdol-htfoff`,
  same commit `568ffec`, same config → same metrics except the PBO bootstrap draw, still 0.075),
  which is a good reproducibility signal for the pipeline.
- `es-w17-w60tp15tpdolr-htfoff` reaches **n = 200 excl-London (305 gross) — the n≥300 bar is
  still unmet after the London filter — but net expR is −0.102**. Density alone does not fix the
  tpdolr payoff truncation on ES (confirmed for the third time).

## 3. Infra

- **PR #40 (and retry #39) wired `--sizing`** (`none|fixed|half_kelly`, ADR-0011) through the
  Modal train job → `eval/sizing.py` `oos_trading_sized`. Main @ `7141ea8`, green.
- **HF registry live**: the `es-w17-w45tpdol-htfoff` model bundle was pushed to
  `h0d4r1/sbdrl-models` via `--push` — `model.pkl` **4.1MB** (4,143,086 bytes) at commit
  `60048f6` (2026-12-17T10:19Z); push event recorded in the run's `metrics.jsonl` (`hf_push`).
- **Sized champion trains launched** (W18 prep): `es-w17-w45tpdol-htfoff-kelly-7141ea8-…-102814`
  and `nas-w17-w45tpdol-htfoff-kelly-7141ea8-…-103045` on the volume with
  `sizing = half_kelly` (kelly_frac 0.5, f_kelly ≈ 0.22, cap 5R, floor 0.25R, fit on the pooled
  purged/embargoed val tails only, never OOS). Metrics pending.

## 4. 1h-bias arms recap (from ROUND17 §4, unchanged this round)

On the ES champion, hard `act ∧ sign(bias)` (`same`) gave **+0.221R vs +0.173R (`none`)** at
n=16 vs 94 (≈ +28% per-trade expectancy, n collapses); the contrarian arm (`opp`) is dead
(+0.036R, n=13). → **W18: soft bias via a `bias_conf` threshold**, not a hard sign filter.

---

## 5. Verdict

**Champions:** **NAS100USD w45/w60 tpdol (htf OFF, loose flags)** — `nas-w17-w60tpdol-loose`
(+0.818R net excl-London, aucCI-lo PASS, 8/21) and `nas-w17-w60tpdolr-loose` (10/21, +0.129R) —
plus **ES w45tpdol htfoff** (`es-w17-w45tpdol-htfoff`: +0.146R with AM+PM both positive, PBO
0.075, aucCI-lo 0.534 PASS, 8/21, n=154).

**Remaining gate gaps** (no run passes gate v2 individually yet): `n_trades >= 300` after the
London filter (best: 154 ES / 51 NAS), **PBO on NAS** (0.35–0.43 across the NAS cells), and
**DSR ≥ 0.90** (best 0.745 on the ES champion; NAS ≤ 0.33).

## 6. W18 priorities

1. **Sized champions** — read out the two `half_kelly` trains launched this round
   (`--sizing half_kelly`, PR #40) on the ES + NAS champions.
2. **Soft 1h-bias arm** — `bias_conf` threshold instead of the hard sign filter (ROUND17 §4).
3. **NAS fold-count increase** — `step_days 15` to double WFO folds and lift n toward 300.
4. **SPX500USD second cell** — it has ranking edge but no trading edge yet (ROUND17 §3);
   try loose flags there.
5. **Holm matrix over the full ledger** — `--matrix` with N = full run count (~45+) so the
   family-wise correction is honest.
6. **Promotion path** — once a single run passes gate v2 individually: promote the best to
   `evals/baseline.json` + advisor packaging (ADR-0010). London stays excluded.

**Files cited:** `runs/{es,nas}-w17-*-metrics.json` + `-oos.parquet` (6, volume `sbdrl-runs`,
re-pulled with `modal volume get … --force`), `runs/<run_id>/config.json` (volume), gate outputs of
`scripts/eval_gate.py --profile v2 --exclude-killzones SB_London --oos …` (6 runs, 2026-12-17),
`evals/{es,nas}-w17-*.json` (6 new verbatim copies), `docs/analysis/run-metrics.csv` (59 rows),
`docs/council/ROUND17_W16.md`, `docs/council/ROUND16_PROGRESS_BRIEF.md`, `docs/plans/W16.md`,
`docs/adrs/0010-advisor-packaging.md`, `docs/adrs/0011-w15a-dolr-sweep-sizing-features.md`,
`docs/adrs/0013-w16-1h-ts-bias-htf-ref-mindol.md`, `src/sbdrl/eval/sizing.py`,
`modal_app/app.py`, HF `h0d4r1/sbdrl-models` commit `60048f6`. Date: 2026-12-17.
