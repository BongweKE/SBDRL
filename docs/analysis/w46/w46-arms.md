# W46 arms — per-kz conformal alpha ABOVE the floor (`alpha_kz >= 0.30`) to ADD acts — 2026-12-21 (UTC)

Branch `feat/w46-alpha` on `origin/main @ a5ab2e3` (PR #109 merged). **No code changes** — this PR
touches only `docs/analysis/w46/`. Question under test: the only remaining gating fail on the champion
is `n_trades 277<300` (PM `INSUFFICIENT` at n=30<40, ADR-0016 MIN_N_KZ=40). W43 showed alpha-kz
overrides **below** the alpha_eff floor (grid 0.2 + margin 0.12 → floor 0.08) *remove* acts (PM n
30→6–10). The untested direction: **alpha_kz above the floor adds acts** (larger alpha → smaller
q_hat → narrower sets → more singleton acts) toward n≥300 and PM n≥40.

```bash
bash docs/analysis/w46/scripts/run_arms.sh            # 6 train arms (Modal L40S)
bash docs/analysis/w46/scripts/run_arms.sh eval <run_id>...   # --job eval --matrix-size 95 --symbol POOL
bash docs/analysis/w46/scripts/gates.sh <run_id>...   # gates -> /tmp/w46-gates/<run_id>-{v2,v4}.txt
PYTHONPATH=src .venv/bin/python docs/analysis/w46/scripts/summarize.py <run_id>...
PYTHONPATH=src .venv/bin/python docs/analysis/w46/scripts/eval_local.py <run_id>...  # P4-P6 (spend limit)
```

Machine-readable: `docs/analysis/w46/w46-arms.json`.

## 0. Setup — what was held constant

- **Base config (W41 champion base / W42–W45):** 5sym pool v2
  `features_pool_ES-NAS100USD-NQ-GC-SI_w45_slsweep_tpdol_v2.parquet` (239 cols) +
  `labels_pool_ES-NAS100USD-NQ-GC-SI_w45_slsweep_tpdol_v2.parquet` (2531 events) on
  `sbdrl-data/processed`; news-only cell `--extra-drop-cols htf_,ote_,sess_,dl_` (**127 feats** —
  `dl_` ablated per W45-ssl X2);
  `--dataset syncster-data/historical-market-data --symbol POOL --gpu L40S --train-days 365
  --step-days 15 --val-folds 8 --min-train-events 30 --alpha-margin 0.12 --min-act-rate 0.20
  --cal-method shrink --cal-mondrian`, **DEFAULT threshold act rule** (alpha-kz is active there;
  inert under `--act-rule ev`). Eval `--job eval --matrix-size 95 --symbol POOL`. 223 WFO folds/arm.
- **Gates:** local, `scripts/eval_gate.py runs/<run_id>-metrics.json --profile v2|v4
  --exclude-killzones SB_London --oos runs/<run_id>-oos.parquet` (N=95, same protocol as W42–W45).
- **Ops notes (gotchas):** (a) after PR #109 the `modal run` *client* raised
  `DeserializationError: 'numpy' not available` in `.venv-modal` — fixed by pip-installing numpy
  into the **client venv only** (no repo/image change; the server-side run had completed);
  (b) the Modal workspace `ciforicraf-ai` hit its **spend limit** after the P3 eval, so the P4–P6
  evals ran **locally** via `scripts/eval_local.py`, a byte-equivalent replication of
  `modal_app/app.py::evaluate()` over local `runs/<run_id>/` dirs; (c) `modal volume get` flattens
  basenames into cwd — pulled per-run into `/tmp/w46-vol/<run_id>/` then assembled the
  `runs/<run_id>-{metrics.json,config.json}` + `runs/<run_id>-oos.parquet` aliases the gates read.

## 1. Arms

| arm | `--alpha-kz` | extra | intent |
|---|---|---|---|
| P1 | `SB_AM=0.30` | — | AM above the floor |
| P2 | `SB_PM=0.40` | — | PM above the floor |
| P3 | `SB_AM=0.30,SB_PM=0.40` | — | both above the floor |
| P4 | `SB_AM=0.35,SB_PM=0.45` | — | both higher (alpha_eff 0.23/0.33) |
| P5 | `SB_AM=0.30,SB_PM=0.40` | `--min-act-rate 0.10` | P3 + relaxed floor (does the 0.20 floor bind?) |
| P6 | — (control) | — | base cell, no alpha-kz, same sha — reproduction |

## 2. Results — gate v2 (21 checks) and v4 (ADR-0016 three-valued), excl-London `--oos`, N=95

| arm | run_id (suffix) | alpha_eff (def/AM/PM) | tuned (α,p) | v2 | v4 | n total (AM/PM) | pooled expR (ci_lo) | AM expR (ci_lo) | PM expR (ci_lo) | ECE | PBO | DSR | breakeven | cov OOS | v4 PM line |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| champion ref (W37 s15) | `375a56f-…-212115` | 0.08 all | (0.2, 0.5) | 18/21 | 19/20 +1 INS | 277 (247/30) | +0.278 (**+0.012**) | +0.304 (+0.014) | +0.069 (−0.612) | 0.0487 | 0.009 | 0.9998 | 3.48R | — | PM n=30<40 INSUFFICIENT |
| **P1** AM=0.30 | `p1-am030-…-162138` | **0.18 all** | (0.30, 0.5) | **13/21** | 13/21 | **520** (435/85) | +0.063 (−0.121) FAIL | +0.117 (−0.076) | −0.214 (−0.554) | 0.0440 | 0.065 | 0.974 | 1.53R | **0.780 FAIL** | PM FAIL (n=85≥40) |
| **P2** PM=0.40 | `p2-pm040-…-162915` | 0.23 / 0.23 / 0.28 | (0.35, 0.5) | **13/21** | 13/21 | **602** (514/88) | +0.051 (−0.105) FAIL | +0.075 (−0.094) | −0.093 (−0.498) | 0.0440 | 0.063 | 0.945 | 1.47R | **0.719 FAIL** | PM FAIL (n=88) |
| **P3** AM=0.30,PM=0.40 | `p3-am030pm040-…-164304` | 0.08 / 0.18 / 0.28 | (0.20, 0.5) | **14/21** | 14/21 | **523** (435/88) | +0.081 (−0.106) FAIL | +0.117 (−0.076) | −0.093 (−0.498) | 0.0440 | 0.053 | 0.968 | 1.69R | **0.778 FAIL** | PM FAIL (n=88) |
| **P4** AM=0.35,PM=0.45 | `p4-am035pm045-…-165655` | 0.08 / 0.23 / 0.33 | (0.20, 0.5) | **14/21** | 14/21 | **571** (514/57) | +0.052 (−0.106) FAIL | +0.075 (−0.094) | −0.156 (−0.534) | 0.0440 | 0.077 | 0.918 | 1.52R | **0.737 FAIL** | PM FAIL (n=57) |
| **P5** = P3 + min-act 0.10 | `p5-p3-minact010-…-170409` | 0.08 / 0.18 / 0.28 | (0.20, 0.5) | **14/21** | 14/21 | **523** (435/88) | +0.081 (−0.106) FAIL | +0.117 (−0.076) | −0.093 (−0.498) | 0.0440 | 0.053 | 0.968 | 1.69R | **0.778 FAIL** | PM FAIL (n=88) |
| **P6** control | `p6-ctrl-…-171124` | 0.08 all | (0.20, 0.5) | **18/21** | **19/20 +1 INS** | 287 (254/33) | +0.275 (**+0.004**) | +0.316 (+0.038) | −0.047 (−0.674) | 0.0440 | 0.008 | 0.9997 | 3.50R | 0.882 PASS | PM n=33<40 **INSUFFICIENT** |

PR-AUC ci_lo = 0.6195 in every arm (same 127-feat cell; PASS vs base 0.4589). All arms pass ECE
(0.0440≤0.05), PBO (≤0.077≤0.10), DSR (≥0.918≥0.90 at N=95), breakeven (≥1.47R≥0.2R).
v2 fail sets — **P1/P2 (13/21):** pooled ci_lo, AM ci, PM, `>=2/3` (=0), OOS coverage + all three
per-kz coverage. **P3/P4/P5 (14/21):** same minus London coverage (P3/P5 London 0.885 PASS; P4 all
four coverage FAIL). **P6 (18/21):** only `n_trades 287<300`, PM per-kz, `>=2/3` (=1) — identical
shape to the champion. v4: P1–P5 PM line flips INSUFFICIENT→**FAIL** (n_PM 57–88 ≥ 40); P6 keeps
`INSUFFICIENT (n_kz=33 < MIN_N_KZ=40)`, reported not gating.

## 3. Verdicts

1. **Does any arm reach n≥300 with pooled ci_lo>0 (v4 20/20)? NO.** P1–P5 all clear n≥300
   (520–602) but pooled ci_lo flips **negative** (−0.105…−0.121); P6 keeps ci_lo **+0.004** but
   n=287<300. No arm scores v4 20/20 (best 19/20 = P6 only).
2. **Does PM reach n≥40 (out of INSUFFICIENT) or ci_lo>0? n: YES** — every alpha arm pushes PM n to
   57–88 (≥40), so v4's PM line moves INSUFFICIENT→FAIL. **ci_lo>0: NO** — PM expectancy is
   negative in every arm (−0.047…−0.214, ci_lo −0.50…−0.67). The PM power wall moves from
   "insufficient sample" to "significantly negative at n≥40".
3. **Mechanism — direction CONFIRMED, quality is the blocker.** alpha_kz above the floor **adds
   acts** exactly as W43 predicted (total 287→520–602, PM 33→57–88). But the marginal acts are
   low-quality: pooled expectancy falls +0.275→+0.05…+0.08 with ci_lo<0, and the narrower sets
   **undercover** (OOS coverage 0.60–0.78 vs the [0.85,0.95] band) → v2 13–14/21. Side finding:
   a *single*-kz override (P1/P2) makes the tuner extend the **global** alpha grid (tuned α=0.30 /
   0.35 up to `alpha_grid_extend_max=0.35`), raising alpha_eff for *all* killzones (0.18/0.23);
   P3–P5 keep global α=0.2 (alpha_eff 0.08). **P5 = P3 bit-for-bit**: the `--min-act-rate` floor does
   NOT bind — `constraints_met=False` falls back to max val net R at (0.2, 0.5) either way.
4. **Promotion candidate? NO.** Promotion requires v2≥18/21 AND fixing a failing check. Only P6
   keeps 18/21 and it fixes nothing (287<300). All alpha arms drop to 13–14/21 (coverage + ci_lo).
   **Champion unchanged:** `pool-w37-5sym-shrink-mon-s15-375a56f-20261218-212115`
   (v2 18/21, v4 19/20, pooled +0.278 [+0.012], only `n_trades 277<300` gating).
5. **Control reproduction: CONFIRMED.** P6 on sha `a5ab2e3` reproduces the W45-ssl X2 control
   exactly (v2 18/21, v4 19/20 + PM INS n=33, n=287 (254/33), pooled +0.275 (+0.004), AM +0.316
   (+0.038), PM −0.047 (−0.674), PBO 0.008, DSR 0.9997, ECE 0.0440, breakeven 3.50R) — the v2 pool
   with `dl_` dropped is the same 127-feat news-only cell.

**Net:** the alpha-above-floor lever moves n_trades the right way (the W43 direction is validated)
and breaks the PM INSUFFICIENT wall on n, but the added acts are not expectancy-positive at
realistic cost and the narrower conformal sets fail the coverage band — so no arm is promotable.
The n≥300 gap is an *act-quality* problem, not an act-quantity problem: more acts via wider
miscoverage do not pay; the champion's 277 high-precision acts remain the best pooled-ci_lo>0
configuration found.

## 4. Cost

6× train (~7–8 min each) + 3× eval on Modal L40S before the workspace spend limit tripped
(≈ $0.40 at $1.99/h); P4–P6 evals local (free). Local gates green: `ruff check src tests modal_app`,
`mypy src/sbdrl`, `pytest -m 'not slow'` (EXIT=0).

*Date: 2026-12-21 (UTC). Author: build agent, branch `feat/w46-alpha`. PR left open.*
