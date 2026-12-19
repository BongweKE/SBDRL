# SBDRL progress brief for the owner — 2026-12-18 (W21 → W34, promotion of the working baseline)

> Updated by [PROGRESS_BRIEF_2026-12-19.md](PROGRESS_BRIEF_2026-12-19.md) (W35–W40 arc, W40 exit-sizing
> wave verdicts; promoted pair unchanged).

Plain-language summary of the last fourteen research waves (W21–W34, 2026-12-17 → 2026-12-18)
of the Silver Bullet ML advisor: what we built, what each wave changed, the final promoted
model, and what it does and does not prove. Every number is cited to a file in this repo;
the detailed per-wave readouts are in `docs/council/ROUND21…ROUND25*.md`, the run ledger in
`docs/analysis/run-metrics.csv` (127 rows) and `evals/*.json` (134 files).

---

## 1. What we built (the pipeline, in one table)

| Stage | What it is | Where |
|---|---|---|
| **Data** | Free 1-minute futures bars (ES, NAS100USD, NQ, GC, SI) from HF `syncster-data/historical-market-data@eff0dac5` — real volume, UTC-stored, NY-time killzones | `docs/data.md`, ADR-0001/0003 |
| **Features** | ~106 causal features per bar: ICT detectors (FVG/MSS/DoL), microstructure, session VWAP, overnight gap, Parkinson/Garman-Klass vol, OFI — all future-mutation leak-tested | `docs/features.md`, `src/sbdrl/features/` |
| **Labels** | "Silver Bullet confluence" events inside the three SB windows (London 03:00–04:00, AM 10:00–11:00, PM 14:00–15:00 NY), triple-barrier outcome in R (TP capped at DoL, SL sweep) | `docs/strategy.md`, `src/sbdrl/labels.py` |
| **Model** | LightGBM P(win), 167-fold anchored walk-forward (purge + 60-bar embargo, ADR-0007), hyperparameters tuned on pooled validation tails only — never on OOS | `src/sbdrl/train.py`, `docs/models.md` |
| **Pooled multi-symbol** | One model per fold over 3–4 symbols (ES+NAS100USD+NQ[+GC]), pooled cost model per (symbol, killzone) (ADR-0014) — this is what fixed the "not enough trades" blocker | ROUND23 §, `cost_model_kind="pooled_by_symbol"` |
| **Calibration + act rule** | Mondrian (per-killzone) conformal + calibrated p, pooled (alpha, p_thresh) tuning, optional per-killzone threshold (`--mondrian-pthresh`, PR #63) | `src/sbdrl/train.py` |
| **Gate** | 21-check statistical gate v2 (`scripts/eval_gate.py --profile v2 --exclude-killzones SB_London --oos …`): PR-AUC CI > base, per-kz CIs, expectancy ≥ 0.05R with CI>0 per killzone, n≥300, PBO≤0.10, DSR≥0.90 (N logged), MCC, ECE≤0.05, Brier, coverage, breakeven ≥ 0.2R, constant folds < 50% + Holm matrix over the ledger | `docs/evaluation.md`, `scripts/eval_gate.py` |

---

## 2. The W21 → W34 arc (what changed, best result each wave)

"Best" = highest gate-v2 pass count under the honest re-gate (PR #62+#65: all confidence
intervals are real day-block CIs now). Net = expectancy in R per trade after realistic costs,
London excluded (the advisor only trades AM/PM on ES).

| Wave | What changed | Best run | Gate | Net expR | Key numbers |
|---|---|---|---|---|---|
| W21–W24 | Pooled 2sym/3sym pools, `dr10` DoL-range filter, margin 0.10–0.12; pure-SB ablation; 9:30-gap test | `pool-w24-3sym-dr10-m10` | 17/21 | +0.203R | PBO 0.071, DSR 0.996; `pool-w21-w45-dr10-s30` +0.276R both killzones positive |
| W25–W26 | `val_folds=8` + `step_days=20`, min-act 0.25; PR #58 `--cal-method` | `pool-w26-3sym-plain-m12-vf8-s20` | 19/21 | **+0.313R** | AM +0.293 / PM +0.571, PBO **0.007**, DSR 0.9998, n=281 — blockers left: n≥300, ECE |
| W27–W30 | Calibration arms (platt/auto), 4sym pool adds GC (n≥300 solved: 318–332), Mondrian calibration PR #60 | `pool-w30-3sym-m12-vf8-s20-mon-auto-ma20` | 20/21 as-run → **18/21 honest** | +0.264R | AM +0.256 / PM +0.361, PBO 0.011, DSR 0.9996, n=318; ECE-vs-PM tradeoff mapped |
| W31–W32 | m08 mon-platt boundary, mdl50/mdl100 smoothing, s15, global platt m00; PR #62 honest per-kz CI; PR #63 `--mondrian-pthresh` | `pool-w32-4sym-s15-monauto-ma20` | **18/21** | +0.249R | AM +0.249 (ci +0.011), PM +0.257 (ci −0.847), PBO 0.013; **PM ci_lo < 0 in every run ever** |
| W33 | All four arms + `--mondrian-pthresh` at min-act 0.20; 5sym (add SI) | `pool-w33-4sym-monauto-ma20-mp` | **18/21** | +0.269R (CIlo **+0.044**) | AM +0.261 (ci +0.027), PM +0.365 (ci −0.550), **PBO 0.006** (best ever), DSR 0.9994, n=305, ECE 0.069 |
| W34 | min-act 0.10 + mp (more trades), s15+ma10, 5sym+ma10 | `pool-w34-4sym-platt-ma10-mp` | **18/21** | +0.160R (CIlo +0.006) | **ECE 0.0476 PASS**, AM +0.166 (ci +0.012), PM +0.090 (ci −0.670), n=162; `monauto-ma10-mp` PM point **+1.65R** but n=207 (17/21) |

**Honest ceiling: 18/21.** Five runs reach it (w30-3sym-mon-auto, w30-4sym-mon-auto,
w32-s15-monauto, w33-monauto-mp, w34-platt-ma10-mp); the remaining checks are always the same
two: **PM per-killzone CI > 0** and **ECE ≤ 0.05** (plus the ≥2/3-killzones consequence), or n
for the ma10/platt arms. Holm family-wise over the 44-run W21–W32 ledger (no OOS recompute →
London included → conservative): **0/44 rejected at α=0.05**, best p = 0.228
(`pool-w32-4sym-s15-monauto`) — the point estimates are positive and stable (top-run PBO ≤ 0.03,
DSR ≥ 0.998) but not 5%-significant after correcting for the 95-config search.

---

## 3. The promoted working baseline — model card

**Promoted (owner decision 2026-12-18): `pool-w30-3sym-m12-vf8-s20-mon-auto-ma20-9bf6dd1-20261218-062000`**
— 3-symbol pooled (ES+NAS100USD+NQ), margin 0.12, min-act 0.20, Mondrian conformal +
Mondrian calibration, isotonic/platt auto-selected, window w45, horizon v60, `tp_dol`/`sl_sweep`/
`next_bar`/`sep10`, 167 folds, 106 features, 2372 events. Full card: `evals/pool-w30-3sym-m12-vf8-s20-mon-auto-ma20-9bf6dd1-20261218-062000-metrics.json`.
Gate v2 excl-London `--oos`, re-run post-#62+#65 (all CIs real):

| Metric | Value | Check |
|---|---|---|
| Gate v2 (21 checks) | **18/21** — fails: PM ci>0, ≥2/3 kz, ECE | FAIL (documented) |
| Pooled PR-AUC (base 0.4705) | 0.664, CI [0.623, 0.702] | PASS (CIlo > base) |
| Per-kz PR-AUC CIlo ≥ 2/2 kz | AM and PM clear | PASS |
| Net expectancy @ realistic cost | **+0.264R, CIlo +0.045** | PASS |
| AM expectancy | **+0.256R, CIlo +0.042** | PASS (exp≥0.05, ci>0) |
| PM expectancy | +0.361R, CIlo **−0.512** | **FAIL (ci>0)** |
| n trades | 318 | PASS (≥300) |
| PBO / DSR | 0.011 / 0.9996 (N=95 logged) | PASS |
| MCC / Brier | 0.323 / 0.224 < 0.249 | PASS |
| ECE | **0.0698** | **FAIL (≤0.05)** |
| Conformal coverage OOS | 0.878 (per-kz 0.870–0.879) | PASS |
| Positive-year fraction / constant folds | 1.0 / 0 of 167 | PASS |
| Breakeven cost | **5.36R** (realistic cost ~0.11–0.13R RTH) | PASS |
| Holm family-wise (44-run ledger) | 0/44 rejected, best p 0.228 | no 5% proof |

Challengers kept: `pool-w33-4sym-monauto-ma20-mp` (18/21, CIlo +0.044, PBO 0.006) and
`pool-w34-4sym-platt-ma10-mp` (18/21, ECE 0.0476 PASS, n=162).

---

## 4. What the model does — and does not do

**Does:**
- **Ranks** Silver Bullet setups: PR-AUC CI above the base rate in both tradable killzones
  (AM 0.56 base, PM 0.25 base) — the ranking edge is real and survives the purge/embargo.
- **Pays after costs in the pooled AM/PM-only configuration**: +0.264R net per trade with the
  CI lower bound above zero (+0.045R); AM alone is CI-positive (+0.256R, CIlo +0.042);
  breakeven cost 5.36R is ~40× the realistic ~0.12R cost; PBO 0.011 / DSR 0.9996 across 95
  searched configs.
- **Stays quiet when unsure** (conformal + calibrated threshold, act rate ~20%); coverage in
  the 0.85–0.95 band.
- **Scope is AM/PM windows only**: London (03:00–04:00 NY) is a no-trade zone on ES at its
  realistic 1.2R cost (`ES_RECOMMENDED_KILLZONES = ("SB_AM","SB_PM")`, ADR-0010).

**Does not (yet):**
- **PM is not statistically proven**: point +0.36R but CI [−0.51, +1.23] — only ~150 PM
  trades. Ten waves of knobs did not clear it (null crosses documented: margin/min-act pairs
  byte-identical, mdl100 collapsed, SI costs 3.6–27.8R kill the 5sym pool, per-kz thresholds
  and min-act 0.10 raised the PM point to +1.65R but halved n to 207).
- **Calibration is off at the top bin** (ECE 0.0698 vs the 0.05 bar; top bin conf ~0.97 vs
  acc ~0.80). Only the platt family passes ECE (0.0476) and it costs the PM point or the trade
  count.
- **Not a 5% family-wise proof**: Holm over the 44-run ledger rejects 0/44 at α=0.05
  (matrix mode without OOS recompute, London included — conservative).
- **The "9:30 gap → ~70% hit" ICT claim is falsified**: on ES, large top-quartile gaps hit the
  50% CE within 30 min only **31.6%** [28.5, 34.8] (overall gap hit rate 48.8%) — nowhere near
  70% (`docs/council/ROUND21_W22-W25.md` §, `runs/gap930_ES.json`).
- **Pure-SB geometry ranks but does not pay on ES**: dropping all volume features keeps the
  ranking edge (PR-AUC CIlo > base) but net ≈ 0 on ES, while volume-confluence ES pays
  (+0.146R champion); on NAS100USD (synthetic CFD volume) pure-SB alone pays (+1.005R) — so
  volume matters where it is real (`docs/council/ROUND21_W22-W25.md` §3).

---

## 5. Remaining research directions (prioritized)

1. **PM statistical power** — more PM trades (longer history, e.g. 730d for ES/NQ/NAS) and/or
   higher PM expectancy; the only route to PM ci>0.
2. **ECE calibration** — per-killzone calibration curves or temperature scaling (the error is
   within-bin, mostly the over-confident top bin; blending calibrators does not help).
3. **Fill-probability haircut** — `--fill-prob 0.8` re-gate on the frozen W21–W34 runs (cheap,
   no retrain; limit/OTE fills are touch-sensitive).
4. **OTE/tick entries** — W20 `ote62/ote705/ote79` / `etick<n>` variants on the promoted cell.
5. **1h-bias under the pool regime** — re-test the 1h arms pooled (they were single-symbol).
6. **NotebookLM summaries** of the council docs — pending on the owner side.
7. Formal promotion rule (unchanged): a future run passing all 21 gate-v2 checks **and**
   Holm-rejected at α=0.05 over the N=95 ledger goes to `evals/baseline.json` + HF
   `h0d4r1/sbdrl-models`; until then the working baseline above is recorded here and in
   `docs/council/ROUND25_W33-W34_FINAL.md` §5, and `evals/baseline.json` stays PRE-FIX.

*Sources: `docs/council/ROUND21_W22-W25.md` … `docs/council/ROUND25_W33-W34_FINAL.md`,
`docs/analysis/run-metrics.csv`, `evals/*.json`, `runs/*-metrics.json` + `-oos.parquet`
(main checkout, volume `sbdrl-runs`), gate outputs of `scripts/eval_gate.py` (PRs #58, #60,
#62, #63, #65). Date: 2026-12-18.*
