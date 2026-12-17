# Plan vs progress — SBDRL

**Plans compared:** `docs/research-plan.md` (weeks 1–7 build order, lines 7–33; open questions line 39;
Phase 2 weeks 9–14, lines 46–60) + `docs/architecture.md` (layers table lines 29–45, storage lines
53–66) + original owner decisions (`docs/council/ROUND1_GROUNDWORK.md:45-52`).
**Actual state:** main worktree tree (`src/sbdrl/`, `modal_app/`, `scripts/`, `tests/`, `docs/`),
`evals/*.json`, `runs/`, `docs/council/ROUND1..ROUND13`, `docs/changes.md`. All paths below are in the
main worktree (read-only here); analysis artifacts live next to this file
(`run-metrics.csv`, `factor-attribution.md`).

## 0. What exists now (inventory)

```
src/sbdrl/
  config.py            # HF_DATASETS-ready config, killzones, VariantsConfig (window/horizon/TP/SL/sep/entry)
  data/{loaders,sessions,news}.py
  features/{ict,ict_ext,microstructure,temporal}.py
  labels.py  pipeline.py  train.py
  models/{baseline,gbm,calibration,checkpoint,registry}.py
  eval/{walkforward,metrics,backtest,overfit,costs}.py
  advisor.py           # ADR-0010 packaged advisor, ES_RECOMMENDED_KILLZONES=(SB_AM,SB_PM) at :90
  cli.py               # ingest|eda|features|label|train|eval|advise|model-card
modal_app/app.py       # jobs ingest|eda|features(--variants)|train(--push,--resume,--min-act-rate)|gpu-check|eval; HF_DATASETS at :72
scripts/               # eval_gate.py (1574 lines, profiles v1+v2, --matrix Holm, --exclude-killzones/--oos),
                       # check_gates.sh, check_adrs.sh, validate_data.py, setup_secrets.sh, install_hooks.sh
tests/                 # 10 files: test_{data,features,labels,eval,eval_gate,train,pbo_dsr,costs,advisor}.py (~5,450 lines)
docs/                  # index, architecture, strategy, data, features, models, evaluation, sops, ci-cd, changes,
                       # adrs/0001-0010, council/ (5 REVIEW_ + ROUND1-13), research/inbox/ (7 reports)
evals/ 19 json, runs/ 28 run dirs + eda + summaries
.github/workflows/     # pr.yml (continue-on-error model-eval-gate + actionlint), gpu-smoke.yml
requirements*.txt      # base, -dev, -drl (sandbox only), -ml (sandbox only), -modal
```

## 1. Status by plan item

| # | Plan item (source) | Status | Evidence |
|---|---|---|---|
| W1 | Data pipeline: `sbdrl ingest/eda` on Modal, validate SOURCE_TZ, gaps, killzone counts, ingest tests (`research-plan.md:7-9`) | **Done** | `src/sbdrl/data/*`, `modal_app/app.py:880-882`; ROUND2 (`docs/council/ROUND2_EDA.md`): 3,497,069 bars, tz=America/New_York validated; `runs/eda/eda_summary.json`; `tests/test_data.py` |
| W1-opt | ES futures as second source "optionally" (`research-plan.md:8-9`, decision deferred "after week 1" line 39) | **Done — but only in Phase 2 (W9), and it became the main result** | `modal_app/app.py:72` HF_DATASETS + `--dataset/--symbol` (`app.py:22,103-110`); ROUND12 (`docs/council/ROUND12_ES.md`); see §3 contradiction |
| W2 | Detectors + labels: FVG/MSS/sweep/OB/DoL, confluence events, triple-barrier + MFE/MAE, sanity counts (`research-plan.md:10-12`) | **Done** | `src/sbdrl/features/ict.py`, `labels.py`, `pipeline.py`; ROUND3: 3,912 events w60 → re-baselined 858 w30 (ROUND6:8); `runs/features_label_summary.json`, `runs/label_summary.json`; `tests/test_features.py`, `test_labels.py` (no-lookahead known-answers) |
| W3 | Baseline LightGBM under anchored WFO + purged/embargoed folds, PR-AUC/Brier + trading metrics per kz, SHAP sanity (`research-plan.md:13-14`) | **Done, SHAP ablation not run** | `src/sbdrl/models/gbm.py`, `eval/walkforward.py`; `evals/baseline.json` (week-3 v2, PR-AUC 0.318 < base 0.325, `:14-16`), `runs/metrics_gbm_v2.json`; ROUND4:11-21. SHAP is only in `requirements-ml.txt` (sandbox); no SHAP/ablation artifact in `evals/` or `runs/` |
| W4 | Fix-and-rebaseline: leak fixes, sign bug, unified act rule, faithful confluence, edge gate encoded in `scripts/eval_gate.py` (`research-plan.md:15-24`) | **Done** | ROUND5 P0/P1 (`docs/council/ROUND5_COUNCIL.md:12-44`); ROUND6: 858 events, gate FAIL 3/12; `scripts/eval_gate.py` real (profile v1, `:214-225`); `tests/test_eval_gate.py` (828 lines) |
| W5 | Confidence layer: calibration/conformal on purged tail only, ECE + OOS coverage, tuned (α, p_thresh), ensemble std (`research-plan.md:25-28`) | **Done (ensemble std not separate — flat_mass knob instead)** | `src/sbdrl/models/calibration.py` (isotonic/Platt, Mondrian per-kz, alpha_margin, ACI), `train.py`; ROUND7: ECE 0.159→0.046 on gbm-v6; OOS coverage still 0.68–0.82 (open, ROUND13:12) |
| W6 | Overfitting audit + packaging: CPCV→PBO/DSR/cost sweep/ablations vs gate; run dirs + Volumes + HF Hub registry + model card; advisor `{direction, p̂, conformal_set, tier}` (`research-plan.md:29-31`, `architecture.md:26`) | **Done** | `eval/overfit.py` (PBO/DSR), `eval/costs.py` (per-kz cost model), `eval/backtest.py`; `models/registry.py:60 push_model_to_hf`, `models/checkpoint.py`; ADR-0010 `src/sbdrl/advisor.py` + `cli.py:194,274`; ROUND10 packaging + CI repair; `docs/advisor.md`; `tests/test_pbo_dsr.py`, `test_costs.py`, `test_advisor.py` |
| W7 | Optional hybrid: PPO/SAC meta-labeler on frozen GBM signals (`research-plan.md:32-33`) | **Not started — deliberately dropped for signals** | ADR-0002 (`docs/adrs/0002-supervised-gbm-not-drl.md:15-18`): end-to-end DRL not used; `requirements-drl.txt:1-3` "sandbox only"; no torch/sb3 import in `src/sbdrl/` |
| — | Model registry: HF Hub `h0d4r1/sbdrl-models` + model cards (ROUND1 owner decision 3, `ROUND1_GROUNDWORK.md:48`) | **Partially done** | Push path exists (`modal_app/app.py:18,199-201,521 --push`; `models/registry.py:60`), but no promoted model: `evals/baseline.json:3` still says "PRE-FIX baseline … do not promote a failing run"; promotion of `es-v4-w45sltpdol` is the pending W14 decision (`ROUND13_W13.md:32`) |
| — | MLflow tracking (`architecture.md:62` "MLflow optional") | **Not adopted — decision reversed** | ADR-0006 amendment (`docs/adrs/0006-run-and-model-versioning.md:23-28`): no self-hosted MLflow in v1; `requirements-ml.txt:5` sandbox-only; ROUND5 (`ROUND5_COUNCIL.md:44`). `architecture.md:62` still says "optional" — doc drift |
| — | Live killzone signal service (ROUND1 owner decision 5: "historic advisor + backtest first; live service later", `ROUND1_GROUNDWORK.md:52`) | **Not started** (as planned) | `docs/advisor.md:7-9`: packaged *historic* advisor only; no serving/websocket code in `src/sbdrl/` |
| — | CI: PR gates, model-eval gate, secrets, hooks, releases (`research-plan.md` via ROUND1) | **Done** | `.github/workflows/pr.yml` (repaired ROUND10: `continue-on-error` + actionlint), `gpu-smoke.yml`; `scripts/check_gates.sh`, `install_hooks.sh`, `setup_secrets.sh`; ADR-0008 |
| P2-W9 | Ingest free ES/NQ 1-min from `syncster-data/historical-market-data`, label-variant dump, per-kz cost model (`research-plan.md:51-54`) | **Done** | ROUND12 (`ROUND12_ES.md:5-6`); variants in `config.py` VariantsConfig (`config.py:170-180,239-240`); cost model in `eval/costs.py` + `metrics.json cost_model` (ES: AM 0.112R, PM 0.125R, London 1.2R) |
| P2-W10-13 | Grid trains on densest variants, per-kz models, ablations, act-rule frontier, gate v2 (`research-plan.md:55-57`) | **Done** | 19 ES/NQ runs (`evals/es-*.json`, `evals/nq-*.json`); gate v2 in `scripts/eval_gate.py:93-110` + `--matrix` Holm + `--exclude-killzones/--oos` (`:42-56`); ROUND12-13. Full M≈24–27 matrix CPCV-PBO: **partial** — `overfit.pbo` per run exists, no single matrix-wide PBO artifact committed |
| P2-W14 | Pre-registered primary + matrix CPCV-PBO + decision point: promote to `evals/baseline.json` + ship advisor, or keep honest advisor (`research-plan.md:58-59`) | **Pending (the one open decision)** | ROUND13 decision point (`ROUND13_W13.md:27-35`): option 1 = buy MarketParquet ES 2008-2016 ($79) for n≥300; option 2 = promote `es-v4-w45sltpdol` (partial gate pass) + AM/PM-only advisor. Neither executed yet |

## 2. Done / partially done / not started / obsolete (summary)

- **Done:** data layer + tz validation; detectors + labels (+variants matrix); GBM baseline under
  leak-free anchored WFO; ROUND5 P0 fixes; honest calibration/Mondrian conformal; PBO/DSR/cost sweep;
  edge gate v1+v2 (real, CI-enforced); packaging (advisor + model card + provenance sidecar); HF Hub
  push path; checkpoint/resume; multi-symbol Modal plumbing; ES/NQ Phase-2 experiments W9–W13; tests
  (10 files) + CI.
- **Partially done:** model promotion/registry (path exists, nothing promoted; `evals/baseline.json`
  still pre-fix); conformal OOS coverage 0.80–0.82 vs [0.85,0.95] band and ECE 0.108 vs ≤0.05
  (ROUND13:11-12,35); matrix-wide CPCV-PBO + Holm family-wise verdict (code exists, no committed
  matrix run); SHAP/feature ablation (planned W3/H5, never run); W14 decision (ES history extension
  vs promote-now).
- **Not started:** live killzone signal service (deferred by owner, ROUND1:52); DRL hybrid
  meta-labeler (dropped, ADR-0002); self-hosted MLflow (rejected, ADR-0006 amendment).
- **Obsolete / superseded:** legacy scripts/notebooks (removed from tree, git history only —
  `docs/changes.md:5-9`); NSX as second symbol (headers-only dead end, `ROUND9_WEEK7.md:38-43`);
  gate v1 thresholds "CI>0.325 in every killzone / DSR≥0.95 / flat 0.1R cost" replaced by gate v2
  (`scripts/eval_gate.py:93-110`; `ROUND11_next-phase.md:229-247`); Databento paid data (replaced by
  free `syncster-data`, `ROUND11_SYNTHESIS.md:34-35`).

## 3. Where the results contradict the plan

1. **"SPX CFD first, ES optional later / decide after week 1"** (`research-plan.md:39`;
   ROUND1 owner decision 1, `ROUND1_GROUNDWORK.md:46`) — **contradicted by results.** On SPX CFD
   (Volume=0, no overnight) every run measured exactly "no edge" (PR-AUC = base, PBO 0.28–0.50,
   DSR 0.04–0.24 — ROUND10 table `docs/council/ROUND10_PACKAGING.md:36-41`; ROUND11_SYNTHESIS:15).
   The ES decision was effectively deferred to W9 (Phase 2, `research-plan.md:46-50`) and ES is where
   all the edge appeared (PR-AUC 0.589 vs base 0.488, PBO 0.059 — ROUND13:8-9). Had week-1's
   "optionally add ES" been taken literally, ~8 months of SPX weeks could have been short-circuited.
2. **DRL as "optional hybrid" (week 7, `research-plan.md:32-33`)** — superseded before building:
   21 prior DRL runs unstable (ROUND1:6-8), ADR-0002 chose supervised GBM; `requirements-drl.txt`
   kept sandbox-only. The plan's DRL line is obsolete, not merely unstarted.
3. **MLflow as tracking default** (`architecture.md:62` "MLflow optional"; research inbox
   `docs/research/inbox/ml-research.md:81-85,133` "recommended default") — **rejected** by ADR-0006
   amendment (run dirs + metrics.jsonl + HF Hub registry suffice for v1). `architecture.md:62` was
   never updated — doc drift to fix.
4. **Gate v1 cost/statistics** (`research-plan.md:21-24`): flat 0.1R cost was 3–13× optimistic vs
   real SPX-CFD spreads (`ROUND11_SYNTHESIS.md` diagnosis (2)); per-kz CI > 0.325 in *every* kz was
   unattainable at n≈300–400/kz (`ROUND11_next-phase.md` §4.1). Gate v2 (`scripts/eval_gate.py:93-110`)
   replaced it; plan text still quotes v1 numbers.
5. **Baseline promotion rule** ("do not promote a failing run", `evals/baseline.json:3`) vs ROUND13's
   option 2 "promote es-v4-w45sltpdol with *partial* gate pass documented" (`ROUND13_W13.md:32`) —
   the two rules conflict; owner decision pending at W14.
6. **Calendar:** plan dated 2026-03-30 (weeks 1–6) but weeks 4–8 actually landed 2026-12-16 and Phase 2
   W9–13 on 2026-12-16/17 (`docs/council/ROUND6-13` headers) — ~8.5-month slip, structure unchanged.

## 4. Bottom line

The build followed the plan's *structure* faithfully (pipeline → labels → baseline → leak fixes →
confidence → audit → packaging), and Phase 2 (ES + label matrix + gate v2) delivered what the
original plan only hypothesized. The plan's *priors* that the results overturned: SPX-CFD-first
sequencing, the v1 gate's per-killzone-everywhere/statistical thresholds and flat 0.1R cost, MLflow
as default tracking, and DRL as a viable hybrid. Open items are exactly the W14 decision
(ES history 2008–2016 purchase vs promote-partial; `ROUND13_W13.md:27-35`), coverage/ECE hygiene,
SHAP ablations, the matrix-wide PBO/Holm run, model promotion to `evals/baseline.json` + HF Hub, and
the (deliberately deferred) live signal service.
