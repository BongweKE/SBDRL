# W46 — HMM regime features (`hmm_`) + seed-bag ensemble (lit-dl-drl DO-NEXT + audit Q6)

*Date: 2026-12-19 (UTC). Author: research/build agent, branch `feat/w46-hmm-bag`. Design note;
arm results land in `docs/analysis/w46-hmm/`.*

## 1. Backlog items implemented

1. **lit-dl-drl DO-NEXT "regime as input, never a hard filter"** (`docs/research/lit-dl-drl-2026-12-19.md`
   hybrid row 4: *HMM regime features `hmm_state_*`, 2–3 state, expanding-window fit ≤ event
   time, into the GBM; risk = regime-filter-by-backdoor*). Implemented as a **soft feature
   group only** — `hmm_state0..2` posteriors + `hmm_regime` (argmax) + `hmm_vol_state`
   (highest-variance state). No event is ever gated on the regime (the W16–W18 hard-filter
   falsification stays falsified; the regime enters the GBM as 5 numeric columns).
2. **pipeline-audit Q6 seed-bag** (`docs/research/pipeline-audit-2026-12-19.md` §Q6:
   *DO a seed-bag B ∈ {5, 10} per fold (mean proba); Var(mean) = ρσ² + (1−ρ)σ²/B — the
   σ/√B std lever on the CI width*). Implemented as `--seed-bag B` in `train.py`.

## 2. Design

### 2.1 HMM regime model — `src/sbdrl/models/hmm.py` (NEW, pure numpy, no new dependency)

- K-state (default **3**) Gaussian-emission HMM on **1h log returns per symbol**
  (1m grid resampled `closed='left', label='left'` — the repo HTF convention).
  Baum-Welch EM, scaled forward-backward, relative-tol early stop, **deterministic**
  (quantile init; states sorted by mean ascending after each fit → canonical state ids).
  hmmlearn deliberately NOT added (would need an ADR + image rebuild; 1-D Gaussian HMM is
  ~150 lines numpy).
- **Causal fit (ADR-0009)**: rolling `window_days=60` (1h bars) window, **refit every
  `refit_every_days=7` trading days on bars with date strictly before the refit day** —
  so the parameters applied at bar `t` are always fitted on bars `< t` (rolling; the window
  effectively expands until 60d of history exist). Minimum `min_history_days=20` of history
  before the first refit.
- **Per-bar posteriors**: forward-**filtered** (causal) posterior `P(state_t | returns ≤ t)`
  on the 1h grid, chained across refit segments (reset to the fitted startprob at each
  refit), then broadcast to the 1m grid as the posterior of the **last completed 1h bar**
  (shift(1) at the 1h grid, ffill onto 1m). Documented deviation from "smoothed": smoothing
  (forward-backward) would consume bars after `t` within the day → lookahead; we filter.
  The difference is intraday only.
- **Features** (`features/hmm.py`, group `hmm_` in `FEATURE_GROUPS`, ablatable with
  `--extra-drop-cols hmm_`): `hmm_state0..2` (posteriors, rows sum to 1), `hmm_regime`
  (argmax), `hmm_vol_state` (argmax emission variance of the active fit — the high-vol
  regime id). **Zero-NaN**: bars before the first refit get uniform `1/K`, regime 0,
  vol_state 0 (deterministic fallback, distinguishable by the uniform block).
- **Delivery**: (a) `pipeline.build_features` bakes the group when
  `FeatureConfig.enable_hmm_features` is on; (b) train-side `--hmm-regimes K` on the Modal
  train job computes the SAME group inside `train.load_event_dataset` on the **full bar
  frame** from the features parquet's `Close` column (pooled frames per symbol via the
  `symbol` column) — **no pool rebuild / sidecar join needed**. `hmm_regimes=0` (default)
  is byte-identical to pre-W46. Cost: ~40 s per symbol per 2700 days (1h-grid EM) →
  ~3–4 min for the 5sym pool inside the train job.
- **Leakage test**: future-mutation (mutate Close after cut T → `hmm_` values at bars ≤ T
  bit-identical) in `tests/test_w46_hmm_bag.py`, incl. a pooled two-symbol independence test.

### 2.2 Seed-bag ensemble — `train.py::train_advisor(seed_bag=B)` (audit Q6)

- After the (single-seed) 16-combo lgbm mini-grid selection on the pooled val tails, the
  **SELECTED combo is refit per WFO fold with B seeds** `seed..seed+B-1` (per-killzone
  path included), and the **calibrated probas are averaged across the B seeds BEFORE
  conformal**: the expanding-tail calibrator is fit on the bagged raw val proba
  `mean_b p_raw_b`, then `p_cal = mean_b calibrator(p_raw_b)` on val and OOS alike.
- Rationale (Breiman 1996): `Var(mean) = ρσ² + (1−ρ)σ²/B` — with our per-tree
  `feature_fraction=0.8`/bagging ρ is already < 1, so the bag buys a real but diminishing
  σ/√B shrink of the p̂ variance; the gated outcome CI (day-block bootstrap over trade
  outcomes) cannot flip from n=277→300 by ensembling alone — the measured target is
  **PR-AUC CI-lo, ECE, and pooled/AM/PM expectancy CI-lo at fixed n** (audit Q6 caveat).
- Grid selection stays single-seed (val-only selection, documented) — the 16×B refit cost
  is avoided; only the selected combo is bagged.
- `seed_bag=1` (default) is **byte-identical** to pre-W46 (test-pinned: identical OOS
  `proba_raw`/`proba_cal`/`act`/`pos`). Recorded in `config.json` (`seed_bag`,
  `seed_bag_seeds`) and `metrics.json` (`seed_bag`); the bundle gains `seed_bag` /
  `seed_bag_models` keys only when B>1. Modal passthrough: `--job train --seed-bag B`.

### 2.3 Modal

`modal_app/app.py` train job gains `--hmm-regimes K` (0=off | 2..6) and `--seed-bag B`
(1..50), validated loudly, passed to `train_advisor` (both lowercase — the entrypoint
lowercases params, pinned by `tests/test_modal_app.py`).

## 3. Arms (≤4 train+eval runs; news-only cell on the pool v2 parquet; gate v2+v4)

Common train command (champion cell = news-only on
`features_pool_ES-NAS100USD-NQ-GC-SI_w45_slsweep_tpdol_v2.parquet`):

```bash
modal run modal_app/app.py --job train --exp <EXP> --gpu L40S --symbol POOL \
  --dataset syncster-data/historical-market-data \
  --features-file features_pool_ES-NAS100USD-NQ-GC-SI_w45_slsweep_tpdol_v2.parquet \
  --labels-file labels_pool_ES-NAS100USD-NQ-GC-SI_w45_slsweep_tpdol_v2.parquet \
  --train-days 365 --step-days 15 --val-folds 8 --min-train-events 30 \
  --alpha-margin 0.12 --min-act-rate 0.20 --cal-method shrink --cal-mondrian \
  --extra-drop-cols htf_,ote_,sess_,dl_ <ARM FLAGS>
```

| arm | arm flags | meaning |
|---|---|---|
| H1 | `--hmm-regimes 3` | news-only cell **+ hmm_** (127 + 5 feats), computed train-side from the pool parquet (no rebuild) |
| H2 | `--seed-bag 5` | news-only + seed-bag B=5 |
| H3 | `--hmm-regimes 3 --seed-bag 5` | H1 + H2 combined |
| H4 | (none) | control: news-only, no hmm, no bag — must reproduce the W44/W45 control cell |

Gate per arm (local, after `modal volume get sbdrl-runs "/<run_id>/metrics.json"` +
`"/<run_id>/artifacts/oos_predictions.parquet"`):

```bash
python scripts/eval_gate.py <m.json> --profile v2 --exclude-killzones SB_London --oos <oos.parquet>
python scripts/eval_gate.py <m.json> --profile v4 --exclude-killzones SB_London --oos <oos.parquet>
```

Verdict rule (pre-registered): `hmm_` and/or `seed-bag` is a promotion candidate only if it
lifts **pooled ci_lo AND PR-AUC ci_lo** (v2) over H4 without degrading ECE / coverage / PBO,
and any arm reaching v4 20/20 (no INSUFFICIENT per-kz cell at MIN_N_KZ=40, i.e. n_kz ≥ 40
everywhere excl. London) is a champion candidate. n_trades ≥ 300 remains the primary gate
blocker (champion W37: n=277).

## 4. ADR note

No new ADR: ADR-0002 is unchanged (the GBM stays the signal model — the HMM is a feature
extractor feeding it, and the seed-bag is an ensemble knob inside the existing trainer, not a
new architecture), and no eval gate/threshold changed (v2/v4 profiles used as-is). Per the repo
rule, a MADR ADR is required only for gate changes here; if the council wants the HMM feature
contract versioned, that is a follow-up `docs/adrs/0018-*.md`.

## 5. Results (2026-12-21, PR #111, sha dfe5c8a)

Full table + raw gate outputs: `docs/analysis/w46-hmm/arms.md` (+ `pool-w46-*/gate-v{2,4}.txt`).
Arms H1–H4 trained on Modal (L40S, ~8 min each) on the pool v2 parquet, news-only cell,
gated v2+v4 excl SB_London, N=95:

| arm | v2 / v4 | gate n | pooled ci_lo | PR-AUC ci_lo | ECE | PBO |
|---|---|---|---|---|---|---|
| H4 control | FAIL 18/21 / 19/20 (AM PASS) | 287 | **+0.0039** | 0.6195 | 0.0440 | 0.008 |
| H1 `--hmm-regimes 3` | FAIL 15/21 / 15/20 | 284 | −0.1095 | 0.6240 | 0.0553 FAIL | 0.017 |
| H2 `--seed-bag 5` | FAIL 16/21 / 16/20 | 294 | −0.0620 | 0.6299 | 0.0451 | 0.012 |
| H3 both | FAIL 16/21 / 16/20 | 294 | −0.0718 | **0.6359** | 0.0458 | 0.013 |

**Verdict: neither lever lifts the pooled expectancy ci_lo (only the control is > 0) and no
arm reaches n ≥ 300 or a v4 20/20 (PM INSUFFICIENT n=26–33 in all arms) → neither is a
promotion candidate; champion unchanged.** Both levers DO lift pooled PR-AUC ci_lo
(+0.004…+0.016, H3 best) — ranking skill up at fixed n, not converted into traded expectancy
by the current act rule (matches the audit Q6 caveat: ensembling shrinks p̂ variance, not the
outcome CI). H1 alone degrades ECE (0.0553 > 0.05). Queued follow-ups: seed-bag B=10,
alpha_kz ≥ 0.30 (above the alpha_eff floor), both aimed at the n≥300 / PM power wall.
