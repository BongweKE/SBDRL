# Council ROUND 10 — week-8: packaged honest advisor + CI repair (2026-12-16)

Branch `feat/groundwork-v2` @ `746307e` (PR #1). Owner decision (ROUND9): **package the honest
advisor now**; NSX checked and rejected (see ROUND9 addendum — `h0d4r1/NSX` yearly files are
~1.2 KB headers-only; NSX features run yielded 381,781 bars / 133 w45 events — too sparse; multi-symbol
plumbing is in place for a real second dataset).

## Week-8 delivery

- **Packaged advisor** (ADR-0010, `src/sbdrl/advisor.py` + CLI):
  - `sbdrl advise --run-dir runs/<id>` → per-event advice `{timestamp, killzone, direction,
    p_raw, p_cal, conformal_set, acted, tier}` — tier A = acted (conformal singleton {win} ∧
    p_cal ≥ p_thresh, same `act_rule` as training), B = watch, C = abstain; plus bar-level historic
    mode over a saved model bundle. Every sheet carries a provenance sidecar with PR-AUC+CI,
    Brier vs base, ECE, MCC, coverage (pooled+per-killzone), PBO, corrected DSR, tuned
    (α, p_thresh) and the **live edge-gate verdict**.
  - `sbdrl model-card --run-dir runs/<id>` → renders `docs/model-card-template.md` with metrics +
    gate verdict. Verified on the real gbm-v6 run: tiers **A=17 / B=19 / C=819** — abstain-heavy,
    exactly what the gate FAIL dictates.
  - HF push path: `modal run … --job train --push` mounts `sbdrl-hf-write` → `h0d4r1/sbdrl-models`.
- **CI repaired**: `pr.yml` used the invalid job key `allow-failure` (invalidates the whole
  workflow — every push run failed with zero jobs since 665cb11); now `continue-on-error: true`
  on model-eval-gate (real gate merged; fails by design until a run clears it). `gpu-smoke.yml`
  input `type: bool` → `boolean`. Added a pinned, sha256-verified **actionlint** step to pr.yml so
  workflow schema errors are caught in CI (verified locally with actionlint 1.7.7).
- Multi-symbol Modal plumbing: `HF_DATASETS` registry (SPX pinned `283f84c…`, NSX pinned
  `a170f01…`), `--dataset/--symbol/--revision/--features-file/--labels-file` on jobs,
  symbol-suffixed artifacts (`features_NSXUSD.parquet`, `labels_NSXUSD_w45.parquet`, …).

## Final state of the evidence (all leak-free, embargoed, gate-checked; artifacts in `evals/`)

| run | events | folds | pooled PR-AUC (base) | acted | exp@0.1R | gate |
|---|---|---|---|---|---|---|
| gbm-v3 (w30×v60, post-leak-fix) | 858 | 33 | 0.403 (0.402) | 7 | +0.286R* | FAIL |
| gbm-v5-w45 (w45×v60) | 1,155 | 96 | 0.384 (0.381) | 100 | **+0.113R** | FAIL 3/14 |
| gbm-v6 (w45×v30) | 1,155 | 96 | 0.368 (0.379) | 17 | −0.171R | FAIL 2/14 |
| per-killzone w45 (AM/Lon/PM) | 544/298/313 | 134/81/78 | 0.377/0.364/0.363 | 0/3/3 | — | FAIL |

\* v3 traded on the pre-week-5 act rule; not comparable. Best honest trading number: w45×v60
+0.113R@0.1R on 100 trades, CI includes 0.

**Bottom line for the owner:** on SPX CFD 1-min (Volume=0, CFD reset bar, no real overnight
session) the Silver Bullet confluence as operationalized shows **no statistically solid ranking
edge in any killzone**; best acted expectancy is positive but not significant, and PBO/DSR say the
selection so far is consistent with noise. The packaged advisor therefore abstains by default and
only flags tier-A setups, with full provenance. To go further: a real second dataset (ES/NQ futures
with volume — the NSX repo was empty) is the highest-value next input; the multi-symbol plumbing,
gate, and packaging are ready for it.
