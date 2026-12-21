# Architecture Decision Records (MADR 4.0)

One file per decision: `NNNN-title.md`, numbered sequentially, **immutable** (a changed decision gets
a new ADR that `superseded by` the old one). Write an ADR (status `proposed`) **before** coding any
architecturally significant change; ship it `accepted` in the same PR; reference it in the PR body as
`Decision: ADR-NNNN`. `scripts/check_adrs.sh` enforces numbering/frontmatter in CI.

Write one for: new dependency, data/model contract change, security/auth, infra or CI/CD pattern, and
[ML] new model architecture, dataset version, or eval-threshold change.

## Index
- [0001](0001-repo-restructure-hf-primary.md) — Repo restructure; Hugging Face as primary data source
- [0002](0002-supervised-gbm-not-drl.md) — Supervised GBM for signals; DRL only as sizing meta-layer
- [0003](0003-utc-internal-iana-timezones.md) — UTC internal storage; IANA tz for NY killzones
- [0004](0004-ephemeral-modal-compute.md) — Ephemeral Modal compute + Volumes; local CPU dev
- [0005](0005-calibrated-conformal-confidence.md) — Calibrated + conformal confidence; act/abstain rule
- [0006](0006-run-and-model-versioning.md) — Run dirs + HF Hub model registry + model cards
- [0007](0007-walkforward-eval-protocol.md) — Walk-forward + purged/embargoed eval; PBO/DSR; no lookahead
- [0008](0008-cicd-adr-docs-conventions.md) — CI/CD, ADR, docs, secrets, hooks conventions
- [0009](0009-leak-fixes-and-confluence-spec.md) — P0 leak fixes (causal pivots/OB, HTF asof-join, FFD orientation, WFO embargo) + Silver Bullet confluence spec
- [0010](0010-advisor-packaging.md) — Packaged historic advisor: per-bar advice (tiers A/B/C, abstain) + provenance + model card from a finished run; honest "no edge on SPX CFD" packaging
- [0011](0011-w15a-dolr-sweep-sizing-features.md) — W15a: capped-DoL `dol_r` TP mode + 12-cell TP:SL sweep label matrix, eval-side sizing (half-Kelly/fixed on pooled val tails, `size` column), top-5 causal microstructure features
- [0012](0012-w15b-ts-filters-meta-labeler.md) — W15b: `ts-eval` CPU job (strictly pre-event GARCH(1,1)/ARIMA(1,0,1)/2-state HMM filters at confluence only, `ts_eval` metrics section) + `meta-train` GPU job (numpy PPO/SAC meta-labeler on frozen GBM signals, ADR-0002: filter/size only, `meta_metrics` section)
- [0013](0013-w16-1h-ts-bias-htf-ref-mindol.md) — W16: 1h TS-bias filter layer (NY-hour-aligned causal resample-merge, filter-only under ADR-0002), HTF/session reference features (`features/htf.py`), `mindol` label axis
- [0014](0014-pooled-multisymbol.md) — W19: pooled multi-symbol training (one GBM + `symbol` one-hots over `features_pool_*`/`labels_pool_*`, `(event_time, symbol)` alignment), pooled per-symbol cost model at gate v2 `--oos` (`pool[symbol][killzone]`), `--job features-pool`, `--symbol POOL`
- [0015](0015-w20-spec-driven-levers.md) — W20 owner-spec validation levers (docs/research/inbox/ict-sb-validation-spec-2026-12-17.md): `kzall` all-day labels + `--job kz-control` inside/outside-window arms, `--job gap930` 9:30-gap CE-by-10:00 claim, `dolrange` pool-range label axis (`dr<pts>`/`drw<pts>`), FVG body-close invalidation + `tick<n>`/`ote*` entries, `p_fill` limit-fill haircut + gate `--fill-prob`
- [0016](0016-gate-v4-perkz-insufficient.md) — Gate profile v4: three-valued per-killzone expectancy verdict (PASS/FAIL/INSUFFICIENT when `n_kz < V4_MIN_N_KZ=40`; INSUFFICIENT reported, not gating; summary `#PASS/(#PASS+#FAIL)>=2/3` with `>=1` PASS); v1/v2/v3 byte-identical; promotion still requires v2 (`evals/baseline.json` policy); MinTRL power-wall motivation (council critique 2026-12-19 §1)
- [0017](0017-gate-v5-sized-profile.md) — Gate profile v5: v4 checks + W40 trading-ext gates re-run on the SIZED rows (`cost_sweep_sized`/`trading_metrics_ext_sized`/`per_year_sized` on `ret_R*size`; size absent → unit); sized pooled CI `dates=` fix; v1–v4 byte-identical; promotion still requires v2, v5 reported alongside; sizing cannot create edge (only scale it), sized ci_lo>0 with unit ci_lo<0 = cost-model red flag
- [0018](0018-w46-news2-calendar.md) — W46: extended macro-event calendar `news2_events.parquet` (Ehsanrs2 ForexFactory MIT 2007→2025-04 + XOOMAR public-domain schedule tail to 2028; USD high/medium; actual/consensus/surprise) + ablatable `news2_` feature group (`features/news2.py`, `FEATURE_GROUPS["news2_"]`, Modal `--job ingest-news2`/`news2-join`); no gate/label change
