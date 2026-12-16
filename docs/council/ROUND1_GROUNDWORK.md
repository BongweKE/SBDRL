# Council Round 1 — Groundwork synthesis (2026-03-30)

Five expert subagents reviewed the legacy work, the current code, Modal, DevOps, and 2026 ML
research. Verdict: **PROCEED to build, with a hard pivot away from end-to-end DRL.**

## What the evidence says
- **Prior DRL runs (21) were unstable** (`research/inbox/prior-experiments.md`): best +1.23% return
  on 10 trades with a broken Sharpe; recurring paralysis, reward hacking, killzone misalignment,
  degenerate metrics, in-sample-only eval, ephemeral storage, CPU-only training.
- **2026 research** (`research/inbox/ml-research.md`): supervised GBMs beat pure DRL for tabular
  OHLCV entry signals; use triple-barrier labels, purged/embargoed walk-forward, CPCV→PBO/DSR,
  calibration + conformal for confidence.
- **Codebase** (`research/inbox/codebase-analysis.md`): the Colab pipeline's real value is HF
  ingestion + fracdiff/MBD + the env mechanics; but tz was never localised, FVG/MSS were stubbed in
  the current file, env `info` keys broke eval metrics, and many `FIX:` comments document the
  instability campaign.
- **Modal/devops** (`research/inbox/modal-playbook.md`, `devops-playbook.md`): ephemeral `modal run`
  + Volumes + `hf-token` secret + L40S GPU; MADR ADRs, docs rule, PR gates, model-eval gate, secrets
  in CI — all adaptable from hodaripay/acAIcia/trees-significance.

## Decisions ratified (ADRs)
0001 HF-primary restructure · 0002 GBM-not-DRL · 0003 UTC/IANA tz · 0004 ephemeral Modal ·
0005 calibration+conformal · 0006 run/model versioning · 0007 walk-forward eval · 0008 CI/ADR/docs.

## CRITICAL risks to watch
1. **Source timezone assumption** — if `SOURCE_TZ` is wrong, killzones are misaligned (the legacy
   bug). Validate in EDA week 1 before trusting any signal.
2. **Lookahead** — the #1 way trading ML lies. Enforced by tests; audit before believing any metric.
3. **Confluence, not FVG alone** — raw FVG win rate ~50% after costs on 1m; set realistic targets.
4. **Small trade counts** — legacy "good" runs had 2–13 trades (degenerate). Require min sample +
   PBO/DSR before claiming edge.

## Action items (next)
- Week 1: ingest+EDA on Modal; validate source tz, gaps, killzone counts; write ingest tests.
- Week 2: detectors + triple-barrier labels; count sanity vs literature.
- Week 3: LightGBM baseline under WFO; SHAP sanity.
- Then confidence layer → overfitting audit → packaging. See `docs/research-plan.md`.

## Open questions for the owner
1. Source tz of the MT4 export (confirm in EDA) — and should we add ES futures 1-min (Databento/IQFeed)?
2. Target instrument: keep SPXUSD CFD, or move to ES/NQ futures? (affects data + tick value)
3. Model registry: HF Hub `h0d4r1/sbdrl-models` OK, or prefer a private org repo / MLflow?
4. CI: enable the optional Modal GPU smoke in CI, or keep GPU runs manual?

## Owner decisions (2026-03-30, after Round 1)
1. **Instrument/data:** SPXUSD CFD from HF `h0d4r1/SPX` first (free, wired); ES futures optional later.
2. **Push:** approved — push `feat/groundwork-v2` to `BongweKE/SBDRL` + open PR (CI runs).
3. **Model registry:** HF Hub **public** `h0d4r1/sbdrl-models/<name>@vX.Y.Z` + model cards.
4. **GPU/cost guardrail:** mix small (T4/L40S) and big (A100/H100) **ephemeral** GPUs; **capture state as
   runs go so a long run can be shut down and resumed** → checkpoint/resume convention implemented
   (`models/checkpoint.py`, `modal_app --resume`, metrics.jsonl) and documented in `docs/sops.md`.
5. **Deliverable scope:** historic advisor + backtest first (weeks 1–6); live killzone signal service later.
6. **Source tz:** unknown — validate in week-1 EDA (NY-session volatility peak); `config.SOURCE_TZ` adjustable.
