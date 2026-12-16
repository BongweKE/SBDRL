# SBDRL docs — index

Canonical docs for the Silver Bullet ML advisor. Read `AGENTS.md` (repo root) first for the rules.

## Orientation
- [architecture.md](architecture.md) — system architecture & data flow (start here)
- [strategy.md](strategy.md) — the ICT Silver Bullet strategy, consolidated from trading notes
- [research-plan.md](research-plan.md) — prioritized research & build plan (weeks 1–6 + optional RL)
- [../README.md](../README.md) — quickstart

## Reference
- [data.md](data.md) — data sources (HF `h0d4r1/SPX`), schema, timezone/DST rules, ingestion, EDA plan
- [features.md](features.md) — feature catalog: ICT detectors, microstructure, HTF, fracdiff, killzones/news
- [models.md](models.md) — model family, training, calibration/conformal confidence, registry & versioning
- [evaluation.md](evaluation.md) — walk-forward, purged/embargoed CV, PBO/DSR, metrics, anti-overfitting checklist
- [sops.md](sops.md) — dev-vs-cloud SOP: local dev, Modal ephemeral runs, volumes, secrets, run storage
- [ci-cd.md](ci-cd.md) — CI/CD: PR gates, model-eval gate, secrets, hooks, releases, model versioning
- [changes.md](changes.md) — changelog (newest first)

## Decisions
- [adrs/](adrs/README.md) — Architecture Decision Records (MADR 4.0)

## Expert review & research
- [council/](council/) — council-of-experts round syntheses (dated, verdicts + action items)
- [research/](research/) — raw research reports from the groundwork subagents (`research/inbox/`)

## Archive
- [archive/](archive/) — superseded docs (empty in tree; legacy pre-groundwork scripts/notebooks live in
  **git history** only — recover via `git checkout <pre-groundwork-sha> -- archive/legacy/`; their key
  learnings are captured in `docs/research/inbox/` and `docs/council/`).
