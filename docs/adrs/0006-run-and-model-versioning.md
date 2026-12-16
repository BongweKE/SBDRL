# ADR-0006: Run and model storage & versioning
- **Status:** accepted
- **Date:** 2026-03-30

## Context
Legacy runs left models in ephemeral Colab dirs; nothing was versioned or reproducible.

## Decision
- **Runs**: every experiment writes `runs/<run_id>/{config.json, metrics.json, artifacts/...}`,
  `run_id = <exp>-<git_sha>-<ts>` (`models/registry.py`). On Modal the same under `/runs/<run_id>` on
  the `sbdrl-runs` Volume. Git stores only small metrics/code, never binaries.
- **Models**: final model = one versioned bundle on **HF Hub** `h0d4r1/sbdrl-models/<name>@vX.Y.Z/`
  = GBM weights + calibrator + conformal quantiles + label spec + feature list + **model card**
  (metrics per killzone, seed, dataset revision, git sha, WFO config). Model versions tracked
  separately from code SemVer (`docs/models.md`, `docs/changes.md`); serving pins `MODEL_VERSION`.
- **Tracking**: MLflow self-hosted optional (`requirements-ml.txt`); artifacts on Modal Volumes / HF.
  W&B only if the team grows.

## Consequences
- Every result is reproducible and comparable; models are versioned and documented; rollback =
  repoint to previous model version.
