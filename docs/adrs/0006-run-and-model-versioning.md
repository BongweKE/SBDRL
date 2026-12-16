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

## Amendment 2026-03-30 (ROUND5 infra-ci review) — NO self-hosted MLflow in v1
- **Decision: do not adopt self-hosted MLflow in v1.** Experiment tracking = run dirs on the
  `sbdrl-runs` Volume (`/runs/<run_id>/{config.json, metrics.jsonl, metrics.json}`) + the HF
  Hub model registry (`h0d4r1/sbdrl-models`) with model cards; CI gates compare against
  `evals/baseline.json`. A self-hosted MLflow server adds an ops surface for no v1 benefit.
- `mlflow` stays in `requirements-ml.txt` as a **sandbox-only** dependency (not installed in
  Modal images, not used by the pipeline); `.gitignore`'s `mlruns/` stays unambiguous.
- Revisit only if the team grows beyond ~2 people (mirroring the W&B clause).
- Also amended: `run_id` carries a real git sha on Modal (computed in the entrypoint, passed as
  an arg — no more `nogit`), and the dataset revision is pinned in run artifacts
  (`modal_app` startup record writes `dataset_revision` into `metrics.jsonl`).
