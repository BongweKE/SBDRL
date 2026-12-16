# ADR-0001: Repo restructure; Hugging Face as primary data source
- **Status:** accepted
- **Date:** 2026-03-30
- **Deciders:** project owner + agent

## Context
The repo root was a pile of Colab export scripts (`SBDRL_Colab.py`, `SBDRL.py`, `FuzzyDRL.py`,
`new.py`, `old.py`, …), notebooks, an old serving app (`ict_project/`), and notes. Data lived in
GCS → GitHub (`BongweKE/Hist_Data_SPX`) → HF (`h0d4r1/SPX`), with GitHub rate-limiting (429) and
models trapped in ephemeral Colab dirs. No package structure, no tests, no CI.

## Decision
- Move all legacy scripts/notebooks/docs/app to git history (pre-groundwork commits; recover via `git checkout <sha> -- git history (pre-groundwork commits)`) (kept for reference, never imported).
- New clean layout: `src/sbdrl/` package, `modal_app/`, `tests/`, `docs/`, `scripts/`, `.github/`.
- **Hugging Face `h0d4r1/SPX` is the single primary data source** (public, apache-2.0); local `data/`
  is a gitignored cache rebuilt by `sbdrl ingest`. GitHub/GCS kept only as legacy fallbacks.
- Package metadata in `pyproject.toml`; `sbdrl` CLI entrypoint.

## Consequences
- Clean, importable, testable code; one data path; reproducible ingest. Legacy behavior is preserved
  in git history (pre-groundwork commits; recover via `git checkout <sha> -- git history (pre-groundwork commits)`) for comparison but is not part of the build.
