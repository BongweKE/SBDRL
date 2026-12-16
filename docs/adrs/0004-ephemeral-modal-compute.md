# ADR-0004: Ephemeral Modal compute + Volumes; local CPU for dev
- **Status:** accepted
- **Date:** 2026-03-30

## Context
Experiments previously ran on Colab/L4 with no persistent storage and CPU-only training. We have
Modal (workspace `ciforicraf-ai`) and want to pay only while computing.

## Decision
- Local `.venv` = code/tests/EDA/commit (CPU). All heavy runs (ingest, full EDA, train on GPU, eval)
  go to **Modal** as ephemeral functions (`modal run modal_app/app.py --job ...`) that write to
  Volumes and exit — pay only while running. Never deploy GPU training apps.
- Volumes: `/data`=`sbdrl-data`, `/runs`=`sbdrl-runs`, `/models`=`sbdrl-models`,
  `/root/.cache/huggingface`=`sbdrl-hf-cache`. Secrets via `modal.Secret.from_name("hf-token")`.
- GPU: **L40S default** ($1.50/h best value); A100/H100 for large runs. CPU for EDA/ingest.
- Modal CLI in a dedicated `.venv-modal`, never the project venv. Details: `docs/sops.md`,
  `modal_app/app.py`, playbook in `docs/research/inbox/modal-playbook.md`.

## Consequences
- No idle GPU cost; reproducible remote runs; artifacts persist on Volumes and are mirrored to HF Hub.
