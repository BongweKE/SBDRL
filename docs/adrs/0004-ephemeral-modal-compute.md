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

## Amendment 2026-03-30 (ROUND5 infra-ci review) — GPU flag, secrets, cost print, locked image, checkpoint cadence
- **GPU is real now**: `--gpu cpu|T4|A10G|L40S|A100|H100` is applied via
  `Function.with_options(gpu=...)` in the `local_entrypoint` (the decorated function stays
  GPU-less and unknown values are a hard error). Inside the container the app runs `nvidia-smi`
  (+ `torch.cuda` if present) and **fails loudly** if a GPU was requested but not visible; it
  prints `GPU OK: <name>` on success (CI gpu-smoke greps for it). The old silent-CPU behavior
  (`--gpu` accepted but ignored) is gone.
- **Secrets**: exactly two project-owned Modal secrets — `sbdrl-secrets` (read: `HF_TOKEN`,
  dataset pulls) and `sbdrl-hf-write` (write-scoped token for `h0d4r1/sbdrl-models` pushes),
  both mounted with `required_keys=["HF_TOKEN"]` so a missing key fails loudly. The shared
  `acaicia-llm-secrets` name and the stray `hf-token` name are retired (docs/sops.md §5,
  docs/ci-cd.md).
- **Cost guardrail**: every run start prints `max possible cost = timeout_seconds × GPU $/h`
  (timeout is the only hard budget cap). Price table refreshed to 2026-03 per-second rates:
  T4 $0.54, A10G $1.00, L40S $1.99, A100-40GB $2.19, H100 $4.29 /h (L40S still best value).
- **Locked image deps**: the image pip-installs the pinned sections of `requirements-modal.txt`
  (modal==1.7.0 for the CLI); `add_local_dir` is anchored to the app file's repo root, not the
  CWD; `HF_HUB_ENABLE_HF_TRANSFER` removed (hf_transfer not installed).
- **HF dataset pin**: all Modal data pulls use `HF_DATASET_REVISION` =
  `283f84cfd31abd344a9899ec5efdba2f3660f902` (full sha from `evals/baseline.json`); CI
  data-validation asserts the same pin. Contract in docs/sops.md §2.
- **Checkpoint cadence**: the runs Volume is committed after every fold's metrics append
  (deduped by fold id → idempotent `--resume`), and the models Volume every
  `SBDRL_CHECKPOINT_EVERY` folds (default 10) **inside** the fold loop — not only at function
  exit, so a timeout kill keeps progress. `--resume` actually calls `load_checkpoint`.
- **run_id**: `<exp>-<git_sha_short>-<yyyymmdd-hhmmss>` with the sha computed in the local
  entrypoint (`git rev-parse --short HEAD`) and passed as an arg; fallback is a loud
  timestamp+random suffix, never a silent `nogit`.

## Amendment 2026-12-16 (coordinator) — dataset is public, read secret retired
- Verified `huggingface.co/api/datasets/h0d4r1/SPX` returns `"private": false` at the pinned
  revision `283f84cf…`, so read jobs mount **no** Modal secret (`SECRETS = []` in
  `modal_app/app.py`). Only `sbdrl-hf-write` (write token for `h0d4r1/sbdrl-models`) exists now,
  mounted via `with_options(secrets=[...])` only when the train entrypoint gets `--push`.
  If the dataset ever becomes private/gated, re-add a read secret `sbdrl-secrets` (HF_TOKEN).
