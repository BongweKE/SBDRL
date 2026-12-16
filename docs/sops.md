# SOPs — dev-vs-cloud workflow

Adapted from trees-significance `docs/SOP.md` and the modal/devops playbooks (see
`docs/research/inbox/`). Rule of thumb: **this machine is for development (code + tests + commit);
Modal is for heavy compute and data.**

## 1. Local development (project `.venv`, CPU)
```bash
source .venv/bin/activate
pip install -r requirements-dev.txt && pip install -e .
ruff check src tests modal_app && mypy src/sbdrl && pytest -m "not slow"   # gates
pre-commit run --all-files
sbdrl ingest --years 2021 2022 2023     # cache HF data -> data/processed
sbdrl eda                               # local EDA -> runs/eda
sbdrl features && sbdrl label           # local feature/label build (small years)
```
Heavy training/eval never runs locally — use Modal.

## 2. Modal — ephemeral compute (dedicated `.venv-modal`)
```bash
python -m venv .venv-modal && source .venv-modal/bin/activate
pip install modal && modal setup        # authenticate (workspace ciforicraf-ai)
modal run modal_app/app.py --job ingest --years 2021 2022 2023
modal run modal_app/app.py --job eda
modal run modal_app/app.py --job train --exp gbm-baseline --gpu L40S   # L40S default; A100/H100 for big runs
modal run modal_app/app.py --job eval  --run-id <run_id>
```
- `modal run` = ephemeral: the function runs, writes to Volumes, exits — **pay only while running**.
  Never `modal deploy` a GPU training app; deploy only persistent web/serve apps and `modal app stop`
  them when idle.
- **Volumes** (mounted in `modal_app/app.py`): `/data`=`sbdrl-data` (cached datasets),
  `/runs`=`sbdrl-runs` (run artifacts), `/models`=`sbdrl-models` (weights),
  `/root/.cache/huggingface`=`sbdrl-hf-cache` (so HF downloads happen once per volume lifetime).
  Call `vol.commit()` after writes; `vol.reload()` before cross-container reads.
- **Secrets**: Modal secret `acaicia-llm-secrets` (carries `HF_TOKEN`) is mounted into the container
  (HF dataset reads; model pushes later). For a dedicated write token:
  `modal secret create hf-token HF_TOKEN=... --force`. Never commit token values; names only in git.
- **GPU choice**: T4 $0.60/h, A10G $1.20, **L40S $1.50 (best value)**, A100-40GB $2.40, H100 $3.60.
- **Cost guardrails**: `timeout` on every function, early checkpointing, `max_inputs`/single-use
  containers. EDA/ingest run on CPU.
- **Checkpoint & resume (owner rule 2026-03-30):** long runs must capture state as they go so a run
  that overruns can be shut down and **continued from where it left off**. Convention
  (`models/checkpoint.py` + `modal_app/app.py --job train --resume`):
  - checkpoint → `/models/<exp>/checkpoint_latest.pkl` (atomic write) every N steps;
  - metrics appended to `/runs/<run_id>/metrics.jsonl` (one JSON per line, with ts);
  - artifacts to `/runs/<run_id>/`; `vol.commit()` after writes.
  - Resume: `modal run modal_app/app.py --job train --exp <exp> --resume --run-id <run_id> [--gpu ...]`
    reloads the latest checkpoint. Mix small (T4/L40S) and big (A100/H100) **ephemeral** GPUs across
    attempts — never a persistent GPU app.

## 3. Run storage convention
- `run_id = <exp>-<git_sha_short>-<yyyymmdd-hhmmss>` (UTC). Local: `runs/<run_id>/{config.json,
  metrics.json, artifacts/}`. Modal: same under `/runs/<run_id>` on `sbdrl-runs`, then commit the
  volume. Final models → HF Hub `h0d4r1/sbdrl-models/<name>@vX.Y.Z/` with a model card
  (`models/registry.py`). Pull a run's artifacts back with `modal volume get sbdrl-runs /runs/<run_id> runs/`.

## 4. EDA / train / eval commands
- EDA: `sbdrl eda` (local) or Modal `eda` job → `runs/eda/{eda_summary.json, eda_by_hour.png}`.
- Train: Modal `train` job (GPU) → fits GBM under WFO, calibration + conformal, writes metrics +
  model to `/runs/<run_id>` and `/models`.
- Eval: Modal `eval` job → recomputes metrics from a run, writes `metrics.json`; compared to
  `evals/baseline.json` in CI.

## 5. Secrets management
- **Never in git** (gitleaks pre-commit + CI). GitHub Actions secrets (CI-only): `HF_TOKEN`,
  `MODAL_TOKEN` — set via `scripts/setup_secrets.sh` (`gh secret set`). Runtime secrets in Modal
  (`hf-token`) and local env. Fork PRs use mock fallbacks (CI skips eval gate without secrets).

## 6. CI/CD
See `docs/ci-cd.md`. Summary: `pr.yml` on every PR — conventional-title → gitleaks → ruff → mypy →
pytest (CPU) → data-validation (HF pinned revision) → model-eval gate vs baseline → ADR check →
smoke. Optional labeled `gpu-smoke.yml` runs a tiny Modal training smoke.

## 7. Gotchas (add here as you hit them)
- Modal client lives in `.venv-modal`, never the project `.venv` (dependency conflicts).
- Modal Volume: <50k files, last-write-wins, ~$0.09/GiB-mo (1 TiB free) — fine for runs/models; use HF
  Hub for shared/versioned models & datasets, S3/R2 (CloudBucketMount) only for external access.
- HF dataset files are large CSVs; stream-download (`requests` stream) and cache — don't re-download
  per run (hf-cache volume).
- SPXUSD CFD volume column is often 0 — don't rely on it; use price-action proxies (range, body/wick).
