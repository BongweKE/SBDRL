# SOPs — dev-vs-cloud workflow

Adapted from trees-significance `docs/SOP.md` and the modal/devops playbooks (see
`docs/research/inbox/`). Rule of thumb: **this machine is for development (code + tests + commit);
Modal is for heavy compute and data.**

## 0. Python version

- `.python-version` = **3.12** — this is what CI (`pr.yml`, `actions/setup-python`) and the Modal
  images (`modal_app/app.py` `python_version="3.12"`) use. The local `.venv` on this machine is
  3.14; that's tolerated for local dev, so keep dependencies compatible with **both** 3.12 and
  3.14 (all pins in `requirements*.txt` are verified py3.12-compatible).

## 1. Local development (project `.venv`, CPU)
```bash
source .venv/bin/activate
pip install -r requirements-dev.txt && pip install -e .
ruff check src tests modal_app && mypy src/sbdrl && pytest -m "not slow"   # gates
bash scripts/check_gates.sh        # full local gate bundle (must match CI — no swallowed steps)
pre-commit run --all-files
sbdrl ingest --years 2021 2022 2023     # cache HF data -> data/processed
sbdrl eda                               # local EDA -> runs/eda
sbdrl features && sbdrl label           # local feature/label build (small years)
```
Heavy training/eval never runs locally — use Modal.

## 2. Modal — ephemeral compute (dedicated `.venv-modal`)
```bash
python -m venv .venv-modal && source .venv-modal/bin/activate
pip install -r requirements-modal.txt && modal setup   # authenticate (workspace ciforicraf-ai)
modal run modal_app/app.py --job ingest --years 2021 2022 2023
modal run modal_app/app.py --job eda
modal run modal_app/app.py --job train --exp gbm-baseline --gpu L40S        # resumable GPU train (see below)
modal run modal_app/app.py --job gpu-check --gpu T4                          # tiny: assert GPU wiring
modal run modal_app/app.py --job eval  --run-id <run_id>
# W15b (ADR-0012), on an existing W15a run:
modal run modal_app/app.py --job ts-eval --run-id <run_id> --symbol ES                  # CPU: TS filters on OOS events
modal run modal_app/app.py --job meta-train --run-id <run_id> --algo ppo --gpu L40S --symbol ES   # GPU 4h cap: meta-labeler
```
- **Multi-symbol datasets (ROUND11 W9):** `--dataset/--symbol` resolve through the
  `HF_DATASETS` registry in `modal_app/app.py`. Besides the `mt4_csv` SPX/NSX entries it now
  carries `syncster-data/historical-market-data` (free ES/NQ futures 1-min, pinned revision
  `eff0dac55d843b3b83caec819efa213021a3e3e5`) as a `format: "parquet"` entry with a per-symbol
  `symbols` file map (`ES`/`NQ` -> `data/futures/1m/<SYM>.parquet`). The parquet loader
  (`loaders.ingest_futures_parquet`) is picked automatically and caches to
  `/data/processed/{SYMBOL}_M1_{y0}-{y1}_utc.parquet`; the features job ingests on cache
  miss via `load_ohlcv`, so:
  ```bash
  # ES features + all label variants (CPU; ingest of the pinned parquet happens automatically):
  modal run modal_app/app.py --job features --variants --dataset syncster-data/historical-market-data --symbol ES
  # NQ the same way with --symbol NQ; explicit ingest of another symbol/year range:
  modal run modal_app/app.py --job ingest --dataset syncster-data/historical-market-data --symbol NQ --years 2016,2026
  ```
  ES/NQ carry **real volume**, so the volume feature block is auto-ON for them
  (`FeatureConfig.enable_volume_features="auto"`); SPX CFD (`Volume=0`) stays auto-OFF.
  License: card `other` — training only, never redistribute the raw parquet files.
- `modal run` = ephemeral: the function runs, writes to Volumes, exits — **pay only while running**.
  Never `modal deploy` a GPU training app; deploy only persistent web/serve apps and `modal app stop`
  them when idle.
- **Volumes** (mounted in `modal_app/app.py`): `/data`=`sbdrl-data` (cached datasets),
  `/runs`=`sbdrl-runs` (run artifacts), `/models`=`sbdrl-models` (weights),
  `/root/.cache/huggingface`=`sbdrl-hf-cache` (so HF downloads happen once per volume lifetime).
  Uncommitted Volume writes are **lost if the container is killed** (timeout) — therefore the
  train job commits the runs Volume after every fold's metrics append and the models Volume
  every N folds (see §2.3); still call `vol.commit()` after any other writes and `vol.reload()`
  before cross-container reads.
- **Secrets** (amended 2026-12-16): `h0d4r1/SPX` is **public** at the pinned revision, so
  read jobs mount NO secret. Only model pushes need one:
  - `sbdrl-hf-write` — write-scoped HF token for pushes to `h0d4r1/sbdrl-models`, mounted
    (with `required_keys=["HF_TOKEN"]`, failing loudly if absent) **only** when the train
    entrypoint is run with `--push`.
    `modal secret create sbdrl-hf-write HF_TOKEN=<write-scoped token> --force`
  If the dataset ever becomes private/gated, re-add a read secret `sbdrl-secrets` (HF_TOKEN)
  to `SECRETS` in `modal_app/app.py`.
  start. Never commit token values; names only in git (gitleaks). GitHub Actions CI secrets are
  `HF_TOKEN`, `MODAL_TOKEN_ID`, `MODAL_TOKEN_SECRET` (see §5).
- **HF dataset revision pin (contract)**: all **Modal** data pulls use each registry entry's
  pinned full sha via `HF_DATASETS` in `modal_app/app.py` — `h0d4r1/SPX` @
  `283f84cfd31abd344a9899ec5efdba2f3660f902` (source of truth: `evals/baseline.json`
  `dataset_revision`) and `syncster-data/historical-market-data` (ES/NQ futures, ROUND11 W9) @
  `eff0dac55d843b3b83caec819efa213021a3e3e5`. `src/sbdrl/config.py` keeps `main` for local dev;
  CI `data-validation` (`scripts/validate_data.py`) downloads from the pinned revision and
  asserts it matches `evals/baseline.json`. Bump a revision deliberately via PR, changing
  `evals/baseline.json` and `modal_app/app.py` together.
- **GPU flag behavior (ROUND5 CRITICAL-1)**: `--gpu cpu|T4|A10G|L40S|A100|H100` is applied for real
  via `Function.with_options(gpu=...)` in the entrypoint; inside the container the app runs
  `nvidia-smi` (and `torch.cuda` if torch is installed) and **fails loudly** if a GPU was
  requested but is not visible — it prints `GPU OK: <name>` on success (CI gpu-smoke greps for
  this line). Unknown `--gpu` values are a hard error.
- **Cost guardrails**: `timeout` on every function is the only hard budget cap (Modal has no
  per-function spend limit). At every run start the app prints
  `max possible cost = timeout_seconds × GPU $/h`. Reference hourly rates (modal.com/pricing,
  per-second billing, checked 2026-03): T4 $0.54, A10G $1.00, **L40S $1.99 (best value)**,
  A100-40GB $2.19, H100 $4.29; CPU-only ≈ $0.13/h. L40S default for training; A100/H100 for big
  runs; CPU for ingest/eda/eval. EDA/ingest run on CPU.

### 2.1 Resumable GPU training run (exact commands)
```bash
# launch (run_id is auto-derived: <exp>-<git_sha_short>-<yyyymmdd-hhmmss> UTC)
modal run modal_app/app.py --job train --exp gbm-v3 --gpu L40S
# => prints [cost] max possible cost ... and [run] run_id=<run_id> ...

# if the run hits the timeout (or you stop it), resume the SAME run_id:
modal run modal_app/app.py --job train --exp gbm-v3 --gpu L40S --resume --run-id <run_id>
```
- `run_id = <exp>-<git_sha_short>-<yyyymmdd-hhmmss>` (UTC). The git sha is obtained in the
  local entrypoint via `git rev-parse --short HEAD` and passed to the container as an arg, so
  cloud run_ids carry the code version. If git is unavailable the entrypoint falls back to a
  `ts<epoch>r<rand>` suffix **with a loud warning** — never a silent `nogit` (ROUND5 HIGH-3).
- Short timeout for a smoke/slice: add `--timeout-s 900` (applied via `with_options(timeout=...)`).

### 2.2 Checkpoint & resume mechanics (owner rule 2026-03-30, hardened ROUND5 CRITICAL-2)
- Inside the fold loop (hooks installed by `modal_app/app.py` around `sbdrl.train`'s per-fold
  calls): every fold appends one row to `/runs/<run_id>/metrics.jsonl` (deduped by `fold` id, so
  `--resume` is idempotent and never duplicates rows) and commits the **runs** Volume; every
  **N folds** (`SBDRL_CHECKPOINT_EVERY`, default **10**) the checkpoint is committed to the
  **models** Volume — not only at function exit, so a timeout-killed run keeps its progress.
- `--resume` calls `load_checkpoint` on `/models/<exp>/checkpoint_latest.pkl`, logs what it
  found (and writes `resume_from.json` into the run dir), reuses the given `--run-id`, and the
  fold-dedupe makes re-run folds append only new metrics.
- Mix small (T4/L40S) and big (A100/H100) **ephemeral** GPUs across attempts — never a
  persistent GPU app.

## 3. Run storage convention
- `run_id = <exp>-<git_sha_short>-<yyyymmdd-hhmmss>` (UTC). Local: `runs/<run_id>/{config.json,
  metrics.json, artifacts/}`. Modal: same under `/runs/<run_id>` on `sbdrl-runs`, then commit the
  volume. Each run also records its `config.json` incl. data revision. Final models → HF Hub
  `h0d4r1/sbdrl-models/<name>@vX.Y.Z/` with a model card (`models/registry.py`), pushed with the
  `sbdrl-hf-write` secret. Pull a run's artifacts back with
  `modal volume get sbdrl-runs /runs/<run_id> runs/`.

## 4. EDA / train / eval commands
- EDA: `sbdrl eda` (local) or Modal `eda` job → `runs/eda/{eda_summary.json, eda_by_hour.png}`.
- Train: Modal `train` job (GPU) → fits GBM under WFO, calibration + conformal, writes metrics +
  model to `/runs/<run_id>` and `/models`.
- Eval: Modal `eval` job → recomputes metrics from a run, writes `metrics.json`; compared to
  `evals/baseline.json` in CI (see docs/ci-cd.md — the gate is being made real under ROUND5 P1).

## 5. Secrets management
- **Never in git** (gitleaks pre-commit + CI; `.gitleaks.toml` has NO blanket path allowlists —
  only specific verified false positives with comments).
- GitHub Actions (CI-only): `HF_TOKEN`, `MODAL_TOKEN_ID`, `MODAL_TOKEN_SECRET` — set via
  `scripts/setup_secrets.sh` (`gh secret set`). Fork PRs use mock fallbacks (CI skips the eval
  gate loudly when `HF_TOKEN` is unset).
- Modal runtime (workspace `ciforicraf-ai`): `sbdrl-hf-write` only (write-scoped, pushes to
  `h0d4r1/sbdrl-models`, mounted on `--push`); the dataset `h0d4r1/SPX` is public at the pinned
  revision so reads need no secret. Local env for HF CLI if needed.

## 6. CI/CD
See `docs/ci-cd.md`. Summary: `pr.yml` on every PR — conventional-title → gitleaks (pinned,
sha256-verified v8.30.1) → ruff → mypy → pytest (CPU) → data-validation (HF pinned revision) →
model-eval gate vs baseline → ADR check → smoke. Optional label-gated `gpu-smoke.yml` runs a tiny
Modal `gpu-check` (asserts GPU presence in logs) and, on demand, a short train slice.

## 7. Packaged advisor: `sbdrl advise` + `sbdrl model-card` (week 8, ADR-0010)

The week-8 deliverable turns a finished run into a **historic advisor sheet** + model card.
See `docs/advisor.md` for the full schema (tiers A/B/C, provenance, honest-finding note).

```bash
# run mode — per-event advice from a finished run (local after pulling the volume, or on Modal)
modal volume get sbdrl-runs /runs/<run_id> runs/          # pull the run from the sbdrl-runs Volume
sbdrl advise --run-dir runs/<run_id> --out advice.parquet  # + advice.provenance.json sidecar
sbdrl advise --run-dir runs/<run_id> --killzone SB_AM --out advice_am.parquet

# bar-level historic mode — score killzone bars with a saved model bundle
modal volume get sbdrl-models /models/<exp> models/
sbdrl advise --features data/processed/features.parquet --model models/<exp>/model.pkl \
    --labels data/processed/labels.parquet --out bars.parquet [--include-outside]

# model card (gate verdict + metrics) rendered into the run dir
sbdrl model-card --run-dir runs/<run_id>                   # writes runs/<run_id>/model_card.md
```
- `advise` prints the tier counts and the **edge-gate verdict** (PASS/FAIL from
  `scripts/eval_gate.py` on the run's `metrics.json`) — with the current honest finding
  (no edge on SPX CFD) the gate FAILs and the sheet is abstain-heavy (tier A only where the
  run's act rule fired). That is the intended behavior, not a bug.
- Model push to HF Hub `h0d4r1/sbdrl-models` stays behind the train job's `--push` flag,
  which mounts the **`sbdrl-hf-write`** secret (`modal secret create sbdrl-hf-write
  HF_TOKEN=<write-scoped token> --force`) — see §2 and §5. Never commit tokens.

## 8. Gotchas (add here as you hit them)
- Modal client lives in `.venv-modal`, never the project `.venv` (dependency conflicts).
- Modal Volume: <50k files, last-write-wins, ~$0.09/GiB-mo (1 TiB free) — fine for runs/models; use HF
  Hub for shared/versioned models & datasets, S3/R2 (CloudBucketMount) only for external access.
- **Uncommitted Volume writes are lost on a timeout kill** — always `commit()` after writes
  (the train job does this per fold / every N folds automatically).
- HF dataset files are large CSVs; stream-download (`requests` stream) and cache — don't re-download
  per run (hf-cache volume). All cloud pulls use the pinned revision (§2).
- Do NOT set `HF_HUB_ENABLE_HF_TRANSFER=1` — `hf_transfer` is not installed (removed in ROUND5);
  downloads go through `requests`.
- SPXUSD CFD volume column is often 0 — don't rely on it; use price-action proxies (range, body/wick). ES/NQ futures (syncster) have real volume; the volume feature block auto-enables on them (`enable_volume_features="auto"`).
- The syncster ES/NQ parquet files are single ~35–41 MB files at nested paths
  (`data/futures/1m/ES.parquet`) — `download_hf_file` preserves the nested path under
  `data/raw/`. License is `other` (no explicit license): train on them, never redistribute.
- Local `.venv` is Python 3.14 while CI/Modal are 3.12 — keep deps compatible with both (§0).
