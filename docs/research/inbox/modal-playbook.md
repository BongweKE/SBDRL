# Modal.com Playbook for Ephemeral GPU/CPU ML Experiments + Run Artifacts

**Prepared:** 2026-03-30 · **For:** SBDRL project (`/home/pro-g/ProG/SBDRL`)
**Sources studied:** `/home/pro-g/ProG/trees-significance` (AGENTS.md, PROGRESS.md, `modal/`, `config/modal_config.py`, `docs/SOP.md`, `scripts/`, `results/`, dashboards, `.github/workflows/ci.yml`, `.venv-modal`), `/home/pro-g/ProG/ModalDocs` + `/home/pro-g/ProG/ModalTests/get-started.py`, `/home/pro-g/ProG/acAIcia` (backend/ingestion/eval_runner/frontend).
All references are `path:line`.

---

## 0. Auth status on this machine (verified 2026-03-30)

Modal **is authenticated and ready to use from SBDRL**:

- `~/.modal.toml` contains an active profile `ciforicraf-ai` with `token_id`/`token_secret` (created 2026-08-17).
- `/home/pro-g/ProG/SBDRL/.venv/bin/modal` → **modal client 1.7.0**.
- `modal token info` → `Workspace: ciforicraf-ai (ac-YoJ8uBRBXSUGhSYKvm4AdC)`, user `ciforicraf-ai`.
- `modal secret list` already shows reusable secrets in this workspace: `gee-service-account`, `planet-data`, `comments-admin`, `acaicia-llm-secrets` (holds `HF_TOKEN` etc.), `acaicia-db-secrets`, `rich-db-secrets`.
- `modal app list` shows deployed apps incl. `trees-significance-dashboard-v2`, `trees-significance-dashboard-phase2`.
- No `MODAL_TOKEN*` env var is set in the current shell — auth comes from the `~/.modal.toml` profile, so **do not rely on `MODAL_TOKEN` being present**; if a script needs it, either read the profile via the modal SDK or create a secret. (trees-significance lists `MODAL_TOKEN` as a "provide as env var" item for GPU runs — `AGENTS.md:71-72`.)

**Setup pattern (dedicated venv, never the project venv)** — trees-significance `AGENTS.md:60-66`, `docs/SOP.md:35-39`, `modal/README.md:3-7`:
```bash
python3 -m venv .venv-modal
source .venv-modal/bin/activate
pip install modal            # 1.7.0 in use
modal setup                  # browser auth, once → writes ~/.modal.toml
```
Rule of thumb (`docs/SOP.md:31`): if a stage needs >~4 GB RAM, >a few CPU-hours, a GPU, or downloads >a few GB → it runs on Modal, not locally.

---

## 1. App skeleton with GPU (copy-pasteable)

Minimal pattern from `ModalTests/get-started.py` + `trees-significance/modal/yolo_real_train.py:24-60`:

```python
import modal

app = modal.App("sbdrl-experiments")          # name shows in `modal app list`

# Image: pin python, pip deps, system libs; torch with CUDA via the PyTorch index
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1-mesa-glx", "libglib2.0-0")          # opencv/system deps
    .pip_install("torch==2.5.1", "torchvision==0.20.1", "ultralytics==8.3.50",
                 "numpy==1.26.4", "pandas==2.2.3")
    .run_commands("pip install torch --index-url https://download.pytorch.org/whl/cu121")  # CUDA torch
)

# Persistent volumes (create lazily)
DATA_VOL   = modal.Volume.from_name("sbdrl-datasets", create_if_missing=True)   # cached datasets
RUNS_VOL   = modal.Volume.from_name("sbdrl-runs",     create_if_missing=True)   # run artifacts
MODELS_VOL = modal.Volume.from_name("sbdrl-models",   create_if_missing=True)   # weights
HF_CACHE   = modal.Volume.from_name("sbdrl-hf-cache", create_if_missing=True)   # HF downloads

@app.function(
    image=image,
    gpu="A100-40GB",                 # see §2 for GPU choice
    volumes={"/data": DATA_VOL, "/runs": RUNS_VOL, "/models": MODELS_VOL,
             "/root/.cache/huggingface": HF_CACHE},
    secrets=[modal.Secret.from_name("sbdrl-secrets")],   # HF_TOKEN / WANDB_API_KEY inside
    timeout=14400,                   # 4 h hard cap = cost guardrail
    memory=32768,                    # 32 GB RAM
)
def train(run_id: str, epochs: int = 100):
    ...                              # your training code
    with open(f"/runs/{run_id}/metrics.json", "w") as f:
        json.dump(metrics, f)
    RUNS_VOL.commit()                # persist writes before exit (§3)
    return metrics

@app.local_entrypoint()               # CLI: modal run modal_app.py --run-id abc --epochs 50
def main(run_id: str = "dev", epochs: int = 100):
    print(train.remote(run_id=run_id, epochs=epochs))
```

Key mechanics:
- `@app.function(...)` decorators register functions; `@app.local_entrypoint()` makes the file runnable via `modal run file.py --flag value` (Modal auto-parses primitive args — `ModalDocs/Deployment.md:67-81`).
- One-off jobs = **ephemeral app**: `modal run ...` creates a temporary app that stops automatically when the client exits (`--detach` to keep it) — `ModalDocs/Deployment.md:13-43`. You pay only while the function runs.
- Separate functions for EDA / train / eval / status, dispatched by flags — exactly how `modal/yolo_real_train.py:53-60,253-295,298-320` defines `train_yolov8` (GPU, timeout=14400), `check_status` (CPU, timeout=300), `evaluate_model` (GPU, timeout=600) behind one `main(...)`. Same split in `modal/unet_train.py`: `build_tiles` (CPU, timeout=3600, `:100`), `train_fold` (A100-40GB, timeout=86400, memory=32768, `:408-411`), `train_lso_all` (`single_use_containers=True`, `:415-419`), `train_final` (`:530`), `check` (`:555`).
- Multi-file projects: package with `__init__.py` and run `modal deploy -m pkg.app`; include local code via `image.add_local_python_source("mymodule")` or `add_local_file`/`add_local_dir` (`ModalDocs/FileAndProjectStructure.md`; acAIcia `backend/app.py:33-52` uses `add_local_python_source("backend")` + `add_local_file` for CSVs; `dashboard_modal_v2.py:77-83` uses `add_local_file` for HTML/JSON).

## 2. GPU selection

From `ModalDocs/2-GPUs.md` + `config/modal_config.py:89-103`:

| Request | Meaning | Project price guide (`config/modal_config.py:89-96,285-292`) |
|---|---|---|
| `gpu="T4"` | 16 GB, cheapest | ~$0.60/h — inference (`RECOMMENDED_GPU["inference"]`) |
| `gpu="A10G"` | 24 GB | ~$1.20/h — batch |
| `gpu="L40S"` | 48 GB | ~$1.50/h — **recommended for training** |
| `gpu="A100"` / `"A100-40GB"` / `"A100-80GB"` | 40/80 GB | ~$2.40/h — used for all trees-significance training (`yolo_real_train.py:56`, `unet_train.py:409`) |
| `gpu="H100"` / `"H100:8"` | 80 GB ×n | ~$3.60/h (H100); `H100!` pins to avoid auto-upgrade to H200 (`2-GPUs.md:106-117`) |
| `gpu="any"` | any available GPU | (`2-GPUs.md:256`) |
| `gpu=["H100", "A100-40GB:2"]` | **fallback list**, tried in order | (`2-GPUs.md:144-157`) — use for availability |
| `gpu="A100:2"` | multi-GPU single node | (`2-GPUs.md:159-167`) |

Practical rules observed in the repos:
- acAIcia picks **L4 for vLLM LLM inference** (`backend/gemma_inference.py:67`) and **T4 for embedding ingestion** (`ingestion/app.py:26`) — cheapest GPU that fits the model.
- trees-significance trains on **A100-40GB** and serves on **T4** (`modal/api/main.py` `RECOMMENDED_GPU = {"inference": "T4"}`, `:85,727-737`).
- Install GPU torch with the CUDA wheel index: `.run_commands("pip install torch --index-url https://download.pytorch.org/whl/cu121")` (`config/modal_config.py:50-53`, `modal_iterative_test.py:31-33`) or use an official CUDA image via `Image.from_registry` (`2-GPUs.md:326+`).
- CPU-only functions just omit `gpu` and set `cpu=`/`memory=` (dashboard: `cpu=1, memory=512` — `dashboard_modal_v2.py:91-95`).

## 3. Volumes: layout for datasets + run artifacts

Pattern from `modal/README.md:79-96`, `docs/SOP.md:46-48`, `ModalDocs/DataSharingAndStorage.md`:

```python
data_vol  = modal.Volume.from_name("sbdrl-datasets", create_if_missing=True)
runs_vol  = modal.Volume.from_name("sbdrl-runs",     create_if_missing=True)
models_vol= modal.Volume.from_name("sbdrl-models",   create_if_missing=True)

@app.function(volumes={"/data": data_vol, "/runs": runs_vol, "/models": models_vol}, ...)
def f():
    ...
    runs_vol.commit()     # REQUIRED to persist writes from a container
```

**Layout used by trees-significance** (`modal/README.md:79-96`): one volume per concern, mounted at short paths —
- `trees-gee-cache:/cache` — GEE query results (`gee_monthly_*.json`), restricted label CSVs
- `trees-planet-cache` / `trees-cir-cache` — downloaded imagery (GeoTIFFs, RGB PNGs, meta JSON)
- `trees-significance-training:/yolo` — datasets + tiles (`yolo_dataset/`, `tiles_real/`, `manifest_real.json`)
- `trees-significance-models:/models` — weights + per-run results (`<project>/train/weights/best.pt`, `training_results.json`, `unet_real/fold_i.json`, `lso_results.json`)
- `trees-comments:/comments` — even SQLite state lives on a volume (`docs/SOP.md:109`)
- HF model cache volume mounted at `/root/.cache/huggingface` (acAIcia `backend/gemma_inference.py:59-61`, `eval_runner.py:30,69`) — avoids re-downloading weights each run.

**Volume semantics to respect** (`DataSharingAndStorage.md:146-160,215-220,309-345`):
- Call `vol.commit()` after writes inside a container (background commits also happen, but commit explicitly before exit/return). Call `vol.reload()` before reading changes made by other containers (acAIcia does `vol.reload()` first — `ingestion/app.py:53`).
- Volumes are fast for **reads**, do **not** auto-sync writes; last-write-wins on the same file; avoid >5 concurrent commits; best <50k files, hard cap 500k inodes per volume.
- Browse/manage outside containers: `modal volume ls/put/get/rm <name>` and `modal shell` (volumes mounted at `/mnt`) (`DataSharingAndStorage.md:70-138`); or the Python SDK `Volume.from_name(...).read_only()` etc.

**Dataset caching to avoid re-download** — the core trick in `modal/gee_pipeline.py:100-105` and `modal/ethiopia_delineation_modal.py:232-236`: check `os.path.exists(cache_path)` first and return the cached JSON (zero quota/cost); only compute + write + `vol.commit()` on a miss. `ethiopia_delineation_modal.py` splits one big job into per-group cached sub-pulls so a timeout/preemption loses nothing and re-runs are free (`:1-13, 380-388`).

## 4. Secrets (HF_TOKEN / WANDB / service accounts)

- Create from CLI, **inline the value, never a path**: `modal secret create my-secrets HF_TOKEN="$HF_TOKEN" WANDB_API_KEY="..."` ; rotate with `--force`. acAIcia's interactive rotator: `update_secrets.sh:27-50`; SOP rule: `modal secret create <name> KEY="$(cat file)"` — file *content*, not path (`docs/SOP.md:92-93`).
- Attach in code: `secrets=[modal.Secret.from_name("my-secrets")]` on `@app.function` — keys appear as env vars (`ModalDocs/SecretsAndEnv.md:23-54`; multiple secrets allowed, later overrides earlier). Programmatic alternative: `modal.Secret.from_dict({...})` (`SecretsAndEnv.md:56-67`).
- Registered secrets in the shared workspace (names only, never values in git — `modal/README.md:98-102`, `docs/SOP.md:88-93`, `AGENTS.md:70-76`): `gee-service-account` (`EE_SA_JSON`, `EE_PROJECT` — consumed in `modal/gee_pipeline.py:60-67`), `planet-data` (`PLANET_API_KEY`), `compute-config` (`USE_GPU`), `comments-admin`, `acaicia-llm-secrets` (`HF_TOKEN`, `MODEL_ID`, provider API keys — `backend/gemma_inference.py:23-27,92-94`; `cli_admin.py:122` lists the key names).
- Reading a secret inside a function is just `os.environ["HF_TOKEN"]`; check presence and fail loudly with a clear warning (acAIcia pattern, `gemma_inference.py:92-94`).
- `modal/check_compute_config.py` shows the diagnostic pattern: a tiny function that mounts the secret and prints masked key names/lengths.

## 5. Ephemeral compute pattern (pay only while running) + cost guardrails

1. **One-off experiments: `modal run`**, never a deployed app (`docs/SOP.md:64-65`: "Scale to zero when done: use `modal run` for one-off training, not a deployed app left running"). Ephemeral apps stop when the client disconnects (`ModalDocs/Deployment.md:13-22`).
2. **Deployed apps only for persistent endpoints** (dashboard/API): `modal deploy file.py`, URL `https://<workspace>--<app-name>.modal.run`; stop idle ones with `modal app stop <name> -y` (`modal/README.md:31,60-77`; precedent: the idle T4-GPU API was stopped as pure cost — `modal/README.md:29-42`; `docs/SOP.md:65`).
3. **Timeouts everywhere** as the primary cost guardrail: `timeout=60…86400` per function (`config/modal_config.py:125-131` TIMEOUT_CONFIGS; `unet_train.py` uses 86400 for LSO folds, 14400 for final). For web endpoints note Modal caps HTTP requests at 150 s regardless of function timeout (`ModalDocs/WebEndpoints.md:818-824`).
4. **Checkpoint early/often to the volume** (weights every 5 epochs in `yolo_real_train.py:129` `save_period=5`; per-fold JSON in `unet_train.py:452-456`) so a preemption/timeout loses little; wrap each unit of work so cached pieces are free to re-run.
5. **Resource sizing**: `memory=` (4–64 GB ladder in `config/modal_config.py:115-122`) and `cpu=`; use `max_inputs=1` for single-node big jobs (`gee_pipeline.py:151`) and `single_use_containers=True` for one-shot GPU runs (`unet_train.py:417`).
6. **GPU choice + fallbacks** (§2 table); budget alerts configured at $10/$50/$100 (`config/modal_config.py:295-297` GPU_COSTS/BUDGET_*) — implement as: log GPU name + elapsed time in every run's metrics JSON (done in `yolo_real_train.py:99-104,190-196`) and compute cost = hours × table.
7. **Scheduling** for recurring jobs: `@app.function(schedule=modal.Period(days=1))` + `modal deploy` (`ModalDocs/4-Scheduling`); arbitrary one-shot code can run in `modal.Sandbox.create(...)` + `sb.exec(...)` (`ModalDocs/Sandboxes`).
8. **Web apps autoscaling**: `max_containers`, `scaledown_window` (keep-warm seconds — acAIcia uses `scaledown_window=600` on the L4 vLLM app, `gemma_inference.py:63`), `@modal.concurrent(max_inputs=50)` (`ModalDocs/3-Scaling:29-34,268+`; `frontend/modal_app.py:17` uses `max_containers=5`).

## 6. Storing / versioning run artifacts — recommendation

Observed local pattern: `scripts/automated_test.py:987-1015` writes `results/automated_test_<YYYYmmdd_HHMMSS>/{results.json,metrics.json,summary.json,results.csv,errors.json}` — timestamped run dirs. On Modal the same idea goes to volumes: `f"/models/{project_name}/train/..."` + `training_results.json` per run (`yolo_real_train.py:117,213-230`), `unet_real/fold_{i}.json` + aggregate `lso_results.json` (`unet_train.py:452-456,478-505`), plus a human log with `entry_id`/`supersedes` links (`docs/MODEL_TRAINING_LOG.md`, mandated by `AGENTS.md:136-150`).

**Recommended stack for SBDRL:**
1. **Modal Volume = primary run store.** Layout: `/runs/<run_id>/{config.json, metrics.json, logs.txt, artifacts/}` with `run_id = <exp>-<git-sha>-<timestamp>`; `/models/` for weights; `/data/` for cached datasets; `/root/.cache/huggingface` for HF cache. Pros: fastest mount, free egress within Modal, `create_if_missing`, browsable via CLI. Cons: last-write-wins, <50k files/volume — so keep one file per artifact and use one volume per domain, and **never** store secrets/committed source there.
2. **HF Hub for anything you want to share/version publicly** (models, datasets): `huggingface_hub.push_to_hub` / `snapshot_download` with `HF_HUB_ENABLE_HF_TRANSFER=1` + `hf_transfer` (`ModalDocs/DataSharingAndStorage.md:570-602`); gated repos via `HF_TOKEN` secret. Use repo naming `<org>/<project>-<model>-<run_id>` for per-run versioning.
3. **S3/R2/GCS via `modal.CloudBucketMount` only if external parties need direct bucket access** (`DataSharingAndStorage.md:486,610-660`).
4. **Git gets only small derived summaries** (metrics JSON, REPORT.md), never weights/raw data (gitignored — `AGENTS.md:38-40, §8`; `docs/SOP.md:46,79`).
Rule of thumb: *Volume for hot cache + big artifacts, HF Hub for published models/datasets, git for small metrics + code + docs.*

## 7. Running EDA / train / eval as separate Modal functions

One app file, several `@app.function`s with different resources, dispatched by a `@app.local_entrypoint()` with boolean/int flags — copy this shape directly from `modal/yolo_real_train.py:298-320` / `modal/unet_train.py:578-592`:

```python
@app.function(image=cpu_image, volumes={"/data": DATA_VOL, "/runs": RUNS_VOL}, timeout=1800)
def eda(dataset: str, run_id: str): ...            # CPU: profiling, plots -> /runs/<run_id>/eda/

@app.function(image=gpu_image, gpu="A100-40GB", volumes={...}, secrets=[...], timeout=14400, memory=32768)
def train(run_id: str, epochs: int, lr: float): ... # GPU: writes /runs/<run_id>/{config,metrics}.json + /models/<run_id>.pt, RUNS_VOL.commit()

@app.function(image=gpu_image, gpu="L40S", volumes={...}, timeout=1800, memory=16384)
def evaluate(run_id: str): ...                      # reload best weights from /models, write eval metrics to /runs/<run_id>/

@app.function(image=cpu_image, volumes={"/runs": RUNS_VOL}, timeout=120)
def status(): ...                                   # list run dirs + read metrics (free, no GPU)

@app.local_entrypoint()
def main(eda: bool = False, train_run: bool = False, evaluate: str = None,
         run_id: str = "dev", epochs: int = 100, lr: float = 1e-4):
    if eda: print(eda.remote(...))
    elif train_run: print(train.remote(run_id=run_id, epochs=epochs, lr=lr))
    elif evaluate: print(evaluate.remote(evaluate))
    else: print(status.remote())
```
```bash
modal run modal_app.py --eda --run-id exp001
modal run modal_app.py --train-run --run-id exp001 --epochs 100
modal run modal_app.py --evaluate exp001
```
Chain them locally or via one orchestrator function that calls `.remote()` in sequence (pattern: `gee_pipeline.py:166-170` `get_all_kayas` calls `get_kaya_series.remote(...)` in a loop; `ethiopia_delineation_modal.py:369-378` sequential cached groups).

## 8. Serving (only when needed): web endpoints

- FastAPI on Modal: build the app, then `@app.function(gpu=..., image=..., volumes={"/models": MODELS_VOL}, ...)` + `@modal.asgi_app()` (`modal/api/main.py:727-737`; `dashboard_modal_v2.py:91-98`). Deploy once → `https://<workspace>--<app>-<fn>.modal.run`; preload the model in the function body or `@modal.enter()` (acAIcia `gemma_inference.py:73-120` uses `@app.cls` + `@modal.enter()` to load vLLM once per container, `@modal.concurrent(max_inputs=50)` for batching).
- Deploy scripts are thin wrappers that activate `.venv-modal` first: `modal/deploy_dashboard.sh`, `modal/deploy_api.sh` (`cd` to repo root, `source .venv-modal/bin/activate`, `modal deploy ...`).
- Gotcha (`AGENTS.md:118-120`): `modal deploy` reports "no changes detected" when only mounted files changed → bump a version string in the app file or `modal app stop` + redeploy, then verify `/health`.
- CI never deploys: `.github/workflows/ci.yml` runs pytest/ruff (ruff scope includes `modal/`, line 30) and doc/tracking guards only; Modal deploys stay manual and recorded (`docs/SOP.md:96-104`; `AGENTS.md:167-170`). Modal-in-GitHub-Actions pattern if ever needed: `modal deploy -m pkg.mod` with `MODAL_TOKEN_ID`/`MODAL_TOKEN_SECRET` as repo secrets (`ModalDocs/Deployment.md:446-495`).

## 9. Local dev loop

1. Code + unit tests in the project `.venv`; **never run the modal CLI from the project venv** — use `.venv-modal` (`AGENTS.md:60-66`, `docs/SOP.md:12,35-39`).
2. Iterate on one-off runs with `modal run modal/x.py --flag` (ephemeral, auto-stops); stream logs live; `modal app logs <name>` for deployed apps; `modal shell file.py` for an interactive shell on the same image (`ModalDocs/DevelopingAndDebugging.md`).
3. Keep heavy data in volumes; pull small derived JSONs back to git (`docs/SOP.md:58-60`).
4. Before deploying a web app: `modal run` the entrypoint locally first (`modal/api/main.py:745-755` runs uvicorn locally via the local entrypoint).
5. Record every run in a training log with entry_id/supersedes (`AGENTS.md:136-150`) and keep `modal/README.md`-style inventory of apps/volumes/secrets (names only).
6. Cold starts ~1 s; slow boots are usually image size — pin deps, use `hf_transfer`, cache HF on a volume (`ModalDocs/Performance.md:57-72`; `DataSharingAndStorage.md:589-590`).

---

## Quick reference — commands

```bash
source .venv-modal/bin/activate          # modal 1.7.0; auth via ~/.modal.toml profile ciforicraf-ai
modal token info                         # verify auth (workspace ciforicraf-ai, ac-YoJ8uBRBXSUGhSYKvm4AdC)
modal run modal/app.py --run-id x --epochs 50     # ephemeral GPU/CPU run (pay only while running)
modal run modal/app.py --detach                  # keep running after client exits
modal deploy modal/app.py --name my-app          # persistent web app
modal app list / modal app stop <name> -y / modal app logs <name>
modal volume ls/put/get/rm <vol> [/path]         # inspect artifacts
modal secret create sbdrl-secrets HF_TOKEN="..." WANDB_API_KEY="..." --force
modal shell modal/app.py                         # interactive shell on the function's image
```

## Source index

- trees-significance: `AGENTS.md:60-76,118-120,136-170` · `docs/SOP.md:12,31-104` · `config/modal_config.py:24-58,66-80,89-131,285-297` · `modal/README.md` (apps §1, deploy §4, volumes §5, secrets §6) · `modal/yolo_real_train.py:24-60,99-104,213-230,253-320` · `modal/unet_train.py:24-45,100,408-419,452-505,530,555,578-592` · `modal/gee_pipeline.py:36-67,85-105,148-170,240-282` · `modal/ethiopia_delineation_modal.py:1-13,227-236,369-388` · `modal/api/main.py:47-92,727-755` · `dashboard_modal_v2.py:77-98` · `modal/deploy_*.sh` · `modal/check_compute_config.py` · `scripts/automated_test.py:58,987-1015` · `results/automated_test_*/` · `.github/workflows/ci.yml:25-31`
- ModalDocs: `2-GPUs.md:16-50,106-167,256,288-358` · `DataSharingAndStorage.md:44-160,215-220,266-284,309-345,486,570-660` · `Deployment.md:13-43,224-228,446-495,559-564` · `DevelopingAndDebugging.md` (modal shell, logs) · `FileAndProjectStructure.md` (module mode, add_local_python_source) · `SecretsAndEnv.md:23-67` · `3-Scaling` (:29-34,268+) · `4-Scheduling` (Period) · `WebEndpoints.md:818-824` · `Performance.md:57-72` · `Sandboxes` · `ModalTests/get-started.py`
- acAIcia: `backend/gemma_inference.py:23-27,36-67,73-120` · `backend/app.py:12-52` · `ingestion/app.py:19-53` · `eval_runner.py:12-30,66-72` · `frontend/modal_app.py:9-20` · `update_secrets.sh` · `cli_admin.py:97-122`
