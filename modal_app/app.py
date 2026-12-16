"""Modal app: ephemeral, pay-only-while-running compute for SBDRL.

Pattern (from trees-significance / ModalDocs, see docs/research/inbox/modal-playbook.md):
- One Modal App ``sbdrl``. Functions are short-lived; ``modal run`` starts them,
  they do work, write artifacts to Volumes, and exit (you pay only while running).
- Volumes: /data (cached HF datasets), /runs (run artifacts), /models (weights).
  HF cache at /root/.cache/huggingface so datasets download once per volume lifetime.
- Secrets: HF_TOKEN (dataset/model push), MODAL_TOKEN handled by CLI auth.
- GPU: L40S by default (best $/hr); A100/H100 for big training. CPU for EDA/ingest.
- Cost guardrails: timeout on every function, checkpoint early, single-use containers.

Run:  source .venv-modal/bin/activate
      modal run modal_app/app.py --job ingest --years 2021 2022 2023
      modal run modal_app/app.py --job eda
      modal run modal_app/app.py --job train --exp gbm-baseline --gpu L40S
      modal run modal_app/app.py --job eval --run-id <id>
"""

from __future__ import annotations

import modal

APP_NAME = "sbdrl"

# GPU price reference (ModalDocs/2-GPUs.md): T4 $0.60, A10G $1.20, L40S $1.50,
# A100-40GB $2.40, H100 $3.60 per hour. L40S = best value for training.
GPU_CHOICES = {
    "cpu": None,
    "T4": "T4",
    "A10G": "A10G",
    "L40S": "L40S",
    "A100": "A100-40GB",
    "H100": "H100",
}

# Base image with the core deps; heavy ML deps added per-job.
# Light deps for ingest/eda/eval (fast image build). NOTE: no xgboost here — its wheel pulls
# nvidia-nccl-cu13 (206 MB) and kills the Modal build; LightGBM is the primary model anyway.
CORE_PIPS = [
    "pandas>=2.2",
    "numpy>=1.26",
    "pyarrow>=15",
    "requests>=2.31",
    "huggingface_hub>=0.24",
    "pyyaml>=6.0",
    "typer>=0.12",
    "rich>=13",
    "scipy>=1.12",
]
# Heavy training deps — only in the TRAIN image (built on demand for `train`).
TRAIN_PIPS = [
    "scikit-learn>=1.4",
    "lightgbm>=4.3",
    "catboost>=1.2",
    "statsmodels>=0.14",
    "matplotlib>=3.8",
    "shap>=0.45",
    "optuna>=3.6",
    "joblib>=1.4",
    "duckdb>=1.0",
    # fracdiff not on PyPI for py3.12 -> numpy FFD fallback in features/temporal.py
]


def _image(extra_pips: list[str]) -> modal.Image:
    # add_local_dir must be the LAST build step (Modal mounts local files at startup).
    return (
        modal.Image.debian_slim(python_version="3.12")
        .pip_install(*CORE_PIPS, *extra_pips)
        .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "PYTHONPATH": "/root/src"})
        .add_local_dir("./src", "/root/src")  # ship the sbdrl package into the image
    )


BASE_IMAGE = _image([])  # ingest / eda / eval (light, CPU)
TRAIN_IMAGE = _image(TRAIN_PIPS)  # train (GPU) — heavy, built on demand

VOLUMES = {
    "/data": modal.Volume.from_name("sbdrl-data", create_if_missing=True),
    "/runs": modal.Volume.from_name("sbdrl-runs", create_if_missing=True),
    "/models": modal.Volume.from_name("sbdrl-models", create_if_missing=True),
    "/root/.cache/huggingface": modal.Volume.from_name("sbdrl-hf-cache", create_if_missing=True),
}

# Secrets: acaicia-llm-secrets carries HF_TOKEN (used for HF dataset reads and later model pushes).
# For a dedicated write token, create one: modal secret create hf-token HF_TOKEN=... --force
SECRETS = [modal.Secret.from_name("acaicia-llm-secrets")]

app = modal.App(APP_NAME)


def _common(gpu: str | None, image: modal.Image, timeout: int):
    kwargs = dict(image=image, volumes=VOLUMES, secrets=SECRETS, timeout=timeout)
    if gpu:
        kwargs["gpu"] = gpu
    return kwargs


@app.function(**_common(None, BASE_IMAGE, timeout=3600))  # CPU, IO-bound
def ingest(years: list[int]) -> dict:
    """Ingest HF 1-min data into the /data volume cache (CPU, IO-bound)."""
    import sys
    from dataclasses import replace
    from pathlib import Path

    sys.path.insert(0, "/root")
    from sbdrl.config import DataConfig, Paths
    from sbdrl.data.loaders import ingest_symbol

    paths = replace(
        Paths(),
        raw=Path("/data/raw"),
        processed=Path("/data/processed"),
        runs=Path("/runs"),
        models=Path("/models"),
    )
    df = ingest_symbol(DataConfig(years=tuple(years)), paths, years=tuple(years))
    modal.Volume.from_name("sbdrl-data").commit()
    return {"rows": int(len(df))}


@app.function(**_common(None, BASE_IMAGE, timeout=1800))  # CPU
def eda() -> dict:
    import sys
    from dataclasses import replace
    from pathlib import Path

    sys.path.insert(0, "/root")
    from sbdrl.config import Config, Paths
    from sbdrl.data.loaders import ingest_symbol, load_cached
    from sbdrl.data.sessions import (
        add_killzone_flags,
        add_session_flags,
        add_time_features,
        to_new_york,
    )

    cfg = Config()
    paths = replace(
        Paths(),
        raw=Path("/data/raw"),
        processed=Path("/data/processed"),
        runs=Path("/runs"),
        models=Path("/models"),
    )
    df = load_cached(paths=paths) or ingest_symbol(cfg.data, paths)
    df = add_time_features(add_session_flags(add_killzone_flags(df)))
    if "ret_1" not in df:
        df["ret_1"] = df["Close"].pct_change()
    ny_hour = to_new_york(df.index).hour
    summary = {
        "rows": int(len(df)),
        "killzone_counts": df[["SB_London", "SB_AM", "SB_PM"]].sum().to_dict(),
        "vol_by_ny_hour": df["ret_1"].groupby(ny_hour).std().round(8).to_dict(),
    }
    out = Path("/runs/eda")
    out.mkdir(parents=True, exist_ok=True)
    (out / "eda_summary.json").write_text(__import__("json").dumps(summary, indent=2, default=str))
    modal.Volume.from_name("sbdrl-runs").commit()
    return summary


@app.function(**_common(None, BASE_IMAGE, timeout=3600))  # CPU; 3.5M-bar feature+label build
def features(window: int = 30) -> dict:
    """Build the full feature matrix + windowed confluence labels on the cached data (all years).

    Writes features.parquet + labels.parquet to /data/processed and a summary to /runs.
    """
    import sys
    from dataclasses import replace
    from pathlib import Path

    sys.path.insert(0, "/root")
    from sbdrl.config import Config, Paths
    from sbdrl.pipeline import run_features_and_labels

    cfg = Config()
    paths = replace(
        Paths(),
        raw=Path("/data/raw"),
        processed=Path("/data/processed"),
        runs=Path("/runs"),
        models=Path("/models"),
    )
    summary = run_features_and_labels(
        cfg,
        paths,
        out_features=paths.processed / "features.parquet",
        out_labels=paths.processed / "labels.parquet",
        summary_path=paths.runs / "features_label_summary.json",
        window=window,
    )
    modal.Volume.from_name("sbdrl-data").commit()
    modal.Volume.from_name("sbdrl-runs").commit()
    return summary


@app.function(**_common(GPU_CHOICES["L40S"], TRAIN_IMAGE, timeout=6 * 3600))
def train(exp: str, gpu: str = "L40S", resume: bool = False, run_id: str = "") -> dict:
    """Train the GBM advisor under anchored walk-forward; artifacts to /runs/<run_id>.

    Checkpoint/resume (cost guardrail): a checkpoint is written to /models/<exp>/
    checkpoint_latest.pkl every N steps and metrics are appended to
    /runs/<run_id>/metrics.jsonl, so a run that hits its timeout can be stopped and
    resumed with --resume (same exp). GPU is chosen per run (T4/L40S/A100/H100) — mix
    small and big ephemeral GPUs as needed.
    """
    import sys
    from dataclasses import replace
    from pathlib import Path

    sys.path.insert(0, "/root")
    from sbdrl.config import Paths
    from sbdrl.models.checkpoint import append_metrics, load_checkpoint, save_checkpoint
    from sbdrl.models.registry import new_run_id, save_run_artifact

    paths = replace(
        Paths(),
        runs=Path("/runs"),
        models=Path("/models"),
        raw=Path("/data/raw"),
        processed=Path("/data/processed"),
    )
    if resume and run_id:
        run_dir = paths.runs / run_id
    else:
        run_id, run_dir = new_run_id(exp, paths)
    ckpt = load_checkpoint(paths.models, exp) if resume else None
    save_run_artifact(
        run_dir,
        "config.json",
        {
            "exp": exp,
            "gpu": gpu,
            "resume": resume,
            "resumed_from": bool(ckpt),
            "status": "scaffold",
        },
    )
    append_metrics(
        run_dir, {"stage": "start", "gpu": gpu, "resume": resume, "ckpt_loaded": bool(ckpt)}
    )
    # TODO(research-plan week 3): load features from /data/processed, run WFO, fit GBM,
    # calibrate + conformal; call save_checkpoint(paths.models, exp, state) every N steps;
    # append_metrics(run_dir, {...}) per fold; save model to /models and artifacts to run_dir.
    save_checkpoint(paths.models, exp, {"exp": exp, "gpu": gpu, "step": 0, "scaffold": True})
    modal.Volume.from_name("sbdrl-runs").commit()
    modal.Volume.from_name("sbdrl-models").commit()
    return {
        "run_id": run_id,
        "gpu": gpu,
        "resume": resume,
        "status": "scaffold — wire training per docs/research-plan.md",
    }


@app.function(**_common(None, BASE_IMAGE, timeout=1800))  # CPU
def evaluate(run_id: str) -> dict:
    import sys

    sys.path.insert(0, "/root")
    from pathlib import Path

    run_dir = Path("/runs") / run_id
    # TODO: load run artifacts from run_dir, recompute metrics, write metrics.json
    return {"run_id": run_id, "status": "scaffold", "run_dir": str(run_dir)}


@app.local_entrypoint()
def main(
    job: str,
    exp: str = "gbm-baseline",
    run_id: str = "",
    gpu: str = "L40S",
    resume: bool = False,
    window: int = 30,
    years: str = "2021,2022,2023",
):
    yrs = [int(y) for y in years.split(",") if y.strip()]
    if job == "ingest":
        print(ingest.remote(yrs))
    elif job == "eda":
        print(eda.remote())
    elif job == "features":
        print(features.remote(window))
    elif job == "train":
        print(train.remote(exp, gpu, resume, run_id))
    elif job == "eval":
        print(evaluate.remote(run_id))
    else:
        raise SystemExit(f"unknown job {job!r} (ingest|eda|features|train|eval)")
