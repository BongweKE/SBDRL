"""Run tracking + model registry.

Every experiment writes a run directory  runs/<run_id>/{config.json, metrics.json,
features.parquet, model.joblib, ...}. run_id = <exp>-<git_sha>-<ts>. Final models
are pushed to a HF Hub model repo (h0d4r1/sbdrl-models) with a model card; MLflow
is optional (requirements-ml.txt). See docs/models.md and ADR-0006.
"""

from __future__ import annotations

import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path

from sbdrl.config import RUN_ID_FORMAT, Paths


def git_sha_short() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"]).decode().strip()
    except Exception:
        return "nogit"


def new_run_id(exp: str, paths: Paths | None = None) -> tuple[str, Path]:
    paths = paths or Paths()
    paths.ensure()
    ts = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    run_id = RUN_ID_FORMAT.format(exp=exp, sha=git_sha_short(), ts=ts)
    run_dir = paths.runs / run_id
    (run_dir / "artifacts").mkdir(parents=True, exist_ok=True)
    return run_id, run_dir


def save_run_artifact(run_dir: Path, name: str, obj) -> Path:
    """Save a JSON-serialisable object (dict/list/str) or a pandas object into the run dir."""
    run_dir.mkdir(parents=True, exist_ok=True)
    p = run_dir / name
    if name.endswith(".json"):
        with open(p, "w") as fh:
            json.dump(obj, fh, indent=2, default=str)
    else:
        p = run_dir / "artifacts" / name
        if hasattr(obj, "to_parquet"):
            obj.to_parquet(p)
        elif hasattr(obj, "to_csv"):
            obj.to_csv(p)
        else:
            with open(p, "w") as fh:
                fh.write(str(obj))
    return p


def load_run_manifest(run_dir: Path) -> dict:
    with open(run_dir / "config.json") as fh:
        return json.load(fh)


def push_model_to_hf(
    local_dir: Path,
    repo_id: str,
    token: str | None = None,
    commit_message: str = "new model version",
) -> str:
    """Push a model folder to a HF Hub model repo (creates it if needed). Returns the commit URL."""
    from huggingface_hub import HfApi, create_repo

    api = HfApi(token=token)
    create_repo(repo_id=repo_id, repo_type="model", exist_ok=True, private=False)
    return api.upload_folder(
        folder_path=str(local_dir),
        repo_id=repo_id,
        repo_type="model",
        commit_message=commit_message,
    )
