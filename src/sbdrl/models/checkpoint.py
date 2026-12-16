"""Checkpoint / resume for long Modal runs (cost guardrail, per owner 2026-03-30).

Long training runs write a checkpoint to the /models Volume every N steps and append
metrics to /runs/<run_id>/metrics.jsonl, so a run that exceeds its timeout (or is
stopped manually) can be **resumed from the latest checkpoint** instead of restarted.
Run with ``--resume`` (and the same run_id / exp) to continue.
"""

from __future__ import annotations

import json
import time
from pathlib import Path


def checkpoint_path(models_dir: Path, exp: str) -> Path:
    return models_dir / exp / "checkpoint_latest.pkl"


def save_checkpoint(models_dir: Path, exp: str, state: dict) -> Path:
    p = checkpoint_path(models_dir, exp)
    p.parent.mkdir(parents=True, exist_ok=True)
    import joblib

    tmp = p.with_suffix(".pkl.tmp")
    joblib.dump(state, tmp)
    tmp.replace(p)
    return p


def load_checkpoint(models_dir: Path, exp: str) -> dict | None:
    p = checkpoint_path(models_dir, exp)
    if not p.exists():
        return None
    import joblib

    return joblib.load(p)


def append_metrics(run_dir: Path, metrics: dict) -> Path:
    """Append one metrics record (with ts) to metrics.jsonl — survives interruption."""
    run_dir.mkdir(parents=True, exist_ok=True)
    p = run_dir / "metrics.jsonl"
    rec = {"ts": time.time(), **metrics}
    with open(p, "a") as fh:
        fh.write(json.dumps(rec, default=str) + "\n")
    return p
