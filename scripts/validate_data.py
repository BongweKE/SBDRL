"""CI data-validation: schema + integrity of the HF dataset pinned by revision.

Used by pr.yml `data-validation` job. The dataset revision is pinned to the full sha recorded
in evals/baseline.json (`dataset_revision`); we download from `resolve/<sha>/` and assert the
sha matches the baseline, so dataset drift on `main` cannot slip through CI
(ROUND5 infra-ci HIGH-4). Cloud (Modal) pulls use the same pin via modal_app/app.py
(HF_DATASET_REVISION); bump both deliberately via PR when the dataset changes.
"""

from __future__ import annotations

import json
import pathlib
import tempfile

from sbdrl.config import REPO_ROOT, DataConfig
from sbdrl.data.loaders import download_hf_file, load_mt4_csv, validate_1m


def pinned_base_url() -> tuple[str, str]:
    """Return (base_url_at_pinned_revision, full_sha) from evals/baseline.json."""
    baseline = json.loads((REPO_ROOT / "evals" / "baseline.json").read_text())
    rev = baseline["dataset_revision"]  # "h0d4r1/SPX@<full sha>"
    repo_id, _, sha = rev.partition("@")
    assert repo_id and len(sha) == 40, f"bad dataset_revision in baseline: {rev!r}"
    url = f"https://huggingface.co/datasets/{repo_id}/resolve/{sha}/"
    return url, sha


def main() -> None:
    cfg = DataConfig()
    base_url, sha = pinned_base_url()
    tmp = pathlib.Path(tempfile.mkdtemp())
    f = download_hf_file("DAT_MT_SPXUSD_M1_2023.csv", tmp, base_url)
    df = load_mt4_csv(f, cfg.source_tz)
    v = validate_1m(df)
    assert str(df.index.tz) == "UTC", df.index.tz
    assert list(df.columns) == ["Open", "High", "Low", "Close", "Volume"], df.columns
    assert v["duplicate_index"] == 0, v
    assert v["monotonic"], v
    assert v["nan_cells"] == 0, v
    assert v["rows"] > 100_000, v
    print(f"data-validation OK at pinned revision {sha[:12]} ({base_url})", v)


if __name__ == "__main__":
    main()
