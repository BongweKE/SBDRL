"""CI data-validation: schema + integrity of the HF dataset pinned by revision.

Used by pr.yml `data-validation` job. Fails if the SPX dataset schema/integrity drifts.
"""

from __future__ import annotations

import pathlib
import tempfile

from sbdrl.config import DataConfig
from sbdrl.data.loaders import download_hf_file, load_mt4_csv, validate_1m


def main() -> None:
    cfg = DataConfig()
    tmp = pathlib.Path(tempfile.mkdtemp())
    f = download_hf_file("DAT_MT_SPXUSD_M1_2023.csv", tmp, cfg.hf_base_url)
    df = load_mt4_csv(f, cfg.source_tz)
    v = validate_1m(df)
    assert str(df.index.tz) == "UTC", df.index.tz
    assert list(df.columns) == ["Open", "High", "Low", "Close", "Volume"], df.columns
    assert v["duplicate_index"] == 0, v
    assert v["monotonic"], v
    assert v["nan_cells"] == 0, v
    assert v["rows"] > 100_000, v
    print("data-validation OK", v)


if __name__ == "__main__":
    main()
