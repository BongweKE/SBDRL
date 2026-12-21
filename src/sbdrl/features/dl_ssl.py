"""W45 ``dl_`` feature group: frozen SSL-encoder embeddings (lit-dl-drl DO-NEXT #2).

The per-bar 64-d embeddings produced by the frozen masked-patch encoder
(:mod:`sbdrl.models.ssl`, Modal jobs ``ssl-pretrain`` / ``ssl-embed``) are stored as a
SIDECAR parquet keyed by ``(event_time, symbol)`` — ``dl_emb_<tag>.parquet`` in
``/data/processed`` — and joined onto the existing pool feature parquet by the ``ssl-join``
features-job glue (:func:`join_dl_sidecar`), producing a NEW pool parquet
(``features_pool_..._dlv3.parquet``) instead of rebuilding the 239-col pool.

The group is registered in ``FEATURE_GROUPS`` under the prefix ``dl_`` so it is ablatable
train-side with the existing machinery: ``--extra-drop-cols dl_`` drops all 64 columns
(``train.select_feature_cols`` prefix match) — that is the X2 control arm.

Causality (ADR-0009): the embedding at event/bar time ``t`` is the encoder output over the
right-aligned window ``[t - 255, t]`` only — bars ``> t`` never contribute
(future-mutation test in ``tests/test_dl_ssl.py``). The join itself is key-based on
``(event_time, symbol)`` and never mixes rows across symbols or times.

Zero-NaN policy: the sidecar and the joined parquet must have finite ``dl_emb_*`` values on
every row that carries them; :func:`load_sidecar` and :func:`join_dl_sidecar` raise otherwise.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

DL_GROUP = "dl_"
DL_EMB_DIM = 64
DL_FEATURE_COLUMNS: tuple[str, ...] = tuple(f"dl_emb_{i}" for i in range(DL_EMB_DIM))
TIME_COL = "event_time"
SYMBOL_COL = "symbol"


def dl_emb_columns(dim: int = DL_EMB_DIM) -> tuple[str, ...]:
    """The ``dl_emb_0..dim-1`` column names."""
    return tuple(f"dl_emb_{i}" for i in range(dim))


def sidecar_from_embeddings(
    times: Sequence, symbols: Sequence[str], emb: np.ndarray
) -> pd.DataFrame:
    """Assemble the sidecar frame: DatetimeIndex (UTC, name ``event_time``) + ``symbol`` column
    + ``dl_emb_0..63`` float32 columns. Validates shape and finiteness (zero-NaN)."""
    times = list(times)
    symbols = list(symbols)
    emb = np.asarray(emb, dtype=np.float32)
    if emb.ndim != 2 or emb.shape[0] != len(times) or emb.shape[0] != len(symbols):
        raise ValueError(
            f"sidecar shape mismatch: emb {emb.shape} vs {len(times)} times / {len(symbols)} symbols"
        )
    if emb.shape[1] != DL_EMB_DIM:
        raise ValueError(f"embedding dim {emb.shape[1]} != {DL_EMB_DIM}")
    if not np.isfinite(emb).all():
        raise ValueError("zero-NaN policy violated: non-finite embedding values")
    idx = pd.DatetimeIndex(pd.to_datetime(times, utc=True), name=TIME_COL)
    out = pd.DataFrame({SYMBOL_COL: symbols}, index=idx)
    for i, col in enumerate(DL_FEATURE_COLUMNS):
        out[col] = emb[:, i]
    return out


def _check_unique_keys(df: pd.DataFrame, time_col: str) -> None:
    tmp = df.reset_index() if time_col not in df.columns else df
    first = tmp.columns[0] if time_col not in df.columns else time_col
    if tmp.duplicated(subset=[first, SYMBOL_COL]).any():
        raise ValueError("(event_time, symbol) keys must be unique")


def load_sidecar(path: Path | str) -> pd.DataFrame:
    """Load + validate a sidecar parquet: UTC DatetimeIndex named ``event_time``, a ``symbol``
    column, all ``dl_emb_*`` columns present and finite (zero-NaN), and unique
    ``(event_time, symbol)`` keys (the join key)."""
    df = pd.read_parquet(path)
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError(f"sidecar index must be DatetimeIndex, got {type(df.index).__name__}")
    if str(df.index.tz) != "UTC":
        raise ValueError(f"sidecar index must be UTC, got tz={df.index.tz!r}")
    if df.index.name != TIME_COL:
        df = df.rename_axis(TIME_COL)
    if SYMBOL_COL not in df.columns:
        raise ValueError("sidecar missing 'symbol' column")
    missing = [c for c in DL_FEATURE_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"sidecar missing dl_ columns: {missing[:5]}...")
    vals = df[list(DL_FEATURE_COLUMNS)].to_numpy(dtype=np.float32)
    if not np.isfinite(vals).all():
        raise ValueError("zero-NaN policy violated: sidecar has non-finite dl_emb_* values")
    _check_unique_keys(df, TIME_COL)
    return df


def _as_time_col(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with the index materialized as a column named ``event_time``."""
    out = df.reset_index()
    first = out.columns[0]
    if first != TIME_COL:
        out = out.rename(columns={first: TIME_COL})
    return out


def join_dl_sidecar(
    features: pd.DataFrame,
    sidecar: pd.DataFrame,
    *,
    require_complete: bool = True,
) -> pd.DataFrame:
    """Join the ``dl_`` sidecar onto a (pooled) feature frame on ``(event_time, symbol)``.

    - one-to-one ``validate="one_to_one"`` left merge onto the features (features are the
      superset; with full-bar embeddings every bar row matches);
    - the ``dl_emb_*`` columns are APPENDED at the end — all pre-existing columns are returned
      bit-identical (asserted per column), so dropping ``dl_`` train-side reproduces the
      pre-join feature matrix exactly (the X2 control arm);
    - zero-NaN / completeness: with ``require_complete=True`` any feature row without a
      sidecar match raises; the joined ``dl_`` block is asserted finite either way.
    """
    if SYMBOL_COL not in features.columns:
        raise ValueError("features frame must carry a 'symbol' column (pooled frame)")
    f = _as_time_col(features)
    s = _as_time_col(sidecar)
    missing = [c for c in DL_FEATURE_COLUMNS if c not in s.columns]
    if missing:
        raise ValueError(f"sidecar missing dl_ columns: {missing[:5]}...")
    if SYMBOL_COL not in s.columns:
        raise ValueError("sidecar missing 'symbol' column")
    if s.duplicated(subset=[TIME_COL, SYMBOL_COL]).any():
        raise ValueError("sidecar (event_time, symbol) keys must be unique")
    orig_cols = list(features.columns)
    merged = f.merge(
        s[[TIME_COL, SYMBOL_COL, *DL_FEATURE_COLUMNS]],
        on=[TIME_COL, SYMBOL_COL],
        how="left",
        validate="one_to_one",
    )
    dl_vals = merged[list(DL_FEATURE_COLUMNS)].to_numpy(dtype=np.float32)
    n_missing = int(np.isnan(dl_vals).any(axis=1).sum())
    if require_complete and n_missing:
        raise ValueError(
            f"completeness violated: {n_missing} feature rows have no sidecar embedding "
            "(zero-NaN policy)"
        )
    finite_vals = dl_vals[~np.isnan(dl_vals)]
    if finite_vals.size and not np.isfinite(finite_vals).all():
        raise ValueError("zero-NaN policy violated: non-finite dl_emb_* after join")
    # pre-existing columns bit-identical (the merge must not touch them)
    for c in orig_cols:
        a = f[c].to_numpy()
        b = merged[c].to_numpy()
        if a.dtype.kind in "fc":
            af = a.astype(float)
            bf = b.astype(float)
            same = (af == bf) | (np.isnan(af) & np.isnan(bf))
        else:
            same = a == b
        if not bool(np.all(same)):
            raise ValueError(f"join mutated pre-existing column {c!r} — refusing")
    merged = merged.set_index(TIME_COL)
    merged.index = pd.DatetimeIndex(merged.index, name=TIME_COL)
    src_tz = features.index.tz
    if src_tz is None:
        if merged.index.tz is None:
            merged.index = merged.index.tz_localize("UTC")
    elif str(merged.index.tz) != str(src_tz):
        merged.index = merged.index.tz_convert(src_tz)
    return merged[orig_cols + list(DL_FEATURE_COLUMNS)]
