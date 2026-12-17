"""W19 pooled multi-symbol dataset assembly (ADR-0014).

The per-symbol feature/label frames written by the Modal ``features`` job
(``/data/processed/features_<SYM>.parquet`` + ``labels_<SYM>[_<suffix>].parquet``)
are already causal per symbol (closed bars only, ADR-0009). This module concatenates
them into ONE pooled frame for a single pooled GBM:

- every pooled row carries a ``symbol`` string column (dropped from the feature
  matrix by ``train.DROP_COLS`` — it is metadata, not a feature) plus one
  ``sym_<SYM>`` one-hot column per pooled symbol (kept — that IS the symbol signal);
- the labels pool carries the ``symbol`` column too, so the OOS parquet written by
  ``train_advisor`` has a ``symbol`` column and the eval gate can price each row at
  ``cost_model_pool[symbol][killzone]`` (see :mod:`sbdrl.eval.costs`);
- the pool job merges the per-symbol cost models under each symbol
  (``features_label_summary_POOL.json`` → ``cost_model = {SYM: {kz: {...}}}``).

Causality / timezone contract: pooling is a pure row-wise concat — it never mixes
rows across symbols or across time. All inputs must already be UTC-indexed
(ADR-0003); :func:`build_pool` asserts this and asserts the per-symbol frames share
identical columns (except the added ``symbol`` / ``sym_*`` columns), so no NaN can be
introduced by misaligned columns. Event times MAY coincide across symbols — the
pooled index therefore has duplicates, and ``train.load_event_dataset`` aligns pooled
frames on ``(event_time, symbol)`` instead of by index label.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

SYMBOL_COL = "symbol"
POOL_SYMBOL = "POOL"  # pseudo-symbol used for cost-model lookup (features_label_summary_POOL.json)


def sym_col(symbol: str) -> str:
    """One-hot column name for a pooled symbol (``sym_ES``, ``sym_NAS100USD``, ...)."""
    return f"sym_{symbol}"


def symbol_labels_name(symbol: str, suffix: str = "") -> str:
    """Per-symbol label-variant file name: ``labels_<SYM>_<suffix>.parquet`` (or ``labels_<SYM>.parquet``)."""
    return f"labels_{symbol}_{suffix}.parquet" if suffix else f"labels_{symbol}.parquet"


def pool_features_name(suffix: str = "", symbols: tuple[str, ...] = ()) -> str:
    """Pooled feature file name. W23 fix: include a short symbol-set token so pools with
    different symbol sets never collide on one filename (ES,NAS vs ES,NAS,NQ)."""
    tag = "_" + "-".join(symbols) if symbols else ""
    return f"features_pool{tag}_{suffix}.parquet" if suffix else f"features_pool{tag}.parquet"


def pool_labels_name(suffix: str = "", symbols: tuple[str, ...] = ()) -> str:
    """Pooled label file name (same symbol-set token as features)."""
    tag = "_" + "-".join(symbols) if symbols else ""
    return f"labels_pool{tag}_{suffix}.parquet" if suffix else f"labels_pool{tag}.parquet"


def _assert_utc_index(df: pd.DataFrame, what: str) -> None:
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError(f"{what}: index must be a DatetimeIndex, got {type(df.index).__name__}")
    tz = df.index.tz
    if tz is None or str(tz) != "UTC":
        raise ValueError(
            f"{what}: pooling must not mix timezones — index must be UTC (ADR-0003), got tz={tz!r}"
        )


def build_pool(
    features_by_symbol: Mapping[str, pd.DataFrame],
    labels_by_symbol: Mapping[str, pd.DataFrame],
    symbols: Sequence[str],
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Concatenate per-symbol feature/label frames into pooled frames (ADR-0014).

    Returns ``(features_pool, labels_pool, report)``. ``features_pool`` gains a
    ``symbol`` column plus one ``sym_<SYM>`` one-hot per symbol (exactly one hot per
    row); ``labels_pool`` gains the ``symbol`` column. Both are sorted by event/bar
    time (stable), so downstream walk-forward windows see index[0] = min, index[-1] = max.

    Assertions (fail loudly, never silently align):
    - ``symbols`` non-empty, unique, and exactly the keys of both mappings;
    - every input frame is UTC-indexed (no timezone mixing);
    - per-symbol feature frames share IDENTICAL columns (the only columns allowed to
      differ after pooling are the added ``symbol`` / ``sym_*`` ones);
    - per-symbol label frames share identical columns;
    - concat introduces no NaN (per-column NaN count of the pool == sum of per-symbol
      NaN counts) and the one-hot block sums to exactly 1 on every row.
    """
    syms = [str(s) for s in symbols]
    if not syms:
        raise ValueError("symbols must be non-empty")
    if len(set(syms)) != len(syms):
        raise ValueError(f"duplicate symbols in {syms!r}")
    if set(syms) != set(features_by_symbol) or set(syms) != set(labels_by_symbol):
        raise ValueError(
            f"symbols {syms!r} must be exactly the keys of features_by_symbol "
            f"{sorted(features_by_symbol)} and labels_by_symbol {sorted(labels_by_symbol)}"
        )

    feat_frames: list[pd.DataFrame] = []
    label_frames: list[pd.DataFrame] = []
    base_feat_cols: list[str] | None = None
    base_label_cols: list[str] | None = None
    nan_feat: dict[str, int] = {}
    nan_label: dict[str, int] = {}
    report: dict = {"symbols": syms, "n_bars": {}, "n_events": {}}

    for s in syms:
        f = features_by_symbol[s]
        l = labels_by_symbol[s]
        _assert_utc_index(f, f"features[{s!r}]")
        _assert_utc_index(l, f"labels[{s!r}]")
        fcols = list(f.columns)
        lcols = list(l.columns)
        if base_feat_cols is None:
            base_feat_cols = fcols
        elif set(fcols) != set(base_feat_cols):
            raise ValueError(
                f"features[{s!r}] columns differ from features[{syms[0]!r}]: "
                f"only in {s!r}: {sorted(set(fcols) - set(base_feat_cols))}, "
                f"only in {syms[0]!r}: {sorted(set(base_feat_cols) - set(fcols))} — "
                "pooling requires identical per-symbol feature columns (only the added "
                "symbol / sym_* columns may differ)"
            )
        if base_label_cols is None:
            base_label_cols = lcols
        elif set(lcols) != set(base_label_cols):
            raise ValueError(
                f"labels[{s!r}] columns differ from labels[{syms[0]!r}]: "
                f"only in {s!r}: {sorted(set(lcols) - set(base_label_cols))}, "
                f"only in {syms[0]!r}: {sorted(set(base_label_cols) - set(lcols))}"
            )
        for c in base_feat_cols:
            nan_feat[c] = nan_feat.get(c, 0) + int(f[c].isna().sum())
        for c in base_label_cols:
            nan_label[c] = nan_label.get(c, 0) + int(l[c].isna().sum())

        fp = f.copy()
        fp[SYMBOL_COL] = s
        for s2 in syms:
            fp[sym_col(s2)] = 1.0 if s2 == s else 0.0
        feat_frames.append(fp)

        lp = l.copy()
        lp[SYMBOL_COL] = s
        label_frames.append(lp)
        report["n_bars"][s] = int(len(f))
        report["n_events"][s] = int(len(l))

    features_pool = pd.concat(feat_frames, axis=0).sort_index(kind="stable")
    labels_pool = pd.concat(label_frames, axis=0).sort_index(kind="stable")

    # no NaN mixing: concat over identical columns cannot introduce NaN — assert it
    for c, n in nan_feat.items():
        got = int(features_pool[c].isna().sum())
        if got != n:
            raise ValueError(
                f"features_pool column {c!r}: NaN count {got} != sum of per-symbol NaN counts {n} "
                "— column misalignment during pooling"
            )
    for c, n in nan_label.items():
        got = int(labels_pool[c].isna().sum())
        if got != n:
            raise ValueError(
                f"labels_pool column {c!r}: NaN count {got} != sum of per-symbol NaN counts {n} "
                "— column misalignment during pooling"
            )
    added = [SYMBOL_COL] + [sym_col(s) for s in syms]
    if int(features_pool[added].isna().sum().sum()) != 0:
        raise ValueError("pooled symbol / sym_* columns must not contain NaN")

    onehots = features_pool[[sym_col(s) for s in syms]]
    sums = onehots.sum(axis=1).to_numpy(dtype=float)
    if not np.all(sums == 1.0):
        raise ValueError("symbol one-hot block must sum to exactly 1 on every pooled row")
    # symbol column consistent with the one-hot block (argmax of the hot row == symbol)
    hot = onehots.to_numpy(dtype=float).argmax(axis=1)
    sym_of_row = np.array([syms.index(v) for v in features_pool[SYMBOL_COL].tolist()])
    if not np.array_equal(hot, sym_of_row):
        raise ValueError("symbol column inconsistent with the sym_* one-hot block")

    report["n_rows_features_pool"] = int(len(features_pool))
    report["n_rows_labels_pool"] = int(len(labels_pool))
    report["n_feature_columns"] = int(features_pool.shape[1])
    report["one_hot_cols"] = [sym_col(s) for s in syms]
    report["feature_base_columns"] = int(len(base_feat_cols or []))
    report["label_columns"] = list(labels_pool.columns)
    return features_pool, labels_pool, report


def merge_cost_models(
    cost_models_by_symbol: Mapping[str, Mapping],
) -> dict[str, dict]:
    """Merge per-symbol cost models under each symbol: ``{SYM: {kz: {r_size_pt, spread_pts, cost_R}}}``.

    Each entry of ``cost_models_by_symbol`` is one per-symbol summary's ``cost_model``
    (as written by ``pipeline.run_features_and_labels``). Fails loudly when a symbol
    has no/empty cost model — a partial pool cost model must not silently understate
    the gate's realistic cost. The result is the ``cost_model`` of
    ``features_label_summary_POOL.json``; the eval job copies it into
    ``metrics.json["cost_model"]`` and the gate prices each OOS row at
    ``cost_model_pool[symbol][killzone]`` (see :func:`sbdrl.eval.costs.pooled_cost_R_map`).
    """
    out: dict[str, dict] = {}
    missing: list[str] = []
    for sym, cm in cost_models_by_symbol.items():
        if not isinstance(cm, Mapping) or not cm:
            missing.append(str(sym))
            continue
        inner: dict = {}
        for kz, v in cm.items():
            inner[str(kz)] = dict(v) if isinstance(v, Mapping) else v
        out[str(sym)] = inner
    if missing:
        raise ValueError(
            f"missing/empty per-symbol cost_model for symbols {missing} — run the features job "
            "per symbol first (features_label_summary_<SYM>.json carries cost_model)"
        )
    return out
