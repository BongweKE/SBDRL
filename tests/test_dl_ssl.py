"""W45 dl_ SSL feature group (lit-dl-drl DO-NEXT #2) tests.

Covers:
- numpy windowing pipeline of ``sbdrl.models.ssl``: channel construction (zero-NaN),
  right-aligned windows (incl. left edge padding), per-window instance normalization,
  patchify shapes/content, mask ratio + bounds + determinism;
- LEAKAGE (future-mutation): windows ending at bars <= T are bit-identical after mutating
  ALL bars > T — first on the numpy pipeline, then (torch importorskip) through the real
  encoder: embeddings at t must be invariant to changes in bars > t;
- zero-NaN policy: non-finite channels are sanitized; ``embed_patches`` raises on non-finite;
  sidecar builder validates shape/finiteness;
- ``sbdrl.features.dl_ssl``: sidecar load validation, one_to_one join on (event_time, symbol),
  pre-existing columns bit-identical, dl_ columns appended, completeness + NaN raise;
- ``FEATURE_GROUPS["dl_"]`` registration (64 cols) and the train-side ablation prefix
  (``select_feature_cols`` keeps dl_ by default, drops with ``extra_drop_cols=("dl_",)``);
- Modal CLI passthrough (source-level, no modal import): entrypoint exposes the
  ssl-pretrain / ssl-embed / ssl-join jobs and forwards the ssl_* params.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sbdrl.features import FEATURE_GROUPS
from sbdrl.features.dl_ssl import (
    DL_EMB_DIM,
    DL_FEATURE_COLUMNS,
    join_dl_sidecar,
    load_sidecar,
    sidecar_from_embeddings,
)
from sbdrl.models import ssl

REPO_ROOT = Path(__file__).resolve().parents[1]


def _synth_ohlcv(n: int = 600, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 100 + np.cumsum(rng.normal(0, 0.5, n))
    open_ = close + rng.normal(0, 0.1, n)
    high = np.maximum(open_, close) + np.abs(rng.normal(0, 0.2, n))
    low = np.minimum(open_, close) - np.abs(rng.normal(0, 0.2, n))
    vol = np.abs(rng.normal(1000, 100, n))
    idx = pd.date_range("2024-01-02 14:30", periods=n, freq="1min", tz="UTC")
    return pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": vol}, index=idx
    )


# ---- numpy pipeline ---------------------------------------------------------------


def test_ohlcv_channels_shape_finite_and_sane():
    df = _synth_ohlcv(300)
    X = ssl.ohlcv_channels(df)
    assert X.shape == (300, 5)
    assert np.isfinite(X).all()  # zero-NaN
    # logret channel matches diff(log(close)), first = 0
    logret = np.diff(np.log(df["Close"].to_numpy()), prepend=np.log(df["Close"].to_numpy()[0]))
    np.testing.assert_allclose(X[:, 0], logret, atol=1e-12)
    # constant prices -> zero logret / range, pos pinned 0.5, still finite
    flat = df.copy()
    flat[["Open", "High", "Low", "Close"]] = 100.0
    Xf = ssl.ohlcv_channels(flat)
    assert np.isfinite(Xf).all()
    assert np.all(Xf[:, 0] == 0.0) and np.all(Xf[:, 2] == 0.0) and np.all(Xf[:, 3] == 0.5)
    # NaN/inf input is sanitized to 0 (zero-NaN policy)
    bad = df.copy()
    bad.loc[bad.index[5], "Close"] = np.nan
    bad.loc[bad.index[6], "Volume"] = np.inf
    assert np.isfinite(ssl.ohlcv_channels(bad)).all()


def test_extract_right_windows_right_aligned_and_edge_pad():
    X = np.arange(20, dtype=float).reshape(20, 1)
    W = ssl.extract_right_windows(X, window=8, end_positions=[10, 19, 3, 0])
    assert W.shape == (4, 8, 1)
    np.testing.assert_array_equal(W[0, :, 0], np.arange(3, 11))  # [10-7 .. 10]
    np.testing.assert_array_equal(W[1, :, 0], np.arange(12, 20))
    # edge padding replicates bar 0
    np.testing.assert_array_equal(W[2, :, 0], np.array([0, 0, 0, 0, 0, 1, 2, 3]))
    np.testing.assert_array_equal(W[3, :, 0], np.zeros(8))
    with pytest.raises(ValueError):
        ssl.extract_right_windows(X, window=8, end_positions=[20])


def test_instance_normalize_per_window():
    rng = np.random.default_rng(1)
    W = rng.normal(5, 2, (4, 32, 3))
    Wn, mean, std = ssl.instance_normalize(W)
    np.testing.assert_allclose(Wn.mean(axis=1), 0.0, atol=1e-10)
    np.testing.assert_allclose(Wn.std(axis=1), 1.0, atol=1e-10)
    # constant window floored (std -> 1, no NaN)
    Wc = np.ones((2, 32, 3))
    Wnc, _, _ = ssl.instance_normalize(Wc)
    assert np.isfinite(Wnc).all() and np.all(Wnc == 0.0)


def test_patchify_shape_and_content():
    W = np.arange(2 * 8 * 3).reshape(2, 8, 3).astype(float)
    P = ssl.patchify(W, patch=4)
    assert P.shape == (2, 2, 12)
    np.testing.assert_array_equal(P[0, 0], W[0, 0:4].reshape(-1))
    np.testing.assert_array_equal(P[0, 1], W[0, 4:8].reshape(-1))


def test_make_masks_ratio_bounds_determinism():
    m = ssl.make_masks(100, 16, mask_ratio=0.4, seed=0)
    assert m.shape == (100, 16)
    assert (m.sum(axis=1) == 6).all()  # round(0.4*16)=6
    m1 = ssl.make_masks(50, 16, mask_ratio=0.4, seed=7)
    m2 = ssl.make_masks(50, 16, mask_ratio=0.4, seed=7)
    assert (m1 == m2).all()
    # bounds: ratio 0.99 -> at most 15 masked (one unmasked left); ratio 0.01 -> at least 1
    assert ssl.make_masks(10, 16, 0.99, 0).sum(axis=1).max() <= 15
    assert ssl.make_masks(10, 16, 0.01, 0).sum(axis=1).min() >= 1
    with pytest.raises(ValueError):
        ssl.make_masks(10, 16, 1.5, 0)


def test_future_mutation_invariance_numpy_pipeline():
    df = _synth_ohlcv(600, seed=3)
    X = ssl.ohlcv_channels(df)
    T = 400
    ends = np.arange(0, 601)  # will clip below
    ends = np.arange(0, len(X))
    W = ssl.extract_right_windows(X, 256, ends)
    Wn, _, _ = ssl.instance_normalize(W)
    P = ssl.patchify(Wn, 16)
    # mutate ALL bars after T
    X2 = X.copy()
    rng = np.random.default_rng(9)
    X2[T + 1 :] = rng.normal(0, 100, X2[T + 1 :].shape)
    W2 = ssl.extract_right_windows(X2, 256, ends)
    Wn2, _, _ = ssl.instance_normalize(W2)
    P2 = ssl.patchify(Wn2, 16)
    mask = ends <= T
    np.testing.assert_array_equal(P[mask], P2[mask])  # bit-identical for t <= T


# ---- sidecar + join ----------------------------------------------------------------


def _pool_frame() -> pd.DataFrame:
    # pooled-style frame: duplicate event times across symbols, symbol column
    idx = pd.DatetimeIndex(
        pd.to_datetime(
            ["2024-01-02 15:00", "2024-01-02 15:00", "2024-01-02 15:05", "2024-01-03 15:00"], utc=True
        ),
        name="event_time",
    )
    return pd.DataFrame(
        {
            "feat_a": [1.0, 2.0, 3.0, 4.0],
            "feat_b": [0.5, 0.25, 0.125, 1.0],
            "symbol": ["ES", "NQ", "ES", "GC"],
        },
        index=idx,
    )


def _sidecar(n_keys: int = 4, seed: int = 0, dim: int = DL_EMB_DIM) -> pd.DataFrame:
    pool = _pool_frame()
    rng = np.random.default_rng(seed)
    emb = rng.normal(0, 1, (len(pool), dim)).astype(np.float32)
    return sidecar_from_embeddings(list(pool.index), list(pool["symbol"]), emb)


def test_sidecar_from_embeddings_validation():
    pool = _pool_frame()
    emb = np.zeros((4, DL_EMB_DIM), np.float32)
    sc = sidecar_from_embeddings(list(pool.index), list(pool["symbol"]), emb)
    assert list(sc.columns) == ["symbol", *DL_FEATURE_COLUMNS]
    assert sc.index.name == "event_time" and str(sc.index.tz) == "UTC"
    with pytest.raises(ValueError):
        sidecar_from_embeddings(list(pool.index), list(pool["symbol"]), np.zeros((3, DL_EMB_DIM), np.float32))
    with pytest.raises(ValueError):
        sidecar_from_embeddings(list(pool.index), list(pool["symbol"]), np.zeros((4, 32), np.float32))
    bad = emb.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError):
        sidecar_from_embeddings(list(pool.index), list(pool["symbol"]), bad)


def test_load_sidecar_roundtrip_and_validation(tmp_path):
    sc = _sidecar()
    p = tmp_path / "dl_emb_w45.parquet"
    sc.to_parquet(p)
    loaded = load_sidecar(p)
    assert list(loaded.columns) == ["symbol", *DL_FEATURE_COLUMNS]
    pd.testing.assert_frame_equal(loaded, sc)
    # NaN sidecar rejected (zero-NaN)
    bad = sc.copy()
    bad.loc[bad.index[0], "dl_emb_0"] = np.nan
    pb = tmp_path / "bad.parquet"
    bad.to_parquet(pb)
    with pytest.raises(ValueError):
        load_sidecar(pb)
    # duplicate (event_time, symbol) rejected
    dup = pd.concat([sc, sc.iloc[[0]]])
    pdup = tmp_path / "dup.parquet"
    dup.to_parquet(pdup)
    with pytest.raises(ValueError):
        load_sidecar(pdup)


def test_join_dl_sidecar_one_to_one_identical_and_complete():
    pool = _pool_frame()
    sc = _sidecar()
    joined = join_dl_sidecar(pool, sc)
    # dl_ appended at the end, pre-existing columns bit-identical
    assert list(joined.columns) == list(pool.columns) + list(DL_FEATURE_COLUMNS)
    for c in pool.columns:
        np.testing.assert_array_equal(joined[c].to_numpy(), pool[c].to_numpy())
    # embeddings land on the right (event_time, symbol) rows (positional — the pooled
    # index has duplicate event times across symbols, so .loc[t] would be cartesian)
    emb = sc.set_index([sc.index, sc["symbol"]])[[c for c in DL_FEATURE_COLUMNS]]
    joined_reset = joined.reset_index()
    for i in range(len(pool)):
        t = pool.index[i]
        sym = pool["symbol"].iloc[i]
        np.testing.assert_allclose(
            joined_reset.loc[i, list(DL_FEATURE_COLUMNS)].to_numpy(dtype=np.float32),
            emb.loc[(t, sym)].to_numpy(dtype=np.float32),
        )
    assert np.isfinite(joined[list(DL_FEATURE_COLUMNS)].to_numpy(dtype=np.float32)).all()


def test_join_dl_sidecar_incomplete_or_nan_raises():
    pool = _pool_frame()
    sc = _sidecar().iloc[:3]  # missing the GC row
    with pytest.raises(ValueError):
        join_dl_sidecar(pool, sc, require_complete=True)
    # partial allowed only when finite on matched rows
    joined = join_dl_sidecar(pool, sc, require_complete=False)
    assert np.isnan(joined.loc[pool.index[3], "dl_emb_0"])
    bad = _sidecar()
    bad.loc[bad.index[0], "dl_emb_1"] = np.inf
    with pytest.raises(ValueError):
        join_dl_sidecar(pool, bad, require_complete=False)


def test_feature_groups_dl_registered_and_ablatable():
    assert "dl_" in FEATURE_GROUPS
    assert FEATURE_GROUPS["dl_"] == tuple(DL_FEATURE_COLUMNS)
    assert len(FEATURE_GROUPS["dl_"]) == 64
    assert all(c.startswith("dl_") for c in FEATURE_GROUPS["dl_"])
    # train-side ablation prefix: kept by default, dropped with extra_drop_cols=("dl_",)
    from sbdrl.train import select_feature_cols

    df = _pool_frame()
    for i, c in enumerate(DL_FEATURE_COLUMNS):
        df[c] = float(i)
    kept = select_feature_cols(df)
    assert all(c in kept for c in DL_FEATURE_COLUMNS)
    dropped = select_feature_cols(df, extra_drop_cols=("dl_",))
    assert not any(c.startswith("dl_") for c in dropped)
    assert "feat_a" in dropped and "feat_b" in dropped


# ---- torch model (importorskip per test — torch only in the Modal SSL image / GPU venv) ---


def test_build_model_forward_and_embed_shape():
    torch = pytest.importorskip("torch", reason="torch not installed in this env")
    model = ssl.build_model(window=64, patch=16, d_model=64, n_layers=2, n_heads=4, dim_ff=64)
    model.eval()
    patches = np.random.default_rng(0).normal(0, 1, (8, 4, 16 * 5)).astype(np.float32)
    cls_emb, recon = model(torch.from_numpy(patches))
    assert cls_emb.shape == (8, 64)
    assert recon.shape == (8, 4, 80)
    e = ssl.embed_patches(model, patches, batch_size=3, device="cpu")
    assert e.shape == (8, 64)
    assert np.isfinite(e).all()


def test_pretrain_one_epoch_loss_finite_and_checkpoint_roundtrip(tmp_path):
    torch = pytest.importorskip("torch", reason="torch not installed in this env")
    frames = {"ES": _synth_ohlcv(2000, seed=1), "NQ": _synth_ohlcv(2000, seed=2)}
    model, history = ssl.pretrain_ssl(
        frames, window=64, patch=16, d_model=64, n_layers=2, n_heads=4, dim_ff=64,
        epochs=2, batch_size=64, stride=16, device="cpu", log_every=0,
    )
    assert len(history) == 2
    assert all(np.isfinite(h["loss"]) for h in history)
    ck = tmp_path / "encoder.pt"
    ssl.save_ssl_checkpoint(ck, model, {"tag": "test"})
    model2, meta = ssl.load_ssl_model(ck, device="cpu")
    assert meta["tag"] == "test"
    p = np.random.default_rng(0).normal(0, 1, (4, 4, 80)).astype(np.float32)
    with torch.no_grad():
        e1 = model.embed(torch.from_numpy(p))
        e2 = model2.embed(torch.from_numpy(p))
    torch.testing.assert_close(e1, e2)


def test_embed_future_mutation_invariance_with_encoder():
    pytest.importorskip("torch", reason="torch not installed in this env")
    # THE leakage test: embedding at t must be invariant to changes in bars > t
    df = _synth_ohlcv(700, seed=5)
    model = ssl.build_model(window=64, patch=16, d_model=64, n_layers=2, n_heads=4, dim_ff=64)
    T = 500
    ends = np.arange(len(df))
    emb_before = ssl.embed_frame(df, model, window=64, patch=16, end_positions=ends, batch_size=128, device="cpu")
    mut = df.copy()
    rng = np.random.default_rng(11)
    for col in ("Open", "High", "Low", "Close", "Volume"):
        mut.loc[mut.index[T + 1 :], col] = mut.loc[mut.index[T + 1 :], col].to_numpy() + rng.normal(0, 50, len(mut.index[T + 1 :]))
    emb_after = ssl.embed_frame(mut, model, window=64, patch=16, end_positions=ends, batch_size=128, device="cpu")
    mask = ends <= T
    np.testing.assert_allclose(emb_before[mask], emb_after[mask], atol=1e-5, rtol=1e-5)
    assert np.isfinite(emb_after).all()  # zero-NaN


def test_embed_events_sidecar_keyed_by_event_time_symbol():
    pytest.importorskip("torch", reason="torch not installed in this env")
    frames = {"ES": _synth_ohlcv(700, seed=5), "NQ": _synth_ohlcv(650, seed=6)}
    model = ssl.build_model(window=64, patch=16, d_model=64, n_layers=2, n_heads=4, dim_ff=64)
    # events at bar times (and one between bars -> last bar <= event)
    ev_times = pd.DatetimeIndex(
        [frames["ES"].index[300], frames["ES"].index[650], frames["NQ"].index[200],
         frames["NQ"].index[649] + pd.Timedelta(seconds=30)],
        name="event_time",
    )
    events = pd.DataFrame({"symbol": ["ES", "ES", "NQ", "NQ"]}, index=ev_times)
    # make index tz-aware UTC
    events.index = pd.DatetimeIndex(pd.to_datetime(events.index, utc=True), name="event_time")
    sc = ssl.embed_events(frames, events, model, window=64, patch=16, batch_size=2, device="cpu")
    assert list(sc.columns) == ["symbol", *DL_FEATURE_COLUMNS]
    assert len(sc) == 4
    assert np.isfinite(sc[list(DL_FEATURE_COLUMNS)].to_numpy(dtype=np.float32)).all()
    # the between-bars event must equal the embedding at the last bar <= event
    pos = ssl.event_end_positions(frames["NQ"].index, pd.DatetimeIndex([events.index[3]]))
    emb_last = ssl.embed_frame(frames["NQ"], model, window=64, patch=16, end_positions=pos, batch_size=2, device="cpu")
    np.testing.assert_allclose(
        sc.loc[events.index[3], list(DL_FEATURE_COLUMNS)].to_numpy(dtype=np.float32),
        emb_last[0],
        atol=1e-6,
    )


# ---- Modal CLI passthrough (source-level; no modal import needed) -------------------


def test_modal_cli_ssl_jobs_passthrough():
    src = (REPO_ROOT / "modal_app" / "app.py").read_text()
    main_block = src[src.index("def main("):]
    head = main_block[: main_block.index("):\n")]
    main_params = set(re.findall(r"^    (\w+):", head, flags=re.M))
    for flag in ("ssl_tag", "ssl_symbols", "ssl_epochs", "ssl_window", "ssl_stride",
                 "ssl_batch", "ssl_timeout_s", "ssl_events_only", "dl_sidecar", "join_pool", "out_tag",
                 "ssl_dataset"):
        assert flag in main_params, f"entrypoint missing --{flag.replace('_', '-')}"
        assert flag == flag.lower()
    # the three jobs are dispatched
    for job in ('"ssl-pretrain"', '"ssl-embed"', '"ssl-join"'):
        assert f"job == {job}" in src, f"entrypoint missing job {job}"
    # ssl-pretrain applies the GPU for real (with_options) and forwards the ssl knobs
    i = src.index("ssl_pretrain.with_options(**opts).remote(")
    blk = src[i : i + 3000]
    for s in ("tag=ssl_tag", "symbols=ssl_symbols or SSL_DEFAULT_SYMBOLS", "epochs=ssl_epochs",
              "window=ssl_window", "stride=ssl_stride", "batch_size=ssl_batch",
              "timeout_s=ssl_timeout_s", "push=push", "sha=sha"):
        assert s in blk, f"ssl-pretrain dispatch does not forward {s}"
    # ssl-embed + ssl-join dispatch forward the sidecar/join knobs
    j = src.index("ssl_embed.with_options(")
    blk2 = src[j : j + 1500]
    assert "tag=ssl_tag" in blk2 and "sidecar=dl_sidecar" in blk2 and "events_only=ssl_events_only" in blk2
    assert "dataset=ssl_dataset" in blk2 and "dataset=ssl_dataset" in blk
    k = src.index("ssl_join.remote(")
    blk3 = src[k : k + 800]
    assert "sidecar=dl_sidecar" in blk3 and "out_tag=out_tag" in blk3 and "pool_features=join_pool" in blk3
    # unknown-job message lists the new jobs
    assert "ssl-pretrain|ssl-embed|ssl-join" in src
    # the SSL image pins torch via the requirements-modal.txt image-ssl section
    assert 'SSL_PIPS = _REQS.get("image-ssl", [])' in src
    req = (REPO_ROOT / "requirements-modal.txt").read_text()
    assert "# --- image-ssl ---" in req and "torch==" in req
