"""W45: self-supervised masked-patch encoder (PatchTST-style) over 1m OHLCV windows.

Implements lit-dl-drl DO-NEXT #2 (docs/research/lit-dl-drl-2026-12-19.md §3.3 / backlog row 2):
pretrain a small PatchTST-style encoder on the FULL 1m history of the pool symbols
(self-supervised, no labels), freeze it, and emit a per-bar 64-d embedding as a NEW
ablatable feature group ``dl_`` (``dl_emb_0..63``, see :mod:`sbdrl.features.dl_ssl`) fed to
the existing GBM. The encoder never sees labels and never sees bars after the window end.

Design (leakage contract, ADR-0009):
- The embedding at bar/event time ``t`` is the encoder output over the RIGHT-ALIGNED window
  ``[t - window + 1, t]`` (256 bars by default) — bars ``> t`` never enter the window, so the
  embedding is invariant to any future mutation (enforced by
  ``tests/test_dl_ssl.py::test_embed_future_mutation_invariance*``).
- Channel construction (:func:`ohlcv_channels`) is pointwise/causal: log-return, (close-open)/
  close, (high-low)/close, close position in the bar range, log1p(volume). Zero-NaN:
  non-finite values are mapped to 0.
- Normalization is PER-WINDOW instance normalization (RevIN-style, PatchTST): each window is
  standardized by its own per-channel mean/std computed over ``[t-window+1, t]`` only — no
  full-sample statistics, so no cross-time leakage and no per-symbol global stats needed.
- Pretraining objective: masked-patch reconstruction. The window is split into non-overlapping
  patches of ``patch`` bars (16 by default -> 16 patches); a random ``mask_ratio`` (40%) of the
  patches is masked (input token zeroed); the model reconstructs the normalized patch values of
  the masked positions from the unmasked context (bidirectional WITHIN the window — allowed,
  since the whole window is <= t). Loss = MSE over masked patch positions only.
- Architecture: linear patch projection to ``d_model=64`` + CLS token + learned positional
  embeddings -> 4-layer pre-norm TransformerEncoder (nhead=4, dim_ff=128, dropout=0.1) ->
  LayerNorm; reconstruction head Linear(d_model -> patch*C). The EMBEDDING is the normalized CLS
  token (64-d).

torch is imported lazily (``_torch()``) so this module — and the whole package — imports fine
without torch installed (local CPU dev / CI); the numpy windowing helpers are torch-free and
unit-tested directly. Only :func:`build_model` / :func:`pretrain_ssl` / :func:`load_ssl_model` /
:func:`embed_patches` need torch (they run on the Modal GPU image, which pins torch in
requirements-modal.txt ``image-ssl`` section).
"""

from __future__ import annotations

import json
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# ---- defaults (pre-registered in docs/research/w45-ssl-2026-12-19.md) -------------
WINDOW_BARS = 256  # embedding window [t-255, t]
PATCH_BARS = 16  # patch length -> 16 patches per window
MASK_RATIO = 0.40
D_MODEL = 64  # embedding dim (dl_emb_0..63)
N_LAYERS = 4
N_HEADS = 4
DIM_FF = 128
DROPOUT = 0.10
N_CHANNELS = 5
EMB_DIM = D_MODEL
CHANNEL_NAMES = ("logret", "open_close", "hl_range", "pos_in_range", "logvol")
OHLCV_COLS = ("Open", "High", "Low", "Close", "Volume")


def _torch():
    """Lazy torch import — the module must import without torch (CI/local CPU)."""
    import torch  # noqa: PLC0415 — lazy on purpose

    return torch


# ---- numpy windowing pipeline (torch-free, unit-tested) ---------------------------


def ohlcv_channels(df: pd.DataFrame) -> np.ndarray:
    """Pointwise causal channels from an OHLCV frame -> ``(n_bars, 5)`` float64, finite.

    Channels: logret (close-to-close log return, first bar 0), (close-open)/close,
    (high-low)/close, close position in the bar range (0.5 when high==low), log1p(volume).
    Zero-NaN policy: any non-finite value is mapped to 0.0.
    """
    for c in OHLCV_COLS:
        if c not in df.columns:
            raise ValueError(f"ohlcv_channels: missing column {c!r}")
    o = df["Open"].to_numpy(dtype=np.float64)
    h = df["High"].to_numpy(dtype=np.float64)
    low = df["Low"].to_numpy(dtype=np.float64)
    c = df["Close"].to_numpy(dtype=np.float64)
    v = df["Volume"].to_numpy(dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        logc = np.log(c)
        logret = np.diff(logc, prepend=logc[0])
        oc = (c - o) / c
        hl = (h - low) / c
        rng = np.where(h > low, h - low, 1.0)
        pos = np.where(h > low, (c - low) / rng, 0.5)
        logvol = np.log1p(np.clip(v, 0.0, None))
    X = np.stack([logret, oc, hl, pos, logvol], axis=1)
    return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)


def extract_right_windows(
    X: np.ndarray,
    window: int = WINDOW_BARS,
    end_positions: Sequence[int] | np.ndarray | None = None,
) -> np.ndarray:
    """Right-aligned windows: row ``i`` = ``X[end_positions[i] - window + 1 : end_positions[i] + 1]``.

    For the first ``window - 1`` bars the left edge is padded by REPLICATING bar 0
    (deterministic, causal, finite — zero-NaN policy). Returns ``(m, window, C)``.
    Bars after ``end_positions[i]`` never contribute (future-mutation invariance).
    """
    n = len(X)
    if X.ndim != 2:
        raise ValueError("X must be (n_bars, C)")
    if end_positions is None:
        end = np.arange(n, dtype=np.int64)
    else:
        end = np.asarray(end_positions, dtype=np.int64)
        if len(end) and (end.min() < 0 or end.max() >= n):
            raise ValueError(f"end_positions out of range [0, {n - 1}]")
    cols = np.arange(window, dtype=np.int64)
    idx = end[:, None] - (window - 1) + cols[None, :]
    idx = np.clip(idx, 0, n - 1)  # left edge replication
    return X[idx]


def instance_normalize(W: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-window per-channel standardization (RevIN-style): ``(W - mean)/std`` over the
    window axis only. ``std < 1e-8`` (constant window) is floored to 1. Returns
    ``(Wn, mean, std)`` with shapes ``(m, window, C)``, ``(m, 1, C)``, ``(m, 1, C)``."""
    mean = W.mean(axis=1, keepdims=True)
    std = W.std(axis=1, keepdims=True)
    std = np.where(std < 1e-8, 1.0, std)
    return (W - mean) / std, mean, std


def patchify(W: np.ndarray, patch: int = PATCH_BARS) -> np.ndarray:
    """``(m, window, C)`` -> ``(m, window // patch, patch * C)`` (non-overlapping patches)."""
    n, w, c = W.shape
    if w % patch:
        W = W[:, : w - (w % patch), :]
        w = W.shape[1]
    return W.reshape(n, w // patch, patch * c)


def make_masks(
    m: int,
    n_patches: int,
    mask_ratio: float = MASK_RATIO,
    seed: int = 0,
) -> np.ndarray:
    """``(m, n_patches)`` bool mask, exactly ``round(mask_ratio * n_patches)`` patches masked
    per window, clamped to ``[1, n_patches - 1]`` so at least one patch is masked (reconstruction
    target) and at least one is unmasked (context). Deterministic in ``seed``."""
    if not (0.0 < mask_ratio < 1.0):
        raise ValueError(f"mask_ratio must be in (0, 1), got {mask_ratio}")
    k = int(round(mask_ratio * n_patches))
    k = min(max(k, 1), n_patches - 1)
    rng = np.random.default_rng(seed)
    order = np.argsort(rng.random((m, n_patches)), axis=1)
    mask = np.zeros((m, n_patches), dtype=bool)
    mask[np.arange(m)[:, None], order[:, :k]] = True
    return mask


# ---- torch model (lazy) ------------------------------------------------------------


def build_model(
    window: int = WINDOW_BARS,
    patch: int = PATCH_BARS,
    n_channels: int = N_CHANNELS,
    d_model: int = D_MODEL,
    n_layers: int = N_LAYERS,
    n_heads: int = N_HEADS,
    dim_ff: int = DIM_FF,
    dropout: float = DROPOUT,
) -> Any:
    """Build the PatchTST-style masked-patch model. Returns the ``torch.nn.Module`` with a
    ``ssl_config`` attribute (the constructor args, for checkpoint round-trips)."""
    torch = _torch()
    n_patches = window // patch
    patch_dim = patch * n_channels

    class PatchMaskedAutoencoder(torch.nn.Module):  # type: ignore[name-defined]
        def __init__(self) -> None:
            super().__init__()
            self.patch_embed = torch.nn.Linear(patch_dim, d_model)
            self.cls_token = torch.nn.Parameter(torch.zeros(1, 1, d_model))
            self.pos_emb = torch.nn.Parameter(torch.zeros(1, n_patches + 1, d_model))
            layer = torch.nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=n_heads,
                dim_feedforward=dim_ff,
                dropout=dropout,
                batch_first=True,
                norm_first=True,
            )
            self.encoder = torch.nn.TransformerEncoder(layer, num_layers=n_layers)
            self.norm = torch.nn.LayerNorm(d_model)
            self.head = torch.nn.Linear(d_model, patch_dim)
            torch.nn.init.trunc_normal_(self.cls_token, std=0.02)
            torch.nn.init.trunc_normal_(self.pos_emb, std=0.02)

        def forward(self, patches: Any) -> tuple[Any, Any]:
            """``patches`` (B, P, patch_dim) normalized -> ``(cls_emb (B, d_model), recon (B, P, patch_dim))``."""
            tok = self.patch_embed(patches)
            cls = self.cls_token.expand(tok.shape[0], -1, -1)
            x = torch.cat([cls, tok], dim=1) + self.pos_emb
            h = self.norm(self.encoder(x))
            return h[:, 0], self.head(h[:, 1:])

        @torch.no_grad()
        def embed(self, patches: Any) -> Any:
            self.eval()
            return self.forward(patches)[0]

    model = PatchMaskedAutoencoder()
    model.ssl_config = {
        "window": window,
        "patch": patch,
        "n_channels": n_channels,
        "d_model": d_model,
        "n_layers": n_layers,
        "n_heads": n_heads,
        "dim_ff": dim_ff,
        "dropout": dropout,
    }
    return model


def pretrain_ssl(
    frames: Mapping[str, pd.DataFrame],
    *,
    window: int = WINDOW_BARS,
    patch: int = PATCH_BARS,
    mask_ratio: float = MASK_RATIO,
    d_model: int = D_MODEL,
    n_layers: int = N_LAYERS,
    n_heads: int = N_HEADS,
    dim_ff: int = DIM_FF,
    dropout: float = DROPOUT,
    epochs: int = 10,
    batch_size: int = 512,
    lr: float = 1e-3,
    stride: int = PATCH_BARS,
    seed: int = 42,
    device: str = "cuda",
    log_every: int = 200,
) -> tuple[Any, list[dict[str, Any]]]:
    """Masked-patch pretraining on the full 1m history of ``frames`` (symbol -> OHLCV frame).

    Self-supervised: no labels. Windows are right-aligned, strided by ``stride`` bars (default
    one window per patch, non-overlapping), instance-normalized, patchified; a fresh random
    mask per batch (seeded). Loss = MSE on masked patch positions only. Returns
    ``(model, history)`` where history is one ``{"epoch", "loss", "sec"}`` dict per epoch.
    """
    torch = _torch()
    if not frames:
        raise ValueError("frames must be non-empty")
    torch.manual_seed(seed)

    # ---- build the window dataset (numpy, per symbol) ----
    all_patches: list[np.ndarray] = []
    per_symbol_windows: dict[str, int] = {}
    for sym, df in frames.items():
        X = ohlcv_channels(df)
        ends = np.arange(window - 1, len(X), stride, dtype=np.int64)
        W = extract_right_windows(X, window, ends)
        Wn, _, _ = instance_normalize(W)
        P = patchify(Wn, patch)
        all_patches.append(P.astype(np.float32))
        per_symbol_windows[sym] = int(len(ends))
    patches_all = np.concatenate(all_patches, axis=0)
    del all_patches
    n_patches = patches_all.shape[1]
    patch_dim = patches_all.shape[2]
    print(
        f"[ssl] dataset: {len(patches_all):,} windows x {n_patches} patches x {patch_dim} "
        f"(per symbol: {per_symbol_windows})"
    )

    model = build_model(
        window=window,
        patch=patch,
        n_channels=N_CHANNELS,
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        dim_ff=dim_ff,
        dropout=dropout,
    )
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps_per_epoch = max(1, int(np.ceil(len(patches_all) / batch_size)))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs * steps_per_epoch))
    ds = torch.utils.data.TensorDataset(torch.from_numpy(patches_all))
    loader = torch.utils.data.DataLoader(
        ds, batch_size=batch_size, shuffle=True, drop_last=False, generator=torch.Generator().manual_seed(seed)
    )

    history: list[dict[str, Any]] = []
    for epoch in range(epochs):
        t0 = time.time()
        model.train()
        tot = 0.0
        nb = 0
        for step, (batch,) in enumerate(loader):
            batch = batch.to(device)
            mask = torch.from_numpy(
                make_masks(batch.shape[0], n_patches, mask_ratio, seed=seed + epoch * 100003 + step)
            ).to(device)
            inp = batch * (~mask).unsqueeze(-1).to(batch.dtype)
            _, recon = model(inp)
            diff = (recon - batch) ** 2
            loss = (diff * mask.unsqueeze(-1).to(batch.dtype)).sum() / (
                mask.sum().clamp(min=1) * patch_dim
            )
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += float(loss.item())
            nb += 1
            if log_every and step % log_every == 0:
                print(f"[ssl] epoch {epoch} step {step}/{steps_per_epoch} loss {float(loss.item()):.5f}")
        ep_loss = tot / max(nb, 1)
        history.append({"epoch": epoch, "loss": ep_loss, "sec": round(time.time() - t0, 1)})
        print(f"[ssl] epoch {epoch} done: loss {ep_loss:.5f} ({time.time() - t0:.0f}s)")
    del patches_all, ds, loader
    return model, history


# ---- checkpoint IO ------------------------------------------------------------------


def save_ssl_checkpoint(path: Path, model: Any, meta: Mapping[str, Any]) -> None:
    """Save ``{"state_dict", "config", "meta"}`` (torch.save; tensors + primitives only, so
    ``weights_only=True`` loading works)."""
    torch = _torch()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "config": dict(model.ssl_config),
            "meta": dict(meta),
        },
        path,
    )


def load_ssl_model(path: Path, device: str = "cuda") -> tuple[Any, dict[str, Any]]:
    """Load a checkpoint written by :func:`save_ssl_checkpoint`; returns ``(model, meta)``.
    The model is in eval mode on ``device``."""
    torch = _torch()
    ck = torch.load(Path(path), map_location="cpu", weights_only=True)
    model = build_model(**ck["config"])
    model.load_state_dict(ck["state_dict"])
    model.to(device)
    model.eval()
    return model, dict(ck.get("meta", {}))


# ---- embedding ----------------------------------------------------------------------


def embed_patches(
    model: Any,
    patches: np.ndarray,
    *,
    batch_size: int = 1024,
    device: str = "cuda",
) -> np.ndarray:
    """Encode patchified normalized windows -> ``(m, d_model)`` float32 CLS embeddings.
    Zero-NaN policy: raises if any non-finite value appears."""
    torch = _torch()
    model.eval()
    outs: list[np.ndarray] = []
    with torch.no_grad():
        for i in range(0, len(patches), batch_size):
            t = torch.from_numpy(np.ascontiguousarray(patches[i : i + batch_size])).to(device)
            e = model.embed(t).detach().cpu().numpy().astype(np.float32)
            outs.append(e)
    emb = np.concatenate(outs, axis=0) if outs else np.zeros((0, model.ssl_config["d_model"]), np.float32)
    if not np.isfinite(emb).all():
        raise ValueError("zero-NaN policy violated: non-finite embedding values")
    return emb


def embed_frame(
    df: pd.DataFrame,
    model: Any,
    *,
    window: int = WINDOW_BARS,
    patch: int = PATCH_BARS,
    end_positions: Sequence[int] | np.ndarray | None = None,
    batch_size: int = 1024,
    chunk: int = 100_000,
    device: str = "cuda",
) -> np.ndarray:
    """Embed right-aligned windows ending at ``end_positions`` (default: every bar) of one
    symbol's OHLCV frame. Streams in chunks (default 100k windows ≈ 1 GB per intermediate)
    to bound memory. Returns ``(m, d_model)`` float32."""
    X = ohlcv_channels(df)
    n = len(X)
    if end_positions is None:
        end = np.arange(n, dtype=np.int64)
    else:
        end = np.asarray(end_positions, dtype=np.int64)
    outs: list[np.ndarray] = []
    for i in range(0, len(end), chunk):
        W = extract_right_windows(X, window, end[i : i + chunk])
        Wn, _, _ = instance_normalize(W)
        P = patchify(Wn, patch).astype(np.float32)
        outs.append(embed_patches(model, P, batch_size=batch_size, device=device))
        del W, Wn, P
    return np.concatenate(outs, axis=0) if outs else np.zeros((0, EMB_DIM), np.float32)


def event_end_positions(index: pd.DatetimeIndex, event_times: pd.DatetimeIndex) -> np.ndarray:
    """Position of the last bar ``<=`` each event time (``searchsorted(side='right') - 1``,
    clipped to 0). The event's embedding window ends at that bar — bars after the event never
    contribute."""
    pos = index.searchsorted(event_times, side="right") - 1
    return np.clip(pos, 0, max(len(index) - 1, 0)).astype(np.int64)


def embed_events(
    frames: Mapping[str, pd.DataFrame],
    events: pd.DataFrame,
    model: Any,
    *,
    window: int = WINDOW_BARS,
    patch: int = PATCH_BARS,
    batch_size: int = 1024,
    device: str = "cuda",
) -> pd.DataFrame:
    """Sidecar builder: for each event row (index = event_time UTC, column ``symbol``) compute
    the frozen-encoder embedding over ``[t - window + 1, t]``. Returns a DataFrame indexed by
    event_time with columns ``symbol`` + ``dl_emb_0..63`` (float32, finite — zero-NaN)."""
    from sbdrl.features.dl_ssl import DL_FEATURE_COLUMNS, sidecar_from_embeddings

    if "symbol" not in events.columns:
        raise ValueError("events must carry a 'symbol' column")
    rows_t: list[pd.Timestamp] = []
    rows_sym: list[str] = []
    emb_blocks: list[np.ndarray] = []
    for sym, grp in events.groupby("symbol", sort=False):
        if sym not in frames:
            raise ValueError(f"no OHLCV frame for symbol {sym!r} (have {sorted(frames)})")
        idx = frames[sym].index
        times = grp.index
        pos = event_end_positions(idx, times)
        emb = embed_frame(
            frames[sym], model, window=window, patch=patch, end_positions=pos,
            batch_size=batch_size, device=device,
        )
        rows_t.extend(list(times))
        rows_sym.extend([str(sym)] * len(times))
        emb_blocks.append(emb)
    emb_all = np.concatenate(emb_blocks, axis=0) if emb_blocks else np.zeros((0, EMB_DIM), np.float32)
    sidecar = sidecar_from_embeddings(rows_t, rows_sym, emb_all)
    if not np.isfinite(sidecar[list(DL_FEATURE_COLUMNS)].to_numpy(dtype=np.float32)).all():
        raise ValueError("zero-NaN policy violated: non-finite sidecar values")
    return sidecar


def write_history_json(path: Path, history: Sequence[Mapping[str, Any]], **extra: Any) -> None:
    """Write the pretraining loss curve + meta as JSON (consumed by docs/analysis)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"history": list(history), **extra}, indent=2, default=str))
