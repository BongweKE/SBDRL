"""Modal web endpoint serving LIVE Silver-Bullet advisor signals on the most recent
1m data from Yahoo Finance (yfinance).

One Modal App ``sbdrl-live`` with a single CPU web function (no GPU) that, per GET
request ``?symbol=ES``:

1. downloads the latest ``days`` (default 7) of 1m bars for the mapped yfinance ticker
   (ES->ES=F, NQ->NQ=F, GC->GC=F, SI->SI=F, SPX->^GSPC; unknown symbols pass through
   as raw yfinance tickers) via ``yf.download(..., interval="1m", auto_adjust=True)``;
2. normalises the frame (flatten MultiIndex columns, rename to open/high/low/close/volume,
   index tz America/New_York) and builds the full repo feature matrix via
   ``sbdrl.pipeline.build_features`` with a minimal temp-dir Config/Paths, so the
   killzone/SB-window flags are derived from the bar timestamps exactly as in training;
3. loads the promoted model bundle — ``huggingface_hub.hf_hub_download("h0d4r1/sbdrl-models",
   "model.pkl")`` (public repo, no token) with a fallback to the promoted run
   ``pool-w30-3sym-m12-vf8-s20-mon-auto-ma20-9bf6dd1-20261218-062000`` on the read-only
   ``sbdrl-runs`` volume (``/runs/<run_id>/artifacts/model.pkl`` or ``/runs/<run_id>/model.pkl``);
4. scores the SB_AM/SB_PM killzone bars with ``sbdrl.advisor.advise_bars`` (bar mode,
   labels_path=None -> direction from the bar's own FVG flags; London is no-trade on ES,
   so it is excluded from scoring and never appears in the output);
5. returns JSON ``{symbol, yf_symbol, fetched_at, rows, from, to, signals[], n_acted,
   model_run_id}`` where ``signals`` (most recent first, capped at 200) carries
   ``{time, killzone, direction, p_raw, p_cal, tier, acted}`` per scored bar.

The handler wraps :func:`compute_signals` in try/except and answers ``{"error": str(e)}``
with HTTP 200 so the dashboard degrades gracefully; CORS is open
(``Access-Control-Allow-Origin: *``). The container is ephemeral:
``scaledown_window=120`` (the modal>=1.7 name of ``container_idle_timeout``; modal==1.7.0
is pinned in requirements-modal.txt) puts the container to sleep 120 s after the last
request, so you pay only while serving.

Deploy (workspace ciforicraf-ai):

    modal deploy modal_app/live.py

Endpoint (label ``live-signals`` on app ``sbdrl-live``):

    https://<workspace>--sbdrl-live-live-signals.modal.run?symbol=ES

Image: reuses the locked requirements-modal.txt sections exactly like modal_app/app.py
(image-base + image-train, since joblib.load of the LGBM bundle needs lightgbm/joblib),
plus the two pips that file does not carry yet — ``yfinance==1.9.0`` (the data source)
and ``fastapi==0.115.14`` (modal>=1.7 wraps fastapi_endpoint handlers in FastAPI, which
must be present in the image). Volumes: ``/runs`` = ``sbdrl-runs`` mounted READ-ONLY
(fallback model path only — the endpoint never writes) and the HF cache volume
(read-write, so the model.pkl download happens once per volume lifetime, as in app.py).
No secret is mounted: h0d4r1/sbdrl-models is public.
"""

from __future__ import annotations

import json
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import modal

APP_NAME = "sbdrl-live"
REPO_ROOT = Path(__file__).resolve().parents[1]  # .../SBDRL — anchor, never CWD
# Inside the Modal container live.py is mounted at /root/live.py (REPO_ROOT would be "/"),
# so the pinned requirements file is baked into the image at this path (same trick as
# modal_app/app.py); locally we read it from the repo root.
_REQ_FILE_IN_IMAGE = Path("/root/requirements-modal.txt")
REQ_FILE = (
    _REQ_FILE_IN_IMAGE if _REQ_FILE_IN_IMAGE.exists() else REPO_ROOT / "requirements-modal.txt"
)

# ---- model bundle ------------------------------------------------------------
HF_MODEL_REPO = "h0d4r1/sbdrl-models"  # public model repo (no token needed to read)
# Promoted working baseline (docs/council/ROUND25_W33-W34_FINAL.md promotion decision,
# 2026-12-18): used as the fallback when the HF model.pkl is unreachable.
FALLBACK_RUN_ID = "pool-w30-3sym-m12-vf8-s20-mon-auto-ma20-9bf6dd1-20261218-062000"

# ---- symbol mapping (repo symbol -> yfinance ticker) ---------------------------
YF_SYMBOL_MAP = {
    "ES": "ES=F",
    "NQ": "NQ=F",
    "GC": "GC=F",
    "SI": "SI=F",
    "SPX": "^GSPC",
}
OHLCV_LOWER = ["open", "high", "low", "close", "volume"]

MAX_SIGNALS = 200  # cap on returned signals (most recent first)
WEB_TIMEOUT_S = 600
IDLE_SCALEDOWN_S = 120  # scaledown_window == container_idle_timeout (renamed in modal 1.7)


def _pinned_requirements() -> dict[str, list[str]]:
    """Parse requirements-modal.txt sections (locked image deps, same as app.py)."""
    import re

    sections: dict[str, list[str]] = {}
    current = "misc"
    for raw in REQ_FILE.read_text().splitlines():
        m = re.match(r"#\s*---\s*([\w-]+)\s*---", raw)
        if m:
            current = m.group(1)
            continue
        line = raw.split("#", 1)[0].strip()
        if line and not line.startswith("-r"):
            sections.setdefault(current, []).append(line)
    return sections


_REQS = _pinned_requirements()
CORE_PIPS = _REQS["image-base"]
TRAIN_PIPS = _REQS["image-train"]
# Not in requirements-modal.txt yet (owned by the infra workstream, parsed by app.py) —
# added here on top of the shared locked sections so this file stays self-contained:
# yfinance is the live data source; fastapi is required by modal>=1.7 fastapi_endpoint.
EXTRA_PIPS = ["yfinance==1.9.0", "fastapi==0.115.14"]


def _image(extra_pips: list[str]) -> modal.Image:
    # Same build as modal_app/app.py::_image (add_local_dir LAST build step; src shipped
    # at /root/src with PYTHONPATH=/root/src).
    return (
        modal.Image.debian_slim(python_version="3.12")
        .pip_install(*CORE_PIPS, *extra_pips)
        .env({"PYTHONPATH": "/root/src"})
        .add_local_file(str(REQ_FILE), str(_REQ_FILE_IN_IMAGE))
        .add_local_dir(str(REPO_ROOT / "src"), "/root/src")  # ship the sbdrl package
    )


# TRAIN_IMAGE-equivalent + the live-endpoint pips: joblib.load of the promoted LGBM
# bundle needs lightgbm/joblib (image-train section), yfinance/fastapi come from EXTRA_PIPS.
LIVE_IMAGE = _image(TRAIN_PIPS + EXTRA_PIPS)

VOLUMES = {
    # fallback model path only — the endpoint never writes to the runs volume
    "/runs": modal.Volume.from_name("sbdrl-runs", create_if_missing=True).read_only(),
    # HF cache so hf_hub_download(model.pkl) lands once per volume lifetime (as in app.py)
    "/root/.cache/huggingface": modal.Volume.from_name("sbdrl-hf-cache", create_if_missing=True),
}

# modal>=1.7 renamed @modal.web_endpoint to @modal.fastapi_endpoint (same web function,
# same <workspace>--<label>.modal.run URL); requirements-modal.txt pins modal==1.7.0.
_web_endpoint = getattr(modal, "fastapi_endpoint", None) or modal.web_endpoint

app = modal.App(APP_NAME)


def _ensure_src_on_path() -> None:
    """Make ``import sbdrl`` work both in the container (PYTHONPATH=/root/src) and locally."""
    src = str(REPO_ROOT / "src")
    if src not in sys.path:
        sys.path.insert(0, src)


def compute_signals(symbol: str, yf_symbol: str | None = None, days: int = 7) -> dict:
    """Pure compute: latest yfinance 1m bars -> sbdrl features -> model bundle -> advice.

    Returns ``{symbol, yf_symbol, fetched_at, rows, from, to, signals, n_acted,
    model_run_id}``; raises on any upstream failure (the web handler wraps this into
    ``{"error": ...}``). ``signals`` are most-recent-first, capped at ``MAX_SIGNALS``,
    and contain only SB_AM/SB_PM bars (``killzones=["SB_AM", "SB_PM"]`` — London is
    no-trade on ES, so no London rows are ever emitted).
    """
    import joblib
    import pandas as pd
    import yfinance as yf
    from huggingface_hub import hf_hub_download

    symbol = (symbol or "ES").strip().upper()
    yf_symbol = yf_symbol or YF_SYMBOL_MAP.get(symbol, symbol)

    # ---- (1) fetch latest 1m bars from Yahoo Finance -------------------------
    raw = yf.download(
        yf_symbol, period=f"{int(days)}d", interval="1m", auto_adjust=True, progress=False
    )
    if raw is None or len(raw) == 0:
        raise ValueError(f"yfinance returned no 1m rows for {yf_symbol!r} (period={days}d)")
    df = raw.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)  # (Price, Ticker) -> Price
    df.columns = [str(c).strip().lower() for c in df.columns]
    for c in OHLCV_LOWER:  # yfinance always has OHLC; volume may be absent -> 0
        if c not in df.columns:
            df[c] = 0.0
    df = df[OHLCV_LOWER].dropna(subset=["open", "high", "low", "close"])
    df = df[~df.index.duplicated(keep="last")].sort_index()
    idx = pd.DatetimeIndex(df.index)
    df.index = (
        idx.tz_localize("America/New_York")
        if idx.tz is None
        else idx.tz_convert("America/New_York")
    )
    df.index.name = df.index.name or "datetime"
    if len(df) == 0:
        raise ValueError(f"no usable 1m bars for {yf_symbol!r} after cleaning")

    # ---- (2) repo pipeline features on a minimal temp-dir Config/Paths ----------
    _ensure_src_on_path()
    from dataclasses import replace

    from sbdrl.config import Config, Paths
    from sbdrl.pipeline import build_features

    tmp = Path(tempfile.mkdtemp(prefix="sbdrl-live-", dir="/tmp"))
    paths = replace(
        Paths(),
        repo_root=tmp,
        data=tmp / "data",
        raw=tmp / "data" / "raw",
        processed=tmp / "data" / "processed",
        runs=tmp / "runs",
        models=tmp / "models",
    )
    cfg = replace(Config(), paths=paths)
    # build_features expects the canonical capitalised OHLCV schema (see data/loaders.py)
    ohlcv = df.rename(
        columns={"open": "Open", "high": "High", "low": "Low", "close": "Close", "volume": "Volume"}
    )
    # news_events passed explicitly: offline/hermetic (no HF news.csv pull in the endpoint)
    feats = build_features(ohlcv, cfg, news_events=pd.DataFrame(columns=["news"]))
    features_path = tmp / "features_live.parquet"
    feats.to_parquet(features_path)

    # ---- (3) model bundle: HF first, promoted-run volume fallback --------------
    model_path: Path | None = None
    used_fallback = False
    hf_error: Exception | None = None
    try:
        model_path = Path(hf_hub_download(HF_MODEL_REPO, "model.pkl"))  # public, no token
    except Exception as exc:  # noqa: BLE001 — any HF failure falls back to the volume
        hf_error = exc
    if model_path is None or not model_path.exists():
        for cand in (
            Path("/runs") / FALLBACK_RUN_ID / "artifacts" / "model.pkl",
            Path("/runs") / FALLBACK_RUN_ID / "model.pkl",
        ):
            if cand.exists():
                model_path = cand
                used_fallback = True
                break
    if model_path is None or not model_path.exists():
        raise RuntimeError(
            f"model bundle unavailable: hf_hub_download({HF_MODEL_REPO!r}, 'model.pkl') failed "
            f"({hf_error!r}) and no model.pkl under /runs/{FALLBACK_RUN_ID}"
        )
    bundle = joblib.load(model_path)
    if not {"models", "feature_cols"} <= set(bundle):
        raise RuntimeError(
            f"model bundle at {model_path} lacks 'models'/'feature_cols' keys: {sorted(bundle)}"
        )
    model_run_id = bundle.get("run_id") or (FALLBACK_RUN_ID if used_fallback else HF_MODEL_REPO)

    # ---- (4) score SB_AM/SB_PM bars with the advisor (bar mode) -----------------
    from sbdrl.advisor import advise_bars

    sheet = advise_bars(
        features_path=features_path,
        model_path=model_path,
        labels_path=None,  # direction from the bar's own FVG flags
        killzones=["SB_AM", "SB_PM"],  # London is no-trade on ES (W13)
    )
    adv = sheet.advice

    # ---- (5) JSON payload --------------------------------------------------------
    def _num(x) -> float | None:
        try:
            v = float(x)
        except (TypeError, ValueError):
            return None
        return None if v != v else v  # NaN -> None (JSON-safe)

    signals = []
    for ts, row in adv.tail(MAX_SIGNALS).iloc[::-1].iterrows():  # most recent first
        signals.append(
            {
                "time": pd.Timestamp(ts).isoformat(),
                "killzone": str(row["killzone"]),
                "direction": int(row["direction"]),
                "p_raw": _num(row["p_raw"]),
                "p_cal": _num(row["p_cal"]),
                "tier": str(row["tier"]),
                "acted": bool(row["acted"]),
            }
        )
    return {
        "symbol": symbol,
        "yf_symbol": yf_symbol,
        "fetched_at": datetime.now(UTC).isoformat(),
        "rows": int(len(df)),
        "from": pd.Timestamp(df.index[0]).isoformat(),
        "to": pd.Timestamp(df.index[-1]).isoformat(),
        "signals": signals,
        "n_acted": int(adv["acted"].sum()),
        "model_run_id": model_run_id,
    }


def live_signals_payload(symbol: str = "ES", days: int = 7) -> dict:
    """Web-handler core: compute_signals wrapped so any failure degrades to {"error": ...}."""
    try:
        return compute_signals(symbol=symbol, yf_symbol=None, days=days)
    except Exception as exc:  # noqa: BLE001 — the dashboard degrades gracefully, HTTP 200
        return {"error": str(exc)}


@app.function(
    image=LIVE_IMAGE,
    volumes=VOLUMES,
    timeout=WEB_TIMEOUT_S,
    scaledown_window=IDLE_SCALEDOWN_S,  # container_idle_timeout in modal<1.7: sleep when idle
)
@_web_endpoint(label="live-signals", method="GET")
def live_signals(symbol: str = "ES", days: int = 7):
    """GET ?symbol=ES&days=7 -> live advisor signals JSON (CORS *).

    Deploy: ``modal deploy modal_app/live.py`` ->
    https://<workspace>--sbdrl-live-live-signals.modal.run?symbol=ES
    Errors are returned as ``{"error": str(e)}`` with HTTP 200.
    """
    payload = live_signals_payload(symbol=symbol, days=days)
    body = json.dumps(payload, default=str)
    try:  # modal<1.7 webhook response class
        from modal import Response as _Response
    except ImportError:  # modal>=1.7: fastapi_endpoint handlers return a FastAPI/Starlette Response
        from fastapi import Response as _Response
    return _Response(
        content=body,
        media_type="application/json",
        status_code=200,  # always 200 — errors ride in the JSON body
        headers={"Access-Control-Allow-Origin": "*"},
    )
