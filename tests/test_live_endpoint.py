"""Hermetic tests for modal_app/live.py — the sbdrl-live web endpoint's compute path.

No network, no Modal runtime: ``yfinance.download`` is monkeypatched to return a synthetic
3-day 1m NY-tz random-walk OHLCV frame (MultiIndex columns, exactly what yfinance returns
for a single ticker), and ``huggingface_hub.hf_hub_download`` is monkeypatched to return a
toy model bundle (a tiny LGBMClassifier trained on the same feature columns that
``sbdrl.pipeline.build_features`` produces for the synthetic frame, joblib-dumped to a
tmp path).

Covered:
- compute_signals structure: {symbol, yf_symbol, fetched_at, rows, from, to, signals,
  n_acted, model_run_id}; signals are most-recent-first, capped at 200, killzones ⊆
  {SB_AM, SB_PM} (no London rows — London is no-trade on ES), each signal carries
  {time, killzone, direction, p_raw, p_cal, tier, acted} with acted a bool and n_acted
  an int consistent with the signals;
- symbol mapping ES->ES=F / SPX->^GSPC;
- error path: yf.download raising -> compute_signals raises, live_signals_payload
  returns {"error": ...}; HF download raising with no volume fallback -> error dict too.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("modal", reason="modal only installed in the local/dev env, not CI test env")
pytest.importorskip("yfinance", reason="yfinance is the live endpoint's data source")
pytest.importorskip("lightgbm", reason="toy model bundle is an LGBMClassifier")

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

_spec = importlib.util.spec_from_file_location(
    "modal_app_live", REPO_ROOT / "modal_app" / "live.py"
)
live = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(live)


# ---- synthetic 3-day 1m NY-tz random-walk frame (what yfinance returns) ----------

N_DAYS = 3
RTH_MINUTES = 390  # 09:30-16:00 NY


def _synthetic_ohlcv(ticker: str = "ES=F") -> pd.DataFrame:
    rng = np.random.default_rng(42)
    idx = pd.DatetimeIndex(
        [
            t
            for d in pd.bdate_range("2026-12-15", periods=N_DAYS)
            for t in pd.date_range(
                d.strftime("%Y-%m-%d") + " 09:30",
                periods=RTH_MINUTES,
                freq="1min",
                tz="America/New_York",
            )
        ]
    )
    n = len(idx)
    price = 5000.0
    rows = []
    for _ in range(n):
        o = price
        h = price + abs(rng.standard_normal()) * 0.8
        l = price - abs(rng.standard_normal()) * 0.8
        c = price + rng.standard_normal() * 0.5
        rows.append([o, h, l, c, float(rng.integers(100, 5000))])
        price = c
    cols = pd.MultiIndex.from_tuples(
        [(c, ticker) for c in ["Open", "High", "Low", "Close", "Volume"]],
        names=["Price", "Ticker"],
    )
    return pd.DataFrame(rows, index=idx, columns=cols)


def _toy_model_bundle(tmp_path: Path) -> Path:
    """joblib bundle {'models', 'feature_cols', ...} trained on the synthetic features."""
    import joblib
    from lightgbm import LGBMClassifier

    from sbdrl.config import Config
    from sbdrl.models.calibration import ConformalAdvisor, proba3
    from sbdrl.pipeline import build_features
    from sbdrl.train import select_feature_cols

    frame = _synthetic_ohlcv()
    ohlcv = frame.copy()
    if isinstance(ohlcv.columns, pd.MultiIndex):
        ohlcv.columns = ohlcv.columns.get_level_values(0)
    ohlcv.columns = [str(c).strip().lower() for c in ohlcv.columns]
    ohlcv = ohlcv.rename(
        columns={"open": "Open", "high": "High", "low": "Low", "close": "Close", "volume": "Volume"}
    )
    feats = build_features(ohlcv, Config(), news_events=pd.DataFrame(columns=["news"]))
    cols = select_feature_cols(feats)
    X = feats[cols].astype(float)
    y = (feats["ATR"] > feats["ATR"].median()).astype(int).to_numpy()
    clf = LGBMClassifier(n_estimators=20, min_data_in_leaf=5, verbose=-1, random_state=0)
    clf.fit(X, y)
    # generous conformal (alpha=0.3) + low p_thresh so the act rule can fire on some bars
    conf = ConformalAdvisor(alpha=0.3).fit(
        proba3(np.linspace(0.1, 0.9, 50), 0.0), np.tile([1, -1], 25)
    )
    bundle = {
        "models": [clf],
        "feature_cols": list(cols),
        "conformal": conf,
        "p_thresh": 0.3,
        "run_id": "toy-run-0000",
    }
    path = tmp_path / "model.pkl"
    joblib.dump(bundle, path)
    return path


@pytest.fixture()
def hermetic(monkeypatch, tmp_path):
    """Patch yfinance.download + hf_hub_download; return (download_calls, bundle_path)."""
    calls: list[str] = []

    def fake_download(ticker, period=None, interval=None, auto_adjust=None, progress=None, **kw):
        assert interval == "1m"
        calls.append(ticker)
        return _synthetic_ohlcv(ticker)

    bundle_path = _toy_model_bundle(tmp_path)

    def fake_hf_hub_download(repo_id, filename, **kw):
        assert repo_id == live.HF_MODEL_REPO and filename == "model.pkl"
        return str(bundle_path)

    monkeypatch.setattr("yfinance.download", fake_download)
    monkeypatch.setattr("huggingface_hub.hf_hub_download", fake_hf_hub_download)
    return calls, bundle_path


# ---- structure ----------------------------------------------------------------


def test_compute_signals_structure(hermetic):
    calls, _ = hermetic
    out = live.compute_signals("ES", days=7)
    assert calls == ["ES=F"]  # symbol mapped to the yfinance future
    assert set(out) == {
        "symbol",
        "yf_symbol",
        "fetched_at",
        "rows",
        "from",
        "to",
        "signals",
        "n_acted",
        "model_run_id",
    }
    assert out["symbol"] == "ES" and out["yf_symbol"] == "ES=F"
    assert out["model_run_id"] == "toy-run-0000"  # bundle run_id passthrough
    assert out["rows"] == N_DAYS * RTH_MINUTES
    # from/to bracket the synthetic frame and parse as datetimes
    assert pd.Timestamp(out["from"]) == pd.Timestamp("2026-12-15 09:30-05:00")
    assert pd.Timestamp(out["to"]) == pd.Timestamp("2026-12-17 15:59-05:00")  # 390 bars from 09:30
    pd.Timestamp(out["fetched_at"])

    sig = out["signals"]
    assert isinstance(sig, list) and len(sig) == live.MAX_SIGNALS  # 360 scored > 200 cap
    for s in sig:
        assert set(s) == {"time", "killzone", "direction", "p_raw", "p_cal", "tier", "acted"}
        assert s["killzone"] in {"SB_AM", "SB_PM"}  # London never scored
        assert isinstance(s["acted"], bool)
        assert isinstance(s["direction"], int)
        assert s["tier"] in {"A", "B", "C"}
        assert s["p_raw"] is None or isinstance(s["p_raw"], float)
        assert s["p_cal"] is None or isinstance(s["p_cal"], float)
        pd.Timestamp(s["time"])
    assert "SB_London" not in {s["killzone"] for s in sig}
    # most recent first
    times = [pd.Timestamp(s["time"]) for s in sig]
    assert times == sorted(times, reverse=True)
    # n_acted is an int consistent with the (capped) signals
    assert isinstance(out["n_acted"], int) and out["n_acted"] >= 0
    assert out["n_acted"] >= sum(s["acted"] for s in sig)


def test_symbol_mapping_spx(hermetic):
    calls, _ = hermetic
    out = live.compute_signals("SPX", days=3)
    assert calls == ["^GSPC"] and out["yf_symbol"] == "^GSPC" and out["symbol"] == "SPX"
    assert live.YF_SYMBOL_MAP == {
        "ES": "ES=F",
        "NQ": "NQ=F",
        "GC": "GC=F",
        "SI": "SI=F",
        "SPX": "^GSPC",
    }


# ---- error paths --------------------------------------------------------------


def test_yfinance_failure_returns_error_dict(monkeypatch, tmp_path):
    def boom(*a, **kw):
        raise RuntimeError("yahoo down")

    monkeypatch.setattr("yfinance.download", boom)
    bundle_path = _toy_model_bundle(tmp_path)
    monkeypatch.setattr("huggingface_hub.hf_hub_download", lambda *a, **kw: str(bundle_path))
    with pytest.raises(RuntimeError, match="yahoo down"):
        live.compute_signals("ES")
    payload = live.live_signals_payload("ES")  # web-handler wrapper: HTTP-200 error dict
    assert set(payload) == {"error"} and "yahoo down" in payload["error"]


def test_model_unavailable_returns_error_dict(monkeypatch, tmp_path):
    monkeypatch.setattr(
        "yfinance.download",
        lambda ticker, **kw: _synthetic_ohlcv(ticker),
    )

    def no_hf(*a, **kw):
        raise RuntimeError("hf unreachable")

    monkeypatch.setattr("huggingface_hub.hf_hub_download", no_hf)
    payload = live.live_signals_payload("ES")  # no /runs volume locally -> fallback misses
    assert "error" in payload and "model bundle unavailable" in payload["error"]
