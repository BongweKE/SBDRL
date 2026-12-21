"""W46 ``hmm_`` feature group: 2-3 state Gaussian HMM regime probabilities (lit-dl-drl
DO-NEXT: **regime as input, never a hard filter** — the HMM never gates events, it only
feeds soft features to the GBM).

Columns (prefix ``hmm_``, registered in ``FEATURE_GROUPS`` and ablatable train-side with
``--extra-drop-cols hmm_``):

- ``hmm_state0..K-1`` — forward-filtered posterior ``P(state | returns up to t)`` of the
  last COMPLETED 1h bar, broadcast (ffill) onto the 1m grid. States are canonically
  ordered by mean return ascending per fit (:class:`sbdrl.models.hmm.GaussianHMM`).
- ``hmm_regime`` — argmax posterior (the most likely state at t).
- ``hmm_vol_state`` — the state with the highest emission variance of the active fit
  (the high-volatility regime id).

Causality (ADR-0009, enforced by the future-mutation test in
``tests/test_w46_hmm_bag.py``): parameters are fit on a rolling ``window_days`` window of
1h log returns that ENDS STRICTLY BEFORE the current refit day (refit every
``refit_every_days`` trading days); the per-bar filter consumes returns up to t only; a
1h bar's posterior becomes visible to 1m bars only after that 1h bar has closed
(``shift(1)`` at the 1h grid). No bar > t ever contributes.

Zero-NaN policy: 1m bars before the first possible refit (fewer than
``min_history_days`` of history) get the uniform fallback ``1/K`` / ``hmm_regime=0`` /
``hmm_vol_state=0`` — finite everywhere, and distinguishable from a real fit by the
uniform block.

Two entry points:
- :func:`add_hmm_features` — used by ``pipeline.build_features`` when
  ``FeatureConfig.enable_hmm_features`` is on (bakes the group into the features
  parquet) AND by ``train.load_event_dataset`` when ``--hmm-regimes K`` is passed to the
  Modal train job (computes the SAME group on the fly from the features parquet's
  ``Close`` column, so no pool rebuild is needed). Pooled frames (with a ``symbol``
  column) are computed per symbol — regimes are per-instrument, never pooled across
  symbols.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from sbdrl.models.hmm import rolling_hmm_posteriors

HMM_GROUP = "hmm_"
DEFAULT_HMM_STATES = 3


def hmm_feature_columns(n_states: int = DEFAULT_HMM_STATES) -> tuple[str, ...]:
    """``hmm_state0..K-1`` + ``hmm_regime`` + ``hmm_vol_state``."""
    if not (2 <= int(n_states) <= 6):
        raise ValueError(f"n_states must be in 2..6, got {n_states!r}")
    return tuple(f"hmm_state{j}" for j in range(int(n_states))) + ("hmm_regime", "hmm_vol_state")


HMM_FEATURE_COLUMNS: tuple[str, ...] = hmm_feature_columns(DEFAULT_HMM_STATES)


def _hmm_on_bars(index: pd.DatetimeIndex, close: np.ndarray, n_states: int, kw: dict) -> np.ndarray:
    frame = rolling_hmm_posteriors(index, close, n_states=n_states, **kw)
    return frame.to_numpy(dtype=float)


def add_hmm_features(
    df: pd.DataFrame,
    *,
    n_states: int = DEFAULT_HMM_STATES,
    window_days: int = 60,
    refit_every_days: int = 7,
    min_history_days: int = 20,
) -> pd.DataFrame:
    """Return ONLY the ``hmm_`` columns, same row order/index as ``df`` (zero-NaN).

    Requires a ``Close`` column and a UTC(or tz-aware) DatetimeIndex of 1m bars.
    Pooled frames (``symbol`` column present, ADR-0014) are computed PER SYMBOL
    (groupby positions, scattered back in the original row order — the pooled index has
    duplicate timestamps across symbols, so label-based assignment is invalid).
    """
    if "Close" not in df.columns:
        raise ValueError("add_hmm_features needs a 'Close' column")
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError(f"add_hmm_features needs a DatetimeIndex, got {type(df.index).__name__}")
    n_states = int(n_states)
    cols = hmm_feature_columns(n_states)
    out = pd.DataFrame(np.nan, index=df.index, columns=list(cols), dtype=float)
    kw = dict(
        window_days=int(window_days),
        refit_every_days=int(refit_every_days),
        min_history_days=int(min_history_days),
    )
    close_all = df["Close"].to_numpy(dtype=float)
    if "symbol" in df.columns:
        for _sym, pos in df.groupby("symbol", sort=False).indices.items():
            pos = np.asarray(pos)
            order = np.argsort(df.index[pos], kind="stable")  # chronological within symbol
            pos_sorted = pos[order]
            vals = _hmm_on_bars(df.index[pos_sorted], close_all[pos_sorted], n_states, kw)
            out.iloc[pos[order]] = vals  # scatter back in chronological order
    else:
        order = np.argsort(df.index, kind="stable")
        vals = _hmm_on_bars(df.index[order], close_all[order], n_states, kw)
        out.iloc[order] = vals
    if not np.isfinite(out.to_numpy(dtype=float)).all():
        raise ValueError("zero-NaN policy violated: non-finite hmm_ values")
    return out
