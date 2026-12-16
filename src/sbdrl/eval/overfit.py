"""Anti-overfitting statistics: CPCV -> PBO and the corrected (deflated) Sharpe ratio.

References: Bailey, Borwein, López de Prado & Zhu, "The Probability of Backtest
Overfitting" (PBO via combinatorial-purged cross-validation, CPCV) and Bailey &
López de Prado, "The Deflated Sharpe Ratio" (DSR, SSRN 2460551). ROUND5 council
P1 (docs/council/ROUND5_COUNCIL.md) requires both to be computed for real — the
week-3 run never computed PBO and its DSR≈1.0 was a sqrt(n) double-count artifact
(REVIEW_2026-03-30_model-eval.md F6).

Definitions used here (documented in docs/evaluation.md):

- **Per-observation Sharpe** ``sr = mean(r)/std(r)`` with NO ``sqrt(n)`` scaling.
  The variance of the Sharpe estimator already carries the ``1/n`` term, so
  pre-scaling by ``sqrt(n)`` and then dividing by ``n`` again double-counts it
  (that is exactly the legacy artifact in ``metrics.deflated_sharpe``).
- **CPCV**: the time-ordered WFO blocks (folds) are partitioned into IS / OOS by
  randomly choosing ``n_test_blocks`` of ``n_blocks`` blocks as OOS; blocks within
  ``embargo_blocks`` (in block-index space, i.e. time-adjacent) of any OOS block
  are purged from IS. ``N`` random configurations are drawn (seeded, deduplicated,
  capped at C(n_blocks, k)).
- **PBO** = fraction of configurations in which the IS-best strategy's OOS Sharpe
  is below the reference (standard choice: SR* = 0, i.e. "OOS Sharpe < 0").
  With a single strategy this reduces to the fraction of partitions with OOS
  Sharpe < reference. Also reported: median OOS Sharpe, N configs actually used.
- **Corrected DSR** = P(true SR > 0 | N independent trials selected the best):
  ``Var[SR] = var_sr * (1 - skew*SR + (kurt-1)/4 * SR^2) / n`` (kurt = Pearson),
  ``SR* = sqrt(Var) * [(1-gamma) * Phi^-1(1-1/N) + gamma * Phi^-1(1-1/(N*e))]``
  with ``gamma`` the Euler–Mascheroni constant, ``DSR = Phi((SR - SR*) / sqrt(Var))``.
  It is computed on the single pooled OOS return series (not per overlapping fold)
  and per killzone; ``n_trials`` must be the number of strategy configurations
  actually searched (logged in the run artifact), NOT the number of overlapping
  WFO folds.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
from scipy.stats import kurtosis as _scipy_kurtosis
from scipy.stats import norm
from scipy.stats import skew as _scipy_skew

EULER_GAMMA = 0.5772156649015329  # Euler–Mascheroni constant used in the DSR benchmark


def sharpe_per_obs(returns: np.ndarray) -> float:
    """Per-observation Sharpe mean/std (ddof=1), NO sqrt(n) scaling.

    Degenerate cases: <2 obs or zero variance -> 0.0 if mean==0 else +/-inf.
    """
    r = np.asarray(returns, dtype=float).ravel()
    r = r[~np.isnan(r)]
    if r.size < 2:
        return 0.0
    sd = float(r.std(ddof=1))
    mu = float(r.mean())
    if sd == 0.0:
        return 0.0 if mu == 0.0 else math.copysign(math.inf, mu)
    return mu / sd


def cpcv_partitions(
    n_blocks: int,
    n_test_blocks: int,
    n_configs: int,
    embargo_blocks: int = 1,
    seed: int = 42,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Random combinatorial purged partitions of ``n_blocks`` time-ordered blocks.

    Returns a list of ``(is_idx, oos_idx)`` index arrays. Each partition chooses
    ``n_test_blocks`` distinct blocks as OOS; IS = all remaining blocks except
    those within ``embargo_blocks`` (block-index distance) of any OOS block.
    Partitions are deduplicated and capped at C(n_blocks, n_test_blocks).
    """
    if n_blocks < 2:
        raise ValueError("need at least 2 blocks for CPCV")
    k = int(n_test_blocks)
    if k < 1 or k >= n_blocks:
        raise ValueError(f"n_test_blocks={k} out of range for n_blocks={n_blocks}")
    # keep at least one IS block after purging the embargo around OOS blocks
    max_k = n_blocks - (2 * embargo_blocks + 1)
    if max_k >= 1:
        k = min(k, max_k)
    max_combos = math.comb(n_blocks, k)
    n_configs = min(int(n_configs), max_combos)
    rng = np.random.default_rng(seed)
    seen: set[tuple[int, ...]] = set()
    parts: list[tuple[np.ndarray, np.ndarray]] = []
    attempts = 0
    max_attempts = max(100, n_configs * 50)
    while len(parts) < n_configs and attempts < max_attempts:
        attempts += 1
        oos = np.sort(rng.choice(n_blocks, size=k, replace=False))
        key = tuple(int(b) for b in oos)
        if key in seen:
            continue
        seen.add(key)
        is_mask = np.ones(n_blocks, dtype=bool)
        is_mask[oos] = False
        for b in oos:
            lo = max(0, int(b) - embargo_blocks)
            hi = min(n_blocks, int(b) + embargo_blocks + 1)
            is_mask[lo:hi] = False
        is_idx = np.where(is_mask)[0]
        if is_idx.size == 0:
            continue
        parts.append((is_idx, oos))
    return parts


@dataclass(frozen=True)
class PBOResult:
    """Result of CPCV -> PBO.

    ``pbo`` = fraction of configurations where the IS-best strategy's OOS Sharpe
    is below ``reference_sharpe`` (standard reference = 0). ``n_configs`` is the
    number of configurations actually evaluated (<= requested, <= C(n,k)).
    """

    pbo: float
    n_configs: int
    n_test_blocks: int
    embargo_blocks: int
    reference_sharpe: float
    n_strategies: int
    is_sharpe_best: np.ndarray = field(repr=False)
    oos_sharpe_best: np.ndarray = field(repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "is_sharpe_best", np.asarray(self.is_sharpe_best, dtype=float))
        object.__setattr__(self, "oos_sharpe_best", np.asarray(self.oos_sharpe_best, dtype=float))

    def __float__(self) -> float:
        return float(self.pbo)

    @property
    def oos_sharpe_median(self) -> float:
        if self.oos_sharpe_best.size == 0:
            return float("nan")
        return float(np.median(self.oos_sharpe_best))

    def as_dict(self) -> dict:
        return {
            "pbo": float(self.pbo),
            "n_configs": int(self.n_configs),
            "n_test_blocks": int(self.n_test_blocks),
            "embargo_blocks": int(self.embargo_blocks),
            "reference_sharpe": float(self.reference_sharpe),
            "n_strategies": int(self.n_strategies),
            "oos_sharpe_median": self.oos_sharpe_median,
            "is_sharpe_best": self.is_sharpe_best.tolist(),
            "oos_sharpe_best": self.oos_sharpe_best.tolist(),
        }


def _as_block_series(block_returns: Sequence[Sequence[float]]) -> list[np.ndarray]:
    blocks = [np.asarray(b, dtype=float).ravel() for b in block_returns]
    blocks = [b for b in blocks if b.size > 0 and not np.all(np.isnan(b))]
    if len(blocks) < 2:
        raise ValueError("pbo_from_returns needs >= 2 non-empty block return series")
    return blocks


def pbo_from_returns(
    block_returns: Sequence[Sequence[float]] | Mapping[str, Sequence[Sequence[float]]],
    n_configs: int = 1000,
    n_test_blocks: int | None = None,
    embargo_blocks: int = 1,
    seed: int = 42,
    reference: float = 0.0,
) -> PBOResult:
    """Probability of Backtest Overfitting via combinatorial-purged CV (CPCV).

    Parameters
    ----------
    block_returns:
        Either a sequence of per-block (per-WFO-fold) OOS return series for a
        single strategy, or a mapping ``{strategy_name: [block series, ...]}`` for
        several strategies/configurations. Blocks must be time-ordered.
    n_configs:
        Number of random CPCV configurations to draw (capped at C(n_blocks, k)).
    n_test_blocks:
        Number of blocks per OOS set (default ``max(2, n_blocks // 4)``, clamped so
        at least one IS block survives the embargo).
    embargo_blocks:
        Purge from IS any block within this many block-indices of an OOS block
        (time-adjacent folds; corresponds to the label-horizon embargo in bars).
    seed:
        Seed for the RNG (reproducible).
    reference:
        Reference Sharpe for the PBO count. Standard definition (Bailey et al.):
        the IS-best strategy is overfit if its OOS Sharpe < 0, so default 0.0.

    Returns
    -------
    PBOResult with ``pbo``, ``n_configs`` (actually used), the per-config IS/OOS
    Sharpe of the IS-best strategy, and the median OOS Sharpe.
    """
    if isinstance(block_returns, Mapping):
        strategies: dict[str, list[np.ndarray]] = {
            name: _as_block_series(blocks) for name, blocks in block_returns.items()
        }
    else:
        strategies = {"strategy": _as_block_series(block_returns)}
    if not strategies:
        raise ValueError("no strategies given")
    n_blocks = len(next(iter(strategies.values())))
    for name, blocks in strategies.items():
        if len(blocks) != n_blocks:
            raise ValueError(f"strategy {name!r} has {len(blocks)} blocks, expected {n_blocks}")
    k = n_test_blocks if n_test_blocks is not None else max(2, n_blocks // 4)
    parts = cpcv_partitions(n_blocks, k, n_configs, embargo_blocks=embargo_blocks, seed=seed)
    if not parts:
        raise ValueError("no CPCV partitions could be constructed")
    is_best: list[float] = []
    oos_best: list[float] = []
    for is_idx, oos_idx in parts:
        is_sr = []
        oos_sr = []
        for blocks in strategies.values():
            is_ret = np.concatenate([blocks[i] for i in is_idx])
            oos_ret = np.concatenate([blocks[i] for i in oos_idx])
            is_sr.append(sharpe_per_obs(is_ret))
            oos_sr.append(sharpe_per_obs(oos_ret))
        best = int(np.argmax(is_sr))  # IS-best strategy in this configuration
        is_best.append(is_sr[best])
        oos_best.append(oos_sr[best])
    oos_arr = np.asarray(oos_best, dtype=float)
    # configurations where the IS-best strategy fails OOS below the reference
    pbo = float(np.mean(oos_arr < reference)) if oos_arr.size else float("nan")
    return PBOResult(
        pbo=pbo,
        n_configs=len(parts),
        n_test_blocks=int(parts[0][1].size),
        embargo_blocks=int(embargo_blocks),
        reference_sharpe=float(reference),
        n_strategies=len(strategies),
        is_sharpe_best=np.asarray(is_best, dtype=float),
        oos_sharpe_best=oos_arr,
    )


def deflated_sharpe_corrected(
    returns: Sequence[float] | None = None,
    *,
    n_trials: int = 1,
    var_sr: float = 1.0,
    sr: float | None = None,
    n_obs: int | None = None,
    skew: float | None = None,
    kurt: float | None = None,
) -> dict:
    """Corrected Deflated Sharpe Ratio (Bailey & López de Prado), no sqrt(n) double count.

    Either pass raw ``returns`` (moments computed empirically) or precomputed
    ``sr`` (per-observation mean/std — NOT mean/std*sqrt(n)), ``n_obs``, ``skew``,
    ``kurt`` (Pearson; normal = 3).

    Returns a dict with ``dsr`` = Phi((SR - SR*)/sqrt(Var[SR])), the benchmark
    ``sr_star``, ``var_sr_hat``, and the inputs, so run artifacts can log all of it.
    """
    if returns is not None:
        r = np.asarray(returns, dtype=float).ravel()
        r = r[~np.isnan(r)]
        if r.size < 2:
            raise ValueError("need >= 2 return observations for DSR")
        n_obs = int(r.size)
        sr = sharpe_per_obs(r)
        skew = float(_scipy_skew(r)) if skew is None else float(skew)
        kurt = float(_scipy_kurtosis(r) + 3.0) if kurt is None else float(kurt)  # Fisher -> Pearson
    else:
        if sr is None or n_obs is None:
            raise ValueError("pass either `returns` or both `sr` and `n_obs`")
        n_obs = int(n_obs)
        sr = float(sr)
        skew = 0.0 if skew is None else float(skew)
        kurt = 3.0 if kurt is None else float(kurt)
    n_trials = max(int(n_trials), 1)
    if n_obs < 2:
        raise ValueError("need n_obs >= 2")
    # variance of the Sharpe estimator — the ONLY place n enters (no sqrt(n) pre-scale)
    var_hat = var_sr * (1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr**2) / n_obs
    if var_hat <= 0:
        return {
            "dsr": 0.0,
            "sr": sr,
            "n_obs": n_obs,
            "n_trials": n_trials,
            "skew": skew,
            "kurt": kurt,
            "var_sr_hat": float(var_hat),
            "sr_star": float("nan"),
        }
    sd = math.sqrt(var_hat)
    if n_trials == 1:
        sr_star = 0.0
    else:
        sr_star = sd * (
            (1.0 - EULER_GAMMA) * norm.ppf(1.0 - 1.0 / n_trials)
            + EULER_GAMMA * norm.ppf(1.0 - 1.0 / (n_trials * math.e))
        )
    dsr = float(norm.cdf((sr - sr_star) / sd))
    return {
        "dsr": dsr,
        "sr": float(sr),
        "n_obs": n_obs,
        "n_trials": n_trials,
        "skew": skew,
        "kurt": kurt,
        "var_sr_hat": float(var_hat),
        "sr_star": float(sr_star),
    }


def dsr_per_group(
    returns_by_group: Mapping[str, Sequence[float]],
    n_trials: int = 1,
    var_sr: float = 1.0,
) -> dict[str, dict]:
    """Corrected DSR per group (e.g. per killzone) on each group's pooled OOS series."""
    return {
        name: deflated_sharpe_corrected(returns=r, n_trials=n_trials, var_sr=var_sr)
        for name, r in returns_by_group.items()
    }
