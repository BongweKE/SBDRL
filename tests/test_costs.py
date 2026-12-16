"""Per-killzone cost model tests (W9-B, ROUND11 diagnosis item 2) — known values.

Covers ``sbdrl.eval.costs``: R size per killzone (median ATR at event time), the
spread -> cost_R conversion (``spread_pts / R_size``), the ``CostConfig`` defaults
(0.3 pt RTH, 1.5 pt at 03:00 SB_London), per-event costs in ``apply_cost_R`` /
``breakeven_cost_R`` / ``cost_sweep`` (grid = multiplier on the per-killzone base
cost), and the per-killzone breakdown rows of the sweep.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from sbdrl.config import CostConfig
from sbdrl.eval.costs import (
    DEFAULT_COST_GRID_R,
    ES_COST_MODEL_R,
    GATE_COST_R,
    apply_cost_R,
    blended_cost_R,
    breakeven_cost_R,
    cost_model_per_killzone,
    cost_R_map,
    cost_sweep,
    cost_sweep_with_ci,
    killzone_cost_series,
    r_size_per_killzone,
    spread_cost_R_per_killzone,
)


def _labels_frame() -> pd.DataFrame:
    """Label frame (index = event time) with a killzone column: 2 SB_AM events, 1 SB_London."""
    idx = pd.date_range("2024-01-02 15:00", periods=3, freq="h", tz="UTC")
    return pd.DataFrame(
        {
            "direction": [1, -1, 1],
            "label": [1, -1, 0],
            "ret_R": [2.0, -1.0, 0.0],
            "killzone": ["SB_AM", "SB_AM", "SB_London"],
        },
        index=idx,
    )


def _atr_at(labels: pd.DataFrame, values: list[float]) -> pd.Series:
    return pd.Series(values, index=labels.index, name="ATR")


# ---- R size per killzone ----------------------------------------------------


def test_r_size_per_killzone_median_atr_at_events():
    labels = _labels_frame()
    atr = _atr_at(labels, [2.0, 4.0, 1.0])  # median SB_AM = 3.0, SB_London = 1.0
    # extra bars in the ATR series must not matter (reindexed to event times)
    atr_full = pd.concat(
        [atr, pd.Series([99.0], index=pd.date_range("2024-01-03", periods=1, freq="h", tz="UTC"))]
    )
    out = r_size_per_killzone(labels, atr_full)
    assert out == {"SB_AM": pytest.approx(3.0), "SB_London": pytest.approx(1.0)}


def test_r_size_per_killzone_empty():
    assert r_size_per_killzone(pd.DataFrame(columns=["killzone"]), pd.Series(dtype=float)) == {}


# ---- spread -> cost_R --------------------------------------------------------


def test_spread_cost_R_per_killzone_scalar_and_mapping():
    r = {"SB_AM": 2.0, "SB_London": 1.0}
    # scalar spread: cost_R = spread / R
    assert spread_cost_R_per_killzone(r, 0.4) == {
        "SB_AM": pytest.approx(0.2),
        "SB_London": pytest.approx(0.4),
    }
    # per-killzone spread mapping (03:00 wider): 0.3 / 1.5
    out = spread_cost_R_per_killzone(r, {"SB_AM": 0.3, "SB_London": 1.5})
    assert out["SB_AM"] == pytest.approx(0.15)
    assert out["SB_London"] == pytest.approx(1.5)
    # zero R size -> NaN cost, not a crash
    assert np.isnan(spread_cost_R_per_killzone({"SB_X": 0.0}, 0.3)["SB_X"])


def test_cost_model_per_killzone_config_defaults():
    # CostConfig defaults: 0.3 pt RTH, 1.5 pt at SB_London (03:00); R size = median ATR
    labels = _labels_frame()
    atr = _atr_at(labels, [2.0, 4.0, 1.0])
    cm = cost_model_per_killzone(labels, atr)  # default CostConfig()
    assert set(cm) == {"SB_AM", "SB_London"}
    assert cm["SB_AM"]["r_size_pt"] == pytest.approx(3.0)
    assert cm["SB_AM"]["spread_pts"] == pytest.approx(0.3)  # RTH default
    assert cm["SB_AM"]["cost_R"] == pytest.approx(0.3 / 3.0)
    assert cm["SB_London"]["spread_pts"] == pytest.approx(1.5)  # 03:00 override
    assert cm["SB_London"]["cost_R"] == pytest.approx(1.5 / 1.0)
    # matches ROUND11 diagnosis §6 magnitudes: 0.3/2.43 ~ 0.12R at 10:00, 1.5/1.13 ~ 1.33R at 03:00
    cm2 = cost_model_per_killzone(
        _labels_frame().iloc[[2]], _atr_at(_labels_frame().iloc[[2]], [1.13]), CostConfig()
    )
    assert cm2["SB_London"]["cost_R"] == pytest.approx(1.5 / 1.13)


def test_cost_config_defaults():
    cfg = CostConfig()
    assert cfg.spread_pts == 0.3
    assert cfg.spread_pts_for("SB_London") == 1.5
    assert cfg.spread_pts_for("SB_AM") == 0.3
    assert cfg.spread_pts_for("SB_PM") == 0.3
    assert cfg.spread_pts_for("unknown") == 0.3


# ---- per-event cost vectors ---------------------------------------------------


def test_killzone_cost_series():
    idx = pd.date_range("2024-01-02", periods=3, freq="h", tz="UTC")
    kz = pd.Series(["SB_AM", "SB_London", "other"], index=idx)
    out = killzone_cost_series(kz, {"SB_AM": 0.1, "SB_London": 1.3}, default=0.05)
    assert out.tolist() == [pytest.approx(0.1), pytest.approx(1.3), pytest.approx(0.05)]
    assert out.index.equals(idx)


def test_apply_cost_R_cost_per_event():
    idx = pd.date_range("2024-01-02", periods=3, freq="h", tz="UTC")
    ret_R = pd.Series([2.0, -1.0, 2.0], index=idx)
    pos = pd.Series([1, -1, 0], index=idx)
    cpe = pd.Series([0.1, 1.0, 0.0], index=idx)
    strat = apply_cost_R(ret_R, pos, 0.0, dpos=pos.abs(), cost_per_event=cpe)
    assert np.allclose(strat.to_numpy(), [1.9, -2.0, 0.0])


def test_apply_cost_R_mapping_needs_killzone():
    idx = pd.date_range("2024-01-02", periods=2, freq="h", tz="UTC")
    ret_R = pd.Series([2.0, -1.0], index=idx)
    pos = pd.Series([1, 1], index=idx)
    with pytest.raises(ValueError):
        apply_cost_R(ret_R, pos, {"SB_AM": 0.1})  # mapping without killzone
    kz = pd.Series(["SB_AM", "SB_London"], index=idx)
    strat = apply_cost_R(ret_R, pos, {"SB_AM": 0.1, "SB_London": 1.0}, killzone=kz, dpos=pos.abs())
    assert np.allclose(strat.to_numpy(), [1.9, -2.0])


# ---- breakeven ---------------------------------------------------------------


def test_breakeven_cost_R_flat_and_multiplier():
    idx = pd.date_range("2024-01-02", periods=2, freq="h", tz="UTC")
    ret_R = pd.Series([2.0, -1.0], index=idx)
    pos = pd.Series([1, 1], index=idx)
    # flat: gross 1R over 2 units -> 0.5R
    assert breakeven_cost_R(ret_R, pos, dpos=pos.abs()) == pytest.approx(0.5)
    # per-event base vector [0.1, 1.0]: λ* = gross / Σ base*|Δpos| = 1 / 1.1
    cpe = pd.Series([0.1, 1.0], index=idx)
    assert breakeven_cost_R(ret_R, pos, dpos=pos.abs(), cost_per_event=cpe) == pytest.approx(
        1.0 / 1.1
    )


# ---- cost sweep ---------------------------------------------------------------


def test_default_grid_extends_to_1R_and_keeps_gate_entry():
    assert GATE_COST_R in DEFAULT_COST_GRID_R  # the eval gate reads the 0.1R row
    assert DEFAULT_COST_GRID_R[0] == 0.0 and DEFAULT_COST_GRID_R[-1] == 1.0


def test_cost_sweep_flat_unchanged():
    idx = pd.date_range("2024-01-02", periods=4, freq="h", tz="UTC")
    ret_R = pd.Series([2.0, -1.0, 2.0, -1.0], index=idx)
    pos = pd.Series([1, 1, -1, -1], index=idx)
    rows = cost_sweep(ret_R, pos, grid=(0.0, 0.5), dpos=pos.abs())
    assert [r["cost_R"] for r in rows] == [0.0, 0.5]
    assert rows[0]["cum_R"] == pytest.approx(2.0)  # gross
    assert rows[0]["breakeven_cost_R"] == pytest.approx(0.5)
    assert rows[1]["cum_R"] == pytest.approx(0.0)  # at breakeven
    assert all("per_killzone" not in r for r in rows)  # no killzone -> no breakdown


def test_cost_sweep_per_killzone_known_values():
    idx = pd.date_range("2024-01-02", periods=4, freq="h", tz="UTC")
    ret_R = pd.Series([2.0, -1.0, 2.0, -1.0], index=idx)
    pos = pd.Series([1, 1, -1, -1], index=idx)
    kz = pd.Series(["SB_AM", "SB_AM", "SB_London", "SB_London"], index=idx)
    cost_by_kz = {"SB_AM": 0.1, "SB_London": 1.0}
    # grid value c is a MULTIPLIER on the per-killzone base cost: c=1 -> realistic
    rows = cost_sweep(
        ret_R, pos, grid=(1.0,), dpos=pos.abs(), killzone=kz, cost_R_by_killzone=cost_by_kz
    )
    (row,) = rows
    assert row["cost_R"] == 1.0
    # per-event costs [0.1, 0.1, 1.0, 1.0] -> strat [1.9, -1.1, 1.0, -2.0]
    assert row["cum_R"] == pytest.approx(-0.2)
    assert row["expectancy_R"] == pytest.approx(-0.05)
    assert row["n_trades"] == 4
    # breakeven multiplier λ* = gross 2.0 / Σ base·|Δpos| (2.2) = 0.909...
    assert row["breakeven_cost_R"] == pytest.approx(2.0 / 2.2)
    # per-killzone breakdown
    pk = row["per_killzone"]
    assert set(pk) == {"SB_AM", "SB_London"}
    assert pk["SB_AM"]["n_trades"] == 2 and pk["SB_AM"]["expectancy_R"] == pytest.approx(0.4)
    assert pk["SB_AM"]["cum_R"] == pytest.approx(0.8)
    assert pk["SB_London"]["n_trades"] == 2 and pk["SB_London"]["expectancy_R"] == pytest.approx(
        -0.5
    )
    assert pk["SB_London"]["cum_R"] == pytest.approx(-1.0)
    # c=0 -> free (gross)
    rows0 = cost_sweep(
        ret_R, pos, grid=(0.0,), dpos=pos.abs(), killzone=kz, cost_R_by_killzone=cost_by_kz
    )
    assert rows0[0]["cum_R"] == pytest.approx(2.0)


def test_cost_sweep_per_killzone_requires_killzone():
    idx = pd.date_range("2024-01-02", periods=2, freq="h", tz="UTC")
    ret_R = pd.Series([2.0, -1.0], index=idx)
    pos = pd.Series([1, 1], index=idx)
    with pytest.raises(ValueError):
        cost_sweep(ret_R, pos, cost_R_by_killzone={"SB_AM": 0.1})


def test_cost_sweep_with_ci_per_killzone():
    idx = pd.date_range("2024-01-02", periods=8, freq="h", tz="UTC")
    ret_R = pd.Series([2.0, -1.0, 2.0, -1.0, 2.0, -1.0, 2.0, -1.0], index=idx)
    pos = pd.Series([1] * 8, index=idx)
    kz = pd.Series(["SB_AM", "SB_London"] * 4, index=idx)
    rows = cost_sweep_with_ci(
        ret_R,
        pos,
        grid=(1.0,),
        dpos=pos.abs(),
        killzone=kz,
        cost_R_by_killzone={"SB_AM": 0.1, "SB_London": 1.0},
        n_boot=200,
    )
    (row,) = rows
    assert row["cost_R"] == 1.0
    assert "expectancy_ci" in row and "expectancy_ci_lower" in row
    assert row["expectancy_ci_lower"] <= row["expectancy_R"] <= row["expectancy_ci_upper"]
    # SB_AM rows are the +2R wins (strat 1.9 after 0.1 cost), SB_London the -1R losses
    # (strat -2.0 after 1.0 cost)
    assert row["per_killzone"]["SB_AM"]["expectancy_R"] == pytest.approx(1.9)
    assert row["per_killzone"]["SB_London"]["expectancy_R"] == pytest.approx(-2.0)


def test_cost_sweep_cost_per_event_base():
    idx = pd.date_range("2024-01-02", periods=2, freq="h", tz="UTC")
    ret_R = pd.Series([2.0, -1.0], index=idx)
    pos = pd.Series([1, 1], index=idx)
    base = pd.Series([0.25, 0.25], index=idx)
    rows = cost_sweep(ret_R, pos, grid=(2.0,), dpos=pos.abs(), cost_per_event=base)
    # multiplier 2 on base 0.25 -> flat 0.5 per trade -> cum 0
    assert rows[0]["cum_R"] == pytest.approx(0.0)
    assert rows[0]["breakeven_cost_R"] == pytest.approx(
        1.0 / 0.5
    )  # gross 1 / Σ(0.25*1 *2)... = 2.0


# ---- ES futures realistic per-killzone cost model (ROUND12 / W11 gate v2) ------


def test_es_cost_model_R_round12_values():
    # ROUND12: measured by the W9 features run on ES 1-min (syncster @ eff0dac5) with the
    # default CostConfig spreads (0.3 pt RTH, 1.5 pt at 03:00 SB_London) against the ES
    # median ATR at event time (R size ~ 2.68 pt AM, 2.40 pt PM, 1.25 pt London)
    assert ES_COST_MODEL_R == {"SB_AM": 0.112, "SB_PM": 0.125, "SB_London": 1.2}
    assert all(v > 0 for v in ES_COST_MODEL_R.values())
    # provenance: spread_pts / cost_R == R size in points
    assert 0.3 / ES_COST_MODEL_R["SB_AM"] == pytest.approx(2.68, abs=0.01)
    assert 0.3 / ES_COST_MODEL_R["SB_PM"] == pytest.approx(2.40, abs=0.01)
    assert 1.5 / ES_COST_MODEL_R["SB_London"] == pytest.approx(1.25)


def test_cost_R_map_normalizes_both_forms():
    # features-run summary form: {kz: {"r_size_pt":…, "spread_pts":…, "cost_R": c}}
    summary_form = {
        kz: {"r_size_pt": 2.0, "spread_pts": c, "cost_R": c} for kz, c in ES_COST_MODEL_R.items()
    }
    assert cost_R_map(summary_form) == pytest.approx(ES_COST_MODEL_R)
    # plain map (e.g. a --costs JSON passed to scripts/eval_gate.py)
    assert cost_R_map(ES_COST_MODEL_R) == pytest.approx(ES_COST_MODEL_R)
    assert cost_R_map(None) == {}
    assert cost_R_map({"SB_X": {"cost_R": float("nan")}, "SB_AM": 0.112}) == {"SB_AM": 0.112}
    assert cost_R_map({"SB_AM": "nope"}) == {}


def test_blended_cost_R_known_values():
    # es-v1-w45 acted trades per killzone: AM 38, PM 23, London 24 (n=85)
    n = {"SB_AM": 38, "SB_PM": 23, "SB_London": 24}
    expect = (0.112 * 38 + 0.125 * 23 + 1.2 * 24) / 85
    got = blended_cost_R(ES_COST_MODEL_R, n)
    assert got == pytest.approx(expect)
    assert got == pytest.approx(0.4227, abs=1e-3)  # London's 1.2R dominates the blend
    # a partial cost model must not silently understate the pooled cost
    assert np.isnan(blended_cost_R({"SB_AM": 0.112}, n))
    assert np.isnan(blended_cost_R(ES_COST_MODEL_R, {}))
    # summary form works too
    summary_form = {kz: {"cost_R": c} for kz, c in ES_COST_MODEL_R.items()}
    assert blended_cost_R(summary_form, n) == pytest.approx(expect)


def test_cost_sweep_with_es_cost_model_per_kz_row():
    """cost_R=1.0 in the sweep = multiplier 1.0 on ES_COST_MODEL_R = the realistic
    per-killzone cost — the row gate v2 gates on (scripts/eval_gate.py --profile v2)."""
    idx = pd.date_range("2024-01-02", periods=3, freq="h", tz="UTC")
    ret_R = pd.Series([2.0, -1.0, 2.0], index=idx)
    pos = pd.Series([1, 1, 1], index=idx)
    kz = pd.Series(["SB_AM", "SB_PM", "SB_London"], index=idx)
    rows = cost_sweep(
        ret_R, pos, grid=(1.0,), dpos=pos.abs(), killzone=kz, cost_R_by_killzone=ES_COST_MODEL_R
    )
    (row,) = rows
    assert row["cost_R"] == 1.0
    # per-event costs [0.112, 0.125, 1.2] -> strat [1.888, -1.125, 0.8] -> cum 1.563
    assert row["cum_R"] == pytest.approx(2.0 - 0.112 - 1.0 - 0.125 + 2.0 - 1.2)
    assert row["expectancy_R"] == pytest.approx((1.888 - 1.125 + 0.8) / 3)
    pk = row["per_killzone"]
    assert pk["SB_AM"]["expectancy_R"] == pytest.approx(1.888)
    assert pk["SB_PM"]["expectancy_R"] == pytest.approx(-1.125)
    assert pk["SB_London"]["expectancy_R"] == pytest.approx(0.8)
    # breakeven multiplier λ* = gross 3.0 / Σ base·|Δpos| = 3.0 / 1.437
    assert row["breakeven_cost_R"] == pytest.approx(3.0 / (0.112 + 0.125 + 1.2))
    # c=0 stays free (gross)
    rows0 = cost_sweep(
        ret_R, pos, grid=(0.0,), dpos=pos.abs(), killzone=kz, cost_R_by_killzone=ES_COST_MODEL_R
    )
    assert rows0[0]["cum_R"] == pytest.approx(3.0)
