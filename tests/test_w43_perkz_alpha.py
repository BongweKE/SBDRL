"""W43 per-killzone conformal alpha (``--alpha-kz``) tests.

Covers:
- :func:`sbdrl.models.calibration.parse_alpha_kz` parsing + validation
  (unknown killzone -> error, alpha outside the open interval (0, 0.5) ->
  error, empty -> ``{}``).
- Default path unchanged: ``MondrianConformalAdvisor(alpha_kz={})`` produces
  byte-identical quantiles/sets to the pre-W43 advisor (no ``alpha_kz``).
- Per-kz override: ``alpha_kz={"SB_PM": ...}`` changes ONLY that group's
  quantile; the effective alpha is ``max(alpha_kz[g] - margin, ALPHA_EFF_MIN)``.
- Conformal monotonicity on a synthetic calibration set: a LARGER alpha gives
  a SMALLER q_hat (lower coverage target) hence NARROWER class sets and MORE
  singleton {win} acts — i.e. alpha 0.15 acts at least as often as 0.10 on the
  same rows (the PM power-wall lever: wider acting, not wider sets — in score
  space the accepted region {s <= q_hat} shrinks with alpha).
- train.py plumbing: ``tune_act_rule(alpha_kz=...)`` records the override and
  the per-killzone effective alpha; invalid input raises.
"""

from __future__ import annotations

import numpy as np
import pytest

from sbdrl.models.calibration import (
    ALPHA_EFF_MIN,
    MondrianConformalAdvisor,
    parse_alpha_kz,
    proba3,
)
from sbdrl.models.calibration import predict_set as conformal_predict_set
from sbdrl.train import act_rule, tune_act_rule

# ---- parse_alpha_kz ---------------------------------------------------------


def test_parse_alpha_kz_valid_string():
    assert parse_alpha_kz("SB_PM=0.15,SB_AM=0.10") == {"SB_PM": 0.15, "SB_AM": 0.10}
    assert parse_alpha_kz(" SB_PM = 0.2 ") == {"SB_PM": 0.2}
    assert parse_alpha_kz("SB_London=0.49") == {"SB_London": 0.49}


def test_parse_alpha_kz_empty_is_default():
    assert parse_alpha_kz(None) == {}
    assert parse_alpha_kz("") == {}
    assert parse_alpha_kz("   ") == {}
    assert parse_alpha_kz({}) == {}


def test_parse_alpha_kz_dict_input_validated():
    assert parse_alpha_kz({"SB_PM": 0.15}) == {"SB_PM": 0.15}


@pytest.mark.parametrize("bad", ["SB_PM", "SB_PM=", "SB_PM=abc", "PM=0.15", "0.15"])
def test_parse_alpha_kz_malformed(bad):
    with pytest.raises(ValueError):
        parse_alpha_kz(bad)


@pytest.mark.parametrize("bad_kz", ["SB_east", "PM", "sb_pm", "SB_PM2"])
def test_parse_alpha_kz_unknown_killzone_errors(bad_kz):
    with pytest.raises(ValueError, match="unknown killzone"):
        parse_alpha_kz(f"{bad_kz}=0.15")


@pytest.mark.parametrize("bad_alpha", ["0", "0.0", "-0.1", "0.5", "0.7", "1.0"])
def test_parse_alpha_kz_alpha_out_of_open_interval_errors(bad_alpha):
    with pytest.raises(ValueError, match="alpha"):
        parse_alpha_kz(f"SB_PM={bad_alpha}")


def test_parse_alpha_kz_wrong_type():
    with pytest.raises(ValueError):
        parse_alpha_kz(0.15)  # type: ignore[arg-type]


# ---- Mondrian default path byte-identical -----------------------------------


def _synthetic(n_per_group: int = 200, seed: int = 0):
    rng = np.random.default_rng(seed)
    groups = np.array(["SB_AM"] * n_per_group + ["SB_PM"] * n_per_group)
    p_am = rng.uniform(0.35, 0.9, n_per_group)  # AM: higher win rate
    p_pm = rng.uniform(0.2, 0.6, n_per_group)  # PM: lower win rate
    p = np.concatenate([p_am, p_pm])
    y = np.concatenate(
        [rng.random(n_per_group) < p_am, rng.random(n_per_group) < p_pm]
    ).astype(int)
    y3 = np.where(y == 1, 1, -1)
    return proba3(p), y3, groups


def test_default_alpha_kz_byte_identical():
    p3, y3, groups = _synthetic()
    old = MondrianConformalAdvisor(alpha=0.10, alpha_margin=0.12).fit(p3, y3, groups)
    new = MondrianConformalAdvisor(alpha=0.10, alpha_margin=0.12, alpha_kz={}).fit(
        p3, y3, groups
    )
    assert new.alpha_kz == {}
    assert old.alpha_eff == new.alpha_eff
    assert old.n_cal == new.n_cal
    for g in old.advisors:
        assert old.advisors[g].q_hat == new.advisors[g].q_hat
    assert old.default.q_hat == new.default.q_hat
    assert np.array_equal(
        conformal_predict_set(old, p3, groups), conformal_predict_set(new, p3, groups)
    )


# ---- per-kz override + monotonicity -----------------------------------------


def test_alpha_kz_overrides_only_named_group():
    p3, y3, groups = _synthetic()
    base = MondrianConformalAdvisor(alpha=0.10, alpha_margin=0.12).fit(p3, y3, groups)
    ov = MondrianConformalAdvisor(alpha=0.10, alpha_margin=0.12, alpha_kz={"SB_PM": 0.15}).fit(
        p3, y3, groups
    )
    # AM untouched (same base alpha 0.10 -> same effective alpha and quantile)
    assert ov.alpha_eff["SB_AM"] == base.alpha_eff["SB_AM"]
    assert ov.advisors["SB_AM"].q_hat == base.advisors["SB_AM"].q_hat
    # PM uses base 0.15 -> alpha_eff = max(0.15 - 0.12, ALPHA_EFF_MIN) = 0.03
    assert ov.alpha_eff["SB_PM"] == pytest.approx(max(0.15 - 0.12, ALPHA_EFF_MIN))
    assert base.alpha_eff["SB_PM"] == pytest.approx(max(0.10 - 0.12, ALPHA_EFF_MIN))
    # default (pooled fallback) untouched
    assert ov.alpha_eff["default"] == base.alpha_eff["default"]


def test_alpha_kz_margin_floor_applies():
    p3, y3, groups = _synthetic()
    # alpha_kz 0.10 with margin 0.12 floors at ALPHA_EFF_MIN exactly like the global path
    ov = MondrianConformalAdvisor(alpha=0.05, alpha_margin=0.12, alpha_kz={"SB_PM": 0.10}).fit(
        p3, y3, groups
    )
    assert ov.alpha_eff["SB_PM"] == pytest.approx(ALPHA_EFF_MIN)


def test_alpha_kz_invalid_in_constructor():
    with pytest.raises(ValueError):
        MondrianConformalAdvisor(alpha=0.10, alpha_kz={"SB_PM": 0.5})
    with pytest.raises(ValueError):
        MondrianConformalAdvisor(alpha=0.10, alpha_kz={"SB_PM": 0.0})


def test_larger_alpha_narrower_sets_more_acts():
    # Synthetic conformal check (task: SB_PM alpha 0.15 vs 0.10). Standard
    # conformal semantics: q_hat = ceil((n+1)(1-alpha))-th smallest score, set
    # = {c: p_c >= 1 - q_hat}. A LARGER alpha -> SMALLER q_hat -> HIGHER
    # inclusion threshold -> NARROWER sets -> more singleton {win} acts (the
    # PM power lever). Assert the monotonicity in both quantile and set space.
    p3, y3, groups = _synthetic(n_per_group=400, seed=7)
    pm = groups == "SB_PM"
    a10 = MondrianConformalAdvisor(alpha=0.10, alpha_margin=0.0).fit(p3, y3, groups)
    a15 = MondrianConformalAdvisor(alpha=0.15, alpha_margin=0.0).fit(p3, y3, groups)
    q10 = a10.advisors["SB_PM"].q_hat
    q15 = a15.advisors["SB_PM"].q_hat
    assert q15 <= q10  # larger miscoverage -> smaller accepted score region
    s10 = conformal_predict_set(a10, p3[pm], groups[pm])
    s15 = conformal_predict_set(a15, p3[pm], groups[pm])
    # every 0.15-set is a subset of the 0.10-set (narrower), and strictly
    # smaller on average on this synthetic draw
    assert np.all(s15 <= s10)
    assert s15.sum() < s10.sum()
    # more singleton acts at the larger alpha (wider acting, the point of the lever)
    p_pm = p3[pm, 2]
    act10 = act_rule(s10, p_pm, 0.5)
    act15 = act_rule(s15, p_pm, 0.5)
    assert act15.sum() >= act10.sum()


def test_per_kz_alpha_changes_pm_sets_not_am_sets():
    p3, y3, groups = _synthetic()
    base = MondrianConformalAdvisor(alpha=0.10, alpha_margin=0.12).fit(p3, y3, groups)
    ov = MondrianConformalAdvisor(alpha=0.10, alpha_margin=0.12, alpha_kz={"SB_PM": 0.15}).fit(
        p3, y3, groups
    )
    sb = conformal_predict_set(base, p3, groups)
    so = conformal_predict_set(ov, p3, groups)
    am = groups == "SB_AM"
    pm = groups == "SB_PM"
    assert np.array_equal(sb[am], so[am])  # AM sets identical
    assert not np.array_equal(sb[pm], so[pm])  # PM sets changed


# ---- train.py plumbing ------------------------------------------------------


def _val_tail(n=300, seed=1):
    rng = np.random.default_rng(seed)
    groups = np.array(["SB_AM"] * (n // 2) + ["SB_PM"] * (n // 2))
    p = rng.uniform(0.3, 0.8, n)
    y = (rng.random(n) < p).astype(int)
    ret = np.where(y == 1, 2.0, -1.0) + rng.normal(0, 0.05, n)
    return p, y, ret, groups


def test_tune_act_rule_records_alpha_kz():
    p, y, ret, groups = _val_tail()
    out = tune_act_rule(
        p,
        y,
        ret,
        cost=0.0001,
        alpha_grid=(0.05, 0.10, 0.15, 0.20),
        p_thresh_grid=(0.5,),
        flat_mass=0.0,
        min_act_rate=0.0,
        coverage_band=(0.0, 1.0),  # permissive: pure plumbing test
        groups=groups,
        alpha_margin=0.12,
        alpha_kz="SB_PM=0.15",
    )
    assert out["alpha_kz"] == {"SB_PM": 0.15}
    conf = out["conformal"]
    assert isinstance(conf, MondrianConformalAdvisor)
    assert conf.alpha_kz == {"SB_PM": 0.15}
    assert out["alpha_eff_per_killzone"]["SB_PM"] == pytest.approx(max(0.15 - 0.12, ALPHA_EFF_MIN))
    assert out["alpha_eff_per_killzone"]["SB_AM"] == pytest.approx(max(out["alpha"] - 0.12, ALPHA_EFF_MIN))


def test_tune_act_rule_alpha_kz_default_empty():
    p, y, ret, groups = _val_tail()
    out = tune_act_rule(
        p,
        y,
        ret,
        cost=0.0001,
        alpha_grid=(0.10,),
        p_thresh_grid=(0.5,),
        flat_mass=0.0,
        min_act_rate=0.0,
        coverage_band=(0.0, 1.0),
        groups=groups,
        alpha_margin=0.12,
    )
    assert out["alpha_kz"] == {}
    conf = out["conformal"]
    assert conf.alpha_kz == {}


@pytest.mark.parametrize("bad", ["SB_NOPE=0.15", "SB_PM=0.9", "SB_PM=0"])
def test_tune_act_rule_alpha_kz_invalid_raises(bad):
    p, y, ret, groups = _val_tail()
    with pytest.raises(ValueError):
        tune_act_rule(
            p,
            y,
            ret,
            cost=0.0001,
            alpha_grid=(0.10,),
            p_thresh_grid=(0.5,),
            flat_mass=0.0,
            min_act_rate=0.0,
            coverage_band=(0.0, 1.0),
            groups=groups,
            alpha_kz=bad,
        )
