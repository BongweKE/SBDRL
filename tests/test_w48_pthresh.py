"""W48 per-killzone act threshold (``--p-thresh-kz "SB_PM=0.70"``) tests.

Covers (W47-diag D1b: PM acts below p_cal ~0.7 are significantly negative):
- :func:`sbdrl.models.calibration.parse_p_thresh_kz` parsing + validation
  (unknown killzone -> error, p_thresh outside the open interval (0, 1) ->
  error, empty -> ``{}``). The parser is the generic
  :func:`sbdrl.models.calibration._parse_kz_float_map` shared with W43
  ``parse_alpha_kz`` (which keeps its own validation semantics).
- :func:`sbdrl.train.p_thresh_per_event`: ``{}`` returns the SCALAR p_thresh
  (byte-identical pre-W48 act rule); a non-empty map returns the per-event
  array ``p_thresh_kz.get(kz, p_thresh)``.
- :func:`sbdrl.train.act_rule` with a per-event threshold array applies the
  per-killzone threshold correctly; with ``p_thresh_kz={}`` the act flags are
  byte-identical to the scalar call.
- train.py plumbing: ``tune_act_rule(p_thresh_kz=...)`` records the override
  and validates it; ``_tuned_act`` applies it in threshold mode and stays
  byte-identical when empty.
- advisor passthrough: ``load_run_advice`` / ``advise_bars`` apply the same
  per-killzone threshold (provenance + tiers), and default (no override) is
  unchanged.
- No lookahead: the per-event threshold depends ONLY on the event's killzone
  (an entry-time column) — permuting the label/return columns leaves the act
  flags unchanged.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sbdrl.advisor import advise_bars, load_run_advice
from sbdrl.models.calibration import ConformalAdvisor, parse_alpha_kz, parse_p_thresh_kz, proba3
from sbdrl.models.calibration import predict_set as conformal_predict_set  # noqa: F401
from sbdrl.train import _tuned_act, act_rule, p_thresh_per_event, tune_act_rule

# ---- parse_p_thresh_kz ------------------------------------------------------


def test_parse_p_thresh_kz_valid_string():
    assert parse_p_thresh_kz("SB_PM=0.70") == {"SB_PM": 0.70}
    assert parse_p_thresh_kz("SB_PM=0.70,SB_AM=0.65") == {"SB_PM": 0.7, "SB_AM": 0.65}
    assert parse_p_thresh_kz(" SB_PM = 0.8 ") == {"SB_PM": 0.8}
    assert parse_p_thresh_kz({"SB_PM": 0.7}) == {"SB_PM": 0.7}


def test_parse_p_thresh_kz_empty_is_default():
    assert parse_p_thresh_kz(None) == {}
    assert parse_p_thresh_kz("") == {}
    assert parse_p_thresh_kz("   ") == {}
    assert parse_p_thresh_kz({}) == {}


@pytest.mark.parametrize("bad", ["SB_PM", "SB_PM=", "SB_PM=abc", "PM=0.7", "0.7"])
def test_parse_p_thresh_kz_malformed(bad):
    with pytest.raises(ValueError):
        parse_p_thresh_kz(bad)


@pytest.mark.parametrize("bad_kz", ["SB_east", "PM", "sb_pm", "SB_PM2"])
def test_parse_p_thresh_kz_unknown_killzone_errors(bad_kz):
    with pytest.raises(ValueError, match="unknown killzone"):
        parse_p_thresh_kz(f"{bad_kz}=0.70")


@pytest.mark.parametrize("bad_p", ["0", "0.0", "-0.1", "1.0", "1.5"])
def test_parse_p_thresh_kz_out_of_open_interval_errors(bad_p):
    with pytest.raises(ValueError, match="p_thresh"):
        parse_p_thresh_kz(f"SB_PM={bad_p}")


def test_parse_p_thresh_kz_wrong_type():
    with pytest.raises(ValueError):
        parse_p_thresh_kz(0.7)  # type: ignore[arg-type]


def test_parse_alpha_kz_still_works_after_generic_refactor():
    # the W43 parser now delegates to the shared _parse_kz_float_map — semantics unchanged
    assert parse_alpha_kz("SB_PM=0.15,SB_AM=0.10") == {"SB_PM": 0.15, "SB_AM": 0.10}
    assert parse_alpha_kz(None) == {}
    with pytest.raises(ValueError, match="unknown killzone"):
        parse_alpha_kz("PM=0.15")
    with pytest.raises(ValueError, match="alpha"):
        parse_alpha_kz("SB_PM=0.5")


# ---- p_thresh_per_event + act_rule ------------------------------------------


def _events():
    # 6 events: kz AM/AM/PM/PM/London/AM; sets all singleton {win} except row 4
    kz = np.array(["SB_AM", "SB_AM", "SB_PM", "SB_PM", "SB_London", "SB_AM"])
    p_cal = np.array([0.62, 0.71, 0.66, 0.72, 0.90, 0.55])
    sets = np.array(
        [
            [0, 0, 1],
            [0, 0, 1],
            [0, 0, 1],
            [0, 0, 1],
            [1, 0, 1],  # not a singleton -> never acts
            [0, 0, 1],
        ],
        dtype="int8",
    )
    return sets, p_cal, kz


def test_p_thresh_per_event_default_is_scalar():
    sets, p_cal, kz = _events()
    th = p_thresh_per_event(0.6, {}, kz)
    assert isinstance(th, float) and th == 0.6  # scalar -> byte-identical act_rule call
    assert np.array_equal(act_rule(sets, p_cal, th), act_rule(sets, p_cal, 0.6))


def test_p_thresh_per_event_per_killzone():
    sets, p_cal, kz = _events()
    th = p_thresh_per_event(0.6, {"SB_PM": 0.70}, kz)
    assert isinstance(th, np.ndarray)
    assert list(th) == [0.6, 0.6, 0.70, 0.70, 0.6, 0.6]  # fallback to global per kz


def test_act_rule_per_kz_threshold_applied_correctly():
    sets, p_cal, kz = _events()
    th = p_thresh_per_event(0.6, {"SB_PM": 0.70}, kz)
    act = act_rule(sets, p_cal, th)
    # AM: p>=0.6 acts (rows 0,1); PM: needs >=0.70 -> only row 3 (0.66 blocked);
    # London row 4 not singleton -> no act; AM row 5 p=0.55 < 0.6 -> no act
    assert list(act) == [True, True, False, True, False, False]


def test_act_rule_default_byte_identical_to_scalar():
    sets, p_cal, kz = _events()
    th = p_thresh_per_event(0.6, {}, kz)
    a_default = act_rule(sets, p_cal, th)
    a_scalar = act_rule(sets, p_cal, 0.6)
    assert np.array_equal(a_default, a_scalar)
    # and the override strictly REMOVES the PM 0.6-0.7 acts (W47-diag D1b direction)
    a_ov = act_rule(sets, p_cal, p_thresh_per_event(0.6, {"SB_PM": 0.70}, kz))
    assert a_ov.sum() < a_scalar.sum()
    assert not a_ov[2] and a_scalar[2]  # the PM p_cal=0.66 act is killed by the override


def test_no_lookahead_threshold_depends_only_on_killzone():
    # the per-event threshold is a pure function of the ENTRY-TIME killzone column;
    # permuting the events (keeping kz aligned with p_cal/sets) must not change
    # the per-event act flags
    sets, p_cal, kz = _events()
    th = p_thresh_per_event(0.6, {"SB_PM": 0.70}, kz)
    act = act_rule(sets, p_cal, th)
    rng = np.random.default_rng(0)
    for _ in range(5):
        perm = rng.permutation(len(p_cal))
        act_perm = act_rule(sets[perm], p_cal[perm], np.asarray(th)[perm])
        assert np.array_equal(act[perm], act_perm)
    # and the threshold itself is rebuilt from the killzone column alone
    assert np.array_equal(th, p_thresh_per_event(0.6, {"SB_PM": 0.70}, kz))


# ---- train.py plumbing ------------------------------------------------------


def _val_tail(n=300, seed=1):
    rng = np.random.default_rng(seed)
    groups = np.array(["SB_AM"] * (n // 2) + ["SB_PM"] * (n // 2))
    p = rng.uniform(0.3, 0.8, n)
    y = (rng.random(n) < p).astype(int)
    ret = np.where(y == 1, 2.0, -1.0) + rng.normal(0, 0.05, n)
    return p, y, ret, groups


def _tune(p, y, ret, groups, **kw):
    return tune_act_rule(
        p,
        y,
        ret,
        cost=0.0001,
        alpha_grid=(0.10,),
        p_thresh_grid=(0.5, 0.6, 0.7),
        flat_mass=0.0,
        min_act_rate=0.0,
        coverage_band=(0.0, 1.0),  # permissive: pure plumbing test
        groups=groups,
        alpha_margin=0.12,
        **kw,
    )


def test_tune_act_rule_records_p_thresh_kz():
    p, y, ret, groups = _val_tail()
    out = _tune(p, y, ret, groups, p_thresh_kz="SB_PM=0.70")
    assert out["p_thresh_kz"] == {"SB_PM": 0.70}


def test_tune_act_rule_p_thresh_kz_default_empty():
    p, y, ret, groups = _val_tail()
    out = _tune(p, y, ret, groups)
    assert out["p_thresh_kz"] == {}


def test_tune_act_rule_p_thresh_kz_invalid_raises():
    p, y, ret, groups = _val_tail()
    with pytest.raises(ValueError, match="unknown killzone"):
        _tune(p, y, ret, groups, p_thresh_kz="PM=0.70")
    with pytest.raises(ValueError, match="p_thresh"):
        _tune(p, y, ret, groups, p_thresh_kz="SB_PM=1.5")


def test_tuned_act_applies_per_kz_and_default_byte_identical():
    sets, p_cal, kz = _events()
    tuning = {"act_rule": "threshold", "p_thresh": 0.6}
    # default: empty override -> identical to the plain scalar act_rule
    a_def = _tuned_act(tuning, sets, p_cal, kz=kz, p_thresh_kz={})
    assert np.array_equal(a_def, act_rule(sets, p_cal, 0.6))
    # override: PM needs 0.70
    a_ov = _tuned_act(tuning, sets, p_cal, kz=kz, p_thresh_kz={"SB_PM": 0.70})
    assert list(a_ov) == [True, True, False, True, False, False]
    # no kz passed -> override inert, scalar path (byte-identical)
    a_nokz = _tuned_act(tuning, sets, p_cal, p_thresh_kz={"SB_PM": 0.70})
    assert np.array_equal(a_nokz, act_rule(sets, p_cal, 0.6))


# ---- advisor passthrough ----------------------------------------------------


def _synthetic_run_dir(tmp_path: Path, p_thresh_kz: dict | None) -> Path:
    run_dir = tmp_path / "runs" / "w48-test-0000000-20261219-000000"
    (run_dir / "artifacts").mkdir(parents=True)
    cfg = {
        "exp": "w48-test",
        "tuned_alpha": 0.2,
        "tuned_p_thresh": 0.6,
        "flat_mass": 0.0,
        "mondrian": True,
        "dataset_revision": "h0d4r1/SPX@283f84cfd31abd344a9899ec5efdba2f3660f902",
    }
    if p_thresh_kz is not None:
        cfg["p_thresh_kz"] = p_thresh_kz
    (run_dir / "config.json").write_text(json.dumps(cfg))
    (run_dir / "metrics.json").write_text(
        json.dumps({"tuning": {"p_thresh": 0.6, "alpha": 0.2}, "acted_rule": {"n_trades": 1}})
    )
    idx = pd.DatetimeIndex(
        [
            "2024-01-02 15:10:00+00:00",  # SB_AM p_cal 0.65 -> acts at 0.6
            "2024-01-02 20:10:00+00:00",  # SB_PM p_cal 0.66 -> acts at 0.6, blocked at 0.70
            "2024-01-02 20:20:00+00:00",  # SB_PM p_cal 0.72 -> acts at both
        ],
        name="utc",
    )
    oos = pd.DataFrame(
        {
            "y": [1.0, 1.0, 1.0],
            "proba_raw": [0.65, 0.66, 0.72],
            "proba_cal": [0.65, 0.66, 0.72],
            "act": [True, False, True],
            "pos": [1.0, 1.0, 1.0],
            "conformal_covered": [1.0, 1.0, 1.0],
            "fold": [0, 0, 0],
            "direction": [1, 1, 1],
            "ret_R": [2.0, 2.0, 2.0],
            "killzone": ["SB_AM", "SB_PM", "SB_PM"],
        },
        index=idx,
    )
    oos.to_parquet(run_dir / "artifacts" / "oos_predictions.parquet")
    return run_dir


def test_load_run_advice_p_thresh_kz_tiers_and_provenance(tmp_path):
    run_dir = _synthetic_run_dir(tmp_path, {"SB_PM": 0.70})
    sheet = load_run_advice(run_dir)
    assert sheet.provenance["p_thresh_kz"] == {"SB_PM": 0.70}
    assert sheet.provenance["p_thresh"] == 0.6
    # tier B (watch) uses the per-kz threshold: PM p_cal 0.66 < 0.70 -> tier C
    assert list(sheet.advice["tier"]) == ["A", "C", "A"]


def test_load_run_advice_default_byte_identical(tmp_path):
    run_dir = _synthetic_run_dir(tmp_path, None)
    sheet = load_run_advice(run_dir)
    assert sheet.provenance["p_thresh_kz"] == {}
    # scalar p_thresh 0.6 everywhere -> PM p_cal 0.66 is tier B (watch), not C
    assert list(sheet.advice["tier"]) == ["A", "B", "A"]


class _DummyModel:
    def predict_proba(self, X):
        p = X["f1"].to_numpy(dtype=float)
        return np.column_stack([1.0 - p, p])


def test_advise_bars_p_thresh_kz_from_bundle(tmp_path):
    import joblib

    feats_idx = pd.DatetimeIndex(
        [
            "2024-01-02 15:00:00+00:00",  # SB_AM p=0.65
            "2024-01-02 20:00:00+00:00",  # SB_PM p=0.66
            "2024-01-02 20:05:00+00:00",  # SB_PM p=0.72
        ],
        name="utc",
    )
    feats = pd.DataFrame(
        {
            "f1": [0.65, 0.66, 0.72],
            "SB_London": [0, 0, 0],
            "SB_AM": [1, 0, 0],
            "SB_PM": [0, 1, 1],
            "In_SB_Window": [1, 1, 1],
            "fvg_bull": [1, 1, 1],
            "fvg_bear": [0, 0, 0],
        },
        index=feats_idx,
    )
    feats_path = tmp_path / "features.parquet"
    feats.to_parquet(feats_path)
    # permissive conformal: q_hat=0.5 -> singleton {win} for every p >= 0.5
    conf = ConformalAdvisor(alpha=0.5).fit(proba3(np.array([0.5, 0.5]), 0.0), np.array([1, -1]))
    bundle = {
        "models": [_DummyModel()],
        "feature_cols": ["f1"],
        "conformal": conf,
        "p_thresh": 0.6,
        "p_thresh_kz": {"SB_PM": 0.70},
    }
    bundle_path = tmp_path / "models" / "exp" / "model.pkl"
    bundle_path.parent.mkdir(parents=True)
    joblib.dump(bundle, bundle_path)
    sheet = advise_bars(feats_path, bundle_path)
    adv = sheet.advice
    assert list(adv["acted"]) == [True, False, True]  # PM 0.66 blocked by the override
    assert list(adv["tier"]) == ["A", "C", "A"]
    # default (no p_thresh_kz key) -> byte-identical: PM 0.66 acts at 0.6
    bundle.pop("p_thresh_kz")
    joblib.dump(bundle, bundle_path)
    sheet0 = advise_bars(feats_path, bundle_path)
    assert list(sheet0.advice["acted"]) == [True, True, True]
    assert list(sheet0.advice["tier"]) == ["A", "A", "A"]  # all acted -> tier A
