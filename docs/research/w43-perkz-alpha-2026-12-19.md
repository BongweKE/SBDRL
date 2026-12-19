# W43 design note — per-killzone conformal alpha (`--alpha-kz`) — 2026-12-19

Branch `feat/w43-perkz-alpha` on main @ `cfa899e`. Code: `src/sbdrl/models/calibration.py`
(`parse_alpha_kz`, `MondrianConformalAdvisor.alpha_kz`), `src/sbdrl/train.py`
(`tune_act_rule`/`train_advisor` `alpha_kz` kwarg + metrics), `modal_app/app.py`
(`--alpha-kz` passthrough on the train job + entrypoint), tests
`tests/test_w43_perkz_alpha.py`. **No gate change**: `scripts/eval_gate.py` is untouched, so per
the AGENTS.md ADR rule (eval-threshold/contract changes need a MADR ADR) **no ADR is required** —
this is a tuning knob inside the existing Mondrian machinery.

## 1. Motivation — the PM power wall

The champion (`pool-w37-5sym-shrink-mon-s15-375a56f-20261218-212115`) sits at gate v2 18/21 with
three fails: `n_trades 277 < 300`, `per_kz_expectancy.SB_PM` (ci_lo −0.612), `per_kz>=2/3`.
W42 root-caused the PM blocker as **event-count power, not per-symbol cost** (B3/B4 removed
symbols and PM n collapsed 33→18/17 while PM ci_lo got *worse*; the only lever that ever softened
PM ci_lo was more PM acting). Gate v4 (ADR-0016) already makes the PM verdict three-valued:
`n_PM < 40` -> INSUFFICIENT (reported, not gating), so the honest attack on the power wall is
**more PM acts with an honest per-PM coverage target** — exactly a per-killzone alpha. W42 §3
item 6 recorded that this needed a code change (B6 skipped: the Modal CLI had no per-kz alpha
flag); W43 adds it.

## 2. Semantics

`--alpha-kz "SB_PM=0.15,SB_AM=0.10"` parses (via `parse_alpha_kz`) to `{"SB_PM": 0.15, ...}`.
For each named killzone `g`, at **every** `(alpha, p_thresh)` grid point the Mondrian quantile is
fit at base alpha `alpha_kz[g]` instead of the grid `alpha`; the W11 margin then applies as
usual: `alpha_eff_g = max(alpha_kz[g] - margin_g, ALPHA_EFF_MIN=0.02)`. Unnamed killzones and the
pooled `default` fallback keep the global grid alpha. Direction: **larger alpha -> smaller q_hat
-> narrower sets -> more singleton {win} acts** in that killzone (set = `{c : p_c >= 1 - q_hat}`;
`q_hat` = `ceil((n+1)(1-alpha))`-th smallest conformity score). Note the W42 B6 shorthand "wider
PM sets" meant wider *acting*: in class space the sets actually narrow with alpha; the test in
`tests/test_w43_perkz_alpha.py::test_larger_alpha_narrower_sets_more_acts` pins the correct
direction (q_hat(0.15) <= q_hat(0.10), sets nested, singleton-act count non-decreasing).

Validation: unknown killzone (not in `sbdrl.labels.KILLZONE_COLS` = SB_London/SB_AM/SB_PM) ->
`ValueError`; alpha must be in the **open** interval `(0, 0.5)` — 0 would degenerate the quantile
(act on everything) and >= 0.5 is below coin-flip coverage. Empty string / None -> `{}` ->
**byte-identical pre-W43 behavior** (asserted in
`test_default_alpha_kz_byte_identical`: same `alpha_eff`, same per-group `q_hat`, same
`predict_set` output).

## 3. Why per-kz alpha is statistically legitimate (Mondrian validity is per class)

- **Barber, Candès, Ramdas & Tibshirani (2021), "Conformal prediction beyond exchangeability"**,
  Annals of Statistics 49(3): the Mondrian (per-group) split-conformal guarantee
  `P(Y_{n+1} ∈ C(X_{n+1}) | group g) >= 1 - alpha_g` holds **within each group** under
  exchangeability of that group's calibration points alone; the groups may have *different*
  distributions AND different alpha levels — the validity of group g's set does not depend on
  what alpha any other group uses. So assigning SB_PM alpha 0.15 while SB_AM keeps the grid
  alpha is a valid per-group procedure with per-group guarantees `coverage_PM >= 1 - 0.15`,
  `coverage_AM >= 1 - alpha_grid`.
- The alpha grid in `tune_act_rule` already scans a *global* alpha over `(0.05, 0.10, 0.15,
  0.20)` and the tuner picks one pair by val net R — choosing a *different* alpha per group is
  the same selection, just finer-grained (Mondrian already makes the quantiles per-group; W43
  makes the miscoverage level per-group too). The (alpha, p_thresh) feasibility/coverage checks
  in the tuner are unchanged and still evaluated per group (`coverage_per_group` with
  `min_group_cal`), so an over-aggressive per-kz alpha that breaks per-group val coverage is
  still caught by the same filter.
- What it is NOT: it does not fix OOS exchangeability violation (the W11 margin still applies on
  top), it does not change the act rule, and it is not a gate change — `scripts/eval_gate.py`
  v1–v4 are byte-untouched, so the v4 three-valued per-kz verdict (ADR-0016) reads the resulting
  per-kz n honestly.
- Related literature: Vovk, Gammerman & Shafer (2005) — Mondrian/inductive conformal per class;
  Romano, Patterson & Candes (2020) — Mondrian conformal prediction for conditional distributions;
  Gibbs & Candès (2021) ACI — the existing `adaptive_conformal` path, which composes with
  `alpha_kz` (ACI adapts around `alpha_eff_g`, which now derives from `alpha_kz[g]`).

## 4. What is recorded (auditability)

- `config.json["alpha_kz"]` — the requested override (`{}` when unset).
- `metrics.json["tuning"]["alpha_kz"]` and `["alpha_eff_per_killzone"]` — requested vs effective
  (post-margin) per-killzone alpha; `metrics.json["conformal_alpha_kz"]` top-level.
- `metrics.json["acted_rule"]["per_killzone"]` — `{kz: {n_events_oos, n_acted, alpha_eff}}`: the
  per-killzone acted n **at the effective alpha**, the same n the gate's `--oos` recompute and
  gate v4's INSUFFICIENT threshold (`V4_MIN_N_KZ=40`) key on.
- `folds[].alpha_eff_per_killzone` — per-fold effective alpha (unchanged field).

## 5. Planned use (W43 arms)

On the 5sym pool v2 parquet, news-only (`--extra-drop-cols htf_,ote_,sess_`), base config as W42:
C2 `--alpha-kz SB_PM=0.15`, C3 `SB_PM=0.12`, C4 `"SB_PM=0.15,SB_AM=0.08"` — testing whether a
higher PM alpha lifts n_PM over the v4 INSUFFICIENT floor (or to ci_lo > 0) without breaking
pooled/AM. C5 is the pure-SB falsification control (drop the volume/VWAP confluence features on
top of news-only). C1 is a 7sym pool expansion. Results: `docs/analysis/w43/`.

## 6. Files

- `src/sbdrl/models/calibration.py` — `ALPHA_KZ_MAX`, `parse_alpha_kz`,
  `MondrianConformalAdvisor.alpha_kz` (+ `__post_init__` validation) and the `fit` override.
- `src/sbdrl/train.py` — `_norm_alpha_kz`, `tune_act_rule(alpha_kz=...)`,
  `train_advisor(alpha_kz=...)`, config/metrics records, `acted_rule.per_killzone`.
- `modal_app/app.py` — `alpha_kz: str = ""` on the `train` function and the `main` entrypoint
  (all-lowercase, so modal's CLI lowercasing is safe), passed to `train_advisor`.
- `tests/test_w43_perkz_alpha.py` — parse/validation, default byte-identical, per-kz override,
  monotonicity, tuner plumbing.
- `docs/models.md` — §"W43: per-killzone conformal alpha".

Date: 2026-12-19 (UTC).
