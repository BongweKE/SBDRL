# ADR-0010: Advisor packaging — historic per-bar advice + model card from a finished run
- **Status:** accepted
- **Date:** 2026-12-16

## Context
Council ROUND9 week-7 (`docs/council/ROUND9_WEEK7.md`) concluded honestly: the pipeline is
trustworthy (leak-free, embargoed, honest calibration/conformal, real PBO/DSR/gate) but the
Silver Bullet confluence on SPX CFD 1-min shows **no statistically solid ranking edge in
any killzone** (PR-AUC ≈ base rate everywhere; gate FAIL 2–3/14 on the best runs; SPX CFD
has Volume=0 and no real overnight session). Week-8 option 3 ("accept and package") is the
fallback deliverable: ship the honest advisor with abstain-heavy behavior.

## Decision
- **New module `src/sbdrl/advisor.py`** (no changes to train/features/labels/pipeline/eval):
  - `load_run_advice(run_dir)` reads `runs/<run_id>/{config.json, metrics.json,
    artifacts/oos_predictions.parquet}` and emits per-event advice records
    `{timestamp, killzone, direction, p_raw, p_cal, conformal_set, acted, tier}` with tiers
    **A** (acted: conformal singleton {win} AND `p_cal >= p_thresh`), **B** (watch:
    `p_cal >= p_thresh`, set not singleton), **C** (abstain). The act rule is re-used
    verbatim from `sbdrl.train.act_rule` — one rule everywhere.
  - `advise_bars(features, model_bundle, ...)` — bar-level historic mode: scores killzone
    bars of a features parquet with a saved joblib bundle (models dir, ADR-0006) under the
    SAME act rule; outside killzones / below threshold → abstain (tier C, not scored).
  - Every advice sheet carries a **provenance** block (PR-AUC+CI, Brier vs base, ECE, MCC,
    conformal coverage pooled+per killzone, PBO, corrected DSR, acted-rule stats, tuned
    `(alpha, p_thresh)`, and the **edge-gate verdict** from `scripts/eval_gate.py`), plus the
    honest-finding note. Written as `<out>.provenance.json` sidecar.
  - `sbdrl model-card --run-dir` renders `docs/model-card-template.md` (`{{placeholder}}`
    tokens) with the run's metrics + gate verdict into `runs/<run_id>/model_card.md`.
  - CLI: `sbdrl advise --run-dir runs/<id> [--out advice.parquet] [--killzone SB_AM]` and
    `sbdrl advise --features ... --model ...` (bar mode).
- **Conformal-set honesty**: `train.py` persists per-event `act` + `conformal_covered`, not
  the raw set matrix. Run mode reports the set exactly for acted events (`[win]`,
  guaranteed by the act rule) and a **sound superset** otherwise (`[-1, 1]` at
  `flat_mass=0`; `[-1, 0, 1]` when `flat_mass>0`). Bar mode with a fitted conformal in the
  bundle reports exact sets. Documented in `docs/advisor.md`.
- **Honest-by-design behavior**: with the gate FAILing, the advisor abstains by default and
  acts only on tier-A setups — rare by design (gbm-v6: 17/855 = 2% act rate). The gate
  verdict is printed on every `advise` run and embedded in every model card, so the
  "no edge on SPX CFD" finding travels with the artifact.

## Consequences
- A finished run is self-describing: advice + provenance + model card, no re-training needed
  to audit what the advisor would have said.
- The advisor can never silently "act a lot" on a failed gate — tier A requires the run's own
  acted flags / the same act rule, and the abstention rate is visible in the sheet.
- Run artifacts stay read-only inputs; the advisor adds no new storage beyond the advice
  parquet + sidecar + model card (all small, git-ignorable under `runs/`).
- Model push to `h0d4r1/sbdrl-models` stays behind `--push` + the `sbdrl-hf-write` Modal
  secret (ADR-0006, docs/sops.md §2/§5).

## Amendment 2026-12-17 (W13, branch `fix/w13-final`) — killzone-list filter (`--killzones`) + filtered provenance expectancy; London no-trade on ES

ROUND13 (ES futures, net of the realistic per-killzone cost AM 0.112R / PM 0.125R /
London 1.2R): AM +0.268R (n=84), PM +0.158R (n=38), **London −1.040R (n=79, CI
significantly negative)** — on ES the London killzone is a **no-trade zone** at realistic
cost. Decisions (implemented in `src/sbdrl/advisor.py`, `src/sbdrl/cli.py`; tests in
`tests/test_advisor.py`; docs in `docs/advisor.md`):

- `load_run_advice` / `advise_bars` accept **`killzones`** (list or comma string) in
  addition to the single `killzone`; CLI: `sbdrl advise … --killzones SB_AM,SB_PM`.
  `ES_NO_TRADE_KILLZONES = ("SB_London",)`, `ES_RECOMMENDED_KILLZONES = ("SB_AM",
  "SB_PM")` are exported for ES runs.
- With a filter active, the provenance block gains **`filtered_expectancy`**: the acted-set
  expectancy (n_trades, expectancy_R + by-day bootstrap CI, cum_R, hit_rate) **recomputed
  on the filtered event set** at the run's cost, per killzone, and — when
  `metrics.json["cost_model"]` exists — at the realistic per-killzone cost (gate
  `cost_sweep[1.0]` semantics, `dpos=|pos|`, plus `blended_cost_R`). The headline
  provenance fields (`n_trades` / `act_rate` / `expectancy_R` / `cum_R`) are replaced by
  the filtered values, the unfiltered ones kept under `"unfiltered"`, and
  `killzones_filter` records the active list.
- The gate side mirrors this: `scripts/eval_gate.py --profile v2 --exclude-killzones
  SB_London [--oos …]` (ADR-0007 W13 amendment). No Modal run from this branch.

## Note on numbering
Filed as `0010` (next sequential number enforced by `scripts/check_adrs.sh` on this base);
renumber to `0012` if/when `0010`/`0011` land from other week-8 branches first.
