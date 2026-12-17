# The packaged advisor (`sbdrl advise`, `sbdrl model-card`) — week 8, ADR-0010

The week-7 council conclusion (`docs/council/ROUND9_WEEK7.md`) is honest and negative:
**the Silver Bullet confluence as operationalized on SPX CFD 1-min shows no
statistically solid ranking edge in any killzone** (PR-AUC ≈ base rate everywhere; the
edge gate FAILs 2–3/14 checks on the best runs). The week-8 deliverable is therefore not
"a better model" but the **packaged historic advisor**: given a *finished* run, emit
per-killzone-bar advice `{direction, p_hat, conformal_set, tier}` **with abstain**, plus a
model card — and let the gate verdict travel with every artifact. The advisor acts rarely;
that is the design, not a bug.

## What it emits

One advice record per row, indexed by `timestamp` (UTC):

| column | meaning |
|---|---|
| `killzone` | `SB_London` / `SB_AM` / `SB_PM` (bar mode: `""` for outside-killzone abstain rows) |
| `direction` | advised direction: `+1`/`-1` when acted, `0` (flat) when abstaining |
| `p_raw` | raw model P(win) (bar mode: NaN outside killzones — not scored) |
| `p_cal` | calibrated P(win) (isotonic/Platt per the run; bar mode without a calibrator in the bundle: `p_cal = p_raw`) |
| `conformal_set` | list of class labels in the conformal set over `{-1, 0, +1}` (loss/flat/win) |
| `acted` | the one act rule fired: conformal set is the singleton `{win}` AND `p_cal >= p_thresh` |
| `tier` | `A` = acted (singleton set + `p_cal >= p_thresh`); `B` = watch (`p_cal >= p_thresh`, set not singleton); `C` = abstain |

**The act rule is the same one everywhere** (`sbdrl.train.act_rule`, re-used verbatim by
the advisor): act iff the conformal set is the singleton `{win}` and
`p_cal >= p_thresh`, with `(alpha, p_thresh)` the run's pooled-val tuned pair
(`config.json`: `tuned_alpha`, `tuned_p_thresh`).

### Conformal-set honesty

`train.py` persists per-event `act` and `conformal_covered`, not the raw set matrix, so in
**run mode** the advisor reports `conformal_set` **exactly** where it matters — acted
events are `[1]` (the act rule *requires* the singleton `{win}`) — and a **sound superset**
otherwise: with `flat_mass = 0` the flat class carries no probability mass, so a
non-acted set is a subset of `[-1, 1]`; with `flat_mass > 0` all of `[-1, 0, 1]` is
reported. In **bar mode**, when the model bundle contains a fitted conformal advisor
(pooled or Mondrian), the sets are exact.

## Modes

### Run mode — per-event advice from a finished run

```bash
sbdrl advise --run-dir runs/<run_id> --out advice.parquet            # all killzones
sbdrl advise --run-dir runs/<run_id> --out advice.parquet --killzone SB_AM
sbdrl advise --run-dir runs/<run_id> --out advice.parquet --killzones SB_AM,SB_PM   # W13: ES runs
```

Reads `runs/<run_id>/{config.json, metrics.json, artifacts/oos_predictions.parquet}` and
writes `advice.parquet` + `advice.provenance.json` (sidecar). The **provenance block**
carries the run's confidence metrics so every advice sheet is self-describing:
PR-AUC (+CI), Brier vs base rate, ECE, MCC, conformal coverage (pooled + per killzone),
PBO, corrected DSR, acted-rule n_trades/act_rate/expectancy, tuned `(alpha, p_thresh)`,
and the **edge-gate verdict** (`passed`, `n_pass`/`n_total`, `failed_checks`) computed by
`scripts/eval_gate.py` on the run's `metrics.json` — plus the honest-finding note.

#### W13 killzone filter — `--killzones SB_AM,SB_PM` (ROUND13)

ROUND13 measured the ES runs net of the **realistic per-killzone cost** (AM 0.112R /
PM 0.125R / London 1.2R spread cost, `sbdrl.eval.costs.ES_COST_MODEL_R`): AM +0.268R
(n=84), PM +0.158R (n=38), **London −1.040R (n=79, CI significantly negative)**. On ES
the **London killzone is a no-trade zone** — `sbdrl.advisor.ES_NO_TRADE_KILLZONES =
("SB_London",)` and `ES_RECOMMENDED_KILLZONES = ("SB_AM", "SB_PM")`; for ES runs advise
with `--killzones SB_AM,SB_PM` (comma list; `--killzone` still takes a single one).
With a filter active:

- advice rows are filtered to the listed killzones (run mode and bar mode alike);
- the provenance block gains **`filtered_expectancy`**: n_trades / act_rate / expectancy_R
  + by-day bootstrap CI / cum_R / hit_rate **recomputed on the filtered event set** —
  at the run's cost, per killzone, and (when the run's `metrics.json` carries a
  `cost_model`) at the realistic per-killzone cost (gate `cost_sweep[1.0]` semantics,
  `dpos=|pos|` per acted event, plus `blended_cost_R`);
- the headline provenance fields `n_trades` / `act_rate` / `expectancy_R` / `cum_R` are
  replaced by the **filtered** values, with the unfiltered ones kept under `"unfiltered"`,
  and `killzones_filter` records the active list.

The same filter exists on the gate side: `scripts/eval_gate.py --profile v2
--exclude-killzones SB_London [--oos runs/<run_id>/artifacts/oos_predictions.parquet]`
evaluates cost sweep / expectancy / n_trades / positive-year on the filtered set and
reports per-killzone expectancy at the realistic cost (`per_kz_expectancy>=2/3`) — see
`docs/evaluation.md`.

### Bar-level historic mode — score killzone bars with a saved model

```bash
sbdrl advise --features data/processed/features.parquet --model models/<exp>/model.pkl \
    --labels data/processed/labels.parquet --out bars.parquet [--killzone SB_AM] [--include-outside]
sbdrl advise --features ... --model ... --out bars.parquet --killzones SB_AM,SB_PM   # W13 (ES runs)
```

Scores killzone bars of a features parquet with a joblib bundle from the models dir
(`models` list of fold models + `feature_cols` required; `calibrator`, `conformal`,
`p_thresh`, `flat_mass` optional — without a conformal advisor no singleton can be
certified, so every bar abstains). `direction` comes from the labels parquet (event
direction) when given, else from the bar's own FVG flags (`fvg_bull`/`fvg_bear`), else
`0`. Bars **outside the killzones are not scored** (`p_raw`/`p_cal` NaN, `acted=False`,
tier `C`); they only appear in the output with `--include-outside`.

## Model card

```bash
sbdrl model-card --run-dir runs/<run_id>                # writes runs/<run_id>/model_card.md
sbdrl model-card --run-dir runs/<run_id> --out card.md   # or elsewhere
```

Renders `docs/model-card-template.md` (`{{placeholder}}` tokens filled from the run's
`metrics.json`/`config.json` by `sbdrl.advisor.build_model_card_context`): identity +
dataset revision, the **gate verdict table**, pooled + per-killzone classification,
coverage audit, PBO/DSR, cost sweep, the tuned act rule, and the honest-finding note.

## Running on Modal volumes / pushing the model

Run artifacts live on the Modal `sbdrl-runs` Volume at `/runs/<run_id>`; pull them back with:

```bash
modal volume get sbdrl-runs /runs/<run_id> runs/     # then: sbdrl advise --run-dir runs/<run_id>
modal volume get sbdrl-models /models/<exp> models/    # bar-mode bundles
```

Push a finished model bundle (GBM + calibrator + conformal + card) to the HF Hub registry
`h0d4r1/sbdrl-models/<name>@vX.Y.Z/` with the train entrypoint's `--push` flag — on Modal
this mounts the **`sbdrl-hf-write`** secret (write-scoped HF token,
`modal secret create sbdrl-hf-write HF_TOKEN=<token> --force`); never commit tokens
(docs/sops.md §5). Locally: `python -c "from sbdrl.models.registry import push_model_to_hf; ..."`
with `HF_TOKEN` in the env.

## Why abstain-heavy is correct here (and killzone-filtered on ES)

On SPX CFD there is no demonstrated edge, so any act is a cost-bearing gamble: the advisor
therefore only acts on tier-A setups (conformal singleton `{win}` **and** calibrated
`p_cal >= p_thresh`) and reports tier B (watch) / C (abstain) explicitly instead of
forcing a direction. The abstention rate is a feature of the honest packaging:
`acted_rule.act_rate` in the run's `metrics.json` (e.g. gbm-v6: 17/855 = 2%) is exactly the
fraction of tier-A rows in the advice sheet. See ADR-0010 and
`docs/council/ROUND9_WEEK7.md` (week-8 option 3).

On **ES futures** the cost structure changes the picture by killzone (ROUND13): at the
realistic per-killzone cost the London window (03:00, 1.2R spread cost) is **net
negative** (−1.040R, n=79, CI significantly negative) while AM (+0.268R, n=84) and PM
(+0.158R, n=38) are positive — so the ES advisor is **killzone-filtered**
(`--killzones SB_AM,SB_PM`; London no-trade), and the gate evaluates the same filtered set
(`--exclude-killzones SB_London`). Act-rate is the other W13 lever: with
`--min-act-rate 0.30` at train time the tuned act rule targets the gate's
n_trades ≥ 300 floor instead of the 0.10 default.
