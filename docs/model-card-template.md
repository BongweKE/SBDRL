# Model card — {{exp}} (`{{run_id}}`)

> Rendered by `sbdrl model-card --run-dir runs/{{run_id}}` from `docs/model-card-template.md`
> ({{generated_at_utc}}). Placeholders are `{{name}}` tokens filled from the run's
> `metrics.json` / `config.json` — see `src/sbdrl/advisor.py::build_model_card_context`.

## Identity & provenance

| field | value |
|---|---|
| run_id | `{{run_id}}` |
| experiment | {{exp}} |
| git sha | {{git_sha}} |
| dataset revision | {{dataset_revision}} |
| n_events / n_folds (WFO) | {{n_events}} / {{n_folds}} |
| base rate P(win) | {{base_rate_win}} |
| tuned act rule | alpha={{tuned_alpha}}, p_thresh={{tuned_p_thresh}} |
| act rule | {{act_rule}} |

## Edge-gate verdict (scripts/eval_gate.py, ROUND5 P1)

**Verdict: {{gate_verdict}}** — {{gate_pass}}/{{gate_total}} checks passed.
Failed checks: {{gate_failed_checks}}.

{{gate_checks_table}}

## OOS classification (pooled)

| metric | value |
|---|---|
| PR-AUC | {{pr_auc}} (CI {{pr_auc_ci}}) |
| Brier (base-rate constant {{brier_base_rate}}) | {{brier}} |
| ECE | {{ece}} |
| MCC | {{mcc}} |
| conformal coverage OOS | {{conformal_coverage_oos}} |

### Per killzone

{{per_killzone_table}}

### OOS conformal coverage per killzone (Mondrian audit)

{{coverage_per_killzone_table}}

## Overfitting & trading (acted rule)

| metric | value |
|---|---|
| PBO (CPCV) | {{pbo}} |
| corrected DSR (N={{n_trials}} trials) | {{dsr_corrected}} |
| n_trades / act_rate | {{n_trades}} / {{act_rate}} |
| expectancy_R | {{expectancy_R}} |
| cum_R | {{cum_R}} |

### Cost sweep (R per trade)

{{cost_sweep_table}}

## Honest finding

{{honest_finding}}

## Usage

```bash
{{advise_command}} --out advice.parquet          # per-event advice + provenance sidecar
{{advise_command}} --out advice.parquet --killzone SB_AM
sbdrl model-card --run-dir runs/{{run_id}}         # re-render this card
```

Advice schema per row: `timestamp, killzone, direction, p_raw, p_cal, conformal_set,
acted, tier` — tiers: **A** acted (conformal singleton {win} AND p_cal ≥ p_thresh), **B**
watch (p_cal ≥ p_thresh, set not singleton), **C** abstain. See `docs/advisor.md`.
