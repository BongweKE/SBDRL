# Research & build plan

Evidence base: `docs/research/inbox/ml-research.md` (19 searches + URLs), `prior-experiments.md`,
`codebase-analysis.md`, `modal-playbook.md`, `devops-playbook.md`. Dates: groundwork 2026-03-30.

## Build order (weeks)
1. **Data pipeline** — `sbdrl ingest`/`eda` on Modal; validate `SOURCE_TZ` (NY-session vol peak),
   gaps, killzone counts, news coverage. Add ingest tests (DST, gaps, alignment). Optionally add ES
   futures 1-min (Databento/IQFeed) as a second source.
2. **Detectors + labels** — finalize FVG/MSS/sweep/OB/DoL detectors (`features/ict.py`, adapt
   `smc-engine`); confluence events in killzones; triple-barrier labels + MFE/MAE (`labels.py`);
   sanity counts vs literature (~50% raw FVG win rate after costs — confluence is the hypothesis).
3. **Baseline model** — LightGBM on the feature set; purged/embargoed anchored WFO; PR-AUC/Brier +
   trading metrics per killzone; SHAP to confirm ICT-theory feature behaviour.
4. **Confidence layer** — per-fold isotonic calibration + conformal sets (MAPIE/`calibration.py`) +
   ensemble std; reliability/ECE report; define the act/abstain rule.
5. **Overfitting audit** — CPCV → PBO, DSR, cost sensitivity; drop in-sample-only features.
6. **Packaging** — run dirs + Modal Volumes + HF Hub model registry + model card; advisor emits
   `{direction, p̂, conformal_set, tier}` per killzone bar; MLflow optional.
7. **Optional hybrid** — small PPO/SAC meta-labeler for bet-sizing on frozen GBM signals
   (`requirements-drl.txt`), vs fixed-fraction sizing under the same WFO.

## Open research questions (track in council rounds)
- Correct `SOURCE_TZ` for the MT4 SPXUSD export (validate in EDA; flip `config.SOURCE_TZ`).
- Optimal confluence definition & label horizon (vertical barrier, TP/SL multiples) — sweep under WFO.
- Whether ES futures data materially improves over SPX CFD (volume/overnight) — decide after week 1.
- Conformal variant (APS vs RAPS vs temporal CP for time series) — compare coverage/ECE.
- Feature set ablations (which ICT geometry features actually carry edge).

## SOPs
See `docs/sops.md` (dev-vs-cloud, Modal, secrets, run storage, EDA/train/eval commands, CI).
