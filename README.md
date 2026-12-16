# SBDRL — Silver Bullet ML Advisor

A high-confidence machine-learning advisor for the **ICT Silver Bullet** intraday setup on
S&P 500 (SPX/ES) 1-minute bars. During the three New York killzones (03:00–04:00, **10:00–11:00**,
14:00–15:00), when a liquidity sweep + market-structure shift + fair-value-gap confluence fires,
the model emits **direction + calibrated probability + conformal prediction set** — i.e. advice
with quantified confidence.

> Supervised gradient-boosted signals (LightGBM) on engineered microstructure features, **not**
> end-to-end DRL. See `docs/adrs/0002` for why (21 prior DRL runs were unstable) and
> `docs/research-plan.md` for the build order.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt && pip install -e .
pytest -m "not slow"                 # local gates
sbdrl ingest --years 2021 2022 2023  # download HF data -> data/processed (UTC parquet)
sbdrl eda                            # killzone/session/volatility-by-hour report -> runs/eda
sbdrl features                       # full feature set -> data/processed/features.parquet
sbdrl label                          # confluence events + triple-barrier labels
```

Heavy runs (train/eval on GPU) go to **Modal** with ephemeral machines — pay only while running:

```bash
python -m venv .venv-modal && source .venv-modal/bin/activate && pip install modal && modal setup
modal run modal_app/app.py --job ingest --years 2021 2022 2023
modal run modal_app/app.py --job train  --exp gbm-baseline --gpu L40S
modal run modal_app/app.py --job eval   --run-id <run_id>
```

Then package the finished run as the **historic advisor** (per-bar advice with abstain
tiers + model card; see `docs/advisor.md`):

```bash
modal volume get sbdrl-runs /runs/<run_id> runs/
sbdrl advise --run-dir runs/<run_id> --out advice.parquet            # + advice.provenance.json
sbdrl advise --run-dir runs/<run_id> --killzone SB_AM --out advice_am.parquet
sbdrl model-card --run-dir runs/<run_id>                              # -> runs/<run_id>/model_card.md
```

The advisor emits `{timestamp, killzone, direction, p_raw, p_cal, conformal_set, acted,
tier}` per killzone bar — tier **A** acts (conformal singleton {win} ∧ `p_cal ≥ p_thresh`),
**B** watch, **C** abstain — and every sheet carries the run's provenance (PR-AUC,
coverage, ECE, PBO, DSR, **edge-gate verdict**). Current honest finding: no solid ranking
edge on SPX CFD, gate FAIL → the advisor abstains by default and acts rarely (by design).

See `docs/sops.md` (dev-vs-cloud), `docs/architecture.md`, `docs/adrs/`, `docs/research-plan.md`.

## Data

Hugging Face dataset [`h0d4r1/SPX`](https://huggingface.co/datasets/h0d4r1/SPX) (public, Apache-2.0):
yearly 1-minute MetaTrader CSVs `DAT_MT_SPXUSD_M1_YYYY.csv` (2010–2023) + `news.csv`. Internally we
store **UTC** and derive New York killzones via the IANA tz database (DST-safe). `data/`, `runs/`,
`models/` are gitignored; model weights live on HF Hub / Modal Volumes, never in git.

## Layout

`src/sbdrl/` package · `modal_app/` Modal app · `tests/` · `docs/` (architecture, ADRs, research
plan, SOPs, council) · git history (pre-groundwork commits; recover via `git checkout <sha> -- git history (pre-groundwork commits)`) (old Colab scripts). Read `AGENTS.md` first.

## Status

Groundwork (v0.1.0): data layer + features + labels + eval + CLI + Modal scaffold + CI skeleton are
in place and tested. Model training/eval is wired per `docs/research-plan.md` (weeks 1–6).
