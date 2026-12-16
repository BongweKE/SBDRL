# Architecture

## Goal
During Silver Bullet killzones, advise on SPX/ES 1-min bars: **direction ∈ {short, flat, long} +
calibrated probability + conformal set**, with confidence metrics, from historic data + engineered
features. Not an autonomous trader — an advisor.

## High-level flow
```
HF dataset h0d4r1/SPX ──► data layer (UTC, tz-safe killzones, news) ──► features ──► confluence events
        │                                                                              │
        │                                              labels (triple-barrier) ◄─────────┘
        ▼
   EDA (runs/eda) ──► model (LightGBM) under anchored walk-forward + purged/embargoed CV
                                              │
                                              ▼
                              calibration (isotonic) + conformal sets + ensemble std
                                              │
                                              ▼
                              eval: PR-AUC/Brier/ECE + expectancy/Sharpe/DSR/PBO + cost-aware backtest
                                              │
                                              ▼
                              run artifacts (runs/<run_id>) + model registry (HF Hub + model card)
                                              │
                                              ▼
                              advisor output: {direction, p̂, conformal_set, tier} per killzone bar
```

## Layers (src/sbdrl/)
| Layer | Module | Responsibility |
|-------|--------|----------------|
| Config | `config.py` | HF repo/files, killzones, sessions, paths, run-id format, Modal volumes/GPU |
| Data | `data/loaders.py` | HF download+cache, MT4 CSV → UTC OHLCV parquet, validation (gaps/dupes) |
| Data | `data/sessions.py` | NY sessions, killzone flags, cyclical time (IANA tz, DST-safe) |
| Data | `data/news.py` | news.csv → event flags `[t−15m, t+30m]`, high-impact mask |
| Features | `features/ict.py` | FVG, swings, MSS, liquidity sweeps, order blocks (vectorised, closed bars) |
| Features | `features/microstructure.py` | ATR, range/body/wick, returns, vol, Amihud ILLIQ, Roll spread, OFI, VWAP dev |
| Features | `features/temporal.py` | HTF context (`closed/label=left` + `shift(1)`), fracdiff (FFD) returns |
| Labels | `labels.py` | confluence events + triple-barrier label, MFE/MAE in R (no lookahead) |
| Models | `models/baseline.py` | LightGBM 3-class advisor (fallback XGBoost) |
| Models | `models/calibration.py` | isotonic/temperature calibration + APS conformal sets over {short,flat,long} |
| Models | `models/registry.py` | run dirs `runs/<run_id>`, push model to HF Hub (`h0d4r1/sbdrl-models`) + model card |
| Eval | `eval/walkforward.py` | anchored walk-forward, purged/embargoed k-fold |
| Eval | `eval/metrics.py` | PR-AUC/Brier/ECE/MCC, expectancy/hit/payoff/maxDD/Sharpe/Sortino, DSR, PBO |
| Eval | `eval/backtest.py` | cost-aware per-bar strategy return (execute at t+1) |
| CLI | `cli.py` | `sbdrl ingest|eda|features|label|train|eval` |

## Compute: local vs Modal (ADR-0004)
- **Local `.venv`**: code, tests, EDA on cached data, commit. CPU only.
- **Modal** (dedicated `.venv-modal`): all heavy/long runs — ingest, full EDA, training (GPU
  L40S default), eval. Ephemeral: `modal run` starts functions, they write to Volumes and exit —
  you pay only while running. Volumes: `/data` (HF cache), `/runs/<run_id>`, `/models`,
  `/root/.cache/huggingface`. Secrets: `hf-token`. Details in `docs/sops.md` + `modal_app/app.py`.

## Storage & versioning
- **Data**: HF `h0d4r1/SPX` is the source of truth; local `data/` is a gitignored cache (rebuilt by
  `sbdrl ingest`). Processed features cached as parquet in `data/processed/`.
- **Runs**: `runs/<run_id>/{config.json, metrics.json, artifacts/...}` locally; on Modal the same
  under `/runs/<run_id>` on the `sbdrl-runs` Volume. `run_id = <exp>-<git_sha>-<ts>`.
- **Models**: final models pushed to HF Hub `h0d4r1/sbdrl-models` as a versioned folder (GBM +
  calibrator + conformal quantiles + label spec + model card with metrics/seed/dataset revision).
  MLflow optional for tracking (`requirements-ml.txt`). See `docs/models.md`, ADR-0006.
- **Code**: git, SemVer tags, conventional commits; model versions tracked separately in
  `docs/models.md` + `docs/changes.md`.

## Key invariants
- **No lookahead** anywhere (features closed-bar + `shift(1)`, labels use post-event bars only,
  backtest executes at t+1). Enforced by `tests/`.
- **UTC internally**; NY killzones derived via IANA tz. CSV source tz is a validated assumption.
- **No binaries in git** (pre-commit rejects model/data files).
- Killzone restriction: signals only inside `In_SB_Window`; outside → flat.
