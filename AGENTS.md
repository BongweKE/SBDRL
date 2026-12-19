# AGENTS.md — SBDRL: Silver Bullet ML Advisor

Read this first after `git pull`. It is the strategic brief for continuing this project with Vibe CLI.
Keep it updated as the project evolves.

## 1. Project

Build a **high-confidence ML advisor** for the ICT **Silver Bullet** intraday setup on S&P 500
(SPX/ES) 1-minute data. The advisor watches the three Silver Bullet killzones (New York time:
03:00–04:00 London, **10:00–11:00 NY AM (primary)**, 14:00–15:00 NY PM) and, when a
liquidity-sweep + market-structure-shift + fair-value-gap confluence fires, emits a
**direction + calibrated probability + conformal set** with confidence metrics.

**Model choice (decided, ADR-0002): supervised gradient-boosted trees (LightGBM) on engineered
microstructure features — NOT end-to-end DRL for signals.** 21 prior DRL runs (see
git history (pre-groundwork commits; recover via `git checkout <sha> -- git history (pre-groundwork commits)`) and `docs/research/inbox/prior-experiments.md`) were unstable (agent paralysis,
reward hacking, degenerate metrics, no out-of-sample test). DRL survives only as an optional
bet-sizing meta-layer on frozen GBM signals (`requirements-drl.txt`, research sandbox).

Strategy source of truth: `docs/strategy.md` (from `/home/pro-g/NOTES/Trading/Models/`).
Architecture: `docs/architecture.md`. Decisions: `docs/adrs/`. Research/build plan:
`docs/research-plan.md`. Dev-vs-cloud workflow: `docs/sops.md`.

## 2. Current state

- Branch `feat/groundwork-v2`: legacy scripts/notebooks moved to git history (pre-groundwork commits; recover via `git checkout <sha> -- git history (pre-groundwork commits)`); new package
  `src/sbdrl/` (data → features → labels → models → eval → CLI), `modal_app/` for ephemeral
  compute, `tests/`, `docs/`. Root is clean.
- Data: Hugging Face dataset `h0d4r1/SPX` (public, apache-2.0) — yearly 1-min MT4 CSVs
  `DAT_MT_SPXUSD_M1_YYYY.csv` (2010–2023, no 2013) + `news.csv`. Canonical internal format:
  UTC `DatetimeIndex` + `Open,High,Low,Close,Volume` (`src/sbdrl/data/loaders.py`).
- Modal is authenticated (workspace `ciforicraf-ai`); use a dedicated `.venv-modal` (never the
  project `.venv`) — see `docs/sops.md`.

## 3. Repo layout

```
src/sbdrl/        config · data (HF ingest, tz-safe killzones, news) · features (ICT/micro/HTF/fracdiff)
                  labels (triple-barrier) · models (GBM + calibration/conformal + registry) · eval (WFO, metrics, backtest) · cli
modal_app/        modal App: ephemeral ingest/eda/train/eval functions, Volumes /data /runs /models, GPU
tests/            pytest (data schema/DST, FVG/MSS known-answer, triple-barrier no-lookahead, eval leakage)
docs/             index · architecture · strategy · data · features · models · evaluation · research-plan ·
                  sops · ci-cd · changes · adrs/ (MADR) · council/ (expert-round syntheses) · research/
scripts/          check_gates.sh · check_adrs.sh · install_hooks.sh · setup_secrets.sh
.github/          workflows/pr.yml (+ optional gpu-smoke) · CODEOWNERS · PR/issue templates
archive/            (empty in tree — legacy pre-groundwork scripts/notebooks live in git history only,
                     recover via `git checkout <pre-groundwork-sha> -- archive/legacy/`; learnings in
                     docs/research/inbox/ + docs/council/)
data/  runs/  models/   gitignored — rebuilt from HF / written by runs; never commit binaries
```

## 4. The rules (IMPORTANT)

- **Documentation rule.** A feature is NOT done until docs are updated: new/changed data schema →
  `docs/data.md`; new feature → `docs/features.md`; new/changed model → `docs/models.md`; new eval
  metric/protocol → `docs/evaluation.md`; new run/CI behavior → `docs/sops.md` / `docs/ci-cd.md`;
  version bumps → `docs/changes.md`; new gotcha → one-line note here + `docs/sops.md`. Every PR's
  template has a docs checklist.
- **ADR rule.** Any architecturally significant decision (new dependency, data/model contract change,
  security, infra/CI pattern, **new model architecture / dataset version / eval-threshold change**) gets
  a MADR ADR in `docs/adrs/NNNN-title.md` (draft `proposed` before coding, ship in the same PR, mark
  `superseded by` when replaced). `scripts/check_adrs.sh` enforces this in CI.
- **Continuous learning rule.** When a task costs real research time or reveals a non-obvious fact,
  capture it immediately in the relevant doc or a dated `docs/council/` / `docs/research/` note — never
  leave it only in chat.
- **No lookahead, ever.** Features use closed bars only; HTF context is `resample(closed='left',
  label='left').shift(1)`; labels use only bars after the event; backtest executes at t+1. Tests in
  `tests/` enforce this.
- **No model/data binaries in git.** `*.safetensors|pt|pth|ckpt|zip|pkl|joblib|parquet` are rejected by
  pre-commit; they live on HF Hub / Modal Volumes / GCS. `data/`, `runs/`, `models/` are gitignored.
- **Timezones:** store UTC; derive NY killzones via IANA tz (`America/New_York`) — never fixed offsets
  across DST. The CSV source tz is an assumption (`config.SOURCE_TZ`) validated in EDA.

## 5. Pipeline — always follow this for changes

1. Branch `feat/<slug>` (or `fix/`, `docs/`, `ci/`, `ml/`, `data/`) from `main`; conventional-commit PR
   title (`feat: ...`); PR template checklist (tests + docs + ADR if applicable).
2. Local gates before pushing: `pip install -r requirements-dev.txt && ruff check src tests modal_app &&
   mypy src/sbdrl && pytest -m 'not slow'`. Then `pre-commit run --all-files` (gitleaks included).
3. CI (`pr.yml`) re-runs gates + data-validation + model-eval gate vs committed baseline + ADR check.
4. Heavy runs (ingest/eda/train/eval) go to **Modal** (`docs/sops.md`), never local GPU; artifacts to
   `runs/<run_id>` locally and `/runs/<run_id>` on the Volume; final models pushed to HF
   (`h0d4r1/sbdrl-models`) with a model card.
5. `main` is protected (pre-push hook blocks direct pushes; escape hatch `ALLOW_MAIN_PUSH=1`).

## 6. Environment / access map

- **Local (this machine):** `.venv` (Python 3.14) for code + tests + commit. Editable install:
  `.venv/bin/pip install -e .`.
- **Modal:** dedicated `.venv-modal` + `modal setup`; `modal run modal_app/app.py --job ...`. Secrets:
  `acaicia-llm-secrets` (HF_TOKEN: dataset read + model push). Volumes: `sbdrl-data`, `sbdrl-runs`,
  `sbdrl-models`, `sbdrl-hf-cache`.
- **Hugging Face:** dataset `h0d4r1/SPX` (read), model repo `h0d4r1/sbdrl-models` (write, via `hf-token`).
- **GitHub:** `BongweKE/SBDRL` (origin). CI secrets to set via `scripts/setup_secrets.sh`:
  `HF_TOKEN`, `MODAL_TOKEN` (CI-only; runtime secrets live in Modal/GitHub env, never committed).

## 7. Pitfalls already fixed (don't re-debug)

- Legacy code treated bar hour as NY hour with no tz localisation and no DST handling → fixed in
  `data/loaders.py` (explicit `source_tz` → UTC) and `data/sessions.py` (IANA tz). Validate assumption
  in EDA before trusting killzone alignment.
- Legacy env `info` lacked keys the eval read (Sharpe ≡ 0) → new `eval/metrics.py` computes from the
  strategy return series directly, not from env `info`.
- Legacy stored models in ephemeral Colab dirs → now `runs/<run_id>` + Modal Volume + HF Hub.
- **RAM/disk hygiene (2026-12-18):** heavy local artifacts are npm `_cacache` (~16G), uv/pip caches, `dashboard/.next`+`node_modules`, modal-downloaded `runs/*.parquet` (gitignored, re-pull from `sbdrl-runs` volume with `--force` when needed), and stale `/tmp` worktrees. Clean with: `npm cache clean --force`, `uv cache clean`, `pip cache purge`, `git worktree remove --force <path>`, kill stray `next-server` from local smoke tests. Runs/artifacts live on Modal volumes — never commit them.
- Legacy MBD/FDDR was O(N²·T) numpy → dropped from the v2 critical path (kept in `requirements-ml.txt`
  only if needed).
