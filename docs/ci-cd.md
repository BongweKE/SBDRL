# CI/CD

Adapted from hodaripay/acAIcia (full playbook: `docs/research/inbox/devops-playbook.md`); fintech-only
controls dropped. Conventions locked by ADR-0008 (amended 2026-03-30, ROUND5 infra-ci).

## Branching & PRs
- `main` is protected (`.githooks/pre-push` blocks direct pushes; escape `ALLOW_MAIN_PUSH=1`).
- Branches: `feat/ fix/ docs/ ci/ ml/ data/ <slug>`. PR title = conventional commit, enforced by
  regex in `pr.yml` (`^(feat|fix|docs|chore|ci|ml|data|refactor|test|style)(\\(.+\\))?: .+`).
- PR template (`.github/PULL_REQUEST_TEMPLATE.md`): summary, tests, **docs updated** checklist,
  **ADR** (`Decision: ADR-NNNN` or "n/a"), model-eval gate note.
- CODEOWNERS: `/src/sbdrl/models/`, `/src/sbdrl/eval/`, `/evals/`, `/docs/adrs/`, `/.github/`.
- Python: `.python-version` = **3.12** = CI (`actions/setup-python`) = Modal image
  (`modal_app/app.py`). Local `.venv` may be 3.14 — keep deps compatible with both.

## Pipelines (`.github/workflows/`)
- Both workflows set `permissions: contents: read` (least-privilege GITHUB_TOKEN).
- **`pr.yml`** (every PR + push to the listed branch globs): title-check → **gitleaks**
  (pinned v8.30.1 binary, **sha256-verified before extraction**, config `.gitleaks.toml` with no
  blanket path allowlists) → ruff → ruff-format → mypy → `pytest -m "not slow"` →
  **data-validation** (`scripts/validate_data.py` downloads the HF dataset at the **pinned
  revision** — full sha from `evals/baseline.json` — and asserts schema/integrity, so dataset
  drift on `main` cannot pass) → **model-eval gate** (runs `scripts/eval_gate.py` vs
  `evals/baseline.json`; **currently `allow-failure: true` with a TODO(ROUND5 P1)** because the
  real edge gate is not merged yet — it must never silently pass; fork PRs without `HF_TOKEN`
  skip loudly with a warning) → **ADR check** (`scripts/check_adrs.sh`) → import/build smoke
  (`python -c "import sbdrl"`).
- **`gpu-smoke.yml`** (optional; runs only on `workflow_dispatch` or a PR labeled `gpu` — never
  on every infra PR): tiny `modal run modal_app/app.py --job gpu-check --gpu T4` that **asserts
  GPU presence in the logs** (the container prints `GPU OK: ...` and fails loudly if `--gpu` was
  requested but no GPU is visible; CI greps for `GPU OK`), skips cleanly (warning, exit 0) when
  Modal secrets are unset or there is no GPU quota. Optional dispatch input `smoke_train=true`
  adds a short train slice (`--job train --exp ci-smoke --gpu T4 --timeout-s 900`); it needs
  `features.parquet` on the `sbdrl-data` Volume. Step-level secrets, pinned `modal==1.7.0` from
  `requirements-modal.txt`.
- Dependabot (`.github/dependabot.yml`): weekly minor/patch for pip + actions; majors manual.

## Hooks
- `scripts/install_hooks.sh` → `git config core.hooksPath .githooks` (pre-push guard).
- `.pre-commit-config.yaml`: ruff, ruff-format, trailing-whitespace, check-yaml/json,
  check-added-large-files (2 MB), detect-private-key, **reject model/data binaries**
  (`*.safetensors|pt|pth|ckpt|zip|onnx|pkl|joblib|parquet|feather`), gitleaks **v8.30.1**
  (`.gitleaks.toml`: no blanket `docs/`/`tests/` allowlists — only specific verified
  false-positive entries with comments; extra rules for `ghp_`/`github_pat_`/Slack/AWS keys).

## Secrets
- GitHub Actions (CI-only): `HF_TOKEN`, `MODAL_TOKEN_ID`, `MODAL_TOKEN_SECRET` — set via
  `scripts/setup_secrets.sh` (`gh secret set`). Never commit values (gitleaks).
- Modal runtime (workspace `ciforicraf-ai`), two project-owned secrets mounted by
  `modal_app/app.py` with `required_keys=["HF_TOKEN"]` (loud failure if missing):
  - `sbdrl-hf-write` — write-scoped `HF_TOKEN` for pushes to `h0d4r1/sbdrl-models` (mounted only on `--push`; dataset `h0d4r1/SPX` is public at the pinned revision, so reads need no secret).
    Create: `modal secret create sbdrl-hf-write HF_TOKEN=<write token> --force`
  `modal secret create sbdrl-hf-write HF_TOKEN=<write-scoped> --force`.
- `scripts/check_gates.sh` = the local pre-push gate bundle (ruff + ruff-format + mypy + pytest
  + adr). It must match CI exactly: **no `|| true` on required steps** (ROUND5 MEDIUM-9 — only
  genuinely optional steps may use it, with a comment).

## Modal images & deps
- `requirements-modal.txt` is the **locked** dependency set, parsed by `modal_app/app.py` into
  the image (`image-base` + `image-train` sections) and installed by CI for the modal CLI
  (`client`: `modal==1.7.0`). `add_local_dir` is anchored to the app file location (not CWD).
  `HF_HUB_ENABLE_HF_TRANSFER` is NOT set (hf_transfer not installed; downloads use `requests`).

## Releases & versioning
- Code: SemVer `vX.Y.Z` tags, changelog in `docs/changes.md`; CI guards tag↔version match.
- Models: versioned separately on HF Hub `h0d4r1/sbdrl-models/<name>@vX.Y.Z` + model card; recorded
  in `docs/models.md` + `docs/changes.md`. Eval gate must pass before a model version is promoted.
- Rollback: revert the PR, or repoint serving to the previous model version.

## Run the gates locally
```bash
bash scripts/check_gates.sh        # ruff + ruff-format + mypy + pytest(not slow) + adr check
pre-commit run --all-files
```
