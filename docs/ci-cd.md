# CI/CD

Adapted from hodaripay/acAIcia (full playbook: `docs/research/inbox/devops-playbook.md`); fintech-only
controls dropped. Conventions locked by ADR-0008.

## Branching & PRs
- `main` is protected (`.githooks/pre-push` blocks direct pushes; escape `ALLOW_MAIN_PUSH=1`).
- Branches: `feat/ fix/ docs/ ci/ ml/ data/ <slug>`. PR title = conventional commit, enforced by
  regex in `pr.yml` (`^(feat|fix|docs|chore|ci|ml|data|refactor|test|style)(\(.+\))?: .+`).
- PR template (`.github/PULL_REQUEST_TEMPLATE.md`): summary, tests, **docs updated** checklist,
  **ADR** (`Decision: ADR-NNNN` or "n/a"), model-eval gate note.
- CODEOWNERS: `/src/sbdrl/models/`, `/src/sbdrl/eval/`, `/evals/`, `/docs/adrs/`, `/.github/`.

## Pipelines (`.github/workflows/`)
- **`pr.yml`** (every PR + push to main): title-check → gitleaks → ruff → mypy → `pytest -m "not slow"`
  → **data-validation** (schema/row-counts/no-NaN/tz round-trip vs HF `h0d4r1/SPX` pinned by revision)
  → **model-eval gate** (run `sbdrl eval` on a small pinned slice; fail if worse than
  `evals/baseline.json`) → **ADR check** (`scripts/check_adrs.sh`) → import/build smoke
  (`python -c "import sbdrl"`). Fork PRs without secrets skip the eval gate (mock fallback).
- **`gpu-smoke.yml`** (optional, `workflow_dispatch` + label `gpu`): tiny Modal training smoke
  (`modal run modal_app/app.py --job train --exp ci-smoke --gpu T4`) to prove GPU wiring.
- Dependabot (`.github/dependabot.yml`): weekly minor/patch for pip + actions; majors manual.

## Hooks
- `scripts/install_hooks.sh` → `git config core.hooksPath .githooks` (pre-push guard).
- `.pre-commit-config.yaml`: ruff, ruff-format, trailing-whitespace, check-yaml/json,
  check-added-large-files (2 MB), detect-private-key, **reject model/data binaries**
  (`*.safetensors|pt|pth|ckpt|zip|onnx|pkl|joblib|parquet|feather`), gitleaks.

## Secrets
- GitHub Actions (CI-only): `HF_TOKEN`, `MODAL_TOKEN` — set via `scripts/setup_secrets.sh`
  (`gh secret set`). Runtime: Modal secret `hf-token`. Never commit values (gitleaks).
- `scripts/check_gates.sh` = the local pre-push gate bundle (ruff+mypy+pytest+adr).

## Releases & versioning
- Code: SemVer `vX.Y.Z` tags, changelog in `docs/changes.md`; CI guards tag↔version match.
- Models: versioned separately on HF Hub `h0d4r1/sbdrl-models/<name>@vX.Y.Z` + model card; recorded
  in `docs/models.md` + `docs/changes.md`. Eval gate must pass before a model version is promoted.
- Rollback: revert the PR, or repoint serving to the previous model version.

## Run the gates locally
```bash
bash scripts/check_gates.sh        # ruff + mypy + pytest(not slow) + adr check
pre-commit run --all-files
```
