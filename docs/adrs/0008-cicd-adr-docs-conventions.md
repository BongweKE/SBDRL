# ADR-0008: CI/CD, ADR, docs, secrets, hooks conventions
- **Status:** accepted
- **Date:** 2026-03-30

## Context
Repo had no CI, no hooks, no ADR process, no docs rule. Patterns adapted from `hodaripay` /
`acAIcia` (see `docs/research/inbox/devops-playbook.md`); fintech-only controls (SoD for money,
ledger backups, signed APKs) intentionally dropped.

## Decision
- **Branching/PR**: `main` protected; feature branches (`feat/fix/docs/ci/ml/data/`); conventional-
  commit PR titles enforced by regex; PR template with tests+docs+ADR checklist; CODEOWNERS.
- **CI** (`pr.yml`): title → gitleaks → ruff → mypy → pytest (CPU, `-m 'not slow'`) → data-validation
  (HF pinned revision) → model-eval gate vs `evals/baseline.json` → ADR check (`check_adrs.sh`) →
  import smoke. Optional labeled GPU smoke via Modal. See `docs/ci-cd.md`.
- **ADRs**: MADR 4.0 in `docs/adrs/`, immutable, `superseded by` lifecycle, enforced by CI.
- **Docs rule**: a feature is not done until the relevant doc is updated (AGENTS.md §4).
- **Secrets**: never in git (gitleaks); GitHub CI secrets `HF_TOKEN`, `MODAL_TOKEN` via
  `scripts/setup_secrets.sh`; runtime secrets in Modal (`hf-token`); fork PRs use mock fallbacks.
- **Hooks**: `core.hooksPath=.githooks`, `pre-push` blocks protected branches (`ALLOW_MAIN_PUSH=1`
  escape); `.pre-commit-config.yaml` = ruff, ruff-format, whitespace, large-file + model-binary
  rejection, gitleaks.
- **Releases**: SemVer tags for code; models versioned separately on HF Hub with model cards.

## Consequences
- PRs are gated and consistent; decisions and docs stay in sync; secrets and binaries can't leak.
