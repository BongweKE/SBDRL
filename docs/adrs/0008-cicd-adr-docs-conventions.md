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

## Amendment 2026-03-30 (ROUND5 infra-ci review) — secrets names, gitleaks, python pin, eval-gate honesty
- **Secrets**: GitHub CI secrets are `HF_TOKEN`, `MODAL_TOKEN_ID`, `MODAL_TOKEN_SECRET`
  (the old `MODAL_TOKEN` name is retired). Modal runtime secrets: `sbdrl-secrets` (read) +
  `sbdrl-hf-write` (push to `h0d4r1/sbdrl-models`); see ADR-0004 amendment and docs/sops.md §5.
- **gitleaks**: pinned v8.30.1 in both `pr.yml` (sha256-verified download before extraction) and
  `.pre-commit-config.yaml`. `.gitleaks.toml` has **no blanket path allowlists** (`docs/`,
  `tests/` are scanned); only specific verified false-positive entries with comments, plus
  rules for `ghp_`, `github_pat_`, Slack `xox…`, AWS `AKIA…`.
- **Python**: `.python-version` = 3.12 (committed) = CI = Modal image; local `.venv` 3.14
  tolerated, deps kept compatible with both.
- **Eval-gate honesty**: `model-eval-gate` in `pr.yml` is `allow-failure: true` with a
  `TODO(ROUND5 P1)` until `scripts/eval_gate.py` implements the real edge gate — it must never
  silently pass as green. Fork PRs without `HF_TOKEN` skip with a loud `::warning::`.
- **Local gates == CI**: `scripts/check_gates.sh` no longer swallows `ruff format --check` with
  `|| true`; only genuinely optional steps may use `|| true`, each with a comment.
- **Workflows**: `permissions: contents: read` on all workflows; `gpu-smoke.yml` runs only on
  `workflow_dispatch` or PRs labeled `gpu`, asserts GPU presence in logs (`GPU OK`), and skips
  cleanly on missing Modal secrets / GPU quota. Modal image deps locked via
  `requirements-modal.txt`.

## Amendment 2026-12-16 (coordinator) — public dataset, single runtime secret
- `h0d4r1/SPX` is public at the pinned revision, so the Modal runtime secret `sbdrl-secrets`
  (read) is retired; only `sbdrl-hf-write` remains, mounted on `--push` (see ADR-0004 amendment
  2026-12-16 and docs/sops.md §5).
