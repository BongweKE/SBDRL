#!/usr/bin/env bash
# Local pre-push gate bundle: lint + typecheck + tests + ADR check. See docs/ci-cd.md.
# Must match CI (pr.yml) exactly: NO step here may be swallowed with `|| true` —
# only genuinely optional steps may use it, and each such use needs a comment saying why
# it is optional. (ROUND5 infra-ci MEDIUM-9: `ruff format --check` used to be `|| true`
# here while CI failed on it, so "ALL GATES PASSED" meant different things locally vs CI.)
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
VENV="${VENV:-.venv/bin}"
echo "== ruff ==";        "$VENV/ruff" check src tests modal_app
echo "== ruff format =="; "$VENV/ruff" format --check src tests modal_app
echo "== mypy ==";        "$VENV/mypy" src/sbdrl
echo "== pytest ==";      PYTHONPATH=src "$VENV/pytest" -m "not slow" -q
echo "== adr check ==";   bash scripts/check_adrs.sh
echo "ALL GATES PASSED"
