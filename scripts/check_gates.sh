#!/usr/bin/env bash
# Local pre-push gate bundle: lint + typecheck + tests + ADR check. See docs/ci-cd.md.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
VENV="${VENV:-.venv/bin}"
echo "== ruff ==";        "$VENV/ruff" check src tests modal_app
echo "== ruff format =="; "$VENV/ruff" format --check src tests modal_app || true
echo "== mypy ==";        "$VENV/mypy" src/sbdrl
echo "== pytest ==";      PYTHONPATH=src "$VENV/pytest" -m "not slow" -q
echo "== adr check ==";   bash scripts/check_adrs.sh
echo "ALL GATES PASSED"
