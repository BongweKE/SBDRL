#!/usr/bin/env bash
# Install git hooks (pre-push guard). Run once after clone.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
chmod +x .githooks/pre-push
git config core.hooksPath .githooks
echo "hooks installed: core.hooksPath=.githooks"
