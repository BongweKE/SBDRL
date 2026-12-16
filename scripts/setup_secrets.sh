#!/usr/bin/env bash
# Push CI-only secrets to GitHub Actions. Requires `gh` auth. Never prints values.
# Usage: HF_TOKEN=hf_... MODAL_TOKEN_ID=... MODAL_TOKEN_SECRET=... bash scripts/setup_secrets.sh
# (ROUND5 infra-ci HIGH-5: GitHub CI secrets are HF_TOKEN + MODAL_TOKEN_ID + MODAL_TOKEN_SECRET;
#  Modal runtime secrets are the two project-owned ones created below.)
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
repo=$(git remote get-url origin | sed -E 's#.*github.com[:/](.+/.+?)(\.git)?$#\1#')
echo "setting secrets on $repo"
[ -n "${HF_TOKEN:-}" ] && gh secret set HF_TOKEN --body "$HF_TOKEN" --repo "$repo"
[ -n "${MODAL_TOKEN_ID:-}" ] && gh secret set MODAL_TOKEN_ID --body "$MODAL_TOKEN_ID" --repo "$repo"
[ -n "${MODAL_TOKEN_SECRET:-}" ] && gh secret set MODAL_TOKEN_SECRET --body "$MODAL_TOKEN_SECRET" --repo "$repo"
echo "done. Modal runtime secrets (separate, workspace ciforicraf-ai):"
echo "  modal secret create sbdrl-secrets  HF_TOKEN=hf_...            --force   # read: h0d4r1/SPX dataset"
echo "  modal secret create sbdrl-hf-write HF_TOKEN=<write-scoped>    --force   # push: h0d4r1/sbdrl-models"
