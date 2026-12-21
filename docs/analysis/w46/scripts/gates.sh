#!/usr/bin/env bash
# W46 gates — run locally in the worktree per arm: gate v2 AND v4, excl-London,
# --oos recompute at N=95 (same protocol as W42/W43/W44/W45).
# Usage: bash docs/analysis/w46/scripts/gates.sh <run_id> [<run_id> ...]
set -euo pipefail
cd "$(dirname "$0")/../../../.."   # worktree root
mkdir -p /tmp/w46-gates
for r in "$@"; do
  for prof in v2 v4; do
    PYTHONPATH=src .venv/bin/python scripts/eval_gate.py "runs/${r}-metrics.json" \
      --profile "$prof" --exclude-killzones SB_London --oos "runs/${r}-oos.parquet" \
      > "/tmp/w46-gates/${r}-${prof}.txt" 2>&1 || true
    echo "gate $prof $r -> /tmp/w46-gates/${r}-${prof}.txt: $(grep RESULT /tmp/w46-gates/${r}-${prof}.txt || tail -1 /tmp/w46-gates/${r}-${prof}.txt)"
  done
done
