#!/usr/bin/env bash
# W45 gates — run locally in the worktree per arm: gate v2 AND v4, excl-London,
# --oos recompute at N=95 (same protocol as W42/W43/W44).
#
# Two arm-specific fallbacks (both gate-code limitations with empty/2-block acted sets,
# worked around WITHOUT touching scripts/eval_gate.py):
#   * L1 (tp30+threshold, n_trades=4 in 2 fold-blocks): the Modal eval job crashes in
#     CPCV (k=2 >= n_blocks=2), so metrics.json is the TRAIN-written one (no eval-added
#     cost_model/overfit keys) -> gate with --costs <features_label_summary_POOL.json>
#     (pulled from sbdrl-runs). PBO/DSR rows FAIL as "missing key" — moot at n=4.
#   * L3 (tp30_slsweep+threshold, n_trades=0): the --oos recompute raises
#     "symbol and killzone series are required with cost_R_by_symbol_killzone" on an
#     empty acted set under the pooled cost model -> run WITHOUT --oos (row-filter
#     re-aggregation; pooled CI not recomputed, n=0 so moot).
#
# Usage: bash docs/analysis/w45/scripts/gates.sh <run_id> [<run_id> ...]
set -euo pipefail
cd "$(dirname "$0")/../../../.."   # worktree root
mkdir -p /tmp/w45-gates
POOL_COSTS="${POOL_COSTS:-/tmp/w45-vol/features_label_summary_POOL.json}"  # modal volume get sbdrl-runs features_label_summary_POOL.json --force
for r in "$@"; do
  COSTS=""
  case "$r" in *l1-*) COSTS="--costs $POOL_COSTS" ;; esac
  for prof in v2 v4; do
    PYTHONPATH=src .venv/bin/python scripts/eval_gate.py "runs/${r}-metrics.json" \
      --profile "$prof" --exclude-killzones SB_London --oos "runs/${r}-oos.parquet" $COSTS \
      > "/tmp/w45-gates/${r}-${prof}.txt" 2>&1 || true
    echo "gate $prof $r -> /tmp/w45-gates/${r}-${prof}.txt: $(grep RESULT /tmp/w45-gates/${r}-${prof}.txt || tail -1 /tmp/w45-gates/${r}-${prof}.txt)"
  done
  case "$r" in *l3-*)  # empty-acted fallback: no --oos
    for prof in v2 v4; do
      PYTHONPATH=src .venv/bin/python scripts/eval_gate.py "runs/${r}-metrics.json" \
        --profile "$prof" --exclude-killzones SB_London \
        > "/tmp/w45-gates/${r}-${prof}-nooos.txt" 2>&1 || true
      echo "gate $prof $r (no --oos) -> $(grep RESULT /tmp/w45-gates/${r}-${prof}-nooos.txt || tail -1 /tmp/w45-gates/${r}-${prof}-nooos.txt)"
    done
  ;; esac
done
