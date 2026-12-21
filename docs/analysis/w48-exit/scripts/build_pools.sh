#!/usr/bin/env bash
# W48-exit step 0+1 — emit the new per-symbol label cells (--extra-combos) and build the
# 5sym pools per suffix. X3's pool (w45_slsweep_tpdol_v2) already exists on sbdrl-data.
# Usage:
#   bash docs/analysis/w48-exit/scripts/build_pools.sh labels <SYM>   # one symbol, features+variants
#   bash docs/analysis/w48-exit/scripts/build_pools.sh labels-all     # all 5 symbols
#   bash docs/analysis/w48-exit/scripts/build_pools.sh pool <SUF>     # one pool
#   bash docs/analysis/w48-exit/scripts/build_pools.sh pool-all       # the 4 new suffixes
set -euo pipefail
cd "$(dirname "$0")/../../../.."   # worktree root
MODAL="${MODAL:-/home/pro-g/ProG/SBDRL/.venv-modal/bin/modal}"
DATASET="syncster-data/historical-market-data"
SYMS="ES,NAS100USD,NQ,GC,SI"
EXTRA="w=45,v=15,sl=sweep_extreme,tp=dol;w=45,v=30,sl=sweep_extreme,tp=dol;w=45,v=45,sl=sweep_extreme,tp=dol;w=45,v=45,sl=sweep_extreme"
SUFFIXES="w45_v15_slsweep_tpdol w45_v30_slsweep_tpdol w45_v45_slsweep_tpdol w45_v45_slsweep"

cmd="${1:-}"; arg="${2:-}"
case "$cmd" in
  labels)
    $MODAL run modal_app/app.py --job features --variants --window 30 \
      --dataset "$DATASET" --symbol "$arg" --extra-combos "$EXTRA" ;;
  labels-all)
    for s in ES NAS100USD NQ GC SI; do
      $MODAL run modal_app/app.py --job features --variants --window 30 \
        --dataset "$DATASET" --symbol "$s" --extra-combos "$EXTRA"
    done ;;
  pool)
    $MODAL run modal_app/app.py --job features-pool --dataset "$DATASET" \
      --symbols "$SYMS" --label-suffix "$arg" ;;
  pool-all)
    for suf in $SUFFIXES; do
      $MODAL run modal_app/app.py --job features-pool --dataset "$DATASET" \
        --symbols "$SYMS" --label-suffix "$suf"
    done ;;
  *) echo "usage: $0 labels <SYM> | labels-all | pool <SUF> | pool-all" >&2; exit 2 ;;
esac
