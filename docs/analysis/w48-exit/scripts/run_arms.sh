#!/usr/bin/env bash
# W48 part B (exit-window / time-stop sweep) — vertical-barrier window as label variants
# on the 5sym pool news-only cell, DEFAULT threshold act rule. Branch feat/w48-exit on
# origin/main @ c4beff3. Code change in this PR: SBDRL_EXTRA_COMBOS env cells
# (src/sbdrl/labels.py) + --extra-combos passthrough on --job features (modal_app/app.py).
#
# W47-diag #3 (docs/analysis/w47-diag/report.md D3/D4): optimal time-stop ~30-45 bars,
# holds >45 bars = -0.43R net AM, TP optimum 1-2R. Sweep vertical_bars (v token) on the
# champion cell w45_slsweep_tpdol (confluence window 45, sl sweep_extreme, tp dol):
#   X1 w45_v30_slsweep_tpdol   (time-stop 30)
#   X2 w45_v45_slsweep_tpdol   (time-stop 45)
#   X3 w45_slsweep_tpdol_v2    (time-stop 60 = default vertical; EXISTING pool; control)
#   X4 w45_v15_slsweep_tpdol   (time-stop 15)
#   X5 w45_v45_slsweep         (time-stop 45, tp stays default 2R — isolates tpdol)
#
# Step 0 (labels, CPU, per symbol): emit the 4 new per-symbol label cells via --extra-combos:
#   for s in ES NAS100USD NQ GC SI; do
#     $MODAL run modal_app/app.py --job features --variants --window 30 \
#       --dataset syncster-data/historical-market-data --symbol $s \
#       --extra-combos "w=45,v=15,sl=sweep_extreme,tp=dol;w=45,v=30,sl=sweep_extreme,tp=dol;w=45,v=45,sl=sweep_extreme,tp=dol;w=45,v=45,sl=sweep_extreme"
#   done
# Step 1 (pools, CPU): features-pool per new suffix (X3 pool already exists on the volume):
#   $MODAL run modal_app/app.py --job features-pool --dataset syncster-data/historical-market-data \
#     --symbols ES,NAS100USD,NQ,GC,SI --label-suffix <SUF>
# Step 2 (below, trains): W46 base cell flags, news-only (drop htf_,ote_,sess_,dl_ = 127 feats).
set -euo pipefail
cd "$(dirname "$0")/../../../.."   # worktree root
MODAL="${MODAL:-/home/pro-g/ProG/SBDRL/.venv-modal/bin/modal}"
SYMS="ES-NAS100USD-NQ-GC-SI"
DATASET="syncster-data/historical-market-data"
BASE="--dataset $DATASET --symbol POOL --train-days 365 --step-days 15 --val-folds 8 \
  --min-train-events 30 --alpha-margin 0.12 --min-act-rate 0.20 \
  --cal-method shrink --cal-mondrian \
  --extra-drop-cols htf_,ote_,sess_,dl_"

run_arm() { # run_arm <exp> <label-suffix>
  local exp="$1" suf="$2"
  echo "=== TRAIN $exp (labels suffix $suf) ==="
  $MODAL run modal_app/app.py --job train --exp "$exp" --gpu L40S \
    $BASE \
    --features-file features_pool_${SYMS}_${suf}.parquet \
    --labels-file labels_pool_${SYMS}_${suf}.parquet
}

eval_arm() {
  echo "=== EVAL $1 ==="
  $MODAL run modal_app/app.py --job eval --run-id "$1" --matrix-size 95 --symbol POOL
}
# Usage: bash docs/analysis/w48-exit/scripts/run_arms.sh eval <run_id>...
if [ "${1:-}" = "eval" ]; then shift; for r in "$@"; do eval_arm "$r"; done; exit 0; fi

# --- the 5 arms (<=5 train+eval budget) ---------------------------------------
run_arm pool-w48-x1-v30 w45_v30_slsweep_tpdol
run_arm pool-w48-x2-v45 w45_v45_slsweep_tpdol
run_arm pool-w48-x3-v60ctrl w45_slsweep_tpdol_v2
run_arm pool-w48-x4-v15 w45_v15_slsweep_tpdol
run_arm pool-w48-x5-v45slsweep w45_v45_slsweep
