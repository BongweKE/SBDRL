#!/usr/bin/env bash
# W48 part A arms — per-killzone act threshold (--p-thresh-kz, W47-diag D1b) +
# pool subset arms (drop SI / NQ / GC, W47-diag D5). Code: feat/w48-pmthresh.
#
# Base config (W46/W47 convention): pool parquet + labels suffix w45_slsweep_tpdol_v2,
# news-only cell --extra-drop-cols htf_,ote_,sess_,dl_ (127 feats),
# --dataset syncster-data/historical-market-data --symbol POOL --gpu L40S
# --train-days 365 --step-days 15 --val-folds 8 --min-train-events 30
# --alpha-margin 0.12 --min-act-rate 0.20 --cal-method shrink --cal-mondrian.
# Eval: --job eval --run-id <id> --matrix-size 95 --symbol POOL.
# Gates (local, after pulling the run dir): scripts/eval_gate.py <m.json>
#   --profile v2|v4 --exclude-killzones SB_London --oos <oos.parquet>   (see gates.sh)
#
# ORDER MATTERS: --job features-pool rewrites the SHARED /runs/features_label_summary_
# POOL.json cost model, so each subset pool is built immediately before its arm's
# train+eval, and the 5sym pool is rebuilt LAST to restore the 5sym POOL summary
# (Q1/Q2/Q6 evals read it).
set -euo pipefail
cd "$(dirname "$0")/../../../.."   # worktree root
MODAL="${MODAL:-/home/pro-g/ProG/SBDRL/.venv-modal/bin/modal}"
DATASET="syncster-data/historical-market-data"
SUF="w45_slsweep_tpdol_v2"
BASE="--dataset $DATASET --symbol POOL --train-days 365 --step-days 15 --val-folds 8 \
  --min-train-events 30 --alpha-margin 0.12 --min-act-rate 0.20 \
  --cal-method shrink --cal-mondrian \
  --extra-drop-cols htf_,ote_,sess_,dl_"

pool() { # pool <symbols-comma>  -> builds features_pool_<syms>_<SUF>.parquet + labels
  echo "=== FEATURES-POOL $1 ==="
  $MODAL run modal_app/app.py --job features-pool --symbols "$1" \
    --label-suffix "$SUF" --dataset "$DATASET"
}

train_arm() { # train_arm <exp> <symbols-comma> [extra train flags...]
  local exp="$1" syms="$2"; shift 2
  local tag; tag=$(echo "$syms" | tr ',' '-')
  echo "=== TRAIN $exp ==="
  $MODAL run modal_app/app.py --job train --exp "$exp" --gpu L40S \
    $BASE \
    --features-file "features_pool_${tag}_${SUF}.parquet" \
    --labels-file "labels_pool_${tag}_${SUF}.parquet" "$@"
}

eval_arm() { # eval_arm <run_id>
  echo "=== EVAL $1 ==="
  $MODAL run modal_app/app.py --job eval --run-id "$1" --matrix-size 95 --symbol POOL
}

# Usage:
#   bash docs/analysis/w48/scripts/run_arms.sh pool4          # build the 4sym pool
#   bash docs/analysis/w48/scripts/run_arms.sh train Q3 <run-args...>
#   bash docs/analysis/w48/scripts/run_arms.sh eval <run_id> [<run_id> ...]
#   bash docs/analysis/w48/scripts/run_arms.sh all             # full sequence below
case "${1:-}" in
  pool5) pool "ES,NAS100USD,NQ,GC,SI" ;;
  pool4) pool "ES,NAS100USD,NQ,GC" ;;
  pool3) pool "ES,NAS100USD,NQ" ;;
  pool2) pool "ES,NAS100USD" ;;
  train) shift; train_arm "$@" ;;
  eval) shift; for r in "$@"; do eval_arm "$r"; done ;;
  all)
    # Q3/Q4/Q5 subset arms first (each pool build immediately precedes its eval)
    pool "ES,NAS100USD,NQ,GC"
    train_arm pool-w48-q3-4sym-pm070 "ES,NAS100USD,NQ,GC" --p-thresh-kz SB_PM=0.70
    pool "ES,NAS100USD,NQ"
    train_arm pool-w48-q4-3sym-pm070 "ES,NAS100USD,NQ" --p-thresh-kz SB_PM=0.70
    pool "ES,NAS100USD"
    train_arm pool-w48-q5-2sym-pm070 "ES,NAS100USD" --p-thresh-kz SB_PM=0.70
    # restore the 5sym pool + POOL cost-model summary, then the 5sym arms
    pool "ES,NAS100USD,NQ,GC,SI"
    train_arm pool-w48-q1-5sym-pm070 "ES,NAS100USD,NQ,GC,SI" --p-thresh-kz SB_PM=0.70
    train_arm pool-w48-q2-5sym-pm065 "ES,NAS100USD,NQ,GC,SI" --p-thresh-kz SB_PM=0.65
    train_arm pool-w48-q6-5sym-ctrl "ES,NAS100USD,NQ,GC,SI"
    ;;
  *) echo "usage: $0 pool5|pool4|pool3|pool2|train <exp> <syms> [flags...]|eval <run_id>...|all" >&2; exit 2 ;;
esac
