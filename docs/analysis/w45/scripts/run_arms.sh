#!/usr/bin/env bash
# W45 label x act-rule sweep — train+eval driver (run from the worktree root with .venv-modal).
# Code: origin/main @ f96ed68 (merged W44, PR #105). No code changes in this wave.
#
# Base config (W41 champion base / W44 D1-D5): 5sym pool v2 features (239 cols) +
# `--extra-drop-cols htf_,ote_,sess_` (news-only cell, 127 feats), train-days 365,
# step-days 15, val-folds 8, min-train-events 30, alpha-margin 0.12, min-act-rate 0.20,
# cal-method shrink + cal-mondrian, dataset syncster-data/historical-market-data,
# symbol POOL, gpu L40S. Eval: --job eval --matrix-size 95 --symbol POOL.
#
# Label variant tokens (emitted by `--job features --variants`, all at confluence
# window 30 = the features-job default; barrier cross tp_rs x sl_modes x tp_modes,
# sl_atr_mult fixed at the 1.0 config default — no variant axis exists for it):
#   ""             = w30, tp_r=2.0, sl=atr1.0, tp=2R   (default labels_<s>.parquet)
#   tp15           = w30, tp_r=1.5, sl=atr1.0, tp=2R
#   tp30           = w30, tp_r=3.0, sl=atr1.0, tp=2R   (W44 D4 labels)
#   tp30_slsweep   = w30, tp_r=3.0, sl=sweep_extreme, tp=2R
# Pools on sbdrl-data/processed (5sym = ES-NAS100USD-NQ-GC-SI):
#   features_pool_ES-NAS100USD-NQ-GC-SI[_<suffix>].parquet + labels_pool_...[_<suffix>].parquet
# L5 note: the task's tp_r=4 sl=atr1.5 cell is NOT emittable without a code change
# (tp_rs max is 3.0; there is no sl_atr_mult variant axis), so L5 runs the closest
# clean lever on the D4 label cell: tp30 labels + ev mult 1.2.
set -euo pipefail
cd "$(dirname "$0")/../../.."   # worktree root
MODAL="${MODAL:-/home/pro-g/ProG/SBDRL/.venv-modal/bin/modal}"
SYMS="ES-NAS100USD-NQ-GC-SI"
DATASET="syncster-data/historical-market-data"
BASE="--dataset $DATASET --symbol POOL --train-days 365 --step-days 15 --val-folds 8 \
  --min-train-events 30 --alpha-margin 0.12 --min-act-rate 0.20 \
  --cal-method shrink --cal-mondrian --extra-drop-cols htf_,ote_,sess_"

pool() { # pool <suffix-or-empty>
  local s="$1"
  if [ -n "$s" ]; then echo "features_pool_${SYMS}_${s}.parquet"; else echo "features_pool_${SYMS}.parquet"; fi
}
pool_lab() {
  local s="$1"
  if [ -n "$s" ]; then echo "labels_pool_${SYMS}_${s}.parquet"; else echo "labels_pool_${SYMS}.parquet"; fi
}

run_arm() { # run_arm <exp> <suffix> [extra train flags...]
  local exp="$1"; local sfx="$2"; shift 2
  echo "=== TRAIN $exp (suffix='$sfx') ==="
  $MODAL run modal_app/app.py --job train --exp "$exp" --gpu L40S \
    $BASE \
    --features-file "$(pool "$sfx")" --labels-file "$(pool_lab "$sfx")" \
    "$@"
}

# --- the 6 arms -------------------------------------------------------------
# L1: D4 labels (tp30: w30 tp_r=3 sl=atr1.0 2R) + DEFAULT threshold act rule
run_arm pool-w45-l1-tp30-thr tp30
# L2: default labels (w30 tp_r=2 sl=atr1.0 2R) + threshold  [the 2:1 reference cell]
run_arm pool-w45-l2-def-thr ""
# L3: tp_r=3 sl=sweep + threshold
run_arm pool-w45-l3-tp30slsw-thr tp30_slsweep
# L4: clean D4 reproduction: tp30 labels + ev mult 1.0 (--ev-tp-r 3.0)
run_arm pool-w45-l4-tp30-ev10 tp30 --act-rule ev --ev-mult 1.0 --ev-tp-r 3.0
# L5: tp30 labels + ev mult 1.2 (substitute for non-emittable tp_r=4 sl=atr1.5 + ev1.2)
run_arm pool-w45-l5-tp30-ev12 tp30 --act-rule ev --ev-mult 1.2 --ev-tp-r 3.0
# L6: tp_r=1.5 sl=atr1.0 + threshold  [the user's 1:1.5 question, clean]
run_arm pool-w45-l6-tp15-thr tp15

# --- eval each run (run_ids printed by the train step above) ----------------
# eval_arm <run_id>
eval_arm() {
  echo "=== EVAL $1 ==="
  $MODAL run modal_app/app.py --job eval --run-id "$1" --matrix-size 95 --symbol POOL
}
# Usage: bash docs/analysis/w45/scripts/run_arms.sh eval <run_id> [<run_id> ...]
if [ "${1:-}" = "eval" ]; then shift; for r in "$@"; do eval_arm "$r"; done; fi
