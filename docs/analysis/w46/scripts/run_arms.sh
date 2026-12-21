#!/usr/bin/env bash
# W46 arms — per-kz conformal alpha ABOVE the floor (alpha_kz >= 0.30) to ADD acts,
# news-only cell on the 5sym pool v2 parquet. Train driver (run from the worktree
# root with .venv-modal). Code: origin/main @ a5ab2e3 (PR #109 merged). NO code
# changes in this wave — this PR touches only docs/analysis/w46/.
#
# Base config (W41 champion base / W42-W45): 5sym pool v2 parquet (239 cols) +
# labels suffix w45_slsweep_tpdol_v2 (2531 events), news-only cell
# --extra-drop-cols htf_,ote_,sess_,dl_ (127 feats; dl_ ablated per W45-ssl X2),
# --dataset syncster-data/historical-market-data --symbol POOL --gpu L40S
# --train-days 365 --step-days 15 --val-folds 8 --min-train-events 30
# --alpha-margin 0.12 --min-act-rate 0.20 --cal-method shrink --cal-mondrian,
# DEFAULT threshold act rule (alpha-kz is active there; INERT under --act-rule ev).
# Eval: --job eval --run-id <id> --matrix-size 95 --symbol POOL.
#
# Key W43 finding being tested: LARGER alpha = MORE acts (smaller q_hat, narrower
# sets). The tuner selects grid max (alpha=0.2, p_thresh=0.5) so global alpha_eff
# floor = max(0.2-0.12, 0.02) = 0.08; W43 overrides 0.12-0.15 landed BELOW the
# floor and REMOVED acts (PM n 30->6-10). UNTESTED direction: alpha_kz >= 0.30
# (alpha_eff = 0.30-0.12 = 0.18+ > 0.08 floor) to ADD acts toward n_trades>=300
# and PM n>=40 (out of ADR-0016 INSUFFICIENT).
set -euo pipefail
cd "$(dirname "$0")/../../../.."   # worktree root
MODAL="${MODAL:-/home/pro-g/ProG/SBDRL/.venv-modal/bin/modal}"
SYMS="ES-NAS100USD-NQ-GC-SI"
SUF="w45_slsweep_tpdol_v2"
DATASET="syncster-data/historical-market-data"
BASE="--dataset $DATASET --symbol POOL --train-days 365 --step-days 15 --val-folds 8 \
  --min-train-events 30 --alpha-margin 0.12 --min-act-rate 0.20 \
  --cal-method shrink --cal-mondrian \
  --extra-drop-cols htf_,ote_,sess_,dl_ \
  --features-file features_pool_${SYMS}_${SUF}.parquet \
  --labels-file labels_pool_${SYMS}_${SUF}.parquet"

run_arm() { # run_arm <exp> [extra train flags...]
  local exp="$1"; shift
  echo "=== TRAIN $exp ==="
  $MODAL run modal_app/app.py --job train --exp "$exp" --gpu L40S \
    $BASE "$@"
}

# --- eval each run (run_ids printed by the train steps above) ----------------
eval_arm() {
  echo "=== EVAL $1 ==="
  $MODAL run modal_app/app.py --job eval --run-id "$1" --matrix-size 95 --symbol POOL
}
# Usage: bash docs/analysis/w46/scripts/run_arms.sh eval <run_id> [<run_id> ...]
if [ "${1:-}" = "eval" ]; then shift; for r in "$@"; do eval_arm "$r"; done; exit 0; fi

# --- the 6 arms (<=6 train+eval budget) --------------------------------------
# P1: AM alpha_kz above floor
run_arm pool-w46-p1-am030 --alpha-kz SB_AM=0.30
# P2: PM alpha_kz above floor
run_arm pool-w46-p2-pm040 --alpha-kz SB_PM=0.40
# P3: both above floor
run_arm pool-w46-p3-am030pm040 --alpha-kz SB_AM=0.30,SB_PM=0.40
# P4: both higher (alpha_eff 0.23/0.33)
run_arm pool-w46-p4-am035pm045 --alpha-kz SB_AM=0.35,SB_PM=0.45
# P5: P3 + min-act floor relaxed to 0.10 (only if the 0.20 floor binds)
run_arm pool-w46-p5-p3-minact010 --alpha-kz SB_AM=0.30,SB_PM=0.40 --min-act-rate 0.10
# P6: control — base cell, no alpha-kz, same sha (reproduction check)
run_arm pool-w46-p6-ctrl
