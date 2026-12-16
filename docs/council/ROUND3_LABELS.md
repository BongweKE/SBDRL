# Council Round 3 — Week-2 detectors + labels on full data (2026-03-30)

Verdict: **detectors/labels now behave sanely on the full 3.5M bars.** A real bug was found and fixed.

## Bug found & fixed (ROUND2 follow-up)
- v1 `liquidity_pool_levels` used **all-time running cummax/cummin** as the sweep pool. In a 2010–2023
  bull market price almost never dips below the all-time running min, so sell-side sweeps never fired
  → **71 events, 70 bear / 1 bull** (one-directional starvation).
- Fix (ADR-worthy, in `features/ict.py`): pools = **previous day's high/low** (NY dates) — the ICT
  "draw on liquidity". After fix (150k-bar slice): sweeps balanced (BSL 928 / SSL 978), events
  balanced (window 120: 155 bear / 154 bull).

## Full-data result (Modal `features --window 60`, exit 0; artifact `runs/features_label_summary.json`)
- Feature matrix: **[3,497,069 × 74]** → `/data/processed/features.parquet`; labels → `labels.parquet`.
- **3,912 confluence events**, direction balanced: **−2,113 / +1,799**.
- Per killzone: **SB_AM 2,077** (primary, most events), SB_PM 997, SB_London 838.
- Triple-barrier labels (TP 2R, SL 1×ATR, vertical 60 bars): **+1 wins 1,273 / −1 losses 2,639** →
  win rate **32.5%**; mean_ret_R **−0.024**. Breakeven for 2R:1R is 33.3% → **raw confluence is
  ~breakeven/slightly negative after costs**, exactly as the research predicted (~50% for FVG alone;
  here 2R barrier needs 33.3%). This is the honest baseline — the ML model's job is to **select the
  subset of events with positive expectancy and abstain on the rest** (confidence layer, ADR-0005).

## Council critique / next
1. 3,912 events is trainable but modest; per-killzone splits (esp. SB_AM n=2,077) are the primary signal.
2. Add more DoL pools (prior session/week H-L, equal highs/lows) and FVG-mitigation features in week 3.
3. Lookahead audit before training: windowed confluence uses only prior bars (rolling window) — OK;
   triple-barrier uses only post-event bars — OK; backtest executes t+1 — OK (tests enforce).
4. Week 3: LightGBM baseline under anchored walk-forward + purged/embargoed folds, per-killzone
   PR-AUC/Brier + trading metrics (expectancy, DSR), SHAP sanity; then calibration + conformal.
