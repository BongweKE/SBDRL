# Features

All features are computed on **closed bars only** (no lookahead). HTF context uses
`resample(closed='left', label='left').shift(1)` so bar `t` only sees HTF bars that closed before `t`.

## Groups (src/sbdrl/features/)
1. **Temporal / killzones** (`data/sessions.py`): `SB_London/SB_AM/SB_PM`, `In_SB_Window`,
   `Session_Asian/London/NY`, `Time_sin/cos`, `Minute_of_day`, `Day_of_week`, `Is_Monday/Friday`.
2. **News** (`data/news.py`): `News_Impact`, `News_High_Impact`.
3. **ICT / SMC detectors** (`features/ict.py`):
   - `fvg_bull/bear` + zone bounds + `fvg_size` — 3-candle imbalance.
   - `swing_high/swing_low` — rolling `swing_n`-bar fractal pivots (liquidity pools).
   - `MSS_up/MSS_down/MSS` — close beyond last swing + displacement > k·ATR.
   - `sweep_BSL/sweep_SSL` — wick beyond pool, close back inside.
   - `OB_bull/OB_bear` — last opposite candle before strong displacement.
   - Derived (research-plan week 2): distance-to-DoL, premium/discount, equal-highs/lows pools,
     session/prev-day/week H-L, FVG age & mitigation.
4. **Microstructure** (`features/microstructure.py`): `ATR`, `range`, `range_atr_ratio`, `body`,
   `body_ratio`, `upper/lower_wick`, `wick_ratio`, `ret_1/5/15/60`, `vol_20/60`, `illiq_amihud`,
   `roll_spread`, `ofi` (volume-weighted sign), `vwap_dev`.
5. **HTF context** (`features/temporal.py`): for 15m/1h/4h/1D — `htf_<tf>_open/high/low/close`,
   `htf_<tf>_ret` (shifted, lookahead-safe).
6. **Fractional differentiation** (`features/temporal.py`): `frac_ret` (FFD via `fracdiff` package,
   else fixed-weight FFD with grid-searched d on ADF), `frac_d`.

## Confluence event (label trigger)
`labels.find_confluence_events`: inside a killzone, `sweep_SSL & MSS_up & fvg_bull` → long (+1);
`sweep_BSL & MSS_down & fvg_bear` → short (−1). These events are the supervised training examples.

## Engineering notes
- Vectorised pandas/numpy; detectors are pure functions of OHLCV (unit-tested with known answers).
- Feature matrix cached to `data/processed/features.parquet`; training reads it, never re-derives.
- SHAP (week 3) verifies features behave as ICT theory says (e.g. distance-to-DoL, FVG size matter).
- Drop features that only help in-sample (week 5 overfitting audit).
