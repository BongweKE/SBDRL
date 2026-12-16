# ICT Silver Bullet — strategy (consolidated)

Source: `/home/pro-g/NOTES/Trading/Models/Silver Bullet.md` and `SB according to NotebookLM.md`
(further notes in `Models/From NotebookLM FX/`). This is the canonical statement of what the ML
advisor must detect.

## What it is
A **time-based algorithmic** intraday model built on **liquidity** and **fair value gaps (FVG)**,
that repeats in three fixed 60-minute windows each day.

### Silver Bullet windows (New York local time)
| Session        | NY time      | GMT (winter) |
|----------------|--------------|--------------|
| London Open    | 03:00–04:00  | 08:00–09:00  |
| **NY AM (primary)** | **10:00–11:00** | **15:00–16:00** |
| NY PM          | 14:00–15:00  | 19:00–20:00  |

A setup **forms inside** the window but the trade may **resolve beyond** it — be patient.
Best session: **NY AM (10:00–11:00)** — high volatility, London/NY overlap, equity open 09:30.
Best instruments: NQ / ES index futures, major FX (GBPUSD, EURUSD), XAUUSD. Our data: **SPXUSD**.

## Core mechanics
1. **Mark liquidity** before the window on the 15m chart: nearest **buy-side (BSL)** and
   **sell-side (SSL)** liquidity.
2. At the window open, wait for a **liquidity sweep** (price takes one side's stops) and a
   **Market Structure Shift (MSS)** on a lower timeframe (1m/3m) toward the next **Draw on
   Liquidity (DoL)**.
3. After the MSS, a **Fair Value Gap (FVG)** is left behind. Price often returns into the FVG —
   that is the **entry**.
4. **SL** above/below the sweep extreme (the FVG-candle high/low); **TP** at the opposing DoL.
   Minimum expectancy: 10 pts / 40 ticks (ES), 20 pts / 80 ticks (NQ), 15 pips (FX).

### Key concepts
- **FVG**: 3-candle imbalance. Bullish FVG when `Low[i] > High[i-2]` (gap between wick of 1st and
  wick of 3rd); zone = `[High[i-2], Low[i]]`. Bearish mirrored. Market revisits imbalances.
- **MSS**: close breaks a short-term swing high/low against the trend, with **displacement**
  (strong, fast move) — often leaves an FVG / order block.
- **Liquidity**: buy stops above highs (BSL), sell stops below lows (SSL). Sweep = wick beyond a
  pool with close back inside.
- **Draw on Liquidity (DoL)**: prev day/session/week high-low, week opening gaps, equal
  highs/lows, HTF FVGs.
- **Premium/Discount**: trade only in discount for longs, premium for shorts (PD arrays:
  breaker, mitigation block, inversion FVG).

## How we operationalize it (→ features/labels)
- **Killzones** → binary flags `SB_London/SB_AM/SB_PM`, `In_SB_Window` (NY time, DST-safe).
- **Detectors** (`src/sbdrl/features/ict.py`): FVG, swing pivots, MSS+displacement, liquidity
  sweeps vs pools, order blocks.
- **Confluence event** (`src/sbdrl/labels.py`): sweep + MSS + FVG aligned in one direction inside a
  killzone → candidate trade.
- **Label** = triple-barrier outcome of that event (TP at DoL/2R, SL at sweep extreme / 1×ATR,
  vertical = killzone end / 60 bars), plus MFE/MAE in R.

## Caution (from research, docs/research/inbox/ml-research.md §1)
Standalone FVG win rate on 1-min data collapses toward ~50% after costs — **the confluence
(sweep+MSS+FVG+killzone+DoL) is the hypothesis**, not the FVG alone. Set realistic targets and
evaluate per-killzone.
