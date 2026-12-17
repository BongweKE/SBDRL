# ICT Silver Bullet & PD Array validation spec — owner-supplied 2026-12-17 (verbatim gist)

Source: owner message 2026-12-17 ("formal specification for a research and validation agent").

## Part A — directly encodable rules
- **Killzones (NY local, DST-aware)**: London 03:00-04:00; NY AM 10:00-11:00; NY PM 14:00-15:00.
  Window constrains setup formation + entry only; trades may be held past window close.
  (Matches our SB_London/SB_AM/SB_PM; our labels use a 60-bar vertical horizon.)
- **Minimum trade framework (pre-trade filter)**: DOL range must offer >= 10 points / 40 ticks
  (index futures), >= 15 pips (forex); 10 handles ~ 20 pips. Framework = best-case delivery
  range, NOT required realized profit. NOTE: this is the size of the *draw-on-liquidity pool's
  range* (e.g. prior-day H-L), NOT the distance from entry to DOL — our W16 `mindol`
  (dist_dol_R >= 2.0) tested the wrong quantity and failed; re-test as `dol_range`.
- **FVG geometry**: 3-candle gap (candle1 high/low vs candle3), volume imbalances adjacent to
  the gap are included in the FVG range for CE (50%) computation. Long entry = limit at candle3
  low + 1 tick (optional scale at upper quadrant/CE). High-prob FVG leaves lower half unfilled
  (bull) / upper half (bear). Bodies must respect the FVG boundary; wicks may pierce
  ("wicks do the damage, bodies tell the story") — i.e. invalidation on BODY close beyond FVG/CE.
- **Evolving SB contingencies**: BPR filter (FVG adjacent to balanced range may not fill);
  no-chase cancellation if stop too wide; breakaway gap -> shift entry to subsequent closer FVG
  within the window.
- **Orderblock (bullish)**: entry at open of down-close candle (+dealing spread); mean threshold
  50% of open-to-close body; valid only after price rallies 2-3x body height; shift up if a
  higher down-close forms first.
- **OTE**: window 08:30-11:00 NY; entries at 62% / 70.5% / 79% fib retracement; targets -0.5
  (scalp, >=15 pips forex) and -1.0 extension (1 std-dev measured move).
- **Judas swing** 00:00-05:00 NY. **9:30 opening gap claim**: large 09:30 NY gap vs prior
  settlement -> its 50% CE is hit within first 30 min (by 10:00) ~70% of the time.

## Part B — research agenda (gaps to resolve empirically)
1. DOL selection formalization (prior day H/L vs equal H/L vs HTF FVG vs NWOG/NDOG; tie-breaks).
2. Execution timeframe (1m vs 3m vs 5m) + objective MSS swing-break rule (N-bar pivot + displacement).
3. "Meaningful" NDOG / "large" 9:30 gap numeric thresholds; verify the 70%-by-10:00 claim OOS.
4. Stop-loss / max-drawdown / trailing rules (ATR-normalized, tick buffers; static vs structural).
5. FVG invalidation: 1m vs 5m body close beyond CE vs full boundary.
6. Reclaimed orderblock objective criteria.
7. Statistical validity: slippage, spread, commission, LIMIT-FILL probability (candle3-low+1tick
   fills are touch-sensitive) — multi-year OOS with realistic costs.

## Part C — recommended validation pipeline
1. Standalone claims first (9:30 gap 70% CE-by-10:00; NDOG/NWOG magnetic reversion), 5y+ futures.
2. Time-window edge test: confluence setups INSIDE the 3 SB windows vs OUTSIDE (control) —
   does the time constraint add genuine edge?
3. Sequential filter layering: 10-handle framework, BPR/breakaway, body-narrative invalidation —
   marginal impact on Sharpe / profit factor.

## Mapping to our repo (2026-12-17)
- Killzones: implemented (ADR-0003); inside-vs-outside control = W20 eval on all-day labels.
- DOL-range framework: W20 label variant `dolrange` (pool range >= threshold in points/ATR).
- FVG body-close invalidation: check `features/ict.py` invalidation rule; add variant if wick-based.
- Entry +1 tick / OTE fib entries: W20 label variants `entry=ote62/79`, `tick_offset`.
- 9:30 gap 70% claim: W20 CPU eval job on ES/NAS 2016-2026.
- Fill realism: cost model already spread-based; add limit-fill probability haircut variant in W20.
