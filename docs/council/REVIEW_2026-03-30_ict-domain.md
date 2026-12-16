# Council Review — ICT / Silver-Bullet domain fidelity (2026-03-30)

**Reviewer:** ICT/Silver-Bullet domain expert · **Branch:** `feat/groundwork-v2` (PR #1, CI green)
**Scope:** does our ML operationalization match the *actual* ICT Silver Bullet, not a strawman?
**Sources read:** `docs/strategy.md`; `/home/pro-g/NOTES/Trading/Models/Silver Bullet.md`;
`SB according to NotebookLM.md`; `From NotebookLM FX/0–3` (incl. OTE, Order Blocks, NWOG/NDOG/ORG);
`docs/research/inbox/ml-research.md` §1; `src/sbdrl/features/ict.py`; `src/sbdrl/labels.py`;
`src/sbdrl/config.py`; `src/sbdrl/data/sessions.py`; `src/sbdrl/pipeline.py`;
`docs/council/ROUND1/ROUND3`; 2024–2026 web backtest evidence (below).

## Verdict

**PROCEED WITH CHANGES — the operationalization is largely faithful, not a strawman, but there is
one real lookahead bug, one semantic gap in MSS, and several core ICT concepts (DoL targets,
premium/discount, min-move filter, equal highs/lows, week gaps, session H/L) are not yet detected
or labeled.** Fix the lookahead bug and the MSS trend-state before any training run; add the DoL /
premium-discount / min-move layer before claiming strategy fidelity.

## What is faithful (verified against the source notes)

- **FVG = 3-candle wick imbalance** — `ict.py:33-37`: bullish `Low[i] > High[i-2]`, zone
  `[High[i-2], Low[i]]`, bearish mirrored. Exactly the "gap between wick of 1st and wick of 3rd"
  in `Silver Bullet.md` / `strategy.md` §Key concepts. ✔
- **Sweep = wick beyond pool + close back inside** — `ict.py:108-109`
  (`High > pool_high & Close < pool_high` for BSL). Matches `strategy.md` and ml-research §1.
  Direction mapping in the confluence is correct: `sweep_SSL → bull` (`labels.py:53`). ✔
- **Killzones 03:00–04:00 / 10:00–11:00 / 14:00–15:00 NY, DST-safe** — `config.py:34-39`,
  `sessions.py:37-49` via IANA `America/New_York` on a UTC index (ADR-0003). Matches "New York
  local time, observe DST" in NotebookLM §2. `PRIMARY_KILLZONE = "SB_AM"` (`config.py:39`) matches
  "best session is NY AM 10–11" (`Silver Bullet.md` "Best ICT Silver Bullet Session"). ✔
  (Note: the GMT column in `Silver Bullet.md`'s table is internally inconsistent — 03:00 EST is
  08:00 GMT, not 07:00 — the NY-wall-clock tz-database approach in code is the correct resolution;
  document the fixed-EST-vs-EDT convention in an ADR.)
- **"Setup forms in window, may resolve beyond"** — event requires the FVG bar inside the killzone
  (`labels.py:44-54`) while the triple-barrier allows resolution up to `vertical_bars = 60` bars
  past the event (`labels.py:22, 98-99`), not clipped at window end. ✔ (but see F5.)
- **Confluence = sweep + MSS + FVG same direction in killzone** — `labels.py:53-54`; matches the
  strategy's "sweep → MSS on LTF → FVG left behind → entry on return" and ml-research §1's warning
  that FVG alone ~50% after costs, the *confluence* is the hypothesis. ROUND3's 32.5% win rate at
  2R (≈ breakeven gross) is consistent with 2024–2026 mechanical backtests (see Evidence).

## Findings

### F1 — HIGH: lookahead bug in `detect_order_blocks` (`ict.py:120-121`)
`ob_bull = (~up).where(strong_up.shift(-1, ...))` — the OB flag at bar *i* depends on bar *i+1*.
These columns land in `features.parquet` (`pipeline.py:52`) and would be consumed as features at
bar *t*, leaking one bar of future info. This contradicts the module docstring "closed bars only —
no lookahead" (`ict.py:10`). **Fix:** mark the OB at the *displacement* bar —
`ob_bull = strong_up & (~up).shift(1)` with zone bounds taken from bar `i-1` (last down candle
before the strong up move) — or keep the flag at the OB candle but `.shift(1)` it before it enters
the feature matrix. Add a regression test: perturb all bars after `t`; every feature at `t` must be
bit-identical.

### F2 — HIGH: MSS has no trend state machine — it fires BOS, not only shifts (`ict.py:64-81`)
`last_high = swings["swing_high"].ffill()` (`ict.py:70-71`) + `close > last_high & body > k*ATR`
fires on *any* close beyond the last swing high — in an uptrend that is a BOS (continuation), not an
MSS. The docstring says "counter-trend swing" (`ict.py:13-15`) but the code never checks trend.
ml-research §1 explicitly prescribes a `trend ∈ {bull, bear, neutral}` state machine where MSS =
first close beyond a swing *against* the trend + impulsive displacement (often leaving an FVG).
As written, MSS over-fires, so the 3,912 confluence events (ROUND3) include many non-shifts —
diluting exactly the confluence the strategy says matters. **Fix:** track trend state; emit
`BOS` (with-trend break), `CHoCH`, `MSS` (counter-trend break + displacement, ideally + FVG created
on the same bar); require MSS in the confluence. Also enforce **temporal ordering**
sweep ≤ MSS ≤ FVG inside the window (`labels.py:50-54` currently accepts any order within 30 bars —
a pre-window sweep can be paired with an unrelated in-window FVG).

### F3 — HIGH: liquidity pools are only prev-day H/L — the core DoL list is missing (`ict.py:84-99`)
`liquidity_pool_levels` returns only `prev_dh/prev_dl` grouped by NY calendar date. The strategy's
DoL list (`Silver Bullet.md` "Types of Liquidity"; `strategy.md` §Key concepts; NotebookLM §2)
also includes: **previous session H/L (esp. London session H/L for the 10–11 window), previous
week H/L, relative equal highs/lows, current/old NWOG (and NDOG / RTH opening range), HTF FVGs**.
NotebookLM §5 says the AM session setup is literally "wait for relative equal highs or lows" — our
sweep detector cannot see those at all. The docstring (`ict.py:90`) already flags this as "week-2
refinement" — do it now. **Fix:** pool registry = {prev day RTH H/L, prev CME-day H/L, prev session
H/L per `SESSIONS`, prev week H/L, equal-high/low clusters within `tol ≈ 0.1×ATR` (ml-research §1),
NWOG/NDOG levels, HTF FVG zones}; mark nearest BSL/SSL on the 15m chart *before* the window opens;
sweep fires vs any pool. Also note `ict.py:92-96` groups by NY calendar date on a 24h SPXUSD CFD —
decide RTH vs CME-day vs calendar-day "day" and document it (futures prev-day H/L = CME trading
day 18:00–17:00, ml-research §7).

### F4 — MEDIUM: label entry/SL/TP don't match the strategy's execution rules (`labels.py:88-114`)
- **Entry at FVG-bar close** (`labels.py:90`) — the strategy's entry is price *returning into* the
  FVG after the MSS ("when price trades back to the FVG you can execute"). **Fix:** event = FVG
  formed after sweep+MSS in killzone; entry = first subsequent bar whose range intersects the FVG
  zone (mitigation) within N bars, else no-trade; label from the entry bar.
- **SL = 1×ATR from entry** (`labels.py:21, 91`) — strategy says SL above/below the **sweep extreme /
  FVG-candle high-low** (`strategy.md` §Core mechanics; `Silver Bullet.md` example: "SL above the high
  of the candle making the FVG"). Keep the ATR variant but add `sl = sweep extreme` (structure
  invalidation) as the primary, plus an `sl_source` column.
- **TP = fixed 2R** (`labels.py:20, 95-97`) — strategy TP is the **opposing DoL**. Add a
  `tp = DoL` variant and record `dist_entry_to_DoL` at event time; keep 2R as the secondary label.
- **Min-move filter absent**: the "minimum trade framework" (10 pts / 40 ticks ES-NQ-class, 15 pips
  FX; for SPXUSD ≈ 10 index points) is a core filter ("if potential move < minimum, best avoided",
  NotebookLM §2). **Fix:** drop events where `|DoL − entry| < min_move` (or add as a feature/gate).

### F5 — MEDIUM: vertical barrier & costs (`labels.py:22, 98-99`)
`vertical_bars = 60` fixed is a reasonable reading of "may resolve beyond the window", but record
`killzone` on each event/label (currently computed only into the summary, `pipeline.py:78-84`) so
per-killzone eval is first-class, and cap the vertical barrier at session end (a 03:55 London event
currently resolves up to 04:55 — fine — but be explicit). `ret_R` is **gross**; 2024–2026 evidence
(below) says mechanical SB is ~breakeven gross and negative after costs, so add `cost_R`
(spread+commission, e.g. 0.02–0.05R) to `ret_R` and report after-cost expectancy.

### F6 — MEDIUM: missing premium/discount gate and other core concepts
No premium/discount (`pd_position` vs dealing-range midpoint — trade longs only in discount,
shorts only in premium; `strategy.md` §Key concepts, NotebookLM §2 "use ICT Premium and Discount to
find the best FVG"). No equal highs/lows, no NWOG/NDOG, no HTF-FVG-as-DoL (F3), no breaker /
mitigation / inversion-FVG PD arrays, no OTE (62–70.5–79% fib framing is optional — skip).
`detect_swings` uses strict `==` max (`ict.py:57-58`), so tied bars all register as pivots — use
argmax/first-occurrence and cluster ties into equal pools. FVG has no age / mitigation-depth /
consequent-encroachment tracking (`ict.py:38-46` only size) — add them as features (ml-research §1:
CE and mitigation state matter; shallow gaps react ~3.2× stronger, SSRN 2025).

### F7 — LOW: confluence window semantics (`labels.py:44-54`)
`window=30` lets the sweep/MSS occur up to 30 bars *before* the killzone while only the FVG bar must
be inside. Defensible (pre-window Judas sweep is part of the model), but the strict reading is
"pools marked *before* the window; sweep + MSS + FVG *at/after* window open". Recommend: sweep/MSS
within the window or ≤15 bars before open, and enforce ordering (F2).

## Evidence from 2024–2026 backtests (web)

Mechanical Silver Bullet (sweep+MSS+FVG in the 10–11 NY window) is ~breakeven gross and **negative
after costs** in independent tests — which validates our ROUND3 baseline (32.5% WR @ 2R ≈ breakeven
gross) and means the advisor's job is subset selection + abstention, with realistic targets:

- EdgeLab 16y NQ (2010–2026): OOS 2019–2026 expectancy **−0.096R** after costs (standard) / −0.142R
  (fade 09:30–10:00); WR ~33.8% @2R, ~48.5% @1R. (edgelabtrading.com/blog/ict-silver-bullet-backtest)
- TradingEdgeJournal 16y ES+NQ (2010–2026): **all 12 long-history cells lost money after costs**
  (−0.08R to −0.28R); 10–11 window often worst per trade. (tradingedgejournal.com)
- AlphaCharts NQ 5m, Oct 2024–Oct 2026, 328 trades: 35.7% WR @2R, **PF 1.03** before costs (+$756
  micro); 1m candles PF 0.98. (getalphacharts.com/backtest/ict-silver-bullet)
- WickCheck NQ 5m 12 months: 21% WR, PF 0.53. (wickcheck.com/backtests/ict-silver-bullet)
- 5-market 2020–2025 sweep: SB lost in all 10 tests after costs, 10–11 window avg −0.099R;
  1R targets show 50–63% WR with occasional positive expectancy in 2026 confirmation periods
  (+0.237R, cemarketsolutions.com). Implication: **label a 1R variant too**, and use MFE/MAE
  regression — don't rely on a single 2R binary label.

## Recommendations (priority order)

1. **Fix the OB lookahead** (`ict.py:120-121`) + add a global lookahead regression test (perturb bars
   > t ⇒ features at t unchanged) before any training.
2. **MSS trend state machine** (BOS/CHoCH/MSS) per ml-research §1 in `ict.py:64-81`; enforce
   sweep→MSS→FVG ordering and in-window (or ≤15-bar pre-window) timing in
   `find_confluence_events` (`labels.py:44-65`).
3. **Full DoL pool registry** in `ict.py:84-99`: prev session H/L (Asian/London/NY from
   `config.SESSIONS`), prev week H/L, prev day RTH H/L, equal-high/low clusters (0.1×ATR),
   NWOG/NDOG, HTF FVG zones; mark nearest BSL/SSL on 15m pre-window; expose `dist_to_DoL` as a
   feature.
4. **Label v3**: entry on first FVG mitigation within N bars; SL at sweep extreme (keep 1×ATR
   variant); TP at opposing DoL (keep 2R variant); `killzone` column; `cost_R`; vertical =
   min(60 bars, session end); keep MFE/MAE; add 1R label variant.
5. **Min-move filter** (≈10 pts SPX) and **premium/discount gate** (dealing-range midpoint feature;
   longs only in discount, shorts only in premium) as event gates or strong features.
6. **Per-killzone modeling**: train/evaluate separately per killzone (SB_AM primary,
   `config.py:39`); report per-killzone PR-AUC/Brier/expectancy **after costs**, plus PBO/DSR per
   ADR-0007.

**Bottom line:** the detectors' *geometry* (FVG, sweep, killzones, confluence, triple barrier) is
faithful to ICT; what's missing is the *context* the strategy actually trades on — the DoL map
(session/week/equal-highs/gaps), trend-aware MSS, premium/discount, and the min-move filter — plus
one lookahead bug in order blocks and an entry/SL/TP that should follow the strategy's execution
rules. Fix F1–F3 before the Week-3 LightGBM baseline; F4–F6 before calling the advisor
"Silver-Bullet-faithful".
