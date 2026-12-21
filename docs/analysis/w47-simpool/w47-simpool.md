# W47 — In-pool OOS showcase simulation (5sym pool, 2017-06..2026-10)

**Question:** what does the champion pool model actually do, as a *trading account*, on its own
out-of-sample events — the same set the v4 gate scores — with realistic per-(symbol, killzone) costs?

**Champion:** `pool-w37-5sym-shrink-mon-s15-375a56f-20261218-212115` (v2 18/21, v4 19/20, v5-unit 23/24;
the only gating miss is `n_trades>=300`; PM is INSUFFICIENT at n=33<40, ADR-0016).
**OOS parquet:** `pool-w46-p6-ctrl-a5ab2e3-20261221-171124-oos.parquet` (W46 P6 control — byte-equivalent
champion metrics; local copy under `/home/pro-g/w46-alpha-wt/runs/`, pullable from the `sbdrl-runs`
volume as `pool-w37-5sym-shrink-mon-s15-375a56f-20261218-212115/...`).
**Gate verification (this file's data):** `python scripts/eval_gate.py <metrics.json> --profile v4
--exclude-killzones SB_London --oos <oos.parquet>` → `RESULT: FAIL (19/20 checks passed); 1 INSUFFICIENT`
(only failing check `n_trades>=300`, value 287; SB_PM INSUFFICIENT n=33).

## Method

1. **Event set.** All 2,336 OOS events in the parquet (2017-06-02 → 2026-10-08 UTC), minus `SB_London`
   (W13 no-trade) → 1,717 AM+PM events across ES, NQ, NAS100USD, GC, SI.
2. **Acted set.** The parquet's `act`/`act_primary` flag, i.e. the tuned rule *conformal singleton {win}
   AND p_cal >= p_thresh* (p_thresh=0.5, pooled Mondrian, alpha_eff=0.08 per killzone) → **287 acted trades
   excl-London** (SB_AM 254, SB_PM 33).
3. **Per-trade fields.** `ret_R` (gross, R units), `cost_R = cost_model_pool[symbol][killzone]` from the
   run's metrics.json (pooled realistic cost, ADR-0014 — e.g. ES AM 0.112R / PM 0.125R, SI AM 3.56R / PM 5.03R),
   `event_time` (UTC), `killzone`, `symbol`, `p_cal = proba_cal`. The parquet carries **no MAE/MFE columns**
   (`mae_mfe_available: false`) — per-trade excursion stats are not available for this run.
4. **Simulation.** equity₀ = $10,000; per acted trade, in event-time order, compounded:
   `pnl_$ = f · equity · (ret_R − cost_R)`, f ∈ {0.005, 0.01}. cost_R is in R units, so the cost scales with
   the same risk fraction (cost_$ = cost_R · f · equity). No leverage, no fixed costs beyond the per-kz spread model.
5. **Risk metrics.** Daily equity curve on NY dates (`America/New_York`), forward-filled over calendar days;
   Sharpe/Sortino = daily-return mean ÷ std × √252 (Sortino uses downside RMS); maxDD on the $ path (also vs peak);
   CAGR over the first→last trade span (3,314 days); profit factor and Kelly f* = p − (1−p)/b on **net** per-trade R.
6. **Breakdowns.** Per-trade realized $ PnL (at each f) attributed to year / calendar month / week-of-month /
   day-of-week / month-of-year / killzone / symbol / p_cal bucket; win rate and expectancy on net R (gross also shown).
   Setup calendar counts all AM+PM events per year×month (NY dates) with the acted subset.

**Artifacts:** `dashboard/public/data/simpool.json` (schema `dashboard/lib/simpool.ts`; generator
`dashboard/scripts/make_simpool.py`), rendered on `/simulate` as the "In-pool OOS (5sym, 2017–2026)" view.

## Headline results

| | f = 0.5% | f = 1.0% |
|---|---|---|
| final equity | **$14,431.05** (+44.3%) | **$19,906.69** (+99.1%) |
| CAGR | **4.13%** | **7.88%** |
| max drawdown | **−$1,014** (10.1% of start, 6.8% of peak) | **−$2,843** (28.4% of start, 13.2% of peak) |
| Sharpe (daily) | **0.45** | **0.45** |
| Sortino (daily) | 1.89 | 1.89 |
| profit factor | 1.97 | 1.97 |
| Kelly f* | 0.346 | 0.346 |
| n / win rate | 287 / **70.4%** | 287 / 70.4% |
| expectancy (net) | **+0.2747R** per trade | +0.2747R |
| total (net) | +78.83R | +78.83R |

Read: the account roughly doubles at 1% risk over 9.1 years with a 13%-of-peak max drawdown — but daily Sharpe
is only ~0.45 because PnL arrives in a few lumpy bursts (see monthly table), not smoothly. Best year **2024**
(+0.71R/trade, +$6,664 at f=1%); worst **2020** (−0.12R/trade). Best month **2024-04** (+4.76R/trade, n=10,
+$6,179 at f=1%); worst **2025-12** (−3.37R/trade, n=2, −$1,357). Best DOW **Monday** (+0.92R/trade, n=80,
+$9,310 at f=1% — most of the edge); worst **Thursday** (−0.08R/trade). By killzone: **SB_AM carries the edge**
(+0.316R, n=254); SB_PM is −0.047R at n=33 (INSUFFICIENT, ADR-0016). By symbol: NAS100USD +0.75R (n=78) and
ES +0.36R (n=102) carry it; NQ ≈ −0.03R (n=99) and SI −3.42R (n=4, cost-dominated: SI costs 3.6–5.0R per trade).
By p_cal bucket the edge concentrates in **0.70–0.80** (+0.447R, n=146); the 0.90+ bucket is negative
(−0.20R, n=21) — consistent with the W46 lesson that marginal/high-alpha acts are not where the quality is.

## Full tables

### Risk f = 0.5%  
| metric | value |
|---|---|
| final equity | $14,431.05 (from $10,000, +44.3%) |
| CAGR | 4.13% over 3314 days |
| max drawdown | $-1,014.30 (10.1% of start, 6.8% of peak) |
| Sharpe (daily, √252) | 0.45 |
| Sortino (daily, √252) | 1.89 |
| profit factor | 1.97 |
| Kelly f* (net R) | 0.3464 |
| trades (acted) | 287 |
| win rate | 70.38% |
| expectancy (net R) | 0.2747R |
| total (net R) | 78.83R |

### Risk f = 1.0%  
| metric | value |
|---|---|
| final equity | $19,906.69 (from $10,000, +99.1%) |
| CAGR | 7.88% over 3314 days |
| max drawdown | $-2,842.69 (28.4% of start, 13.2% of peak) |
| Sharpe (daily, √252) | 0.45 |
| Sortino (daily, √252) | 1.89 |
| profit factor | 1.97 |
| Kelly f* (net R) | 0.3464 |
| trades (acted) | 287 |
| win rate | 70.38% |
| expectancy (net R) | 0.2747R |
| total (net R) | 78.83R |

### By year

| key | trades | win rate | exp net R | exp gross R | PnL f=0.5% | PnL f=1.0% |
|---|---|---|---|---|---|---|
| 2017 | 3 | 66.7% | -0.1618 | -0.0778 | $-24 | $-49 |
| 2018 | 22 | 59.1% | 0.7286 | 0.8053 | $796 | $1,581 |
| 2019 | 20 | 70.0% | -0.0348 | 0.0327 | $-38 | $-85 |
| 2020 | 22 | 63.6% | -0.1171 | -0.0497 | $-139 | $-298 |
| 2021 | 22 | 72.7% | 0.0774 | 0.1324 | $88 | $182 |
| 2022 | 32 | 75.0% | 0.0822 | 0.1510 | $139 | $292 |
| 2023 | 35 | 71.4% | 0.2648 | 0.3195 | $504 | $1,090 |
| 2024 | 70 | 67.1% | 0.7117 | 0.7632 | $2,895 | $6,664 |
| 2025 | 35 | 71.4% | -0.0245 | 0.3337 | $-72 | $-227 |
| 2026 | 26 | 84.6% | 0.1537 | 0.3550 | $281 | $757 |

### By calendar month

| key | trades | win rate | exp net R | exp gross R | PnL f=0.5% | PnL f=1.0% |
|---|---|---|---|---|---|---|
| 2017-09 | 1 | 100.0% | 0.0543 | 0.1667 | $3 | $5 |
| 2017-12 | 2 | 50.0% | -0.2699 | -0.2000 | $-27 | $-55 |
| 2018-02 | 1 | 100.0% | 8.5413 | 8.6667 | $426 | $850 |
| 2018-03 | 1 | 0.0% | -1.1124 | -1.0000 | $-58 | $-120 |
| 2018-04 | 3 | 33.3% | 3.9116 | 4.0000 | $600 | $1,223 |
| 2018-05 | 6 | 50.0% | -0.4363 | -0.3623 | $-143 | $-310 |
| 2018-06 | 4 | 100.0% | 0.2136 | 0.3047 | $46 | $99 |
| 2018-08 | 1 | 100.0% | 0.3584 | 0.3857 | $19 | $42 |
| 2018-10 | 4 | 50.0% | -0.3176 | -0.2689 | $-69 | $-150 |
| 2018-12 | 2 | 50.0% | -0.2294 | -0.1531 | $-25 | $-54 |
| 2019-01 | 3 | 100.0% | 0.2622 | 0.3462 | $42 | $91 |
| 2019-02 | 4 | 50.0% | -0.2325 | -0.1839 | $-51 | $-109 |
| 2019-03 | 1 | 100.0% | 0.7967 | 0.9091 | $43 | $92 |
| 2019-06 | 2 | 100.0% | 0.2928 | 0.3627 | $32 | $68 |
| 2019-07 | 1 | 100.0% | 0.0738 | 0.1011 | $4 | $9 |
| 2019-08 | 1 | 100.0% | 0.6245 | 0.7368 | $34 | $73 |
| 2019-09 | 5 | 60.0% | -0.1263 | -0.0454 | $-34 | $-75 |
| 2019-11 | 2 | 50.0% | -0.4805 | -0.4472 | $-52 | $-112 |
| 2019-12 | 1 | 0.0% | -1.0393 | -1.0000 | $-56 | $-120 |
| 2020-03 | 2 | 0.0% | -1.0824 | -1.0000 | $-116 | $-246 |
| 2020-04 | 2 | 50.0% | 0.0699 | 0.0972 | $7 | $16 |
| 2020-05 | 2 | 50.0% | -0.2484 | -0.1786 | $-27 | $-56 |
| 2020-07 | 2 | 50.0% | -0.4939 | -0.3750 | $-52 | $-110 |
| 2020-08 | 7 | 71.4% | 0.1149 | 0.1719 | $42 | $86 |
| 2020-09 | 1 | 100.0% | 0.2849 | 0.4103 | $15 | $32 |
| 2020-10 | 2 | 100.0% | 0.3547 | 0.4311 | $38 | $79 |
| 2020-11 | 3 | 100.0% | 0.0869 | 0.1143 | $14 | $29 |
| 2020-12 | 1 | 0.0% | -1.1254 | -1.0000 | $-60 | $-127 |
| 2021-02 | 1 | 100.0% | 1.6376 | 1.7500 | $87 | $183 |
| 2021-03 | 2 | 100.0% | 0.2351 | 0.3050 | $25 | $53 |
| 2021-04 | 1 | 0.0% | -1.1124 | -1.0000 | $-60 | $-127 |
| 2021-06 | 1 | 100.0% | 0.0323 | 0.0597 | $2 | $4 |
| 2021-07 | 1 | 100.0% | 0.3275 | 0.3548 | $17 | $37 |
| 2021-08 | 6 | 83.3% | 0.2643 | 0.3342 | $84 | $178 |
| 2021-09 | 1 | 0.0% | -1.0393 | -1.0000 | $-56 | $-119 |
| 2021-11 | 4 | 50.0% | -0.4218 | -0.3944 | $-90 | $-191 |
| 2021-12 | 5 | 80.0% | 0.2976 | 0.3420 | $79 | $165 |
| 2022-01 | 7 | 100.0% | 0.1587 | 0.2346 | $59 | $126 |
| 2022-02 | 4 | 75.0% | 0.1249 | 0.1948 | $26 | $56 |
| 2022-03 | 3 | 100.0% | 0.3261 | 0.4102 | $53 | $113 |
| 2022-04 | 1 | 100.0% | 0.0245 | 0.1368 | $1 | $3 |
| 2022-05 | 2 | 50.0% | -0.5128 | -0.3939 | $-56 | $-119 |
| 2022-06 | 3 | 33.3% | -0.1553 | -0.1280 | $-25 | $-54 |
| 2022-07 | 2 | 50.0% | -0.0526 | 0.0172 | $-6 | $-13 |
| 2022-08 | 1 | 100.0% | 0.1448 | 0.2571 | $8 | $17 |
| 2022-11 | 5 | 80.0% | 0.4165 | 0.4659 | $112 | $237 |
| 2022-12 | 4 | 50.0% | -0.1536 | -0.1018 | $-34 | $-73 |
| 2023-02 | 4 | 50.0% | 0.9670 | 1.0203 | $206 | $437 |
| 2023-03 | 1 | 100.0% | 0.2998 | 0.3291 | $17 | $36 |
| 2023-04 | 5 | 40.0% | 0.0821 | 0.1464 | $22 | $48 |
| 2023-05 | 2 | 50.0% | -0.5479 | -0.4656 | $-61 | $-133 |
| 2023-07 | 1 | 0.0% | -1.0393 | -1.0000 | $-57 | $-125 |
| 2023-09 | 6 | 83.3% | 0.5548 | 0.5990 | $182 | $393 |
| 2023-10 | 9 | 100.0% | 0.4301 | 0.4682 | $217 | $483 |
| 2023-11 | 7 | 71.4% | -0.0536 | 0.0231 | $-22 | $-50 |
| 2024-01 | 9 | 55.6% | -0.1842 | -0.1360 | $-94 | $-210 |
| 2024-02 | 1 | 100.0% | 0.1659 | 0.1952 | $9 | $21 |
| 2024-03 | 8 | 50.0% | -0.0037 | 0.0251 | $-3 | $-8 |
| 2024-04 | 10 | 80.0% | 4.7624 | 4.8075 | $2,725 | $6,179 |
| 2024-05 | 9 | 100.0% | 0.1885 | 0.2358 | $119 | $319 |
| 2024-06 | 2 | 50.0% | -0.3933 | -0.3659 | $-55 | $-150 |
| 2024-07 | 6 | 66.7% | 0.6863 | 0.7433 | $289 | $775 |
| 2024-08 | 10 | 50.0% | -0.1844 | -0.1053 | $-132 | $-361 |
| 2024-09 | 5 | 100.0% | 0.3182 | 0.4140 | $113 | $308 |
| 2024-10 | 8 | 50.0% | -0.1302 | -0.1016 | $-75 | $-205 |
| 2024-11 | 2 | 50.0% | -0.0091 | 0.0617 | $-1 | $-4 |
| 2025-01 | 5 | 60.0% | -0.2889 | -0.2592 | $-103 | $-280 |
| 2025-02 | 4 | 100.0% | 0.1490 | 0.2194 | $42 | $114 |
| 2025-03 | 1 | 100.0% | 0.0704 | 0.0997 | $5 | $14 |
| 2025-05 | 3 | 100.0% | 0.8644 | 0.9811 | $184 | $502 |
| 2025-08 | 2 | 50.0% | -0.0331 | -0.0057 | $-5 | $-15 |
| 2025-09 | 4 | 100.0% | 0.6692 | 0.6975 | $192 | $530 |
| 2025-10 | 9 | 66.7% | 0.4893 | 0.5611 | $321 | $894 |
| 2025-11 | 5 | 60.0% | -0.5915 | 0.1678 | $-220 | $-628 |
| 2025-12 | 2 | 0.0% | -3.3655 | 0.1938 | $-489 | $-1,357 |
| 2026-01 | 12 | 75.0% | -0.0799 | 0.2641 | $-71 | $-198 |
| 2026-03 | 1 | 100.0% | 0.2253 | 0.4154 | $16 | $43 |
| 2026-04 | 6 | 100.0% | 0.6355 | 0.6645 | $270 | $733 |
| 2026-05 | 3 | 100.0% | 0.4955 | 0.6078 | $107 | $294 |
| 2026-06 | 1 | 0.0% | -1.1124 | -1.0000 | $-80 | $-223 |
| 2026-07 | 1 | 100.0% | 0.2679 | 0.3803 | $19 | $53 |
| 2026-09 | 1 | 100.0% | 0.1518 | 0.2642 | $11 | $30 |
| 2026-10 | 1 | 100.0% | 0.1222 | 0.1903 | $9 | $24 |

### By week of month

| key | trades | win rate | exp net R | exp gross R | PnL f=0.5% | PnL f=1.0% |
|---|---|---|---|---|---|---|
| 1 | 69 | 82.6% | 0.2451 | 0.3659 | $969 | $2,220 |
| 2 | 66 | 62.1% | 0.0461 | 0.2202 | $168 | $375 |
| 3 | 68 | 64.7% | 0.0098 | 0.1145 | $-13 | $-155 |
| 4 | 69 | 73.9% | 0.2821 | 0.3288 | $1,108 | $2,528 |
| 5 | 15 | 60.0% | 2.5831 | 2.6698 | $2,199 | $4,939 |

### By day-of-week

| key | trades | win rate | exp net R | exp gross R | PnL f=0.5% | PnL f=1.0% |
|---|---|---|---|---|---|---|
| Mon | 80 | 76.2% | 0.9246 | 1.0325 | $4,162 | $9,310 |
| Tue | 51 | 72.5% | 0.0415 | 0.1680 | $96 | $163 |
| Wed | 56 | 66.1% | 0.1147 | 0.1784 | $395 | $980 |
| Thu | 48 | 62.5% | -0.0843 | -0.0209 | $-192 | $-356 |
| Fri | 52 | 71.2% | 0.0070 | 0.1952 | $-29 | $-190 |
| Sat | 0 | 0.0% | — | — | $0 | $0 |
| Sun | 0 | 0.0% | — | — | $0 | $0 |

### By month of year

| key | trades | win rate | exp net R | exp gross R | PnL f=0.5% | PnL f=1.0% |
|---|---|---|---|---|---|---|
| 1 | 36 | 75.0% | -0.0601 | 0.0925 | $-165 | $-471 |
| 2 | 19 | 73.7% | 0.7568 | 0.8218 | $746 | $1,551 |
| 3 | 20 | 65.0% | -0.0233 | 0.0397 | $-18 | $-24 |
| 4 | 28 | 67.9% | 2.2369 | 2.2902 | $3,567 | $8,075 |
| 5 | 27 | 77.8% | 0.0200 | 0.0978 | $125 | $497 |
| 6 | 13 | 69.2% | -0.0687 | -0.0086 | $-82 | $-256 |
| 7 | 14 | 64.3% | 0.1896 | 0.2557 | $214 | $625 |
| 8 | 28 | 67.9% | 0.0574 | 0.1258 | $50 | $20 |
| 9 | 24 | 83.3% | 0.2674 | 0.3362 | $426 | $1,104 |
| 10 | 33 | 72.7% | 0.2059 | 0.2554 | $440 | $1,126 |
| 11 | 28 | 67.9% | -0.1306 | 0.0473 | $-260 | $-718 |
| 12 | 17 | 47.1% | -0.5306 | -0.0597 | $-612 | $-1,620 |

### By killzone

| key | trades | win rate | exp net R | exp gross R | PnL f=0.5% | PnL f=1.0% |
|---|---|---|---|---|---|---|
| SB_AM | 254 | 74.8% | 0.3164 | 0.4283 | $4,581 | $10,377 |
| SB_PM | 33 | 36.4% | -0.0469 | 0.0462 | $-150 | $-470 |

### By symbol

| key | trades | win rate | exp net R | exp gross R | PnL f=0.5% | PnL f=1.0% |
|---|---|---|---|---|---|---|
| ES | 102 | 72.5% | 0.3563 | 0.4711 | $2,061 | $4,699 |
| GC | 4 | 50.0% | 0.0528 | 0.1514 | $15 | $39 |
| NAS100USD | 78 | 78.2% | 0.7507 | 0.7803 | $3,478 | $8,183 |
| NQ | 99 | 65.7% | -0.0265 | 0.0021 | $-130 | $-253 |
| SI | 4 | 0.0% | -3.4150 | 0.1443 | $-993 | $-2,761 |

### By p_cal bucket

| key | trades | win rate | exp net R | exp gross R | PnL f=0.5% | PnL f=1.0% |
|---|---|---|---|---|---|---|
| 0.60-0.70 | 44 | 56.8% | 0.1554 | 0.3177 | $294 | $455 |
| 0.70-0.80 | 146 | 71.2% | 0.4474 | 0.5278 | $3,729 | $8,464 |
| 0.80-0.90 | 76 | 75.0% | 0.1436 | 0.2018 | $754 | $2,021 |
| 0.90+ | 21 | 76.2% | -0.2022 | 0.1871 | $-346 | $-1,034 |

### Setups per month (all AM+PM events excl-London) — top cells by n

| year-month | events | AM | PM | acted |
|---|---|---|---|---|
| 2023-04 | 57 | 42 | 15 | 5 |
| 2025-10 | 47 | 28 | 19 | 9 |
| 2024-09 | 38 | 30 | 8 | 5 |
| 2023-09 | 34 | 23 | 11 | 6 |
| 2026-05 | 34 | 15 | 19 | 3 |
| 2026-09 | 32 | 20 | 12 | 1 |
| 2026-06 | 30 | 18 | 12 | 1 |
| 2024-08 | 29 | 24 | 5 | 10 |
| 2024-04 | 27 | 23 | 4 | 10 |
| 2025-11 | 27 | 9 | 18 | 5 |
| 2023-08 | 26 | 12 | 14 | 0 |
| 2024-07 | 26 | 21 | 5 | 6 |

(total cells: 113; total events excl-London: 1717; total acted: 287)


## Notes / caveats

- In-pool OOS, not holdout-from-everything: the pool features/labels were built with the same pipeline the
  model was trained on — this sim measures the *advisor's* OOS trading, not fresh-market transfer (that is the
  `/simulate` "Untrained SPX500USD" view).
- Costs are the pooled per-(symbol, killzone) spread model in R units (ADR-0014); SI's huge cost_R reflects its
  point value — its 4 acted trades lose ~−3.4R net each, i.e. cost-dominated, not signal.
- 287 acted < 300 is the *act-quantity* bound, not necessarily a quality bound: the W46 lesson says marginal acts
  (alpha_kz>=0.30) are negative — 18/21 (v2) / 19/20 (v4) is the quality ceiling.
- No MAE/MFE in the OOS parquet → no per-trade excursion columns in `simpool.json`.
- Research showcase, not investment advice.
