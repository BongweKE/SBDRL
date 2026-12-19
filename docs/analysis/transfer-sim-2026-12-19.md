# W43 — Transfer simulation on an untrained instrument (2026-12-19)

Zero-shot transfer of the **promoted calibrated model**
(`pool-w37-5sym-shrink-mon-s15-375a56f-20261218-212115`, HF `h0d4r1/sbdrl-models` @
`e24726581eea8c11ad58e0cd489bfd4b93fa2d0c`, `model.pkl`: 223 fold GBMs, 108 features,
Mondrian shrink calibrator + Mondrian conformal, `p_thresh=0.5`, act rule = conformal
singleton {win} AND `p_cal >= 0.5`) onto an instrument that was **never in the training
pool** (pool = ES, NQ, GC, SI, NAS100USD), plus a $10k fixed-fraction compounding
simulation. Dashboard page: `/simulate` (data: `dashboard/public/data/sim.json`).

## 1. Symbol selection — probe of SB event counts

Features + all label variants were built on Modal for the untrained candidates
(`--job features --variants --dataset syncster-data/historical-market-data --symbol X`,
dataset @ `eff0dac5`), and AM+PM Silver Bullet events counted from
`labels_<SYM>_w45_slsweep_tpdol.parquet` (the champion's label variant):

| symbol | data span | events total | AM+PM total | AM+PM 2021-2023 | 2021-23 by kz |
|---|---|---|---|---|---|
| **SPX500USD** | 2023-02-22 .. 2026-09-25 | 420 | **385** | **124** | AM 70 / PM 54 |
| US30USD | 2023-02-16 .. 2026-10-02 | 400 | 373 | 87 | AM 70 / PM 17 |
| WTICO_USD | 2025-01-06 .. 2026-09-17 | 156 | 103 | 0 | — |
| GC | 2025-10-01 .. 2026-10-07 | 85 | 58 | 0 | — |
| NAS100USD (pool, ref) | 2023-02-22 .. 2026-09-25 | 436 | 408 | 114 | AM 77 / PM 37 |
| ES (pool, ref) | 2016-06-01 .. 2026-10-15 | 861 | 580 | 205 | AM 125 / PM 80 |
| NQ (pool, ref) | 2016-06-02 .. 2026-10-15 | 1075 | 766 | 249 | AM 175 / PM 74 |
| SI (pool, ref) | 2025-09-24 .. 2026-10-08 | 74 | 49 | 0 | — |

**Chosen: SPX500USD (S&P 500 CFD)** — most AM+PM events both in the 2021-2023
OOS-relevant span (124) and overall (385). Notes: the CFD index parquets only cover
2023-02 onward (so "2021-2023" is effectively 2023 for these symbols); GC's parquet only
covers 2025-10..2026-10 (consistent with the earlier "GC zero-shot empty" finding);
US30USD was already known anti-predictive in the 6sym pool (-0.216R per acted AM trade,
6sym variant rejected in W37), so it was a poor candidate despite 373 AM+PM events.

## 2. Zero-shot gate on SPX500USD (honest sign)

`advise_bars` on `features_SPX500USD.parquet` (SB bars only) with the promoted bundle,
killzones AM+PM (pool gate v2 = excl-London), labels `w45_slsweep_tpdol` for direction and
`ret_R`. The `sym_*` one-hots are missing for this symbol → NaN → LGBM treats as missing.
Cost: the symbol's own per-kz cost model from `features_label_summary_SPX500USD.json`
(AM 0.1247R, PM 0.1645R, London 0.9906R — spread 0.3pt / R-size in points).

**2021-2023 span (124 AM+PM events, all in 2023):**

| metric | value |
|---|---|
| acted trades | **4** (act rate 3.2%) |
| expectancy net (acted) | **+0.029R** |
| 95% block-bootstrap CI (by day) net | [-0.072, +0.093]R |
| expectancy gross | +0.154R (CI [+0.180, +0.223]R — n=4, bootstrap degenerate) |
| hit rate net | 75% |
| per-kz | SB_AM only: n=4, +0.029R net (CI [-0.072, +0.093]); SB_PM: 0 acted |

**Full history 2023-02..2026-09 (385 AM+PM events):**

| metric | value |
|---|---|
| acted trades | **9** (act rate 2.3%) — all SB_AM |
| expectancy net (acted) | **+0.148R** |
| 95% CI net | [-0.013, +0.344]R |
| expectancy gross | +0.272R (CI [+0.176, +0.568]R) |
| hit rate net | 66.7% |

**Read:** the sign is *positive* zero-shot on SPX500USD, but the conformal act rule
almost never fires out-of-pool (2-3% vs 17% in-pool), so the acted sample is tiny (4 in
the 2021-23 span, 9 overall) and the net CI straddles zero in the gate span. This is a
weak-positive, low-power result — NOT a tradable edge claim. All 9 acted trades were AM;
PM never certified a singleton.

## 3. Simulation — $10,000 fixed-fraction compounding

Per acted trade (chronological): `PnL_$ = f * equity * (ret_R - cost_R[kz])`, equity
compounds, no leverage. f = 0.5% and 1.0%. Full symbol history (2023-02..2026-09).
Daily equity curve on NY dates; Sharpe = mean/std of daily returns × √252; maxDD on the
daily curve; CAGR over the curve span (1144 days).

| KPI | f = 0.5% | f = 1.0% |
|---|---|---|
| final equity | **$10,066.61** | **$10,133.44** |
| total return | +0.67% | +1.33% |
| CAGR | +0.21% | +0.42% |
| max drawdown | -$66.61 (-0.67%) | -$133.44 (-1.33%) |
| Sharpe (daily, √252) | 0.671 | 0.671 |
| n trades | 9 | 9 |
| win rate | 66.7% | 66.7% |
| expectancy (net) | +0.148R | +0.148R |
| total R (net) | +1.33R | +1.33R |

### Per-trade ledger (all 9 acted trades)

| time (UTC) | kz | p_cal | ret_R | cost_R | net_R | PnL $ @0.5% | PnL $ @1% |
|---|---|---|---|---|---|---|---|
| 2023-04-12 14:39 | SB_AM | 0.693 | +0.213 | 0.125 | +0.088 | +4.39 | +8.79 |
| 2023-04-18 14:32 | SB_AM | 0.698 | 0.000 | 0.125 | -0.125 | -6.24 | -12.48 |
| 2023-04-24 14:40 | SB_AM | 0.714 | +0.223 | 0.125 | +0.098 | +4.89 | +9.78 |
| 2023-08-24 14:27 | SB_AM | 0.683 | +0.181 | 0.125 | +0.056 | +2.79 | +5.58 |
| 2025-07-04 14:33 | SB_AM | 0.681 | +0.061 | 0.125 | -0.064 | -3.21 | -6.42 |
| 2025-07-15 14:39 | SB_AM | 0.685 | +0.437 | 0.125 | +0.313 | +15.63 | +31.27 |
| 2025-08-11 14:49 | SB_AM | 0.694 | 0.000 | 0.125 | -0.125 | -6.25 | -12.52 |
| 2026-01-02 15:17 | SB_AM | 0.682 | +0.425 | 0.125 | +0.300 | +15.01 | +30.06 |
| 2026-05-29 14:40 | SB_AM | 0.689 | +0.914 | 0.125 | +0.790 | +39.59 | +79.39 |

### Breakdowns (n / win rate / net expectancy R / PnL $ @0.5% / @1%)

By year:

| year | n | win | exp net | pnl 0.5% | pnl 1% |
|---|---|---|---|---|---|
| 2023 | 4 | 75.0% | +0.029R | +$5.83 | +$11.66 |
| 2025 | 3 | 33.3% | +0.041R | +$6.18 | +$12.34 |
| 2026 | 2 | 100% | +0.545R | +$54.60 | +$109.44 |

By calendar month: 2023-04 n=3 +0.020R (+$3.04/+$6.08) · 2023-08 n=1 +0.056R (+$2.79/+$5.58) ·
2025-07 n=2 +0.124R (+$12.42/+$24.85) · 2025-08 n=1 -0.125R (-$6.25/-$12.52) ·
2026-01 n=1 +0.300R (+$15.01/+$30.06) · 2026-05 n=1 +0.790R (+$39.59/+$79.39).

By week of month: wk1 n=2 +0.118R · wk2 n=2 -0.018R · wk3 n=2 +0.094R · wk4 n=2 +0.077R ·
wk5 n=1 +0.790R.

By day-of-week (Mon=0): Mon n=2 -0.013R · Tue n=2 +0.094R · Wed n=1 +0.088R · Thu n=1 +0.056R ·
Fri n=3 +0.342R.

By month-of-year: Jan n=1 +0.300R · Apr n=3 +0.020R · May n=1 +0.790R · Jul n=2 +0.124R ·
Aug n=2 -0.035R.

By killzone: SB_AM n=9, 66.7% win, +0.148R net (+$66.61 @0.5% / +$133.44 @1%); SB_PM n=0.

### Setup-occurrence calendar (all AM+PM events per year × month)

44 active cells over 2023-02..2026-09, 385 events total (AM 226 / PM 159), 9 acted.
Busiest cells: 2023-04 (23 events, 3 acted), 2023-08 (19, 1), 2023-11 (19, 0),
2024-09 (16, 0), 2025-08 (18, 1), 2026-04 (14, 0). Full grid in
`dashboard/public/data/sim.json → setups_calendar.events_per_year_month`
(also rendered as heatmaps on `/simulate`). 2024 had 112 events but **zero** acted
trades — the conformal gate shut down entirely that year.

## 4. Method / reproducibility

- Features/labels: `modal run modal_app/app.py --job features --variants --dataset
  syncster-data/historical-market-data --symbol {US30USD,WTICO_USD,SPX500USD}`
  (untracked scratch app in `/home/pro-g/w43-scratch/transfer_app.py` ran probe +
  simulate; nothing outside `dashboard/**` + docs was committed).
- Model: `snapshot_download("h0d4r1/sbdrl-models", revision="e2472658…", allow_patterns=["model.pkl"])`.
- Advise: `sbdrl.advisor.advise_bars(features_sb, model.pkl, labels_w45_slsweep_tpdol,
  killzones=("SB_AM","SB_PM"))`; CIs via `sbdrl.eval.metrics.expectancy_ci_by_day`
  (block bootstrap by day, seed 42, 2000 boots) — same machinery as the eval gate.
- Artifacts: `/runs/w43-transfer/{probe.json, sim_SPX500USD.json, advice_SPX500USD.parquet,
  features_SPX500USD_sb.parquet}` on the `sbdrl-runs` volume; published dataset:
  `dashboard/public/data/sim.json`.
- Dashboard: `/simulate` (risk-fraction toggle 0.5%/1.0%, pure-SVG equity curve, KPI row,
  year/month/week-of-month/dow/month-of-year/killzone tables, setups-per-month +
  acted-per-month heatmaps, zero-shot note). Guarded: renders "Simulation in progress"
  when `sim.json` is absent (verified: HTTP 200 both ways).

## 5. Honest summary

Zero-shot on SPX500USD the promoted model's acted trades are **slightly positive**
(+0.03R net in the 2021-23 span, +0.15R net over full history) but the act rate
collapses from ~17% in-pool to ~2-3%, so the sim is 9 trades and basically flat:
$10,000 → $10,067 @0.5% / $10,133 @1.0% over ~3.2 years. The transfer does not blow up
(unlike US30USD's -0.22R/acted in the 6sym pool), but there is no evidence of a usable
out-of-pool edge either — the CIs straddle zero everywhere. Dashboard shows exactly this.
