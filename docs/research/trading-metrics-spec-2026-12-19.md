# Trading metrics spec — 2026-12-19 (W40)

Traditional trading metrics added to the evaluation path and the dashboard data:
per-trade **and** annualized Sharpe/Sortino, Calmar/MAR, profit factor, payoff ratio,
Kelly, CPC, drawdowns (R and % equity), ulcer index, streaks, time-in-market.

Implemented in `src/sbdrl/eval/metrics.py::trading_metrics_ext(strat_R, event_times=None)`
(NEW function — `trading_metrics_R` is untouched, backward compatible), emitted by
`scripts/eval_gate.py --oos` under `metrics["trading_metrics_ext"]`, and gated by the NEW
additive profile **`v3`** = v2 + 4 trading checks. **v1 and v2 are unchanged — no
goalpost moves on existing checks.**

Research basis (web, 2026-12-19): Lo, *The Statistics of Sharpe Ratios* (serial
correlation inflates naive √N annualization — up to ~65% overstatement for smoothed /
overlapping-return series); Bailey & López de Prado DSR (non-normality / selection);
standard definitions for Sortino (downside deviation), Calmar, MAR, profit factor,
Kelly `f* = p − (1−p)/b`, CPC (compounded payoff `Π(1+R)`), ulcer index
(`sqrt(mean(dd_pct²))`), MAR (CAGR / maxDD).

---

## 1. Conventions (read first)

- **PnL series** `strat_R`: per-event strategy PnL in **R multiples** (can be −1, +2, …);
  `0` = event not acted. Equity curve = **cumsum of R** (linear), NOT `cumprod(1+r)` —
  `cumprod` breaks at `r = −1` (documented in `trading_metrics_R`).
- **Trades** = the non-zero entries of `strat_R`, in event-time order.
- **Compounded equity** `C_t = cumprod(1 + R_t)` is used ONLY for the % metrics
  (`max_drawdown_pct_equity`, `ulcer_index`, `cpc`, `mar`). It is valid only while
  every `R > −1`; if any trade `R ≤ −1` the compounded path is ruined → `cpc = 0`,
  `max_drawdown_pct_equity = −1`, `mar`/`ulcer` computed on the clipped path and flagged.
- `event_times` (optional): timestamps aligned 1:1 with `strat_R`. If `None`, the
  `strat_R.index` is used when it is a `DatetimeIndex`; otherwise all time-based keys
  (annualized ratios, Calmar/MAR, `time_in_market_frac`, `trades_per_year`, …) are
  `NaN` — reported as unavailable, never silently zero.

## 2. Annualizing event-based (per-trade R) Sharpe — the method and the pitfalls

Per-trade Sharpe is `SR_trade = mean(R) / std(R)` (ddof=1) over trades. To annualize an
**event-based** strategy we need a trade frequency; we estimate it from the event
timestamps in the OOS parquet:

```
n_days            = number of unique calendar days (UTC) in event_times
trades_per_day    = n_trades / n_days          (= mean events/day × act_rate)
trades_per_year   = trades_per_day * 252       (252 trading days/year)
years_span        = (t_last − t_first) / 365.25 days
sharpe_annualized   = SR_trade   * sqrt(trades_per_year)
sortino_annualized  = sortino_per_trade * sqrt(trades_per_year)
annualized_return_R = expectancy_R * trades_per_year      (linear R per year)
```

### Pitfalls (why we report BOTH per-trade and annualized, and never annualized alone)

1. **Serial correlation.** The √N scaling assumes i.i.d. trades. Positive
   autocorrelation (overlapping positions, smoothed prices — Lo 2002 shows naive
   annualized Sharpe can be overstated ~65%) inflates the annualized value; negative
   autocorrelation deflates it. Our SB events within a killzone overlap in time, so
   trades are NOT i.i.d. → always read `sharpe_per_trade` next to `sharpe_annualized`.
2. **Non-normal R.** Sharpe assumes normal returns; R here is fat-tailed / skewed
   (costs, gaps). That is why v3 gates on Sortino/Kelly/profit-factor alongside, and why
   DSR (not raw Sharpe) carries the overfitting gate in v1/v2.
3. **Event-based vs calendar Sharpe.** `sharpe_annualized` (event-based, √trades/yr)
   and a calendar-time Sharpe (aggregate R per day, ×√252) answer different questions
   and can diverge when trade frequency varies by regime. We report the event-based
   annualized form here (the series we gate is per-trade R); the per-day aggregation
   remains available via the day-block bootstrap CIs. **Report both per-trade and
   annualized; never compare an annualized number across strategies with different
   trade frequencies.**
4. **Short spans explode.** `trades_per_year` and `years_span` come from the observed
   window; a 4-day OOS slice annualizes to absurd values. Always read `n_trades`,
   `n_days`, `years_span` next to the annualized keys.

## 3. Formulas (all over the trade sequence; `wins = R>0`, `losses = R<0`)

| key | formula |
|---|---|
| `n` / `n_trades` | len(series) / len(trades) |
| `win_rate` | `n_wins / n_trades` (legacy alias `hit_rate` in `trading_metrics_R`) |
| `avg_win` / `avg_loss` | `mean(wins)` / `mean(losses)` (negative; NaN if side empty) |
| `expectancy_R` | `mean(trades)` = `win_rate·avg_win + (1−win_rate)·avg_loss` |
| `payoff_ratio` | `avg_win / |avg_loss|` (b; `inf` if no losses) |
| `profit_factor` | `sum(wins) / |sum(losses)|` (`inf` no losses, `0` no wins) |
| `sharpe_per_trade` | `mean/std(ddof=1)` (unscaled — NOTE: legacy `trading_metrics_R.sharpe_per_trade` = `mean/std·√n`; kept for compat) |
| `sharpe_annualized` | `sharpe_per_trade · sqrt(trades_per_year)` |
| `sortino_per_trade` | `mean / downside_dev`, `downside_dev = sqrt(mean(min(0,R)²))` over ALL trades (target 0) |
| `sortino_annualized` | `sortino_per_trade · sqrt(trades_per_year)` |
| `cum_R` | `Σ R` (linear equity, end value) |
| `max_drawdown_R` | `min(cumsum(R) − cummax(cumsum(R)))` |
| `max_drawdown_pct_equity` | `min((C − cummax(C))/cummax(C))` on compounded `C = cumprod(1+R)` (−1 on ruin) |
| `ulcer_index` | `sqrt(mean(dd_pct²))` where `dd_pct` is the per-event pct drawdown of `C` |
| `cpc` | compounded payoff multiple `Π(1+R_i) = C_end` (0 on ruin) — the CPC (compounding payoff) value |
| `calmar` | `annualized_return_R / |max_drawdown_R|` = `expectancy_R · trades_per_year / |maxDD_R|` (linear-R Calmar) |
| `mar` | `CAGR / |max_drawdown_pct_equity|` with `CAGR = cpc^(1/years_span) − 1` (compounded MAR; NaN if no times / ruin) |
| `kelly_f` | `f* = p − (1−p)/b` with `p = win_rate`, `b = payoff_ratio` (raw, NOT clipped — `sizing.kelly_fraction` clips at 0 for sizing; here we report the raw criterion so `kelly_f > 0` is a meaningful gate) |
| `half_kelly` | `kelly_f / 2` |
| `longest_win_streak` / `longest_loss_streak` | max run of consecutive wins / losses in trade order |
| `trades_per_day` / `trades_per_year` / `events_per_day` | `n_trades/n_days`, `·252`, `n/n_days` |
| `years_span` / `n_days` | `(t_last−t_first)/365.25d`, unique UTC days |
| `time_in_market_frac` | Σ over acted events of (next event time − this event time) / span; last event window = 0. Approximation: position held event-to-event. NaN without times |

Edge cases: `std=0` or `n_trades<2` → `sharpe_per_trade = 0.0`; `downside_dev=0` →
`sortino_per_trade = ±inf` by sign of mean; no losses → `payoff_ratio = profit_factor = inf`,
`kelly_f = p`; no wins → `profit_factor = 0`, `kelly_f = −inf`; empty series → all NaN, `n=0`.

## 4. Exact new JSON keys — `metrics.json["trading_metrics_ext"]`

Emitted by `scripts/eval_gate.py --oos …` (recompute path) as
`m["trading_metrics_ext"] = trading_metrics_ext(strat, event_times)` on the filtered
acted gross series (same series as `oos_trading`, i.e. gross `ret_R` before cost; the
eval job may write the realistic-cost variant under the same key). The dashboard
`/model` page reads **`metrics.json → trading_metrics_ext`** (a gate report may embed the
same dict as `gate.trading_ext` — same keys).

```jsonc
"trading_metrics_ext": {
  "n": 3912, "n_trades": 500,
  "cum_R": 40.0, "expectancy_R": 0.08,
  "win_rate": 0.55, "avg_win": 0.42, "avg_loss": -0.31,
  "payoff_ratio": 1.35, "profit_factor": 1.62,
  "sharpe_per_trade": 0.31, "sharpe_annualized": 2.1,
  "sortino_per_trade": 0.45, "sortino_annualized": 3.05,
  "kelly_f": 0.12, "half_kelly": 0.06,
  "max_drawdown_R": -3.2, "max_drawdown_pct_equity": -0.18,
  "ulcer_index": 0.09, "calmar": 0.8, "mar": 1.1,
  "cpc": 1.9,
  "longest_win_streak": 6, "longest_loss_streak": 4,
  "n_days": 250, "years_span": 0.99, "events_per_day": 15.6,
  "trades_per_day": 2.0, "trades_per_year": 504.0,
  "time_in_market_frac": 0.62
}
```

## 5. Gate profile v3 (ADDITIVE — v1/v2 untouched)

`--profile v3` = every v2 check PLUS four gating checks read from
`metrics["trading_metrics_ext"]` (missing key / NaN = explicit FAIL, like all gate
checks):

| check name | rule |
|---|---|
| `trading_ext.profit_factor>=1.5` | `profit_factor >= 1.5` |
| `trading_ext.calmar>=0.3` | `calmar >= 0.3` |
| `trading_ext.sortino_annualized>0` | `sortino_annualized > 0` (strict) |
| `trading_ext.kelly_f>0` | `kelly_f > 0` (strict) |

In v2 the same `trading_metrics_ext` block is **reported, non-gating**. v1/v2 thresholds
are byte-identical to before — v3 only appends checks.
