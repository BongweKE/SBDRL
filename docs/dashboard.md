# Showcase dashboard (2026-12-18)

Live: **https://sbdrl-dashboard-production.up.railway.app** — Railway project
`sbdrl-dashboard`, service `sbdrl-dashboard` (Nixpacks, rootDirectory `/dashboard`).

## What it is
A minimalist Next.js 14 (App Router, plain CSS, no chart libs) showcase of the whole
project: data story, EDA, promoted model card + gate, full evaluation ledger, XAI
(LightGBM gain + SHAP), a **live signals** page, and a **zero-shot transfer** page.

## Pages
| Route | Content |
|---|---|
| `/` | Headline KPIs, raw-data → advisor pipeline, what won / what didn't |
| `/eda` | Data sources + Yahoo limits, recent-1m EDA charts (SB windows shaded) |
| `/model` | Promoted baseline model card, 21 gate checks (18/21), **trading-metrics (R-space) KPI grid with plain-language tooltips** (W41), metric explainers, reliability/cost-sweep/equity/per-kz charts |
| `/evaluations` | Sortable run ledger, gate-pass-per-wave, PBO/DSR, WFO/Holm explainer, **W40 exit-cap/sizing sweep chart + causal news-features panel** (W41) |
| `/xai` | Feature importance + SHAP beeswarm, "why volume matters" callout |
| `/live` | Symbol picker → `/api/live` → Modal endpoint; SVG candles + tier-A markers + signals table |
| `/transfer` | Zero-shot US30USD/GC: $10k sim at 1%/0.5% risk, per-year/month/week, dow/month/week-of-month seasonality |
| `/simulate` | Two-view toggle (`?view=pool` default / `?view=spx`): **W47 in-pool OOS showcase sim** — champion 5sym pool model (`pool-w37-5sym-shrink-mon-s15-375a56f-20261218-212115`, gate v4 19/20 excl-London) on its own 2017-06..2026-10 OOS events (287 acted, SB_London excluded), $10k compounded at 0.5%/1.0% fixed-fraction risk with per-(symbol,killzone) cost_R (pnl = f × equity × (ret_R − cost_R)); KPI row (final equity, CAGR, maxDD, daily Sharpe/Sortino, profit factor, Kelly f*), pure-SVG equity curve, year/calendar-month/week-of-month/dow/month-of-year/killzone/symbol/p_cal-bucket breakdowns, setups-per-month heatmaps, gate echo. Data: `public/data/simpool.json` (guarded) — analysis: `docs/analysis/w47-simpool/w47-simpool.md`, generator `dashboard/scripts/make_simpool.py`, schema `lib/simpool.ts`. **W43 zero-shot transfer sim** (untrained SPX500USD): unchanged, `public/data/sim.json` (guarded) |

## Data limits (probed 2026-12-18, yfinance/Yahoo — Google Finance has no public API)
- **1m: last ~7 days only** (8 days/request, ≤30 days/symbol rolling). Futures
  (ES=F, NQ=F, GC=F, SI=F) include overnight; indices (^GSPC/^IXIC/^DJI) are RTH-only.
- 5m/15m: 60 days. 1h: up to 730d. 1d: max (ES=F since 2000).
- See `dashboard/data/recent/README.md`; regeneration: `dashboard/scripts/fetch_recent.py`.

## Live signals architecture
`dashboard/app/api/live/route.ts` proxies to the Modal web endpoint
`https://ciforicraf-ai--live-signals.us-east.modal.run?symbol=ES`
(deploy: `modal deploy modal_app/live.py`; app `sbdrl-live`, CPU-only,
`scaledown_window=120` — sleeps when idle). The endpoint fetches yfinance 1m,
builds features via `sbdrl.pipeline.build_features`, loads the self-contained
`h0d4r1/sbdrl-models/model.pkl` (full bundle since PR #74: models + calibrator +
conformal + p_thresh), and runs `advise_bars(killzones=[SB_AM, SB_PM])`.
Railway env var: `LIVE_ENDPOINT`.

## Deploy / refresh
```bash
cd dashboard && railway up --detach --service <svc-id> -m 'msg'   # from repo root context
railway variable set LIVE_ENDPOINT=... --project <p> --environment <e> --service <s>
railway domain generate ...  # *.up.railway.app public URL
```
Rebuild assets: `dashboard/scripts/make_eda_charts.py`, `make_transfer.py`;
eval/XAI charts from `evals/` (see PR #70 generator).

## Gotchas
- `next build` fails with ENOTEMPTY on stale `.next/export` after a killed build → `rm -rf .next`.
- Railway `up` without `--service` can create a duplicate service in a multi-service project — always pass `--service`.
- next/font/google needs fonts.gstatic.com at build → self-hosted Inter (`app/fonts/`).
- Never render raw JSON objects as React children (500) — coerce in `lib/metrics.ts`.

## Metrics (W40 — traditional trading KPIs)

Spec: `docs/research/trading-metrics-spec-2026-12-19.md` (formulas, annualization,
pitfalls). Source of truth for the keys: `metrics.json → trading_metrics_ext`
(emitted by `scripts/eval_gate.py --oos …` and by the eval job; a gate report embeds the
same dict as `gate.trading_ext`). The **`/model`** page reads `metrics.json →
`trading_metrics_ext` if present and renders the **"Trading metrics (R-space)"** KPI grid
(W41, PR: feat/w41-dash-metrics): missing key → section hidden, never zero-filled; in the
dashboard JSON `NaN`/`±Infinity` are serialized as `null` and render as `"—"`
(`lib/metrics.ts` types them as `number | null`, `TradingMetricsExt`). A second block
`trading_metrics_ext_calibrated` carries the same recompute for the CALIBRATED variant
(pool-w37-5sym-shrink-mon-s15) and is shown as a one-line comparison under the grid.

KPIs rendered on `/model` (each with a plain-language hover tooltip — what it means for a
trader): `expectancy_R`, `profit_factor`, `payoff_ratio`, `sharpe_annualized`,
`sortino_annualized`, `calmar`, `kelly_f`, `max_drawdown_R`, `ulcer_index`, `win_rate`,
`time_in_market_frac` (sub-line: JSON key + `n_trades`). The full key list stays in the
spec; `sharpe_per_trade`/`sortino_per_trade`/`mar`/`cpc`/`max_drawdown_pct_equity`/streaks/
`trades_per_year` remain available in the JSON (per-trade and annualized Sharpe are quoted
together in the "Reading the grid" card).

Regeneration (W41): `trading_metrics_ext` in `dashboard/public/data/metrics.json` was
recomputed locally from the promoted runs' OOS parquets via the merged
`scripts/eval_gate.py --oos` path (PR #86): `apply_killzone_filter(metrics,
["SB_London"], oos_path=…)` on `runs/pool-w30-…-9bf6dd1-20261218-062000` (PRIMARY) and the
`sbdrl-runs` volume copy of `pool-w37-5sym-shrink-mon-s15-375a56f-20261218-212115`
(CALIBRATED), then `NaN`/`Inf → null` before writing JSON.

## W40 data file — `public/data/w40.json` (W41)

Written once by the W41 regeneration and read at request time by `/evaluations`
(`getW40()` in `lib/metrics.ts`; absent file → both W40 sections hidden, page still 200).
Contents: `variants[]` — the six PR #87 sweep runs (base, tc1230-1530, tc1100-1500,
tc1230-1600, kelly_p, conf_kelly) with `gate_pass`/`gate_total` (gate v2 excl-SB_London,
`--oos` recompute from the `sbdrl-runs` volume run dirs), `pooled_expectancy_R` +
`pooled_ci_lower/upper` at the realistic-cost row, `n_trades`, `unit_cum_R_net`,
`sized_cum_R_net`, `ece`, `pbo`, `dsr`, `failed_checks[]`; plus `verdict`,
`news_features[]` (the 19 `news_` columns + meanings, PR #88) and
`news_leakage_contract[]`. Rendered as a pure-CSS bar chart (`components/SweepChart.tsx`:
gate-score bars + pooled-CI whiskers) plus a table on `/evaluations`, and the news group
as an info panel (leakage contract + column table) on the same page.

Gate profile `v3` (= v2 + these four trading checks, additive; v1/v2 unchanged) is
rendered in the gate panel: `trading_ext.profit_factor>=1.5`, `trading_ext.calmar>=0.3`,
`trading_ext.sortino_annualized>0`, `trading_ext.kelly_f>0`.
