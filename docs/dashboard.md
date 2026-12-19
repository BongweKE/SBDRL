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
| `/model` | Promoted baseline model card, 21 gate checks (18/21), metric explainers, reliability/cost-sweep/equity/per-kz charts |
| `/evaluations` | Sortable 59-run ledger, gate-pass-per-wave, PBO/DSR, WFO/Holm explainer |
| `/xai` | Feature importance + SHAP beeswarm, "why volume matters" callout |
| `/live` | Symbol picker → `/api/live` → Modal endpoint; SVG candles + tier-A markers + signals table |
| `/transfer` | Zero-shot US30USD/GC: $10k sim at 1%/0.5% risk, per-year/month/week, dow/month/week-of-month seasonality |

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
`trading_metrics_ext` if present and renders the KPI grid below (missing key → section
hidden, never zero-filled; `NaN`/`Infinity` coerced to `"—"` in `lib/metrics.ts`).

| KPI (JSON key) | Where it renders on `/model` | Meaning |
|---|---|---|
| `sharpe_per_trade` / `sharpe_annualized` | KPI grid + equity tooltip | per-trade Sharpe and event-based annualized (×√(trades_per_year)) — report BOTH |
| `sortino_per_trade` / `sortino_annualized` | KPI grid | downside-only deviation version |
| `calmar` / `mar` | KPI grid | annualized return / maxDD (linear-R vs compounded CAGR) |
| `profit_factor` | KPI grid (v3 gate ≥ 1.5) | gross win / gross loss |
| `payoff_ratio` | KPI grid | avg win / \|avg loss\| |
| `kelly_f` / `half_kelly` | KPI grid (v3 gate > 0) | raw Kelly f\* = p − (1−p)/b and half |
| `expectancy_R` / `win_rate` / `avg_win` / `avg_loss` | KPI grid | per-trade expectancy, hit rate, avg win/loss |
| `cpc` | equity chart tooltip | compounded payoff Π(1+R) |
| `max_drawdown_R` / `max_drawdown_pct_equity` | drawdown chart | peak-to-trough in R and % of compounded equity |
| `ulcer_index` | drawdown chart | √(mean(dd_pct²)) — depth×duration of drawdowns |
| `longest_win_streak` / `longest_loss_streak` | KPI grid | consecutive trade runs |
| `n_trades` / `trades_per_year` / `time_in_market_frac` | KPI grid | count, annualized frequency, event-to-event exposure |

Gate profile `v3` (= v2 + these four trading checks, additive; v1/v2 unchanged) is
rendered in the gate panel: `trading_ext.profit_factor>=1.5`, `trading_ext.calmar>=0.3`,
`trading_ext.sortino_annualized>0`, `trading_ext.kelly_f>0`.
