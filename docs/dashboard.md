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
