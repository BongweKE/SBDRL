# SBDRL Dashboard — Silver Bullet Advisor showcase

Next.js 14 (App Router) + TypeScript + React 18 showcase dashboard for the SBDRL
research project. Plain CSS (CSS variables in `app/globals.css`) — no Tailwind, no
chart libraries. Charts are PNGs rendered as `<img>` from `/assets`; the live
page uses one small hand-rolled SVG candlestick component.

Deploy target: **Railway** (Nixpacks), monorepo subdirectory `dashboard/`.

## Pages

| Route          | What it shows                                                                 |
| -------------- | ----------------------------------------------------------------------------- |
| `/`            | Story: headline KPIs, HTML/CSS pipeline, what won / what didn't, gate charts   |
| `/eda`         | Recent-data EDA: sources, Yahoo limits, sessions, SB windows (guarded `eda-*`)   |
| `/model`       | Promoted baseline model card: config, Gate v2 checks, metric explainers, W40 trading-metrics (R-space) KPI grid with tooltips |
| `/evaluations` | Sortable ledger of all runs, waves table, PBO/DSR/scatter charts, W40 exit-cap/sizing sweep chart + causal news-features panel |
| `/xai`         | Feature importance + SHAP charts, plain-language table, volume callout         |
| `/live`        | Client page: symbol picker (ES/NQ/GC/SI) → `/api/live`, SVG candles + signals  |
| `/transfer`    | Zero-shot transfer sim on out-of-pool instruments (graceful fallback)          |
| `/api/live`    | GET proxy to `process.env.LIVE_ENDPOINT?symbol=…`; 503 `{error}` if unset       |

## Data contracts (owned by other PRs — referenced, not committed, here)

- `dashboard/public/data/metrics.json` — read at request time in server
  components via `fs.readFileSync` (`lib/metrics.ts`). Shape:
  `{ generated_at, baseline: { run_id, key: { pooled_expectancy_R, pooled_ci_lower,
  n_trades, pbo, dsr_corrected, ece, pr_auc, breakeven_cost_R, AM_expectancy_R,
  PM_expectancy_R, PM_ci_lower }, config? }, gate: { checks: [{name, pass, value, bar}] },
  waves: [{wave, best_pass, best_run, note}], ledger: [{run_id, wave, pass,
  net_expR, pbo, dsr, n, ece}] }`.
  `lib/metrics.ts` tries `metrics.json`, then `metrics.stub.json`, then an embedded
  stub — the build never fails if the real file is absent. W41 additions:
  `trading_metrics_ext` / `trading_metrics_ext_calibrated` (`TradingMetricsExt`,
  `number | null` — NaN/Inf serialized as null) feed the R-space KPI grid on `/model`.
- `dashboard/public/data/w40.json` — W40 sweep + news data, read at request time by
  `/evaluations` via `getW40()` (`lib/metrics.ts`); absent file → W40 sections hidden,
  page still renders. Shape: `{ generated_at, source, pool, variants: [{ variant,
  run_id, desc, gate_pass, gate_total, pooled_expectancy_R, pooled_ci_lower,
  pooled_ci_upper, n_trades, unit_cum_R_net, sized_cum_R_net, ece, pbo, dsr,
  failed_checks[] }], verdict, news_features: [{ column, meaning }],
  news_leakage_contract: string[] }`. Rendered by `components/SweepChart.tsx`.
- `dashboard/public/data/transfer.json` — read at request time by `/transfer`
  (`lib/transfer.ts`), same fallback chain (`transfer.json` → `transfer.stub.json` →
  embedded "analysis in progress" stub). Shape:
  `{ generated_at, sim: { account_start, risk_per_trade, symbols: { SYM: { final_equity,
  total_R, n_trades, win_rate, expectancy_R, max_dd_R, per_year, per_month, per_week } } },
  seasonality: { by_dow, by_month, by_week_of_month, by_killzone } }`.
  Charts: `/assets/transfer-*.png` (e.g. `transfer-equity.png`).
- `dashboard/public/assets/*.png` — served at `/assets/*.png`.
  `lib/asset.ts` checks `fs.existsSync` and `components/Chart.tsx` renders the
  `<img>` only when the file exists (muted placeholder otherwise).
- `dashboard/data/recent/*.parquet` + `dashboard/public/data/recent.json` —
  recent Yahoo Finance pull (1m = last 7 days only, 5m/15m = 60d, 1d = max).

## Live endpoint

`/api/live?symbol=ES` proxies to `process.env.LIVE_ENDPOINT` (appends
`?symbol=<SYM>`). If `LIVE_ENDPOINT` is unset it returns `503 {"error": ...}` and
the `/live` page shows the error inline. Symbols allowed: `ES, NQ, GC, SI`.

On Railway the variable is set to the deployed Modal web endpoint:

```
LIVE_ENDPOINT=https://ciforicraf-ai--live-signals.us-east.modal.run
```

## Run locally

```bash
cd dashboard
npm install
npm run dev     # http://localhost:3000
npm run build   # production build (must pass in CI/Railway)
PORT=3000 npm start   # binds 0.0.0.0:$PORT (start script: next start -H 0.0.0.0 -p ${PORT:-3000})
```

`package-lock.json` is committed so `npm ci` (Nixpacks install phase) works.
Inter is self-hosted (`app/fonts/Inter-var-latin.woff2`, SIL OFL 1.1) via
`next/font/local`, so the build never needs to fetch Google Fonts.

## Deploy on Railway (rootDirectory = /dashboard)

`nixpacks.toml` drives the build (`nodejs_22` → `npm ci` → `npm run build` →
`npm start`). Steps:

1. Install/login: `npm i -g @railway/cli && railway login`
2. New project + service from this repo with **Root Directory = `/dashboard`**
   (or from the `dashboard/` dir: `railway init && railway up`).
3. Set the environment variable on the service:
   `railway variables set LIVE_ENDPOINT=https://ciforicraf-ai--live-signals.us-east.modal.run`
   (Railway injects `PORT`; the start script binds `0.0.0.0:$PORT`).
4. Generate a public domain: `railway domain` (Settings → Networking → Generate Domain).
5. Redeploy on each push to the dashboard branch: `railway up` (or enable GitHub
   auto-deploys for the branch with root directory `/dashboard`).

## Ownership

This app owns `dashboard/package.json`, `dashboard/next.config.*`,
`dashboard/nixpacks.toml`, `dashboard/tsconfig.json`, `dashboard/app/**`,
`dashboard/components/**`, `dashboard/lib/**`, `dashboard/app/globals.css`,
`dashboard/README.md`, `dashboard/package-lock.json`. `dashboard/public/**`
(assets + metrics.json + transfer.json) and `dashboard/data/**` are provided by
separate PRs.

Research showcase only — not investment advice.
