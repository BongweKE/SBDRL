import fs from 'fs';
import path from 'path';

/**
 * Contract for dashboard/public/data/simpool.json — the W47 in-pool OOS showcase
 * simulation (docs/analysis/w47-simpool/w47-simpool.md). Read at request time; the
 * page guards against a missing file ("analysis in progress" state), so the build
 * and /simulate never fail when the data file is absent.
 *
 * Shape (all fields optional — the page must tolerate any subset):
 * {
 *   generated_at, run_tag, title,
 *   model: { run_id, exp, repo, n_fold_models, n_features, p_thresh, act_rule, oos_parquet },
 *   oos: { n_events, span: {start,end}, n_events_excl_london, acted_excl_london,
 *          mae_mfe_available, mae_mfe_note },
 *   excluded_killzones[], killzones[],
 *   cost_model_kind, cost_model_pool: { SYM: { kz: cost_R } },
 *   gate: { profile, command, result, only_failing_check, n_trades_excl_london,
 *           expectancy_R_net_excl_london, per_kz },
 *   sim: { account_start, risk_fractions: [0.005, 0.01], method,
 *          by_risk: { "0.005": PoolRiskBlock, "0.01": PoolRiskBlock } },
 *   breakdowns: { by_year, by_month, by_week_of_month, by_dow, by_month_of_year,
 *                 by_kz, by_symbol, by_pcal },
 *   setups_calendar: { events_per_year_month: [{year, month, n, n_am, n_pm, n_acted}] },
 *   trades: [...], notes
 * }
 */

export interface PoolEquityPoint {
  d: string;
  equity: number;
}

export interface PoolRiskBlock {
  risk_fraction: number;
  final_equity: number;
  total_return_pct: number;
  cagr: number | null;
  max_dd_usd: number;
  max_dd_pct: number;
  max_dd_pct_peak?: number;
  sharpe_daily: number | null;
  sortino_daily: number | null;
  profit_factor: number | null;
  kelly_f: number | null;
  n_trades: number;
  win_rate: number | null;
  expectancy_R_net: number | null;
  total_R_net: number | null;
  span_days?: number;
  equity_curve: PoolEquityPoint[];
  [k: string]: unknown;
}

export interface PoolBreakdownRow {
  key: string;
  n: number;
  win_rate: number | null;
  expectancy_R_net: number | null;
  expectancy_R_gross: number | null;
  pnl_005: number;
  pnl_01: number;
  [k: string]: unknown;
}

export interface PoolTrade {
  event_time: string;
  symbol: string;
  killzone: string;
  p_cal: number;
  direction: number;
  ret_R: number;
  cost_R: number;
  net_R: number;
  pnl_005: number;
  pnl_01: number;
  equity_after_005: number;
  equity_after_01: number;
  [k: string]: unknown;
}

export interface SimPoolData {
  generated_at?: string;
  run_tag?: string;
  title?: string;
  model?: Record<string, unknown>;
  oos?: {
    n_events?: number;
    span?: { start?: string; end?: string };
    n_events_excl_london?: number;
    acted_excl_london?: number;
    mae_mfe_available?: boolean;
    mae_mfe_note?: string;
    [k: string]: unknown;
  };
  excluded_killzones?: string[];
  killzones?: string[];
  cost_model_kind?: string;
  cost_model_pool?: Record<string, Record<string, number>>;
  gate?: Record<string, unknown>;
  sim?: {
    account_start?: number;
    risk_fractions?: number[];
    method?: string;
    by_risk?: Record<string, PoolRiskBlock>;
  };
  breakdowns?: Record<string, PoolBreakdownRow[] | undefined>;
  setups_calendar?: {
    events_per_year_month?: { year: number; month: number; n: number; n_am: number; n_pm: number; n_acted: number }[];
  };
  trades?: PoolTrade[];
  notes?: string;
  [k: string]: unknown;
}

export function getSimPool(): SimPoolData | null {
  try {
    const p = path.join(process.cwd(), 'public', 'data', 'simpool.json');
    if (!fs.existsSync(p)) return null;
    return JSON.parse(fs.readFileSync(p, 'utf8')) as SimPoolData;
  } catch {
    return null;
  }
}

/** True when the in-pool OOS simulation data is available. */
export function hasSimPoolData(s: SimPoolData | null): s is SimPoolData {
  return !!s && !!s.sim && !!s.sim.by_risk && Object.keys(s.sim.by_risk).length > 0;
}
