import fs from 'fs';
import path from 'path';

/**
 * Contract for dashboard/public/data/sim.json — the W43 transfer simulation
 * (docs/analysis/transfer-sim-2026-12-19.md). Read at request time; the page
 * guards against a missing file ("analysis in progress" state), so the build
 * and /simulate never fail when the data file is absent.
 *
 * Shape (all fields optional — the page must tolerate any subset):
 * {
 *   generated_at, symbol, label_suffix, killzones[],
 *   model: { repo, revision, run_id, n_fold_models, n_features, p_thresh, act_rule },
 *   cost_model_used, n_events_ampm_total,
 *   zero_shot: { gate_span_2021_2023: {...}, all_history: {...} },
 *   sim: {
 *     account_start, risk_fractions: [0.005, 0.01],
 *     by_risk: { "0.005": SimRiskBlock, "0.01": SimRiskBlock },
 *   },
 *   breakdowns: { by_year, by_month, by_week_of_month, by_dow, by_month_of_year, by_kz },
 *   setups_calendar: { events_per_year_month: [{year, month, n, n_am, n_pm, n_acted}] },
 *   trades: [...], notes
 * }
 */

export interface EquityPoint {
  d: string;
  equity: number;
}

export interface SimRiskBlock {
  risk_fraction: number;
  final_equity: number;
  total_return_pct: number;
  cagr: number | null;
  max_dd_usd: number;
  max_dd_pct: number;
  sharpe_daily: number | null;
  n_trades: number;
  win_rate: number | null;
  expectancy_R_net: number | null;
  total_R_net: number | null;
  equity_curve: EquityPoint[];
  [k: string]: unknown;
}

export interface BreakdownRow {
  key: string;
  n: number;
  win_rate: number;
  expectancy_R_net: number;
  expectancy_R_gross: number;
  pnl_005: number;
  pnl_01: number;
  [k: string]: unknown;
}

export interface GateBlock {
  n?: number;
  n_events_ampm?: number;
  act_rate?: number | null;
  expectancy_R_net?: number;
  ci_lo_net?: number;
  ci_hi_net?: number;
  expectancy_R_gross?: number;
  ci_lo_gross?: number;
  ci_hi_gross?: number;
  hit_rate_net?: number;
  n_acted_all?: number;
  per_kz?: Record<string, { n: number; expectancy_R_net: number; ci_lo: number; ci_hi: number; hit_rate: number }>;
  [k: string]: unknown;
}

export interface SimData {
  generated_at?: string;
  symbol?: string;
  label_suffix?: string;
  killzones?: string[];
  model?: Record<string, unknown>;
  cost_model_used?: Record<string, unknown>;
  n_events_ampm_total?: number;
  zero_shot?: { gate_span_2021_2023?: GateBlock; all_history?: GateBlock };
  sim?: {
    account_start?: number;
    risk_fractions?: number[];
    by_risk?: Record<string, SimRiskBlock>;
  };
  breakdowns?: Record<string, BreakdownRow[] | undefined>;
  setups_calendar?: {
    events_per_year_month?: { year: number; month: number; n: number; n_am: number; n_pm: number; n_acted: number }[];
    by_kz_total?: Record<string, number>;
  };
  trades?: Record<string, unknown>[];
  notes?: string;
  [k: string]: unknown;
}

export function getSim(): SimData | null {
  try {
    const p = path.join(process.cwd(), 'public', 'data', 'sim.json');
    if (!fs.existsSync(p)) return null;
    return JSON.parse(fs.readFileSync(p, 'utf8')) as SimData;
  } catch {
    return null;
  }
}

/** True when real simulation data is available. */
export function hasSimData(s: SimData | null): s is SimData {
  return !!s && !!s.sim && !!s.sim.by_risk && Object.keys(s.sim.by_risk).length > 0;
}
