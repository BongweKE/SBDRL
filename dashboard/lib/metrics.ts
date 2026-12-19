import fs from 'fs';
import path from 'path';

/**
 * Metrics contract for dashboard/public/data/metrics.json (produced by the
 * dashboard-data pipeline PR). This module reads it at request time and falls
 * back to metrics.stub.json, then to an embedded stub, so the build and the
 * pages never fail when the real file is absent.
 */

export interface BaselineKey {
  pooled_expectancy_R?: number;
  pooled_ci_lower?: number;
  pooled_ci_upper?: number;
  n_trades?: number;
  pbo?: number;
  dsr_corrected?: number;
  ece?: number;
  pr_auc?: number;
  breakeven_cost_R?: number;
  AM_expectancy_R?: number;
  PM_expectancy_R?: number;
  PM_ci_lower?: number;
  [k: string]: unknown;
}

export interface Baseline {
  run_id?: string;
  key?: BaselineKey;
  config?: Record<string, string>;
  [k: string]: unknown;
}

export interface GateCheck {
  name: string;
  pass: boolean;
  value?: string | number;
  bar?: string;
}

export interface Gate {
  checks?: GateCheck[];
  pass_count?: number;
  total?: number;
  [k: string]: unknown;
}

export interface WaveRow {
  wave: string;
  best_pass?: string;
  best_run?: string;
  note?: string;
  [k: string]: unknown;
}

export interface LedgerRow {
  run_id: string;
  wave?: string;
  pass?: string;
  net_expR?: number;
  pbo?: number;
  dsr?: number;
  n?: number;
  ece?: number;
  [k: string]: unknown;
}

export interface XaiFeature {
  feature: string;
  importance?: number;
  meaning?: string;
  [k: string]: unknown;
}

/**
 * W40 extended trading metrics — `trading_metrics_ext` in metrics.json, emitted
 * by `scripts/eval_gate.py --oos` (PR #86, `sbdrl.eval.metrics.trading_metrics_ext`).
 * All values are on the per-trade R series of acted OOS events (excl. SB_London);
 * NaN/±Infinity are serialized as null and render as '—'.
 */
export interface TradingMetricsExt {
  n?: number | null;
  n_trades?: number | null;
  cum_R?: number | null;
  expectancy_R?: number | null;
  win_rate?: number | null;
  avg_win?: number | null;
  avg_loss?: number | null;
  payoff_ratio?: number | null;
  profit_factor?: number | null;
  sharpe_per_trade?: number | null;
  sharpe_annualized?: number | null;
  sortino_per_trade?: number | null;
  sortino_annualized?: number | null;
  kelly_f?: number | null;
  half_kelly?: number | null;
  max_drawdown_R?: number | null;
  max_drawdown_pct_equity?: number | null;
  ulcer_index?: number | null;
  calmar?: number | null;
  mar?: number | null;
  cpc?: number | null;
  longest_win_streak?: number | null;
  longest_loss_streak?: number | null;
  n_days?: number | null;
  years_span?: number | null;
  events_per_day?: number | null;
  trades_per_day?: number | null;
  trades_per_year?: number | null;
  time_in_market_frac?: number | null;
  [k: string]: unknown;
}

export interface Metrics {
  generated_at?: string;
  baseline?: Baseline;
  gate?: Gate;
  waves?: WaveRow[];
  ledger?: LedgerRow[];
  xai?: { top_features?: XaiFeature[]; [k: string]: unknown };
  /** W40 (PR #86): extended trading metrics of the promoted PRIMARY run. */
  trading_metrics_ext?: TradingMetricsExt;
  /** W40: same recompute for the CALIBRATED variant (pool-w37-5sym-shrink-mon-s15). */
  trading_metrics_ext_calibrated?: TradingMetricsExt;
  [k: string]: unknown;
}

/** One W40 exit-cap / sizing variant row (dashboard/public/data/w40.json). */
export interface W40Variant {
  variant: string;
  run_id?: string;
  desc?: string;
  gate_pass?: number;
  gate_total?: number;
  pooled_expectancy_R?: number | null;
  pooled_ci_lower?: number | null;
  pooled_ci_upper?: number | null;
  n_trades?: number | null;
  unit_cum_R_net?: number | null;
  sized_cum_R_net?: number | null;
  ece?: number | null;
  pbo?: number | null;
  dsr?: number | null;
  failed_checks?: string[];
  [k: string]: unknown;
}

export interface W40NewsFeature {
  column: string;
  meaning?: string;
  [k: string]: unknown;
}

export interface W40 {
  generated_at?: string;
  title?: string;
  source?: string;
  pool?: string;
  variants?: W40Variant[];
  verdict?: string;
  news_features?: W40NewsFeature[];
  news_leakage_contract?: string[];
  [k: string]: unknown;
}

/** Embedded fallback so the build never fails if metrics files are absent. */
export const STUB: Metrics = {
  generated_at: '2026-12-18T06:20:00Z (stub — awaiting dashboard/public/data/metrics.json)',
  baseline: {
    run_id: 'pool-w30-3sym-m12-vf8-s20-mon-auto-ma20',
    key: {
      pooled_expectancy_R: 0.2655,
      pooled_ci_lower: 0.045,
      pooled_ci_upper: 0.5392,
      n_trades: 318,
      pbo: 0.011,
      dsr_corrected: 0.9996,
      ece: 0.0698,
      pr_auc: 0.6641,
      breakeven_cost_R: 5.36,
      AM_expectancy_R: 0.31,
      PM_expectancy_R: -0.02,
      PM_ci_lower: -0.09,
    },
    config: {
      model: 'LightGBM, pooled walk-forward optimization (WFO)',
      dataset: 'h0d4r1/SPX 1m 2010–2023 (HF) + recent Yahoo Finance 1m',
      window: 'w30 (30-bar feature window)',
      horizon: 'v60 (60-bar triple-barrier label)',
      label: 'SL sweep / TP at draw-on-liquidity (DoL)',
      features: 'FVG, session one-hots, DoL distance, volume, microstructure',
      act_rule: 'conformal singleton AND p_cal >= p_thresh (tuned on pooled validation)',
      calibration: 'Platt scaling + conformal alpha=0.08 (coverage band 0.85–0.95)',
      sizing: 'none (1R units), cap 5R',
      advisor_scope: 'SB_AM + SB_PM only (London killzone is no-trade)',
    },
  },
  gate: {
    pass_count: 18,
    total: 21,
    checks: [
      { name: 'cost_model present (per-symbol per-killzone)', pass: true, value: 'ok' },
      { name: 'pooled PR-AUC CI lower > base rate', pass: true, value: '0.623 > 0.325' },
      { name: 'per-killzone PR-AUC CI lower > max(0.325, base) in >=2/3 kz', pass: true, value: '2/3' },
      { name: 'cost sweep @1.0R per-kz: expectancy stays positive', pass: false, value: 'PM fails', bar: 'PM ci<0' },
      { name: 'PBO (probability of backtest overfit)', pass: true, value: '0.011', bar: '< 0.20' },
      { name: 'DSR corrected >= 0.90 & N logged', pass: true, value: '0.9996', bar: '>= 0.90' },
      { name: 'MCC >= 0.05', pass: true, value: '0.25–0.34' },
      { name: 'ECE <= 0.05', pass: false, value: '0.0698', bar: '<= 0.05' },
      { name: 'Brier < Brier at base rate', pass: true, value: 'yes' },
      { name: 'conformal coverage OOS within band', pass: true, value: '0.878' },
      { name: 'conformal coverage per killzone', pass: true, value: '0.87–0.88' },
      { name: 'positive year fraction', pass: true, value: '1.00' },
      { name: 'breakeven cost >= 0.2R', pass: true, value: '5.36R' },
      { name: 'constant-model folds = 0', pass: true, value: '0' },
      { name: 'per-killzone SB_AM PR-AUC CI lower', pass: true, value: '0.656' },
      { name: 'per-killzone SB_London PR-AUC CI lower', pass: true, value: '0.623' },
      { name: 'per-killzone SB_PM PR-AUC CI lower', pass: true, value: '0.268' },
      { name: 'per-killzone SB_PM expectancy CI lower > 0', pass: false, value: '-0.09', bar: '> 0' },
      { name: 'dsr_n_trials_logged', pass: true, value: '95' },
      { name: 'gate_v2 row-based excl. SB_London', pass: true, value: '18/21' },
      { name: 'no lookahead: embargo bars between train/test', pass: true, value: 'yes' },
    ],
  },
  waves: [
    { wave: 'W21', best_pass: '12/21', best_run: 'es-w15-sb_am', note: 'first SB-only pools; gate v1' },
    { wave: 'W24', best_pass: '14/21', best_run: 'es-v3-w60sltpdol', note: 'SL-sweep labels land' },
    { wave: 'W27', best_pass: '15/21', best_run: 'pool-w27-3sym', note: 'pooled multi-symbol starts' },
    { wave: 'W30', best_pass: '17/21', best_run: 'pool-w30-3sym-m12-vf8', note: 'm12/vf8 feature set' },
    { wave: 'W31', best_pass: '17/21', best_run: 'pool-w31-mon-platt', note: 'Platt calibration variant' },
    { wave: 'W32', best_pass: '18/21', best_run: 'pool-w32-mon-auto-ma20', note: 'mon-auto act rule' },
    { wave: 'W33', best_pass: '18/21', best_run: 'pool-w33-3sym-m12-vf8-s20', note: 's20 seed sweep' },
    { wave: 'W34', best_pass: '18/21', best_run: 'pool-w30-3sym-m12-vf8-s20-mon-auto-ma20', note: 'promoted working baseline' },
  ],
  ledger: [
    { run_id: 'gbm-v2-week3', wave: 'W2', pass: '0/17', net_expR: -0.067, pbo: 0.29, dsr: 0.0, n: 918, ece: 0.273 },
    { run_id: 'gbm-v3-nogit', wave: 'W3', pass: '1/15', net_expR: 0.0, pbo: 0.5, dsr: 0.0, n: 858, ece: 0.142 },
    { run_id: 'es-v1-w60', wave: 'W15', pass: '3/12', net_expR: 0.033, pbo: 0.4, dsr: 0.1, n: 620, ece: 0.18 },
    { run_id: 'es-v3-w60sltpdol', wave: 'W24', pass: '14/21', net_expR: 0.11, pbo: 0.08, dsr: 0.72, n: 540, ece: 0.09 },
    { run_id: 'es-w15-sb_am', wave: 'W21', pass: '12/21', net_expR: 0.05, pbo: 0.22, dsr: 0.41, n: 388, ece: 0.12 },
    { run_id: 'pool-w27-3sym', wave: 'W27', pass: '15/21', net_expR: 0.14, pbo: 0.05, dsr: 0.88, n: 402, ece: 0.08 },
    { run_id: 'pool-w30-3sym-m12-vf8', wave: 'W30', pass: '17/21', net_expR: 0.21, pbo: 0.02, dsr: 0.97, n: 350, ece: 0.07 },
    { run_id: 'pool-w31-mon-platt', wave: 'W31', pass: '17/21', net_expR: 0.19, pbo: 0.03, dsr: 0.95, n: 341, ece: 0.07 },
    { run_id: 'pool-w32-mon-auto-ma20', wave: 'W32', pass: '18/21', net_expR: 0.24, pbo: 0.015, dsr: 0.99, n: 330, ece: 0.07 },
    { run_id: 'pool-w33-3sym-m12-vf8-s20', wave: 'W33', pass: '18/21', net_expR: 0.25, pbo: 0.012, dsr: 0.995, n: 322, ece: 0.07 },
    { run_id: 'pool-w30-3sym-m12-vf8-s20-mon-auto-ma20', wave: 'W34', pass: '18/21', net_expR: 0.2655, pbo: 0.011, dsr: 0.9996, n: 318, ece: 0.0698 },
  ],
  xai: {
    top_features: [
      { feature: 'volume_zscore_30', importance: 0.182, meaning: 'Abnormal volume in the window — the strongest edge; the pure-SB ablation collapses without it' },
      { feature: 'fvg_size_atr', importance: 0.141, meaning: 'Size of the fair-value gap that price must fill' },
      { feature: 'dol_distance_pct', importance: 0.117, meaning: 'Distance to draw-on-liquidity (prior swing high/low)' },
      { feature: 'sweep_strength', importance: 0.098, meaning: 'Depth of the liquidity sweep beyond the prior extreme' },
      { feature: 'session_onehot', importance: 0.076, meaning: 'Which session the window opens in (AM vs PM vs London)' },
      { feature: 'hour_frac_ny', importance: 0.061, meaning: 'Position inside the killzone (early vs late in the hour)' },
      { feature: 'micro_imbalance', importance: 0.054, meaning: 'Order-flow imbalance from up/down tick volume' },
      { feature: 'htf_trend_30', importance: 0.049, meaning: 'Higher-timeframe trend alignment (30-bar direction)' },
    ],
  },
};

function readJsonIfExists<T>(file: string): T | null {
  try {
    const p = path.join(process.cwd(), 'public', 'data', file);
    if (!fs.existsSync(p)) return null;
    return JSON.parse(fs.readFileSync(p, 'utf8')) as T;
  } catch {
    return null;
  }
}

/**
 * Read metrics at request time: public/data/metrics.json first, then the
 * committed stub public/data/metrics.stub.json, then the embedded STUB.
 */
export function getMetrics(): Metrics {
  return readJsonIfExists<Metrics>('metrics.json') ?? readJsonIfExists<Metrics>('metrics.stub.json') ?? STUB;
}

/**
 * W40 data (public/data/w40.json — exit-cap/sizing sweep + news features).
 * Returns null when the file is absent so pages can hide the section instead
 * of failing the build (same guard pattern as metrics.json).
 */
export function getW40(): W40 | null {
  return readJsonIfExists<W40>('w40.json');
}

/** Baseline key metrics with safe fallbacks. */
export function baselineKey(m: Metrics = getMetrics()): BaselineKey {
  const b = (m.baseline ?? {}) as Baseline;
  const key = (b.key ?? b) as BaselineKey;
  return {
    pooled_expectancy_R: 0,
    pooled_ci_lower: 0,
    pooled_ci_upper: 0,
    n_trades: 0,
    pbo: 0,
    dsr_corrected: 0,
    ece: 0,
    pr_auc: 0,
    breakeven_cost_R: 0,
    AM_expectancy_R: 0,
    PM_expectancy_R: 0,
    PM_ci_lower: 0,
    ...key,
  };
}

export function gateChecks(m: Metrics = getMetrics()): GateCheck[] {
  // coerce non-string values (e.g. the cost_model dict) so they render as text, not React children
  return (m.gate?.checks ?? []).map((c) => ({
    ...c,
    value: typeof c.value === 'object' && c.value !== null ? JSON.stringify(c.value) : c.value,
    bar: typeof c.bar === 'object' && c.bar !== null ? JSON.stringify(c.bar) : c.bar,
  }));
}

export function gateScore(m: Metrics = getMetrics()): { pass: number; total: number } {
  const checks = gateChecks(m);
  const pass = m.gate?.pass_count ?? checks.filter((c) => c.pass).length;
  const total = m.gate?.total ?? checks.length;
  return { pass, total };
}

export function waves(m: Metrics = getMetrics()): WaveRow[] {
  return m.waves ?? [];
}

export function ledger(m: Metrics = getMetrics()): LedgerRow[] {
  return m.ledger ?? [];
}

export function topFeatures(m: Metrics = getMetrics()): XaiFeature[] {
  return m.xai?.top_features ?? [];
}

export function baselineConfig(m: Metrics = getMetrics()): Record<string, string> {
  return m.baseline?.config ?? STUB.baseline?.config ?? {};
}

/** W40 extended trading metrics of the promoted PRIMARY run (null if absent). */
export function tradingExt(m: Metrics = getMetrics()): TradingMetricsExt | null {
  return m.trading_metrics_ext ?? null;
}

/** W40 extended trading metrics of the CALIBRATED variant (null if absent). */
export function tradingExtCalibrated(m: Metrics = getMetrics()): TradingMetricsExt | null {
  return m.trading_metrics_ext_calibrated ?? null;
}
