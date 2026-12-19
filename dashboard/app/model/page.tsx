import Chart from '@/components/Chart';
import Kpi from '@/components/Kpi';
import { getMetrics, baselineKey, gateChecks, gateScore, baselineConfig, tradingExt, tradingExtCalibrated } from '@/lib/metrics';
import { fmtR, fmtPct, fmtNum, fmtCI, fmtDate, fmtSigned } from '@/lib/format';

export const dynamic = 'force-dynamic';
export const runtime = 'nodejs';

const EXPLAINERS = [
  {
    term: 'PBO — probability of backtest overfit',
    def: 'Share of WFO paths where the backtest looks great but the OOS result is negative. It asks: "given how many configurations I tried, how likely is this curve luck?" 1.1% means almost none of the apparent edge is selection bias.',
  },
  {
    term: 'DSR — deflated Sharpe ratio',
    def: 'The Sharpe of the strategy "deflated" by the number of independent trials and the skew/kurtosis of returns. 99.96% is the probability that the true Sharpe is above zero given what was tried.',
  },
  {
    term: 'ECE — expected calibration error',
    def: 'How far predicted probabilities sit from realized outcomes, averaged over bins. 0.0698 means the model is slightly over-confident on average — one of the 3 gate checks it fails (bar is ≤ 0.05).',
  },
  {
    term: 'Conformal coverage',
    def: 'The act rule emits a prediction set; coverage is how often the true label falls inside it out-of-sample (target band 0.85–0.95, alpha = 0.08). Ours: 0.878 — inside the band, per killzone too.',
  },
  {
    term: 'Breakeven cost',
    def: 'The per-trade cost (in R) at which net expectancy hits zero, from the cost sweep. 5.36R means the +0.26R edge would survive ~5R of total cost per trade — far above realistic commissions/slippage.',
  },
  {
    term: 'Act rule',
    def: 'The advisor only trades when the conformal set is a singleton AND p_cal ≥ p_thresh, tuned on pooled validation (never on OOS). That is what turns a classifier into a selective advisor: 318 acted trades out of ~2.2k OOS events.',
  },
];

/** Plain-language tooltips for the R-space KPI grid (what each means for a trader). */
const TRADING_KPIS: {
  key: keyof NonNullable<ReturnType<typeof tradingExt>>;
  label: string;
  fmt: (v: number | null | undefined) => string;
  tip: string;
  tone?: 'good' | 'bad' | 'accent' | 'plain';
}[] = [
  {
    key: 'expectancy_R',
    label: 'Expectancy',
    fmt: (v) => fmtR(v ?? undefined),
    tip: 'Average profit per acted trade in R (1R = the amount risked on that trade\'s stop), gross of costs, out-of-sample. +0.34R = each trade adds about a third of a risk-unit on average.',
    tone: 'good',
  },
  {
    key: 'profit_factor',
    label: 'Profit factor',
    fmt: (v) => fmtNum(v, 2),
    tip: 'Gross profits ÷ gross losses. Above 1.0 the winners outweigh the losers; 2.43 means $2.43 won for every $1.00 lost.',
    tone: 'good',
  },
  {
    key: 'payoff_ratio',
    label: 'Payoff ratio (b)',
    fmt: (v) => fmtNum(v, 2),
    tip: 'Average win ÷ average loss. Below 1.0, winners are smaller than losers — the edge comes from the win rate, not from big winners.',
  },
  {
    key: 'sharpe_annualized',
    label: 'Sharpe (ann.)',
    fmt: (v) => fmtNum(v, 2),
    tip: 'Per-trade Sharpe × √(trades/year) — the risk-adjusted return per year if this pace repeated. Read with the per-trade Sharpe; serial correlation makes the annualized figure optimistic.',
    tone: 'good',
  },
  {
    key: 'sortino_annualized',
    label: 'Sortino (ann.)',
    fmt: (v) => fmtNum(v, 2),
    tip: 'Like Sharpe but only downside moves count as risk — the ratio a trader actually feels during drawdowns.',
    tone: 'good',
  },
  {
    key: 'calmar',
    label: 'Calmar',
    fmt: (v) => fmtNum(v, 2),
    tip: 'Annualized return ÷ max drawdown (both in R). 18.9 means the annual R return is ~19× the worst peak-to-trough loss.',
  },
  {
    key: 'kelly_f',
    label: 'Kelly f*',
    fmt: (v) => fmtNum(v, 2),
    tip: 'Kelly fraction f* = p − (1−p)/b: the bet size that maximizes long-run growth. 0.45 ≈ 45% of equity per trade at FULL Kelly — we size far below that (half-Kelly at most).',
    tone: 'accent',
  },
  {
    key: 'max_drawdown_R',
    label: 'Max drawdown',
    fmt: (v) => fmtR(v ?? undefined),
    tip: 'Worst peak-to-trough loss on the cumulative-R equity curve. −6.67R means at the worst point you were down ~6.7 stop-losses from the high-water mark.',
    tone: 'bad',
  },
  {
    key: 'ulcer_index',
    label: 'Ulcer index',
    fmt: (v) => fmtNum(v, 2),
    tip: 'RMS of drawdown depth — combines how deep AND how long drawdowns last. Lower is a smoother ride; ~1.0 means equity spent much of the period underwater.',
  },
  {
    key: 'win_rate',
    label: 'Win rate',
    fmt: (v) => fmtPct(v),
    tip: 'Share of acted trades that made money. A high hit rate with payoff < 1 is the signature of this setup: many small wins, rare full-R stops.',
  },
  {
    key: 'time_in_market_frac',
    label: 'Time in market',
    fmt: (v) => fmtPct(v),
    tip: 'Fraction of the OOS span with an open position (each event holds until the next). ~95% — inside killzones the advisor is almost always positioned; the R metrics are per event, not per calendar hour.',
  },
];

export default function ModelPage() {
  const m = getMetrics();
  const k = baselineKey(m);
  const checks = gateChecks(m);
  const gate = gateScore(m);
  const config = baselineConfig(m);
  const runId = m.baseline?.run_id ?? 'unknown';
  const ext = tradingExt(m);
  const extCal = tradingExtCalibrated(m);

  return (
    <div className="page">
      <div className="container">
        <p className="eyebrow">Model</p>
        <h1>Promoted baseline — model card</h1>
        <p className="lede">
          One run survived the gate and was promoted: <code>{runId}</code>. Net expectancy{' '}
          {fmtR(k.pooled_expectancy_R)} per acted trade (95% CI {fmtCI(k.pooled_ci_lower, k.pooled_ci_upper)}),{' '}
          {gate.pass}/{gate.total} gate checks, PBO {fmtPct(k.pbo)}, DSR {fmtPct(k.dsr_corrected, 2)}.
        </p>

        <section className="section">
          <div className="card">
            <h2>Configuration</h2>
            <div className="table-wrap">
              <table>
                <tbody>
                  {Object.entries(config).map(([key, val]) => (
                    <tr key={key}>
                      <th style={{ width: '12rem' }}>{key}</th>
                      <td>{val}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </section>

        <section className="section">
          <h2>Gate v2 checks — {gate.pass}/{gate.total} pass</h2>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Check</th>
                  <th>Result</th>
                  <th>Value</th>
                  <th>Bar</th>
                </tr>
              </thead>
              <tbody>
                {checks.map((c, i) => (
                  <tr key={i}>
                    <td>{c.name}</td>
                    <td>
                      <span className={`chip ${c.pass ? 'chip-pass' : 'chip-fail'}`}>{c.pass ? 'pass' : 'fail'}</span>
                    </td>
                    <td className="num">{c.value ?? '—'}</td>
                    <td className="muted">{c.bar ?? ''}</td>
                  </tr>
                ))}
                {checks.length === 0 && (
                  <tr>
                    <td colSpan={4} className="muted">
                      no gate checks — awaiting dashboard/public/data/metrics.json
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
          <p className="muted small" style={{ marginTop: '0.75rem' }}>
            Known caveats of the promoted run: PM killzone expectancy CI lower bound {fmtSigned(k.PM_ci_lower)}R
            (&lt; 0) and ECE {fmtNum(k.ece, 4)} (&gt; 0.05 bar). The advisor therefore acts in AM/PM but the PM
            claim is the weakest link — stated, not hidden.
          </p>
        </section>

        {ext && (
          <section className="section">
            <h2>Trading metrics (R-space)</h2>
            <p className="lede" style={{ marginBottom: '1rem' }}>
              Traditional trading KPIs on the acted out-of-sample trades (excl. London killzone, gross 1R units,
              1R = one stop-loss). Hover a card for the plain-language meaning. Source:{' '}
              <code>metrics.json → trading_metrics_ext</code> (PR #86 recompute of the promoted run).
            </p>
            <div className="kpi-grid">
              {TRADING_KPIS.map((t) => (
                <Kpi
                  key={t.key}
                  label={t.label}
                  value={t.fmt(ext[t.key] as number | null | undefined)}
                  sub={`${String(t.key)} · n=${ext.n_trades ?? '—'} trades`}
                  tone={t.tone}
                  title={t.tip}
                />
              ))}
            </div>
            <div className="card" style={{ marginTop: '1rem' }}>
              <h3>Reading the grid</h3>
              <ul className="tight">
                <li>
                  Edge is <strong>frequency × small payoff</strong>: win rate {fmtPct(ext.win_rate)} with payoff{' '}
                  {fmtNum(ext.payoff_ratio, 2)} — profit factor {fmtNum(ext.profit_factor, 2)} comes from many wins,
                  each loss capped at −1R.
                </li>
                <li>
                  Kelly f* = {fmtNum(ext.kelly_f, 2)} says the per-trade edge supports sizing, but the gate contract
                  is unit-size; half-Kelly would be {fmtNum(ext.half_kelly, 2)} of equity per trade — see the W40
                  sizing sweep on <a href="/evaluations">/evaluations</a> for why Kelly sizing shrank rather than
                  added (val payoff b &lt; 1).
                </li>
                <li>
                  Drawdowns: max {fmtR(ext.max_drawdown_R ?? undefined)} on the linear R curve, ulcer index{' '}
                  {fmtNum(ext.ulcer_index, 2)}; streaks {ext.longest_win_streak ?? '—'} wins /{' '}
                  {ext.longest_loss_streak ?? '—'} losses; {fmtNum(ext.trades_per_year, 0)} trades/year, time in
                  market {fmtPct(ext.time_in_market_frac)}.
                </li>
                {extCal && (
                  <li className="muted">
                    CALIBRATED variant (pool-w37-5sym-shrink-mon-s15): expectancy {fmtR(extCal.expectancy_R ?? undefined)},
                    profit factor {fmtNum(extCal.profit_factor, 2)}, Sharpe(ann.) {fmtNum(extCal.sharpe_annualized, 2)},
                    maxDD {fmtR(extCal.max_drawdown_R ?? undefined)}, Kelly f* {fmtNum(extCal.kelly_f, 2)}.
                  </li>
                )}
              </ul>
            </div>
          </section>
        )}

        <section className="section">
          <h2>What the metrics mean</h2>
          <dl className="definition-grid">
            {EXPLAINERS.map((e) => (
              <div className="definition" key={e.term}>
                <dt>{e.term}</dt>
                <dd>{e.def}</dd>
              </div>
            ))}
          </dl>
        </section>

        <section className="section">
          <h2>Baseline diagnostics</h2>
          <div className="chart-grid">
            <Chart name="eval-baseline-reliability.png" alt="Reliability diagram of the promoted baseline" caption="Reliability diagram — predicted vs realized hit rate (ECE 0.0698)." />
            <Chart name="eval-baseline-costsweep.png" alt="Cost sweep for the promoted baseline" caption="Net expectancy vs per-trade cost — breakeven 5.36R." />
            <Chart name="eval-baseline-equity.png" alt="Equity curve of the promoted baseline OOS" caption="Cumulative R, out-of-sample, acted trades only." />
            <Chart name="eval-perkz.png" alt="Per-killzone metrics" caption="Per-killzone PR-AUC / expectancy — AM carries, PM is the weak leg." />
            <Chart name="eval-prauc.png" alt="PR-AUC vs base rate" caption="Pooled PR-AUC 0.664 vs base rate 0.325." />
          </div>
        </section>

        <p className="provenance">
          Run <code>{runId}</code> · metrics generated {fmtDate(m.generated_at)} · AM expectancy{' '}
          {fmtR(k.AM_expectancy_R)}, PM expectancy {fmtR(k.PM_expectancy_R)} (CI lower {fmtSigned(k.PM_ci_lower)}R).
        </p>
      </div>
    </div>
  );
}
