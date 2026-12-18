import Chart from '@/components/Chart';
import { getMetrics, baselineKey, gateChecks, gateScore, baselineConfig } from '@/lib/metrics';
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

export default function ModelPage() {
  const m = getMetrics();
  const k = baselineKey(m);
  const checks = gateChecks(m);
  const gate = gateScore(m);
  const config = baselineConfig(m);
  const runId = m.baseline?.run_id ?? 'unknown';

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
