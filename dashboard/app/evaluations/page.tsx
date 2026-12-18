import Chart from '@/components/Chart';
import LedgerTable from '@/components/LedgerTable';
import { getMetrics, ledger, waves, gateScore } from '@/lib/metrics';
import { fmtDate } from '@/lib/format';

export const dynamic = 'force-dynamic';
export const runtime = 'nodejs';

export default function EvaluationsPage() {
  const m = getMetrics();
  const rows = ledger(m);
  const w = waves(m);
  const gate = gateScore(m);

  return (
    <div className="page">
      <div className="container">
        <p className="eyebrow">Evaluations</p>
        <h1>Every run, on the record</h1>
        <p className="lede">
          {rows.length} runs across waves, each scored by Gate v2 ({gate.pass}/{gate.total} for the promoted
          baseline). Click a column header to sort the ledger.
        </p>

        <section className="section">
          <div className="card">
            <h2>How we evaluate — WFO, Holm, leak-free</h2>
            <ul className="tight">
              <li>
                <strong>Walk-forward optimization (WFO), pooled:</strong> each fold trains on data strictly before
                the test block, with an embargo between them, so no future information leaks into training. All
                symbols share one pooled model — per-symbol tuning was tried and did worse.
              </li>
              <li>
                <strong>Multiple-testing control:</strong> across dozens of runs we apply Holm correction on the
                p-value matrix. Best corrected result: 0/44 significant (best p = 0.228) in matrix mode — i.e. we do
                not claim significance from the search itself; the gate metrics (PBO/DSR) are what carry the
                overfitting adjustment.
              </li>
              <li>
                <strong>Leak-free by construction:</strong> labels use only forward bars inside the horizon; features
                use only past bars; the act rule thresholds were tuned on pooled validation only, never on OOS.
              </li>
            </ul>
          </div>
        </section>

        <section className="section">
          <h2>Run ledger</h2>
          <LedgerTable rows={rows} />
        </section>

        <section className="section">
          <h2>Waves</h2>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Wave</th>
                  <th>Best gate pass</th>
                  <th>Best run</th>
                  <th>Note</th>
                </tr>
              </thead>
              <tbody>
                {w.map((r) => (
                  <tr key={r.wave}>
                    <td>{r.wave}</td>
                    <td>{r.best_pass ?? '—'}</td>
                    <td>
                      <code>{r.best_run ?? '—'}</code>
                    </td>
                    <td className="muted">{r.note ?? ''}</td>
                  </tr>
                ))}
                {w.length === 0 && (
                  <tr>
                    <td colSpan={4} className="muted">
                      no waves — awaiting dashboard/public/data/metrics.json
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        </section>

        <section className="section">
          <h2>Across the search</h2>
          <div className="chart-grid">
            <Chart name="eval-gate-waves.png" alt="Best gate score per wave" caption="Best gate pass per wave — the search plateaued at 18/21 from W32 on." />
            <Chart name="d_gate_v2_pass_per_run.png" alt="Gate v2 passes per run" caption="Gate v2 passes per run across the whole ledger." />
            <Chart name="c_pbo_dsr_over_waves.png" alt="PBO and DSR over waves" caption="PBO and DSR of the best run per wave — overfitting pressure stayed low." />
            <Chart name="a_pr_auc_vs_base.png" alt="PR-AUC vs base rate per run" caption="PR-AUC vs base rate per run — most runs cluster near the base rate; the promoted pool separates." />
            <Chart name="b_expectancy_per_killzone_top6.png" alt="Expectancy per killzone for top runs" caption="Expectancy per killzone for the top-6 runs — AM is the consistent leg." />
          </div>
        </section>

        <p className="provenance">Metrics generated {fmtDate(m.generated_at)} · {rows.length} ledger rows.</p>
      </div>
    </div>
  );
}
