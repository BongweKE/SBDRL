import Chart from '@/components/Chart';
import LedgerTable from '@/components/LedgerTable';
import SweepChart from '@/components/SweepChart';
import { getMetrics, getW40, ledger, waves, gateScore } from '@/lib/metrics';
import { fmtDate, fmtNum, fmtR, fmtSigned } from '@/lib/format';

export const dynamic = 'force-dynamic';
export const runtime = 'nodejs';

export default function EvaluationsPage() {
  const m = getMetrics();
  const rows = ledger(m);
  const w = waves(m);
  const gate = gateScore(m);
  const w40 = getW40();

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

        {w40 && w40.variants && w40.variants.length > 0 && (
          <section className="section">
            <h2>W40 — exit-time caps &amp; sizing sweep</h2>
            <p className="lede" style={{ marginBottom: '1rem' }}>
              Six variants of the W37 champion 5-symbol pool (gate v2, excl. London, OOS recompute). The owner-rule
              PM cap (15:30 NY) was tested as a label variant — it does <em>not</em> beat the uncapped base.
            </p>
            <SweepChart variants={w40.variants} />
            <div className="table-wrap" style={{ marginTop: '1rem' }}>
              <table>
                <thead>
                  <tr>
                    <th>Variant</th>
                    <th>Run</th>
                    <th>Gate</th>
                    <th>Pooled exp (CI)</th>
                    <th>n</th>
                    <th>ECE</th>
                    <th>PBO</th>
                    <th>DSR</th>
                    <th>cum_R net (unit → sized)</th>
                  </tr>
                </thead>
                <tbody>
                  {w40.variants.map((v) => (
                    <tr key={v.variant}>
                      <td>
                        <code>{v.variant}</code>
                        <div className="muted small">{v.desc}</div>
                      </td>
                      <td>
                        <code className="small">{v.run_id ?? '—'}</code>
                      </td>
                      <td>
                        <span className={`chip ${v.gate_pass === v.gate_total ? 'chip-pass' : (v.gate_pass ?? 0) >= 16 ? 'chip-neutral' : 'chip-fail'}`}>
                          {v.gate_pass}/{v.gate_total}
                        </span>
                      </td>
                      <td className="num">
                        {fmtSigned(v.pooled_expectancy_R, 3)} [{fmtSigned(v.pooled_ci_lower, 3)},{' '}
                        {fmtSigned(v.pooled_ci_upper, 3)}]
                      </td>
                      <td className="num">{v.n_trades ?? '—'}</td>
                      <td className="num">{fmtNum(v.ece, 4)}</td>
                      <td className="num">{fmtNum(v.pbo, 3)}</td>
                      <td className="num">{fmtNum(v.dsr, 4)}</td>
                      <td className="num">
                        {fmtR(v.unit_cum_R_net ?? undefined)}
                        {v.sized_cum_R_net != null && <> → {fmtR(v.sized_cum_R_net)}</>}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            {w40.verdict && <p className="muted small" style={{ marginTop: '0.75rem' }}>{w40.verdict}</p>}
            <p className="muted small">
              Source: <code>public/data/w40.json</code> — {w40.source}. Failed checks per variant are in the JSON
              (<code>failed_checks</code>).
            </p>
          </section>
        )}

        {w40 && w40.news_features && w40.news_features.length > 0 && (
          <section className="section">
            <h2>W40 — causal news features (19 columns)</h2>
            <p className="lede" style={{ marginBottom: '1rem' }}>
              New <code>news_</code> feature group (PR #88, spec{' '}
              <code>docs/research/news-features-2026-12-19.md</code>): calendar events from <code>h0d4r1/SPX</code>{' '}
              news.csv + a static FOMC calendar, and market-relevant headline flow from ashraq/financial-news with a
              deterministic lexicon sentiment. Ablate the whole group with <code>--extra-drop-cols news_</code>.
            </p>
            <div className="card">
              <h3>Leakage contract</h3>
              <ul className="tight">
                {(w40.news_leakage_contract ?? []).map((c, i) => (
                  <li key={i}>{c}</li>
                ))}
              </ul>
            </div>
            <div className="table-wrap" style={{ marginTop: '1rem' }}>
              <table>
                <thead>
                  <tr>
                    <th>Column</th>
                    <th>Meaning</th>
                  </tr>
                </thead>
                <tbody>
                  {w40.news_features.map((f) => (
                    <tr key={f.column}>
                      <td>
                        <code>{f.column}</code>
                      </td>
                      <td className="muted">{f.meaning ?? ''}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        )}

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

        <p className="provenance">
          Metrics generated {fmtDate(m.generated_at)} · {rows.length} ledger rows
          {w40 && <> · W40 sweep/news data {fmtDate(w40.generated_at)} from <code>public/data/w40.json</code></>}
        </p>
      </div>
    </div>
  );
}
