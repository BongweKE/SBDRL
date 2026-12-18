import Chart from '@/components/Chart';
import Kpi from '@/components/Kpi';
import { getTransfer, hasTransferData } from '@/lib/transfer';
import { fmtR, fmtPct, fmtInt, fmtNum, fmtDate } from '@/lib/format';

export const dynamic = 'force-dynamic';
export const runtime = 'nodejs';

function row(v: Record<string, unknown>, keys: string[]): string {
  for (const k of keys) {
    const val = v[k];
    if (val !== undefined && val !== null) return String(val);
  }
  return '—';
}

function num(v: Record<string, unknown>, keys: string[]): number | undefined {
  for (const k of keys) {
    const val = v[k];
    if (typeof val === 'number' && Number.isFinite(val)) return val;
  }
  return undefined;
}

export default function TransferPage() {
  const t = getTransfer();
  const ready = hasTransferData(t);
  const sim = t.sim ?? {};
  const symbols = sim.symbols ?? {};
  const symbolNames = Object.keys(symbols);
  const first = symbolNames[0] ? symbols[symbolNames[0]] : undefined;
  const seasonality = t.seasonality ?? {};

  // day-of-week x month grid of trade counts (heatmap-ish)
  const byDow = seasonality.by_dow ?? [];
  const byMonth = seasonality.by_month ?? [];
  const dowOrder = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'];
  const monthOrder = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
  const dowIdx = (d: string) => {
    const i = dowOrder.findIndex((x) => x.toLowerCase().startsWith(String(d).toLowerCase().slice(0, 3)));
    return i >= 0 ? i : dowOrder.length;
  };
  const monthIdx = (m: string | number) => {
    if (typeof m === 'number') return m - 1;
    const i = monthOrder.findIndex((x) => x.toLowerCase().startsWith(String(m).toLowerCase().slice(0, 3)));
    return i >= 0 ? i : 12;
  };
  const grid: (number | undefined)[][] = Array.from({ length: 7 }, () => Array(12).fill(undefined) as (number | undefined)[]);
  let gridMax = 1;
  for (const r of byDow) {
    const d = row(r, ['dow', 'day', 'day_of_week']);
    const m = row(r, ['month', 'mon']);
    const n = num(r, ['trades', 'n', 'count']);
    if (n !== undefined) {
      const di = dowIdx(d);
      const mi = monthIdx(m);
      if (di < 7 && mi < 12) {
        grid[di][mi] = n;
        if (n > gridMax) gridMax = n;
      }
    }
  }

  return (
    <div className="page">
      <div className="container">
        <p className="eyebrow">Transfer</p>
        <h1>Zero-shot transfer to instruments outside the training pool</h1>
        <p className="lede">
          The promoted advisor was trained on the pooled ES/NQ/GC/SI Silver Bullet windows. This page stress-tests
          it on instruments that were <strong>never in the training pool</strong> (e.g. US30USD / Dow Jones, and
          anything else the transfer run covers) — a zero-shot transfer check, not a new claim.
        </p>

        {!ready ? (
          <section className="section">
            <div className="card">
              <h2>Analysis in progress</h2>
              <p className="muted">
                {t.note ?? 'Transfer simulation results are not published yet.'} The page will populate
                automatically once <code>dashboard/public/data/transfer.json</code> and the{' '}
                <code>/assets/transfer-*.png</code> charts land via the data/assets PRs.
              </p>
              <div className="chart-grid" style={{ marginTop: '1rem' }}>
                <Chart name="transfer-equity.png" alt="Transfer account growth" caption="Account growth under 1% risk per trade (pending)." />
                <Chart name="transfer-drawdown.png" alt="Transfer drawdown" caption="Drawdown in R (pending)." />
              </div>
            </div>
          </section>
        ) : (
          <>
            <section className="section">
              <h2>Simulated account (risk {fmtPct(sim.risk_per_trade ?? 0.01, 0)} per trade)</h2>
              <div className="kpi-grid">
                <Kpi label="Account start" value={`$${fmtInt(sim.account_start)}`} sub="simulated, per symbol below" />
                <Kpi
                  label="Final equity"
                  value={first?.final_equity !== undefined ? `$${fmtInt(first.final_equity)}` : '—'}
                  sub={`${symbolNames[0] ?? ''} run`}
                />
                <Kpi label="Total R" value={fmtR(first?.total_R)} sub={`${fmtInt(first?.n_trades)} trades · win rate ${fmtPct(first?.win_rate)}`} tone={(first?.total_R ?? 0) > 0 ? 'good' : 'bad'} />
                <Kpi label="Max drawdown" value={fmtR(first?.max_dd_R)} sub={`expectancy ${fmtR(first?.expectancy_R)}`} />
              </div>
            </section>

            <section className="section">
              <h2>Account growth</h2>
              <div className="chart-grid">
                <Chart name="transfer-equity.png" alt="Transfer account growth curve" caption="Account growth under fixed-fractional 1% risk per trade." />
                <Chart name="transfer-drawdown.png" alt="Transfer drawdown in R" caption="Underwater curve in R." />
              </div>
            </section>

            <section className="section">
              <h2>Symbol comparison</h2>
              <p className="muted small">
                These instruments (e.g. US30USD/Dow, GC/Gold variants) were <strong>NOT in the training pool</strong> —
                results below are zero-shot transfer only.
              </p>
              <div className="grid-3">
                {symbolNames.map((s) => {
                  const st = symbols[s];
                  return (
                    <div className="card" key={s}>
                      <h3>{s}</h3>
                      <div className="table-wrap" style={{ border: 'none' }}>
                        <table>
                          <tbody>
                            <tr><th>Final equity</th><td className="num">${fmtInt(st.final_equity)}</td></tr>
                            <tr><th>Total R</th><td className="num">{fmtR(st.total_R)}</td></tr>
                            <tr><th>Trades</th><td className="num">{fmtInt(st.n_trades)}</td></tr>
                            <tr><th>Win rate</th><td className="num">{fmtPct(st.win_rate)}</td></tr>
                            <tr><th>Expectancy</th><td className="num">{fmtR(st.expectancy_R)}</td></tr>
                            <tr><th>Max DD</th><td className="num">{fmtR(st.max_dd_R)}</td></tr>
                          </tbody>
                        </table>
                      </div>
                    </div>
                  );
                })}
              </div>
            </section>

            <section className="section">
              <h2>Per-year breakdown — {symbolNames[0]}</h2>
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>Year</th>
                      <th className="num">PnL ($)</th>
                      <th className="num">Trades</th>
                      <th className="num">Win rate</th>
                    </tr>
                  </thead>
                  <tbody>
                    {(first?.per_year ?? []).map((r, i) => (
                      <tr key={i}>
                        <td>{row(r, ['year'])}</td>
                        <td className="num">{num(r, ['pnl', 'pnl_usd', 'pnl_$']) !== undefined ? `$${fmtInt(num(r, ['pnl', 'pnl_usd']))}` : '—'}</td>
                        <td className="num">{row(r, ['trades', 'n'])}</td>
                        <td className="num">{fmtPct(num(r, ['win_rate']))}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>

            <section className="section">
              <h2>Seasonality</h2>
              <div className="grid-2">
                <div className="card">
                  <h3>Day-of-week × month trade counts</h3>
                  <div className="table-wrap">
                    <table>
                      <thead>
                        <tr>
                          <th>DOW</th>
                          {monthOrder.map((m) => (
                            <th key={m} className="num">{m}</th>
                          ))}
                        </tr>
                      </thead>
                      <tbody>
                        {dowOrder.map((d, di) => (
                          <tr key={d}>
                            <th>{d}</th>
                            {grid[di].map((v, mi) => (
                              <td
                                key={mi}
                                className="num"
                                style={
                                  v !== undefined
                                    ? { background: `rgba(37,99,235,${(0.06 + 0.5 * (v / gridMax)).toFixed(2)})` }
                                    : undefined
                                }
                              >
                                {v ?? ''}
                              </td>
                            ))}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
                <div className="card">
                  <h3>By killzone</h3>
                  <div className="table-wrap">
                    <table>
                      <thead>
                        <tr>
                          <th>Killzone</th>
                          <th className="num">Trades</th>
                          <th className="num">Win rate</th>
                          <th className="num">Expectancy</th>
                        </tr>
                      </thead>
                      <tbody>
                        {(seasonality.by_killzone ?? []).map((r, i) => (
                          <tr key={i}>
                            <td>{row(r, ['killzone', 'kz', 'name'])}</td>
                            <td className="num">{row(r, ['trades', 'n'])}</td>
                            <td className="num">{fmtPct(num(r, ['win_rate']))}</td>
                            <td className="num">{fmtR(num(r, ['expectancy_R', 'expR']))}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                  <h3 style={{ marginTop: '1.25rem' }}>By month</h3>
                  <div className="table-wrap">
                    <table>
                      <thead>
                        <tr>
                          <th>Month</th>
                          <th className="num">Trades</th>
                          <th className="num">Win rate</th>
                        </tr>
                      </thead>
                      <tbody>
                        {byMonth.map((r, i) => (
                          <tr key={i}>
                            <td>{row(r, ['month', 'mon'])}</td>
                            <td className="num">{row(r, ['trades', 'n'])}</td>
                            <td className="num">{fmtPct(num(r, ['win_rate']))}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              </div>
              <div className="chart-grid" style={{ marginTop: '1rem' }}>
                <Chart name="transfer-yearly.png" alt="Per-year transfer PnL" caption="Per-year PnL across transfer symbols." />
                <Chart name="transfer-killzone.png" alt="Transfer expectancy by killzone" caption="Expectancy by killzone on out-of-pool instruments." />
              </div>
            </section>
          </>
        )}

        <p className="provenance">
          Transfer analysis generated {t.generated_at ? fmtDate(t.generated_at) : '— (pending)'} · zero-shot
          transfer only — these instruments were not in the training pool · research showcase, not investment
          advice.
        </p>
      </div>
    </div>
  );
}
