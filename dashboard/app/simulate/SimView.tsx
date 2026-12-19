'use client';

import { useMemo, useState } from 'react';
import Kpi from '@/components/Kpi';
import { fmtInt, fmtPct, fmtR, fmtSigned, fmtDate } from '@/lib/format';
import type { BreakdownRow, GateBlock, SimData, SimRiskBlock } from '@/lib/sim';

const DOW = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'];
const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];

function riskKey(f: number): string {
  return String(f);
}

/** Pure-SVG equity curve (no chart lib). */
function EquityChart({ curve, start }: { curve: { d: string; equity: number }[]; start: number }) {
  const W = 100;
  const H = 36;
  const pts = useMemo(() => {
    if (!curve.length) return { line: '', min: start, max: start };
    const vals = curve.map((c) => c.equity);
    let min = Math.min(start, ...vals);
    let max = Math.max(start, ...vals);
    if (max - min < 1e-9) {
      max = min + 1;
    }
    const pad = (max - min) * 0.06;
    min -= pad;
    max += pad;
    const line = curve
      .map((c, i) => {
        const x = (i / Math.max(curve.length - 1, 1)) * W;
        const y = H - ((c.equity - min) / (max - min)) * H;
        return `${i === 0 ? 'M' : 'L'}${x.toFixed(2)},${y.toFixed(2)}`;
      })
      .join(' ');
    const y0 = H - ((start - min) / (max - min)) * H;
    return { line, min, max, y0 };
  }, [curve, start]);
  return (
    <svg viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none" style={{ width: '100%', height: 180, display: 'block' }}>
      <line x1={0} x2={W} y1={pts.y0 ?? H} y2={pts.y0 ?? H} stroke="#9ca3af" strokeDasharray="2 2" strokeWidth={0.3} />
      <path d={pts.line} fill="none" stroke="var(--accent)" strokeWidth={0.7} vectorEffect="non-scaling-stroke" />
    </svg>
  );
}

function Heatmap({
  title,
  cells,
  value,
}: {
  title: string;
  cells: { year: number; month: number; n: number; n_am: number; n_pm: number; n_acted: number }[];
  value: 'n' | 'n_acted';
}) {
  const years = Array.from(new Set(cells.map((c) => c.year))).sort((a, b) => a - b);
  const grid = useMemo(() => {
    const m = new Map<string, number>();
    let max = 1;
    for (const c of cells) {
      const v = c[value];
      m.set(`${c.year}-${c.month}`, v);
      if (v > max) max = v;
    }
    return { m, max };
  }, [cells, value]);
  return (
    <div className="card">
      <h3>{title}</h3>
      <div className="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Year</th>
              {MONTHS.map((m) => (
                <th key={m} className="num">
                  {m}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {years.map((y) => (
              <tr key={y}>
                <th>{y}</th>
                {MONTHS.map((_, mi) => {
                  const v = grid.m.get(`${y}-${mi + 1}`);
                  return (
                    <td
                      key={mi}
                      className="num"
                      style={v !== undefined ? { background: `rgba(37,99,235,${(0.06 + 0.55 * (v / grid.max)).toFixed(2)})` } : undefined}
                    >
                      {v ?? ''}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

function BreakdownTable({ title, rows, pnlKey, dowLabels }: { title: string; rows: BreakdownRow[]; pnlKey: 'pnl_005' | 'pnl_01'; dowLabels?: string[] }) {
  return (
    <div className="card">
      <h3>{title}</h3>
      <div className="table-wrap">
        <table>
          <thead>
            <tr>
              <th>{title.includes('day-of-week') ? 'DOW' : title.replace(/^By /, '')}</th>
              <th className="num">Trades</th>
              <th className="num">Win rate</th>
              <th className="num">Exp. (net R)</th>
              <th className="num">PnL ($)</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r, i) => (
              <tr key={i}>
                <td>{dowLabels ? dowLabels[Number(r.key)] ?? r.key : r.key}</td>
                <td className="num">{fmtInt(r.n)}</td>
                <td className="num">{fmtPct(r.win_rate)}</td>
                <td className={`num ${(r.expectancy_R_net ?? 0) >= 0 ? 'good' : 'bad'}`}>{fmtR(r.expectancy_R_net)}</td>
                <td className={`num ${(r[pnlKey] ?? 0) >= 0 ? 'good' : 'bad'}`}>${fmtInt(r[pnlKey])}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

function ZeroShotNote({ gate }: { gate: GateBlock | undefined }) {
  if (!gate) return null;
  const exp = gate.expectancy_R_net;
  const tone = exp !== undefined ? (exp >= 0 ? 'good' : 'bad') : '';
  return (
    <div className="callout">
      <strong>Zero-shot check (honest sign):</strong> on {gate.n_events_ampm !== undefined ? fmtInt(gate.n_events_ampm) : '—'} AM+PM Silver Bullet
      events in 2021–2023, the promoted model acted on {fmtInt(gate.n ?? 0)} (act rate {fmtPct(gate.act_rate ?? undefined)}).
      Net expectancy of acted trades: <strong className={tone}>{fmtR(exp)}</strong>{' '}
      (95% block-bootstrap CI [{fmtSigned(gate.ci_lo_net, 3)}, {fmtSigned(gate.ci_hi_net, 3)}]R; gross {fmtR(gate.expectancy_R_gross)}).
      This instrument was <strong>never in the training pool</strong> — whatever the sign, this is what zero-shot transfer looks like.
    </div>
  );
}

export default function SimView({ sim }: { sim: SimData }) {
  const risks = sim.sim?.risk_fractions ?? Object.keys(sim.sim?.by_risk ?? {}).map(Number);
  const [risk, setRisk] = useState<number>(risks[0] ?? 0.005);
  const byRisk = sim.sim?.by_risk ?? {};
  const block: SimRiskBlock | undefined = byRisk[riskKey(risk)] ?? byRisk[String(risk)];
  const start = sim.sim?.account_start ?? 10000;
  const pnlKey = Math.abs(risk - 0.01) < 1e-9 ? 'pnl_01' : 'pnl_005';
  const bd = sim.breakdowns ?? {};
  const gate = sim.zero_shot?.gate_span_2021_2023;
  const all = sim.zero_shot?.all_history;

  if (!block) return null;

  return (
    <>
      <section className="section">
        <h2>Simulated account — {sim.symbol} (untrained instrument)</h2>
        <p className="muted small">
          ${fmtInt(start)} start · fixed-fraction risk per acted trade · PnL = f × equity × (ret_R − cost_R[kz]) · compounded · no leverage ·
          labels <code>{sim.label_suffix}</code> · killzones {(sim.killzones ?? []).join(' + ')} · model{' '}
          <code>{String(sim.model?.repo ?? '')}@{String(sim.model?.revision ?? '').slice(0, 7)}</code> ({String(sim.model?.run_id ?? '')})
        </p>
        <div className="btn-row">
          {risks.map((f) => (
            <button key={f} className={`btn${f === risk ? ' selected' : ''}`} onClick={() => setRisk(f)}>
              risk {fmtPct(f)} / trade
            </button>
          ))}
        </div>
        <div className="kpi-grid">
          <Kpi
            label={`Final equity @ ${fmtPct(risk, 2)}`}
            value={`$${fmtInt(block.final_equity)}`}
            sub={`from $${fmtInt(start)} · ${block.total_return_pct >= 0 ? '+' : ''}${block.total_return_pct.toFixed(1)}% total`}
            tone={block.final_equity >= start ? 'good' : 'bad'}
          />
          <Kpi label="CAGR" value={block.cagr !== null && block.cagr !== undefined ? fmtPct(block.cagr) : '—'} sub={`over ${block.equity_curve.length} days`} />
          <Kpi
            label="Max drawdown"
            value={`$${fmtInt(Math.abs(block.max_dd_usd))}`}
            sub={`${block.max_dd_pct.toFixed(1)}% of start`}
            tone="bad"
          />
          <Kpi label="Sharpe (daily)" value={block.sharpe_daily !== null && block.sharpe_daily !== undefined ? block.sharpe_daily.toFixed(2) : '—'} sub="√252 annualized daily returns" />
          <Kpi
            label="Trades (acted)"
            value={fmtInt(block.n_trades)}
            sub={`win rate ${fmtPct(block.win_rate)} · exp ${fmtR(block.expectancy_R_net)} net`}
          />
          <Kpi label="Total R (net)" value={fmtR(block.total_R_net)} sub={`${fmtInt(sim.n_events_ampm_total ?? 0)} AM+PM setups seen in total`} tone={(block.total_R_net ?? 0) >= 0 ? 'good' : 'bad'} />
        </div>
      </section>

      <ZeroShotNote gate={gate} />
      {all?.expectancy_R_net !== undefined && (
        <p className="muted small">
          Full-history acted stats (2016–2026, all of it zero-shot): n={fmtInt(all.n_acted_all)} · net expectancy {fmtR(all.expectancy_R_net)} (CI [
          {fmtSigned(all.ci_lo_net, 3)}, {fmtSigned(all.ci_hi_net, 3)}]R).
        </p>
      )}

      <section className="section">
        <h2>Equity curve @ {fmtPct(risk, 2)} risk</h2>
        <div className="chart">
          <EquityChart curve={block.equity_curve} start={start} />
          <figcaption>
            ${fmtInt(start)} → ${fmtInt(block.final_equity)} · daily equity (NY dates) · dashed line = starting capital
          </figcaption>
        </div>
      </section>

      <section className="section">
        <h2>Breakdowns @ {fmtPct(risk, 2)} risk</h2>
        <div className="grid-2">
          <BreakdownTable title="By year" rows={bd.by_year ?? []} pnlKey={pnlKey} />
          <BreakdownTable title="By calendar month" rows={bd.by_month ?? []} pnlKey={pnlKey} />
          <BreakdownTable title="By week of month" rows={bd.by_week_of_month ?? []} pnlKey={pnlKey} />
          <BreakdownTable title="By day-of-week" rows={bd.by_dow ?? []} pnlKey={pnlKey} dowLabels={DOW} />
          <BreakdownTable title="By month of year" rows={bd.by_month_of_year ?? []} pnlKey={pnlKey} />
          <BreakdownTable title="By killzone" rows={bd.by_kz ?? []} pnlKey={pnlKey} />
        </div>
      </section>

      <section className="section">
        <h2>Setup-occurrence calendar</h2>
        <p className="muted small">
          AM+PM Silver Bullet confluence events per year × month (NY dates) — how often the setup fired, and how often the model acted.
        </p>
        <div className="grid-2">
          <Heatmap title="Setups per month (all AM+PM events)" cells={sim.setups_calendar?.events_per_year_month ?? []} value="n" />
          <Heatmap title="Acted trades per month" cells={sim.setups_calendar?.events_per_year_month ?? []} value="n_acted" />
        </div>
      </section>

      <p className="provenance">
        Generated {sim.generated_at ? fmtDate(sim.generated_at) : '—'} · zero-shot transfer simulation on {sim.symbol} — NOT in the
        training pool · {sim.notes ?? 'research showcase, not investment advice.'}
      </p>
    </>
  );
}
