'use client';

import { useState } from 'react';
import Kpi from '@/components/Kpi';
import { fmtInt, fmtPct, fmtR, fmtSigned, fmtDate } from '@/lib/format';
import type { GateBlock, SimData, SimRiskBlock } from '@/lib/sim';
import { BreakdownTable, DOW, EquityChart, Heatmap, riskKey } from './simparts';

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
