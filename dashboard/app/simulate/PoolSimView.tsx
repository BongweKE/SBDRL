'use client';

import { useState } from 'react';
import Kpi from '@/components/Kpi';
import { fmtInt, fmtPct, fmtR, fmtSigned, fmtDate } from '@/lib/format';
import type { SimPoolData, PoolRiskBlock } from '@/lib/simpool';
import { BreakdownTable, DOW, EquityChart, Heatmap, riskKey } from './simparts';

function GateNote({ pool }: { pool: SimPoolData }) {
  const gate = pool.gate ?? {};
  const perKz = (gate.per_kz ?? {}) as Record<string, { n_events?: number; n_acted?: number }>;
  const oos = pool.oos ?? {};
  const nActed = typeof oos.acted_excl_london === 'number' ? oos.acted_excl_london : (gate.n_trades_excl_london as number | undefined);
  const expNet = typeof gate.expectancy_R_net_excl_london === 'number' ? (gate.expectancy_R_net_excl_london as number) : undefined;
  return (
    <div className="callout">
      <strong>Gate echo (profile {String(gate.profile ?? 'v4')}):</strong> on {fmtInt(oos.n_events)} pooled OOS events (
      {String(oos.span?.start ?? '').slice(0, 10)} → {String(oos.span?.end ?? '').slice(0, 10)}, SB_London excluded), the
      champion acted on <strong>{fmtInt(nActed)}</strong> trades — net expectancy <strong>{fmtR(expNet)}</strong>.
      Gate result: <strong>{String(gate.result ?? '—')}</strong>
      {typeof gate.only_failing_check === 'string' ? ` — only failing check: ${gate.only_failing_check}` : ''}
      {Object.keys(perKz).length > 0 && (
        <>
          {' '}Per killzone (events → acted):{' '}
          {Object.entries(perKz).map(([kz, v]) => `${kz} ${fmtInt(v.n_events ?? 0)}→${fmtInt(v.n_acted ?? 0)}`).join(' · ')}.
        </>
      )}{' '}
      This is the model's <strong>own out-of-sample</strong> — in-pool, not zero-shot.
    </div>
  );
}

export default function PoolSimView({ pool }: { pool: SimPoolData }) {
  const risks = pool.sim?.risk_fractions ?? Object.keys(pool.sim?.by_risk ?? {}).map(Number);
  const [risk, setRisk] = useState<number>(risks[0] ?? 0.005);
  const byRisk = pool.sim?.by_risk ?? {};
  const block: PoolRiskBlock | undefined = byRisk[riskKey(risk)] ?? byRisk[String(risk)];
  const start = pool.sim?.account_start ?? 10000;
  const pnlKey = Math.abs(risk - 0.01) < 1e-9 ? 'pnl_01' : 'pnl_005';
  const bd = pool.breakdowns ?? {};
  const oos = pool.oos ?? {};

  if (!block) return null;

  return (
    <>
      <section className="section">
        <h2>Simulated account — in-pool OOS, 5sym pool (2017–2026)</h2>
        <p className="muted small">
          ${fmtInt(start)} start · fixed-fraction risk per acted trade · PnL = f × equity × (ret_R − cost_R[symbol][killzone]) ·
          compounded · no leverage · {fmtInt(oos.n_events_excl_london ?? 0)} AM+PM events excl-London → {fmtInt(block.n_trades)} acted ·
          model <code>{String(pool.model?.run_id ?? '')}</code> · acted rule: {String(pool.model?.act_rule ?? '')} · costs:{' '}
          {String(pool.cost_model_kind ?? '')}
          {oos.mae_mfe_available === false ? ` · ${oos.mae_mfe_note ?? 'no MAE/MFE columns in the OOS parquet'}` : ''}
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
          <Kpi label="CAGR" value={block.cagr !== null && block.cagr !== undefined ? fmtPct(block.cagr) : '—'} sub={`over ${(block.span_days ?? block.equity_curve.length).toFixed(0)} days`} />
          <Kpi
            label="Max drawdown"
            value={`$${fmtInt(Math.abs(block.max_dd_usd))}`}
            sub={`${block.max_dd_pct.toFixed(1)}% of start${block.max_dd_pct_peak !== undefined ? ` · ${(block.max_dd_pct_peak as number).toFixed(1)}% of peak` : ''}`}
            tone="bad"
          />
          <Kpi
            label="Sharpe (daily)"
            value={block.sharpe_daily !== null && block.sharpe_daily !== undefined ? block.sharpe_daily.toFixed(2) : '—'}
            sub={`Sortino ${block.sortino_daily !== null && block.sortino_daily !== undefined ? block.sortino_daily.toFixed(2) : '—'} · √252 annualized`}
          />
          <Kpi
            label="Trades (acted)"
            value={fmtInt(block.n_trades)}
            sub={`win rate ${fmtPct(block.win_rate)} · exp ${fmtR(block.expectancy_R_net)} net`}
          />
          <Kpi
            label="Profit factor / Kelly f*"
            value={block.profit_factor !== null && block.profit_factor !== undefined ? block.profit_factor.toFixed(2) : '—'}
            sub={`Kelly f* ${block.kelly_f !== null && block.kelly_f !== undefined ? fmtSigned(block.kelly_f, 3) : '—'} · total ${fmtR(block.total_R_net)} net`}
            tone={(block.total_R_net ?? 0) >= 0 ? 'good' : 'bad'}
          />
        </div>
      </section>

      <GateNote pool={pool} />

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
          <BreakdownTable title="By symbol" rows={bd.by_symbol ?? []} pnlKey={pnlKey} />
          <BreakdownTable title="By p_cal bucket" rows={bd.by_pcal ?? []} pnlKey={pnlKey} />
        </div>
      </section>

      <section className="section">
        <h2>Setup-occurrence calendar (excl-London)</h2>
        <p className="muted small">
          AM+PM Silver Bullet confluence events per year × month (NY dates) across the 5-symbol pool — how often the setup fired,
          and how often the model acted.
        </p>
        <div className="grid-2">
          <Heatmap title="Setups per month (all AM+PM events)" cells={pool.setups_calendar?.events_per_year_month ?? []} value="n" />
          <Heatmap title="Acted trades per month" cells={pool.setups_calendar?.events_per_year_month ?? []} value="n_acted" />
        </div>
      </section>

      <p className="provenance">
        Generated {pool.generated_at ? fmtDate(pool.generated_at) : '—'} · in-pool OOS simulation, champion{' '}
        <code>{String(pool.model?.run_id ?? '')}</code> on its own OOS events ({String(oos.span?.start ?? '').slice(0, 10)} →{' '}
        {String(oos.span?.end ?? '').slice(0, 10)}, SB_London excluded) · {pool.notes ?? 'research showcase, not investment advice.'}
      </p>
    </>
  );
}
