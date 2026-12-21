'use client';

/**
 * Shared presentational pieces for the /simulate views (untrained-instrument sim
 * and in-pool OOS sim). Pure SVG/CSS, no chart lib, matching the dashboard style.
 */

import { useMemo } from 'react';
import { fmtInt, fmtPct, fmtR } from '@/lib/format';
import type { BreakdownRow } from '@/lib/sim';

export const DOW = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'];
export const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];

export function riskKey(f: number): string {
  return String(f);
}

export type PnlKey = 'pnl_005' | 'pnl_01';

export interface SimBreakdownRow {
  key: string;
  n: number;
  win_rate: number | null;
  expectancy_R_net: number | null;
  pnl_005?: number;
  pnl_01?: number;
  [k: string]: unknown;
}

/** Pure-SVG equity curve (no chart lib). */
export function EquityChart({ curve, start }: { curve: { d: string; equity: number }[]; start: number }) {
  const W = 100;
  const H = 36;
  const pts = useMemo(() => {
    if (!curve.length) return { line: '', min: start, max: start, y0: H };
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
      <line x1={0} x2={W} y1={pts.y0} y2={pts.y0} stroke="#9ca3af" strokeDasharray="2 2" strokeWidth={0.3} />
      <path d={pts.line} fill="none" stroke="var(--accent)" strokeWidth={0.7} vectorEffect="non-scaling-stroke" />
    </svg>
  );
}

export function Heatmap({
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

export function BreakdownTable({
  title,
  rows,
  pnlKey,
  dowLabels,
}: {
  title: string;
  rows: SimBreakdownRow[];
  pnlKey: PnlKey;
  dowLabels?: string[];
}) {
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

export type { BreakdownRow };
