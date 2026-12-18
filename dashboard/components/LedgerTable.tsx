'use client';

import { useMemo, useState } from 'react';
import type { LedgerRow } from '@/lib/metrics';
import { fmtNum, fmtPct, fmtR, fmtInt } from '@/lib/format';

type SortKey = 'run_id' | 'wave' | 'pass' | 'net_expR' | 'pbo' | 'dsr' | 'n' | 'ece';
type Dir = 'asc' | 'desc';

const COLUMNS: { key: SortKey; label: string; num?: boolean; render: (r: LedgerRow) => string }[] = [
  { key: 'run_id', label: 'run_id', render: (r) => r.run_id },
  { key: 'wave', label: 'wave', render: (r) => r.wave ?? '—' },
  { key: 'pass', label: 'gate pass', render: (r) => r.pass ?? '—' },
  { key: 'net_expR', label: 'net expR', num: true, render: (r) => fmtR(r.net_expR) },
  { key: 'pbo', label: 'PBO', num: true, render: (r) => fmtPct(r.pbo) },
  { key: 'dsr', label: 'DSR', num: true, render: (r) => fmtPct(r.dsr) },
  { key: 'n', label: 'n', num: true, render: (r) => fmtInt(r.n) },
  { key: 'ece', label: 'ECE', num: true, render: (r) => fmtNum(r.ece) },
];

function cmp(a: LedgerRow, b: LedgerRow, key: SortKey): number {
  const av = a[key];
  const bv = b[key];
  if (typeof av === 'number' && typeof bv === 'number') return av - bv;
  return String(av ?? '').localeCompare(String(bv ?? ''));
}

export default function LedgerTable({ rows }: { rows: LedgerRow[] }) {
  const [sortKey, setSortKey] = useState<SortKey>('net_expR');
  const [dir, setDir] = useState<Dir>('desc');

  const sorted = useMemo(() => {
    const copy = [...rows];
    copy.sort((a, b) => {
      const c = cmp(a, b, sortKey);
      return dir === 'asc' ? c : -c;
    });
    return copy;
  }, [rows, sortKey, dir]);

  const toggle = (key: SortKey) => {
    if (key === sortKey) {
      setDir((d) => (d === 'asc' ? 'desc' : 'asc'));
    } else {
      setSortKey(key);
      setDir(key === 'run_id' || key === 'wave' || key === 'pass' ? 'asc' : 'desc');
    }
  };

  return (
    <div className="table-wrap">
      <table>
        <thead>
          <tr>
            {COLUMNS.map((c) => (
              <th
                key={c.key}
                className={`${c.num ? 'num' : ''} sortable`}
                onClick={() => toggle(c.key)}
                title={`Sort by ${c.label}`}
              >
                {c.label}
                {sortKey === c.key && <span className="arrow">{dir === 'asc' ? '▲' : '▼'}</span>}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {sorted.map((r) => (
            <tr key={r.run_id}>
              {COLUMNS.map((c) => (
                <td key={c.key} className={c.num ? 'num' : ''}>
                  {c.render(r)}
                </td>
              ))}
            </tr>
          ))}
          {sorted.length === 0 && (
            <tr>
              <td colSpan={COLUMNS.length} className="muted">
                no ledger rows — awaiting dashboard/public/data/metrics.json
              </td>
            </tr>
          )}
        </tbody>
      </table>
    </div>
  );
}
