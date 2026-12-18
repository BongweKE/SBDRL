'use client';

export interface Candle {
  t: number; // epoch ms
  o: number;
  h: number;
  l: number;
  c: number;
}

export interface Signal {
  t: number; // epoch ms
  killzone?: string;
  p_cal?: number;
  tier?: string;
  acted?: boolean;
  side?: string; // 'long' | 'short'
}

const W = 1000;
const H = 420;
const PAD = { l: 56, r: 12, t: 18, b: 28 };

const NY_TZ = 'America/New_York';
const nyFmt = new Intl.DateTimeFormat('en-US', {
  timeZone: NY_TZ,
  year: 'numeric',
  month: '2-digit',
  day: '2-digit',
  hour: '2-digit',
  minute: '2-digit',
  hourCycle: 'h23',
});

function nyParts(t: number) {
  const parts = nyFmt.formatToParts(new Date(t));
  const get = (type: string) => parts.find((p) => p.type === type)?.value ?? '';
  const hour = parseInt(get('hour'), 10);
  const minute = parseInt(get('minute'), 10);
  return {
    date: `${get('month')}-${get('day')}`,
    minutes: hour * 60 + minute,
  };
}

export function nyTime(t: number): string {
  const p = nyParts(t);
  const hh = String(Math.floor(p.minutes / 60)).padStart(2, '0');
  const mm = String(p.minutes % 60).padStart(2, '0');
  return `${p.date} ${hh}:${mm} NY`;
}

/** Silver Bullet windows in NY minutes-of-day */
function windowOf(minutes: number): 'AM' | 'PM' | 'LON' | null {
  if (minutes >= 10 * 60 && minutes < 11 * 60) return 'AM';
  if (minutes >= 14 * 60 && minutes < 15 * 60) return 'PM';
  if (minutes >= 3 * 60 && minutes < 4 * 60) return 'LON';
  return null;
}

const WINDOW_STYLE: Record<string, { fill: string; stroke: string; label: string }> = {
  AM: { fill: 'rgba(37,99,235,0.14)', stroke: 'rgba(37,99,235,0.45)', label: 'SB AM 10:00–11:00' },
  PM: { fill: 'rgba(22,163,74,0.12)', stroke: 'rgba(22,163,74,0.45)', label: 'SB PM 14:00–15:00' },
  LON: { fill: 'rgba(107,114,128,0.10)', stroke: 'rgba(107,114,128,0.35)', label: 'London 03:00–04:00 (no-trade)' },
};

export default function CandleChart({ candles, signals }: { candles: Candle[]; signals: Signal[] }) {
  if (candles.length === 0) return null;

  const n = candles.length;
  const plotW = W - PAD.l - PAD.r;
  const plotH = H - PAD.t - PAD.b;
  const step = plotW / n;
  const cw = Math.max(1, step * 0.72);

  let minL = Infinity;
  let maxH = -Infinity;
  for (const c of candles) {
    if (c.l < minL) minL = c.l;
    if (c.h > maxH) maxH = c.h;
  }
  const span = maxH - minL || 1;
  minL -= span * 0.06;
  maxH += span * 0.06;
  const y = (price: number) => PAD.t + (1 - (price - minL) / (maxH - minL)) * plotH;
  const x = (i: number) => PAD.l + i * step + step / 2;

  // group consecutive candles per window for shading
  const shadeRuns: { w: string; i0: number; i1: number }[] = [];
  let cur: { w: string; i0: number } | null = null;
  for (let i = 0; i < n; i++) {
    const w = windowOf(nyParts(candles[i].t).minutes);
    if (w && cur && cur.w === w) {
      // extend current run
    } else if (w) {
      if (cur) shadeRuns.push({ w: cur.w, i0: cur.i0, i1: i - 1 });
      cur = { w, i0: i };
    } else {
      if (cur) shadeRuns.push({ w: cur.w, i0: cur.i0, i1: i - 1 });
      cur = null;
    }
  }
  if (cur) shadeRuns.push({ w: cur.w, i0: cur.i0, i1: n - 1 });

  // day boundary labels
  const dayLabels: { i: number; date: string }[] = [];
  let lastDate = '';
  candles.forEach((c, i) => {
    const d = nyParts(c.t).date;
    if (d !== lastDate) {
      dayLabels.push({ i, date: d });
      lastDate = d;
    }
  });

  // gridlines
  const grid: number[] = [];
  for (let g = 0; g <= 4; g++) grid.push(minL + ((maxH - minL) * g) / 4);

  // map signal time -> nearest candle index (within 30 min)
  const sigByIdx = new Map<number, Signal>();
  for (const s of signals) {
    let best = 0;
    let bestD = Infinity;
    for (let i = 0; i < n; i++) {
      const d = Math.abs(candles[i].t - s.t);
      if (d < bestD) {
        bestD = d;
        best = i;
      }
    }
    if (bestD <= 30 * 60 * 1000) sigByIdx.set(best, s);
  }

  return (
    <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label="1-minute candlesticks with Silver Bullet windows shaded">
      {/* window shading */}
      {shadeRuns.map((r, k) => {
        const style = WINDOW_STYLE[r.w];
        const x0 = PAD.l + r.i0 * step;
        const x1 = PAD.l + (r.i1 + 1) * step;
        return <rect key={k} x={x0} y={PAD.t} width={x1 - x0} height={plotH} fill={style.fill} stroke={style.stroke} strokeWidth={0.5} />;
      })}
      {/* gridlines + price labels */}
      {grid.map((p, k) => (
        <g key={k}>
          <line x1={PAD.l} x2={W - PAD.r} y1={y(p)} y2={y(p)} stroke="#e5e7eb" strokeWidth={1} />
          <text x={PAD.l - 6} y={y(p) + 4} textAnchor="end" fontSize={10} fill="#6b7280">
            {p.toFixed(2)}
          </text>
        </g>
      ))}
      {/* day labels */}
      {dayLabels.map((d, k) => (
        <text key={k} x={x(Math.min(d.i + 5, n - 1))} y={H - 8} textAnchor="start" fontSize={10} fill="#6b7280">
          {d.date}
        </text>
      ))}
      {/* candles */}
      {candles.map((c, i) => {
        const up = c.c >= c.o;
        const color = up ? '#16a34a' : '#dc2626';
        const cx = x(i);
        const yTop = y(Math.max(c.o, c.c));
        const yBot = y(Math.min(c.o, c.c));
        return (
          <g key={i}>
            <line x1={cx} x2={cx} y1={y(c.h)} y2={y(c.l)} stroke={color} strokeWidth={1} />
            <rect x={cx - cw / 2} y={yTop} width={cw} height={Math.max(1, yBot - yTop)} fill={color} />
          </g>
        );
      })}
      {/* tier-A signal markers (triangles) */}
      {Array.from(sigByIdx.entries()).map(([i, s]) => {
        const cx = x(i);
        const long = (s.side ?? 'long') !== 'short';
        const tierA = (s.tier ?? '').toUpperCase() === 'A' || s.acted === true;
        if (!tierA) return null;
        const tipY = long ? y(candles[i].l) + 14 : y(candles[i].h) - 14;
        const pts = long
          ? `${cx},${tipY - 8} ${cx - 6},${tipY} ${cx + 6},${tipY}`
          : `${cx},${tipY + 8} ${cx - 6},${tipY} ${cx + 6},${tipY}`;
        return (
          <g key={`s${i}`}>
            <polygon points={pts} fill="#2563eb" stroke="#ffffff" strokeWidth={1}>
              <title>{`${nyTime(s.t)} · ${s.killzone ?? ''} · p_cal=${s.p_cal ?? '—'} · tier ${s.tier ?? '—'} · ${s.acted ? 'acted' : 'not acted'}`}</title>
            </polygon>
          </g>
        );
      })}
    </svg>
  );
}
