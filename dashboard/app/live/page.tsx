'use client';

import { useCallback, useState } from 'react';
import CandleChart, { Candle, Signal, nyTime } from '@/components/CandleChart';

const SYMBOLS = ['ES', 'NQ', 'GC', 'SI'];

function parseTime(v: unknown): number | null {
  if (v === null || v === undefined) return null;
  if (typeof v === 'number') return v > 1e12 ? v : v * 1000; // s -> ms
  const t = Date.parse(String(v));
  return Number.isNaN(t) ? null : t;
}

function normalizeCandles(raw: unknown): Candle[] {
  const arr = Array.isArray(raw) ? raw : [];
  const out: Candle[] = [];
  for (const c of arr as Record<string, unknown>[]) {
    const t = parseTime(c.time ?? c.ts ?? c.t ?? c.datetime ?? c.date);
    const o = Number(c.open ?? c.o);
    const h = Number(c.high ?? c.h);
    const l = Number(c.low ?? c.l);
    const cl = Number(c.close ?? c.c);
    if (t === null || ![o, h, l, cl].every(Number.isFinite)) continue;
    out.push({ t, o, h, l, c: cl });
  }
  out.sort((a, b) => a.t - b.t);
  return out.slice(-2 * 390); // last ~2 sessions of 1m bars
}

function normalizeSignals(raw: unknown): Signal[] {
  const arr = Array.isArray(raw) ? raw : [];
  const out: Signal[] = [];
  for (const s of arr as Record<string, unknown>[]) {
    const t = parseTime(s.time ?? s.ts ?? s.t ?? s.datetime);
    if (t === null) continue;
    const p = s.p_cal ?? s.p ?? s.prob ?? s.probability;
    out.push({
      t,
      killzone: String(s.killzone ?? s.kz ?? s.window ?? ''),
      p_cal: p !== undefined && p !== null ? Number(p) : undefined,
      tier: String(s.tier ?? ''),
      acted: Boolean(s.acted ?? s.signal ?? true),
      side: String(s.side ?? s.direction ?? 'long'),
    });
  }
  out.sort((a, b) => a.t - b.t);
  return out;
}

export default function LivePage() {
  const [symbol, setSymbol] = useState('ES');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [candles, setCandles] = useState<Candle[]>([]);
  const [signals, setSignals] = useState<Signal[]>([]);
  const [prov, setProv] = useState<{ fetched_at?: string; rows?: number; run_id?: string; symbol?: string }>({});

  const load = useCallback(async (sym: string) => {
    setLoading(true);
    setError(null);
    try {
      const res = await fetch(`/api/live?symbol=${encodeURIComponent(sym)}`, { cache: 'no-store' });
      const body = await res.json().catch(() => ({}));
      if (!res.ok) {
        setError(body?.error ?? `request failed (HTTP ${res.status})`);
        setCandles([]);
        setSignals([]);
        return;
      }
      const data = body?.data ?? body;
      setCandles(normalizeCandles(data.candles ?? data.bars ?? data.rows ?? data.data));
      setSignals(normalizeSignals(data.signals ?? data.alerts));
      const p = data.provenance ?? {};
      setProv({
        fetched_at: p.fetched_at ?? data.fetched_at,
        rows: p.rows ?? data.rows ?? (Array.isArray(data.candles ?? data.bars) ? (data.candles ?? data.bars).length : undefined),
        run_id: p.run_id ?? p.model_run_id ?? data.run_id ?? data.model_run_id,
        symbol: data.symbol ?? sym,
      });
    } catch (e) {
      setError(e instanceof Error ? e.message : 'network error');
    } finally {
      setLoading(false);
    }
  }, []);

  return (
    <div className="page">
      <div className="container">
        <p className="eyebrow">Live</p>
        <h1>Live signals — last ~2 sessions</h1>
        <p className="lede">
          Pick a symbol and fetch the latest research feed. Note: live 1m data via <code>yfinance</code> is limited
          by Yahoo to the <strong>last 7 days only</strong>, so the chart shows the most recent ~2 sessions of 1m
          bars. Silver Bullet windows are shaded (London = no-trade); tier-A signals are triangle markers.
        </p>

        <div className="btn-row">
          {SYMBOLS.map((s) => (
            <button
              key={s}
              className={`btn${symbol === s ? ' selected' : ''}`}
              onClick={() => {
                setSymbol(s);
                load(s);
              }}
            >
              {s}
            </button>
          ))}
          <button className="btn primary" onClick={() => load(symbol)} disabled={loading}>
            {loading ? 'Fetching…' : `Fetch ${symbol}`}
          </button>
        </div>

        <p className="status-line">
          {loading
            ? 'fetching /api/live…'
            : prov.fetched_at
              ? `last fetch: ${prov.fetched_at}${prov.rows !== undefined ? ` · ${prov.rows} rows` : ''}${prov.run_id ? ` · model run ${prov.run_id}` : ''}`
              : 'not fetched yet — press Fetch. Endpoint: /api/live (proxies to LIVE_ENDPOINT; 503 if unset).'}
        </p>

        {error && <div className="error-box">Live feed unavailable: {error}</div>}

        {candles.length > 0 && (
          <>
            <div className="candle-wrap">
              <CandleChart candles={candles} signals={signals} />
              <div className="legend">
                <span className="l-am">SB AM 10:00–11:00 NY</span>
                <span className="l-pm">SB PM 14:00–15:00 NY</span>
                <span className="l-lon">London 03:00–04:00 (no-trade)</span>
                <span className="l-sig">tier-A signal</span>
              </div>
            </div>

            <section className="section">
              <h2>Signals</h2>
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>Time (NY)</th>
                      <th>Killzone</th>
                      <th className="num">p_cal</th>
                      <th>Tier</th>
                      <th>Acted</th>
                    </tr>
                  </thead>
                  <tbody>
                    {signals.map((s, i) => (
                      <tr key={i}>
                        <td>{nyTime(s.t)}</td>
                        <td>{s.killzone || '—'}</td>
                        <td className="num">{s.p_cal !== undefined ? s.p_cal.toFixed(3) : '—'}</td>
                        <td>
                          <span className={`chip ${s.tier?.toUpperCase() === 'A' ? 'chip-pass' : 'chip-neutral'}`}>
                            {s.tier || '—'}
                          </span>
                        </td>
                        <td>{s.acted ? <span className="chip chip-pass">yes</span> : <span className="chip chip-neutral">no</span>}</td>
                      </tr>
                    ))}
                    {signals.length === 0 && (
                      <tr>
                        <td colSpan={5} className="muted">
                          no signals in the fetched window
                        </td>
                      </tr>
                    )}
                  </tbody>
                </table>
              </div>
            </section>

            <p className="provenance">
              Provenance: fetched_at {prov.fetched_at ?? '—'} · rows {prov.rows ?? '—'} · model run{' '}
              <code>{prov.run_id ?? '—'}</code> · symbol {prov.symbol ?? symbol}. Research feed only — not investment
              advice.
            </p>
          </>
        )}
      </div>
    </div>
  );
}
