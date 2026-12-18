import Chart from '@/components/Chart';
import { getMetrics } from '@/lib/metrics';
import { fmtDate } from '@/lib/format';

export const dynamic = 'force-dynamic';
export const runtime = 'nodejs';

const EDA_CHARTS = [
  { name: 'eda-coverage.png', alt: 'Data coverage by year and symbol', caption: 'Coverage of the HF 1m history plus the recent Yahoo pull.' },
  { name: 'eda-session-volume.png', alt: 'Average volume by session', caption: 'Intraday volume profile across Asia / London / NY sessions (NY time).' },
  { name: 'eda-sb-windows.png', alt: 'Silver Bullet windows shaded on the intraday profile', caption: 'SB windows shaded: London 03:00–04:00 (no-trade), AM 10:00–11:00, PM 14:00–15:00 NY time.' },
  { name: 'eda-feature-dist.png', alt: 'Feature distributions in and out of killzones', caption: 'Key feature distributions inside vs outside the Silver Bullet windows.' },
];

export default function EdaPage() {
  const m = getMetrics();
  return (
    <div className="page">
      <div className="container">
        <p className="eyebrow">EDA</p>
        <h1>Recent-data exploratory analysis</h1>
        <p className="lede">
          Where the data comes from, what its limits are, and how the Silver Bullet windows sit inside the
          trading day.
        </p>

        <section className="section">
          <div className="card">
            <h2>Data sources &amp; Yahoo limits</h2>
            <ul className="tight">
              <li>
                History: Hugging Face dataset <code>h0d4r1/SPX</code> — yearly 1-minute OHLCV CSVs, 2010–2023
                (no 2013), plus a news file. Canonical internal format is a UTC <code>DatetimeIndex</code> with
                <code> Open High Low Close Volume</code>.
              </li>
              <li>
                Recent data: Yahoo Finance via <code>yfinance</code>, saved under <code>dashboard/data/recent/</code>.
                Yahoo&apos;s hard limits (probed 2026-12-18): <strong>1m = last 7 days only</strong>,{' '}
                <strong>5m / 15m = last 60 days</strong>, <strong>1d = max history</strong>. Index symbols return
                regular-hours-only 1m bars (09:30–15:59 NY).
              </li>
              <li>
                Because of the 7-day 1m limit, the live page (<a href="/live">/live</a>) can only ever show the last
                ~2 sessions of 1m data — that is a Yahoo constraint, not a choice.
              </li>
            </ul>
          </div>
        </section>

        <section className="section">
          <div className="card">
            <h2>Sessions &amp; Silver Bullet windows</h2>
            <ul className="tight">
              <li>
                Sessions are computed in America/New_York: Asia, London, NY. The three ICT Silver Bullet killzones are
                shaded on the charts below — <strong>London 03:00–04:00</strong> (no-trade for the advisor),{' '}
                <strong>NY AM 10:00–11:00</strong> (primary), <strong>NY PM 14:00–15:00</strong>.
              </li>
              <li>
                The AM window carries the promoted edge (AM expectancy positive with CI above zero); the PM window
                is kept but flagged — its CI lower bound is below zero; London is excluded from acting.
              </li>
            </ul>
          </div>
        </section>

        <section className="section">
          <h2>Charts</h2>
          <div className="chart-grid">
            {EDA_CHARTS.map((c) => (
              <Chart key={c.name} name={c.name} alt={c.alt} caption={c.caption} />
            ))}
          </div>
        </section>

        <p className="provenance">Metrics snapshot {fmtDate(m.generated_at)}.</p>
      </div>
    </div>
  );
}
