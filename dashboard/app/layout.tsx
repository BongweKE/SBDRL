import type { Metadata } from 'next';
import Link from 'next/link';
import localFont from 'next/font/local';
import './globals.css';
import Nav from '@/components/Nav';

// Inter (SIL OFL 1.1) self-hosted as a variable font so builds are hermetic
// (no Google Fonts fetch at build time). Latin subset, wght 100-900.
const inter = localFont({
  src: './fonts/Inter-var-latin.woff2',
  variable: '--font-inter',
  display: 'swap',
});

export const metadata: Metadata = {
  title: 'SBDRL · Silver Bullet Advisor',
  description:
    'Research showcase for the SBDRL machine-learned advisor for the ICT Silver Bullet windows: EDA, promoted model, walk-forward evaluations, XAI and a live signal page.',
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" className={inter.variable}>
      <body>
        <header className="nav">
          <div className="nav-inner">
            <Link href="/" className="brand">
              SBDRL <span>· Silver Bullet Advisor</span>
            </Link>
            <Nav />
          </div>
        </header>
        <main>{children}</main>
        <footer className="footer">
          <div className="container">
            <div>
              <h4>SBDRL — Silver Bullet Advisor</h4>
              <div>
                Data sources: Hugging Face dataset <code>h0d4r1/SPX</code> (1-minute OHLCV, 2010–2023)
                and Yahoo Finance via <code>yfinance</code> for recent data (1m = last 7 days only,
                5m/15m = 60 days, 1d = max history). Model: LightGBM under pooled walk-forward
                optimization with a 21-check promotion gate.
              </div>
            </div>
            <div>
              <h4>Links</h4>
              <ul>
                <li>
                  <a href="https://github.com/BongweKE/SBDRL" target="_blank" rel="noreferrer">
                    github.com/BongweKE/SBDRL
                  </a>
                </li>
                <li>
                  <Link href="/model">Promoted model card</Link>
                </li>
                <li>
                  <Link href="/evaluations">Evaluation ledger</Link>
                </li>
                <li>
                  <Link href="/live">Live signals</Link>
                </li>
              </ul>
            </div>
          </div>
          <div className="container">
            <p className="disclaimer">
              Research showcase only — not investment advice. All metrics are out-of-sample
              backtest statistics on historical data; past performance does not guarantee future
              results. The live page is a research feed, not a signal service.
            </p>
          </div>
        </footer>
      </body>
    </html>
  );
}
