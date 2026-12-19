import SimView from './SimView';
import { getSim, hasSimData } from '@/lib/sim';

export const dynamic = 'force-dynamic';
export const runtime = 'nodejs';

export default function SimulatePage() {
  const sim = getSim();
  const ready = hasSimData(sim);

  return (
    <div className="page">
      <div className="container">
        <p className="eyebrow">Simulate</p>
        <h1>Transfer simulation on an untrained instrument</h1>
        <p className="lede">
          The promoted calibrated advisor (pooled ES/NQ/GC/SI/NAS100USD model) is run zero-shot on an instrument it was{' '}
          <strong>never trained on</strong>. A $10,000 account is compounded with fixed-fraction risk (0.5% and 1.0% per acted
          trade) on every AM/PM Silver Bullet event the model acts on — with full calendar breakdowns and the setup calendar.
        </p>

        {!ready ? (
          <section className="section">
            <div className="card">
              <h2>Simulation in progress</h2>
              <p className="muted">
                This page populates automatically once <code>dashboard/public/data/sim.json</code> lands (W43 transfer-sim
                run). Until then there is nothing to show — by design, the page never renders fabricated numbers.
              </p>
            </div>
          </section>
        ) : (
          <SimView sim={sim} />
        )}
      </div>
    </div>
  );
}
