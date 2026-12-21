import SimTabs from './SimTabs';
import { getSim, hasSimData } from '@/lib/sim';
import { getSimPool, hasSimPoolData } from '@/lib/simpool';

export const dynamic = 'force-dynamic';
export const runtime = 'nodejs';

export default function SimulatePage({ searchParams }: { searchParams?: { view?: string } }) {
  const sim = getSim();
  const simReady = hasSimData(sim);
  const pool = getSimPool();
  const poolReady = hasSimPoolData(pool);
  const initialView = searchParams?.view === 'spx' ? 'spx' : searchParams?.view === 'pool' ? 'pool' : undefined;

  return (
    <div className="page">
      <div className="container">
        <p className="eyebrow">Simulate</p>
        <h1>Account simulations — in-pool OOS vs zero-shot transfer</h1>
        <p className="lede">
          A $10,000 account compounded with fixed-fraction risk (0.5% and 1.0% per acted trade) on every Silver Bullet event the
          champion advisor acts on — with full calendar breakdowns and the setup calendar. Two views: the{' '}
          <strong>in-pool OOS showcase</strong> (champion 5-symbol pool model on its own 2017–2026 out-of-sample events, excl-London)
          and the <strong>zero-shot transfer</strong> view (the same model run on SPX500USD, an instrument it was{' '}
          <strong>never trained on</strong>).
        </p>

        <SimTabs sim={sim} simReady={simReady} pool={pool} poolReady={poolReady} initialView={initialView} />
      </div>
    </div>
  );
}
