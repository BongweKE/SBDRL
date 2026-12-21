'use client';

/**
 * View toggle for /simulate: the W47 in-pool OOS showcase sim (champion 5sym pool
 * model on its own OOS events) vs the W43 zero-shot transfer sim on an untrained
 * instrument (SPX500USD). Defaults to the pool view when its data is present.
 */

import { useState } from 'react';
import type { SimData } from '@/lib/sim';
import type { SimPoolData } from '@/lib/simpool';
import SimView from './SimView';
import PoolSimView from './PoolSimView';

export type SimViewKind = 'pool' | 'spx';

function MissingCard({ label, file }: { label: string; file: string }) {
  return (
    <section className="section">
      <div className="card">
        <h2>Simulation in progress</h2>
        <p className="muted">
          The <strong>{label}</strong> view populates automatically once <code>{file}</code> lands. Until then there is
          nothing to show — by design, the page never renders fabricated numbers.
        </p>
      </div>
    </section>
  );
}

export default function SimTabs({
  sim,
  simReady,
  pool,
  poolReady,
  initialView,
}: {
  sim: SimData | null;
  simReady: boolean;
  pool: SimPoolData | null;
  poolReady: boolean;
  initialView?: SimViewKind;
}) {
  const start: SimViewKind = initialView === 'spx' && simReady ? 'spx' : initialView === 'pool' && poolReady ? 'pool' : poolReady ? 'pool' : 'spx';
  const [view, setView] = useState<SimViewKind>(start);

  return (
    <>
      <div className="btn-row" role="tablist" aria-label="Simulation view">
        <button
          role="tab"
          aria-selected={view === 'pool'}
          className={`btn${view === 'pool' ? ' selected' : ''}`}
          onClick={() => setView('pool')}
          disabled={!poolReady && view !== 'pool'}
        >
          In-pool OOS (5sym, 2017–2026)
        </button>
        <button
          role="tab"
          aria-selected={view === 'spx'}
          className={`btn${view === 'spx' ? ' selected' : ''}`}
          onClick={() => setView('spx')}
          disabled={!simReady && view !== 'spx'}
        >
          Untrained SPX500USD (W43)
        </button>
      </div>
      {view === 'pool' ? (
        poolReady && pool ? <PoolSimView pool={pool} /> : <MissingCard label="in-pool OOS (5sym)" file="dashboard/public/data/simpool.json" />
      ) : simReady && sim ? (
        <SimView sim={sim} />
      ) : (
        <MissingCard label="untrained SPX500USD" file="dashboard/public/data/sim.json" />
      )}
    </>
  );
}
