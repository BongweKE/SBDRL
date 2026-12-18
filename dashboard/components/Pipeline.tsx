const STEPS: { title: string; desc: string; final?: boolean }[] = [
  { title: 'Raw 1m OHLCV', desc: 'HF h0d4r1/SPX, 10+ yrs + recent Yahoo 1m' },
  { title: 'Features', desc: 'FVG, sessions, DoL, volume, microstructure' },
  { title: 'Labels', desc: 'SL sweep / TP at draw-on-liquidity (triple barrier)' },
  { title: 'Pooled WFO LightGBM', desc: 'walk-forward, embargoed folds, Platt + conformal' },
  { title: 'Gate v2', desc: '21 checks, 18 pass — PBO, DSR, ECE, cost sweep…' },
  { title: 'Advisor', desc: 'AM/PM killzones only, tier-A signals acted', final: true },
];

export default function Pipeline() {
  return (
    <div className="pipeline" aria-label="Pipeline diagram">
      {STEPS.map((s, i) => (
        <span key={s.title} style={{ display: 'contents' }}>
          <div className={`pipe-step${s.final ? ' final' : ''}`}>
            <div className="pipe-title">{s.title}</div>
            <div className="pipe-desc">{s.desc}</div>
          </div>
          {i < STEPS.length - 1 && (
            <span className="pipe-arrow" aria-hidden="true">
              →
            </span>
          )}
        </span>
      ))}
    </div>
  );
}
