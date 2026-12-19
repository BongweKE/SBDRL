import type { W40Variant } from '@/lib/metrics';
import { fmtNum, fmtSigned } from '@/lib/format';

/**
 * W40 exit-cap/sizing sweep — pure-CSS bar chart (no chart lib, matches the
 * dashboard's plain-CSS theme). One row per variant: gate score bar (left)
 * and pooled expectancy 95% CI whisker (right) on a shared zero line.
 */
export default function SweepChart({ variants }: { variants: W40Variant[] }) {
  if (!variants.length) return null;

  // CI domain: include 0 and all CI bounds, padded
  const lows = variants.map((v) => Math.min(0, v.pooled_ci_lower ?? 0));
  const highs = variants.map((v) => Math.max(0, v.pooled_ci_upper ?? 0));
  let lo = Math.min(...lows);
  let hi = Math.max(...highs);
  const pad = (hi - lo) * 0.08 || 0.1;
  lo -= pad;
  hi += pad;
  const x = (v: number) => `${(((v - lo) / (hi - lo)) * 100).toFixed(2)}%`;
  const zeroX = x(0);

  return (
    <div className="sweep" role="img" aria-label="W40 sweep: gate score and pooled expectancy CI per variant">
      <div className="sweep-head sweep-row">
        <div className="sweep-label" />
        <div className="sweep-col-title">Gate v2 score (excl. London)</div>
        <div className="sweep-col-title">Pooled expectancy R, 95% CI @ realistic cost</div>
      </div>
      {variants.map((v) => {
        const pass = v.gate_pass ?? 0;
        const total = v.gate_total ?? 1;
        const gatePct = (pass / total) * 100;
        const loC = v.pooled_ci_lower ?? null;
        const hiC = v.pooled_ci_upper ?? null;
        const pt = v.pooled_expectancy_R ?? null;
        return (
          <div className="sweep-row" key={v.variant}>
            <div className="sweep-label">
              <code>{v.variant}</code>
              <span className="muted small">{v.desc}</span>
            </div>
            <div className="sweep-track">
              <div
                className={`sweep-bar ${pass === total ? 'sweep-bar-full' : pass >= 16 ? 'sweep-bar-mid' : 'sweep-bar-low'}`}
                style={{ width: `${gatePct}%` }}
              />
              <span className="sweep-val">
                {pass}/{total}
              </span>
            </div>
            <div className="sweep-track sweep-ci-track">
              <div className="sweep-zero" style={{ left: zeroX }} />
              {loC !== null && hiC !== null && (
                <div
                  className={`sweep-ci ${loC > 0 ? 'sweep-ci-pos' : 'sweep-ci-neg'}`}
                  style={{ left: x(loC), width: `${(((hiC - loC) / (hi - lo)) * 100).toFixed(2)}%` }}
                />
              )}
              {pt !== null && <div className="sweep-pt" style={{ left: x(pt) }} title={fmtSigned(pt, 3)} />}
              <span className="sweep-val">
                {pt !== null ? `${fmtSigned(pt, 3)} [${fmtSigned(loC, 3)}, ${fmtSigned(hiC, 3)}]` : '—'}
              </span>
            </div>
          </div>
        );
      })}
      <div className="sweep-foot muted small">
        bars: gate passes / 21 checks · whiskers: pooled expectancy 95% CI (dot = point estimate, tick = 0R)
      </div>
    </div>
  );
}
