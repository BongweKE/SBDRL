import Chart from '@/components/Chart';
import { getMetrics, topFeatures } from '@/lib/metrics';
import { fmtNum, fmtDate } from '@/lib/format';

export const dynamic = 'force-dynamic';
export const runtime = 'nodejs';

export default function XaiPage() {
  const m = getMetrics();
  const feats = topFeatures(m);

  return (
    <div className="page">
      <div className="container">
        <p className="eyebrow">XAI</p>
        <h1>Why the model fires — feature importance &amp; SHAP</h1>
        <p className="lede">
          The advisor is a gradient-boosted tree ensemble; we explain it with gain importance and SHAP values on
          the pooled out-of-sample set.
        </p>

        <section className="section">
          <h2>Importance &amp; SHAP</h2>
          <div className="chart-grid">
            <Chart name="eval-xai-importance.png" alt="Top features by gain importance" caption="Top features by LightGBM gain importance." />
            <Chart name="eval-xai-shap.png" alt="SHAP summary beeswarm" caption="SHAP summary — direction and magnitude of each feature's effect." />
          </div>
        </section>

        <section className="section">
          <h2>Top features, in plain language</h2>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Feature</th>
                  <th className="num">Importance</th>
                  <th>What it means</th>
                </tr>
              </thead>
              <tbody>
                {feats.map((f) => (
                  <tr key={f.feature}>
                    <td>
                      <code>{f.feature}</code>
                    </td>
                    <td className="num">{f.importance !== undefined ? fmtNum(f.importance) : '—'}</td>
                    <td>{f.meaning ?? ''}</td>
                  </tr>
                ))}
                {feats.length === 0 && (
                  <tr>
                    <td colSpan={3} className="muted">
                      no XAI features — awaiting dashboard/public/data/metrics.json
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        </section>

        <section className="section">
          <div className="callout">
            <strong>Why volume matters:</strong> the pure-Silver-Bullet ablation (ranking setups only by how
            textbook the SB pattern looks, dropping volume/microstructure) collapses PR-AUC back to the base rate.
            The model&apos;s edge comes from <em>volume and microstructure around the sweep</em> — not from the
            pattern&apos;s shape alone. That is why "rank the prettiest setups" does not pay, and why the top feature
            is <code>volume_zscore_30</code>.
          </div>
        </section>

        <p className="provenance">Metrics generated {fmtDate(m.generated_at)}.</p>
      </div>
    </div>
  );
}
