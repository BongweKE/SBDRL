import Chart from '@/components/Chart';
import Kpi from '@/components/Kpi';
import Pipeline from '@/components/Pipeline';
import { getMetrics, baselineKey, gateScore } from '@/lib/metrics';
import { fmtR, fmtPct, fmtInt, fmtCI, fmtDate } from '@/lib/format';

export const dynamic = 'force-dynamic';
export const runtime = 'nodejs';

export default function StoryPage() {
  const m = getMetrics();
  const k = baselineKey(m);
  const gate = gateScore(m);
  const runId = m.baseline?.run_id ?? 'unknown';

  return (
    <div className="page">
      <div className="container">
        <p className="eyebrow">SBDRL · research showcase</p>
        <h1>A machine-learned advisor for the ICT Silver Bullet windows</h1>
        <p className="lede">
          Across <strong>{fmtInt(k.n_trades)} acted out-of-sample trades</strong> in the AM/PM Silver Bullet
          killzones, the promoted pooled walk-forward LightGBM advisor nets{' '}
          <strong>{fmtR(k.pooled_expectancy_R)}</strong> per trade (95% CI {fmtCI(k.pooled_ci_lower, k.pooled_ci_upper)})
          — and it survived a {gate.total}-check promotion gate with {gate.pass} passes, including a
          probability-of-backtest-overfit of {fmtPct(k.pbo)} and a corrected DSR of {fmtPct(k.dsr_corrected, 2)}.
        </p>

        <div className="kpi-grid">
          <Kpi
            label="Net expectancy (OOS)"
            value={fmtR(k.pooled_expectancy_R)}
            sub={`95% CI ${fmtCI(k.pooled_ci_lower, k.pooled_ci_upper)}`}
            tone={k.pooled_ci_lower !== undefined && k.pooled_ci_lower > 0 ? 'good' : 'plain'}
          />
          <Kpi label="PBO" value={fmtPct(k.pbo)} sub="probability of backtest overfit — lower is better" tone="good" />
          <Kpi label="DSR (corrected)" value={fmtPct(k.dsr_corrected, 2)} sub="deflated Sharpe ratio vs. trial count" tone="good" />
          <Kpi label="Acted OOS trades" value={fmtInt(k.n_trades)} sub={`PR-AUC ${k.pr_auc?.toFixed(3) ?? '—'} · ECE ${k.ece?.toFixed(3) ?? '—'}`} />
        </div>

        <section className="section">
          <h2>Pipeline</h2>
          <Pipeline />
        </section>

        <section className="section">
          <div className="grid-2">
            <div className="card">
              <h2>What we tested</h2>
              <ul className="tight">
                <li>
                  ICT Silver Bullet confluence (liquidity sweep + structure shift + fair-value gap) in the three
                  killzones — London 03:00–04:00, NY AM 10:00–11:00, NY PM 14:00–15:00 (New York time).
                </li>
                <li>
                  1-minute OHLCV: Hugging Face <code>h0d4r1/SPX</code> 2010–2023 plus recent Yahoo Finance data;
                  labels are SL-sweep / TP-at-draw-on-liquidity triple barriers.
                </li>
                <li>
                  127 model runs across waves W1–W34, every one scored by the same 21-check Gate v2 under pooled
                  walk-forward optimization with embargoed folds.
                </li>
              </ul>
            </div>
            <div className="card">
              <h2>What won</h2>
              <ul className="tight">
                <li>
                  Pooled multi-symbol WFO LightGBM with a conformal act rule — act only when the conformal set is a
                  singleton and <code>p_cal ≥ p_thresh</code>. Acting on fewer, higher-conviction windows beat
                  trading every signal.
                </li>
                <li>
                  AM and PM killzones only. Volume and microstructure features carry the edge (see{' '}
                  <a href="/xai">XAI</a>).
                </li>
                <li>
                  Honest promotion: the baseline passes {gate.pass}/{gate.total} gate checks with PBO{' '}
                  {fmtPct(k.pbo)} and breakeven cost {k.breakeven_cost_R?.toFixed(2)}R — the edge survives realistic
                  per-trade costs.
                </li>
              </ul>
            </div>
          </div>
        </section>

        <section className="section">
          <div className="card">
            <h2>What didn&apos;t</h2>
            <ul className="tight">
              <li>
                <strong>Pure-Silver-Bullet rank features don&apos;t pay.</strong> Ranking setups by "how textbook the
                SB pattern is" adds no out-of-sample edge; the ablation in <a href="/xai">XAI</a> shows the model
                leans on volume/microstructure instead.
              </li>
              <li>
                <strong>The "9:30 gap fills 70% of the time" claim is falsified</strong> on our data: the measured rate
                is 48.8% overall and 31.6% in the windows we actually trade.
              </li>
              <li>
                <strong>London killzone is a no-trade zone.</strong> The promoted advisor does not act in the
                03:00–04:00 window; the PM killzone&apos;s expectancy CI lower bound is below zero (see{' '}
                <a href="/model">Model</a>), so claims are scoped to AM/PM with that caveat stated.
              </li>
            </ul>
          </div>
        </section>

        <section className="section">
          <h2>Gate waves &amp; per-run gate passes</h2>
          <div className="chart-grid">
            <Chart
              name="eval-gate-waves.png"
              alt="Gate pass count by experiment wave"
              caption="How the best gate score evolved across experiment waves W1–W34."
            />
            <Chart
              name="d_gate_v2_pass_per_run.png"
              alt="Gate v2 checks passed per run"
              caption="Distribution of Gate v2 passes across all runs — the promoted baseline sits at 18/21."
            />
          </div>
        </section>

        <p className="provenance">
          Promoted run <code>{runId}</code> · metrics generated {fmtDate(m.generated_at)} · gate {gate.pass}/
          {gate.total} · full ledger on <a href="/evaluations">/evaluations</a>.
        </p>
      </div>
    </div>
  );
}
