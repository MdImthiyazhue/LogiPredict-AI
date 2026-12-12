import React, { useEffect, useState } from 'react';
import { StatCard } from '../components/common/StatCard';
import { fetchModelInfo, fetchModelPerformance } from '../services/api';
import { ModelPerformanceReport } from '../types';

export const ModelAboutPage: React.FC = () => {
  const [modelInfo, setModelInfo] = useState<any>(null);
  const [performance, setPerformance] = useState<ModelPerformanceReport | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    loadModelData();
  }, []);

  const loadModelData = async () => {
    setLoading(true);
    try {
      const [info, perf] = await Promise.all([
        fetchModelInfo().catch(() => null),
        fetchModelPerformance().catch(() => null),
      ]);
      setModelInfo(info);
      setPerformance(perf);
    } finally {
      setLoading(false);
    }
  };

  const facts = [
    ['Algorithm', 'CatBoost gradient-boosted trees'],
    ['Trained on', 'Orders from 2015–2016'],
    ['Tuned on', 'Early 2017'],
    ['Tested on', '13,068 later orders, never seen in training'],
    ['Explanations', 'Exact SHAP values (TreeExplainer)'],
  ];

  const findings = [
    {
      title: 'Same Day has a noon cutoff',
      body: 'Orders placed before 12:00 PM always took 0 days and were on time. Orders placed at or after 12:00 PM always took 1 day and were late. The model’s perfect score on this group comes from learning that rule.',
    },
    {
      title: 'First Class is always late',
      body: 'All 9,601 First Class orders took exactly 2 days against a 1-day promise. With no on-time orders in the group, its true-negative rate and within-group ROC-AUC cannot be calculated.',
    },
    {
      title: 'Standard Class is random',
      body: 'Transit time is a random whole number from 2 to 6 days. Within this group ROC-AUC is 0.5045, no better than guessing. Its scores all sit below 0.50, so a threshold of 0.42 is needed to catch late orders.',
    },
  ];

  return (
    <div className="space-y-5">
      <section aria-label="Test results" className="stat-grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4">
        <StatCard title="ROC-AUC" value="0.7790" subtitle="How well it ranks late above on-time orders" footnote="A random guess scores 0.5000" accentColor="brand" />
        <StatCard title="PR-AUC" value="0.8605" subtitle="Precision and recall across thresholds" footnote="Baseline late rate: 57.57%" accentColor="emerald" />
        <StatCard title="Brier score" value="0.1735" subtitle="Error in the predicted probabilities" footnote="Lower is better, 0 to 1" accentColor="slate" />
        <StatCard title="Suggested threshold" value="0.42" subtitle="Catches more late orders than 0.50" footnote="At 0.50, Standard Class recall is 0%" accentColor="amber" />
      </section>

      <div className="grid grid-cols-1 gap-5 xl:grid-cols-5">
        <section className="surface-card xl:col-span-2" aria-labelledby="facts-title">
          <div className="panel-header">
            <h2 id="facts-title" className="panel-title">The model</h2>
          </div>
          <dl className="divide-y divide-line text-[13px]">
            {facts.map(([k, v]) => (
              <div key={k} className="grid grid-cols-[7rem_1fr] gap-3 px-4 py-2.5">
                <dt className="text-ink-muted">{k}</dt>
                <dd className="text-ink">{v}</dd>
              </div>
            ))}
          </dl>
          <p className="border-t border-line bg-sunken px-4 py-2.5 text-xs leading-relaxed text-ink-muted">
            It only uses information known when the order is placed, so nothing from after dispatch leaks into a prediction.
          </p>
        </section>

        <section className="surface-card xl:col-span-3" aria-labelledby="cm-title">
          <div className="panel-header">
            <div>
              <h2 id="cm-title" className="panel-title">Test results at two thresholds</h2>
              <p className="text-xs text-ink-muted">13,068 held-out orders. Late is the positive class.</p>
            </div>
          </div>
          <div className="overflow-x-auto">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Threshold</th>
                  <th className="text-right">Late, caught</th>
                  <th className="text-right">False alarms</th>
                  <th className="text-right">On time, cleared</th>
                  <th className="text-right">Late, missed</th>
                  <th className="text-right">Recall</th>
                </tr>
              </thead>
              <tbody className="font-mono tabular-nums">
                <tr>
                  <td className="font-sans text-ink">0.50 (default)</td>
                  <td className="text-right text-ink">4,450</td>
                  <td className="text-right text-ink">503</td>
                  <td className="text-right text-ink">5,042</td>
                  <td className="text-right text-ink">3,073</td>
                  <td className="text-right text-ink">59.15%</td>
                </tr>
                <tr className="bg-accent-soft/60">
                  <td className="font-sans font-medium text-ink">0.42 (suggested)</td>
                  <td className="text-right text-ink">7,061</td>
                  <td className="text-right text-ink">3,745</td>
                  <td className="text-right text-ink">1,800</td>
                  <td className="text-right text-ink">462</td>
                  <td className="text-right font-medium text-ink">93.86%</td>
                </tr>
              </tbody>
            </table>
          </div>
          <p className="border-t border-line bg-sunken px-4 py-2.5 text-xs leading-relaxed text-ink-muted">
            Lowering the threshold to 0.42 misses far fewer late orders (462 instead of 3,073), at the cost of more false alarms.
          </p>
        </section>
      </div>

      <section className="surface-card" aria-labelledby="audit-title">
        <div className="panel-header">
          <div>
            <h2 id="audit-title" className="panel-title">Where the model falls short</h2>
            <p className="text-xs text-ink-muted">Findings from the integrity audit (phase 3.4).</p>
          </div>
        </div>
        <p className="px-4 pt-3 text-[13px] leading-relaxed text-ink-muted">
          The overall ROC-AUC of 0.7790 mostly comes from <span className="font-medium text-ink">sorting orders between shipping modes</span>,
          using delivery rules built into the dataset. It does not come from predicting how long transit actually takes.
        </p>
        <div className="grid grid-cols-1 gap-px bg-line md:grid-cols-3 mt-3 border-t border-line">
          {findings.map((f, i) => (
            <div key={f.title} className="bg-surface px-4 py-3.5">
              <p className="flex items-baseline gap-2 text-[13px] font-medium text-ink">
                <span className="font-mono text-2xs text-ink-faint">0{i + 1}</span>
                {f.title}
              </p>
              <p className="mt-1 text-xs leading-relaxed text-ink-muted">{f.body}</p>
            </div>
          ))}
        </div>
      </section>

      <section className="surface-card" aria-labelledby="shap-title">
        <div className="panel-header">
          <h2 id="shap-title" className="panel-title">How each score is explained</h2>
        </div>
        <div className="grid grid-cols-1 gap-4 px-4 py-3.5 md:grid-cols-2">
          <p className="text-[13px] leading-relaxed text-ink-muted">
            Each prediction is split into exact Shapley values with CatBoost’s TreeExplainer. The baseline log-odds plus every
            feature’s contribution adds up to the model’s raw output, so the drivers shown on the Risk assessment page always
            account for the full score.
          </p>
          <div className="rounded border border-line bg-sunken px-3 py-2.5 font-mono text-xs text-ink">
            <p>
              f(x) = E[f(x)] + &sum; &phi;<sub>i</sub>(x)
            </p>
            <p className="mt-1 text-ink-muted">
              P(late) = 1 / (1 + e<sup>−f(x)</sup>)
            </p>
          </div>
        </div>
      </section>
    </div>
  );
};
