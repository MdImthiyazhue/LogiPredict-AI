import React, { useEffect, useState } from 'react';
import { ArrowRight, RefreshCw } from 'lucide-react';
import { ModelLimitationBanner } from '../components/common/ModelLimitationBanner';
import { fetchRecommendations } from '../services/api';
import { RecommendationsResponse } from '../types';

interface RecommendationsPageProps {
  onNavigate: (tab: string, context?: any) => void;
}

export const RecommendationsPage: React.FC<RecommendationsPageProps> = ({ onNavigate }) => {
  const [data, setData] = useState<RecommendationsResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  // Priority Filter: 'all', 'Critical', 'High', 'Preventive', 'General'
  const [priorityFilter, setPriorityFilter] = useState('all');
  const [categoryFilter, setCategoryFilter] = useState('all');

  useEffect(() => {
    loadRecommendations();
  }, []);

  const loadRecommendations = async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await fetchRecommendations(30);
      setData(res);
    } catch (err: any) {
      setError(err.message || 'Failed to load recommendations');
    } finally {
      setLoading(false);
    }
  };

  const filteredRecs = data
    ? data.recommendations.filter((r) => {
        const matchesPriority = priorityFilter === 'all' || r.priority === priorityFilter;
        const matchesCategory = categoryFilter === 'all' || r.category === categoryFilter;
        return matchesPriority && matchesCategory;
      })
    : [];

  const tabs = [
    { id: 'all', label: 'All', count: data?.total_recommendations },
    { id: 'Critical', label: 'Critical', count: data?.critical_count },
    { id: 'High', label: 'High', count: data?.high_count },
    { id: 'Preventive', label: 'Preventive', count: data?.preventive_count },
    { id: 'General', label: 'Monitoring', count: data?.general_count },
  ];

  const priorityText: Record<string, string> = {
    Critical: 'text-risk-critical',
    High: 'text-risk-high',
    Preventive: 'text-accent',
    General: 'text-ink-muted',
  };
  const priorityMark: Record<string, string> = {
    Critical: 'bg-risk-critical',
    High: 'bg-risk-high',
    Preventive: 'bg-accent',
    General: 'bg-ink-faint',
  };

  return (
    <div className="space-y-5">
      <ModelLimitationBanner />

      <section className="surface-card overflow-hidden" aria-label="Recommended actions">
        <div className="flex flex-wrap items-end justify-between gap-3 border-b border-line px-4">
          <div role="tablist" aria-label="Priority" className="-mb-px flex flex-wrap">
            {tabs.map((t) => {
              const selected = priorityFilter === t.id;
              return (
                <button
                  key={t.id}
                  type="button"
                  role="tab"
                  aria-selected={selected}
                  onClick={() => setPriorityFilter(t.id)}
                  className={`flex items-center gap-1.5 border-b-2 px-3 py-2.5 text-[13px] transition-colors ${
                    selected ? 'border-accent font-medium text-ink' : 'border-transparent text-ink-muted hover:text-ink'
                  }`}
                >
                  {t.label}
                  <span className="font-mono text-2xs text-ink-faint tabular-nums">{t.count ?? 0}</span>
                </button>
              );
            })}
          </div>
          <label className="py-2">
            <span className="sr-only">Category</span>
            <select value={categoryFilter} onChange={(e) => setCategoryFilter(e.target.value)} className="input-saas py-1">
              <option value="all">All categories</option>
              <option value="SLA Alignment">Delivery promise</option>
              <option value="Cutoff Compliance">Order cutoff</option>
              <option value="Market Risk">Market</option>
              <option value="Shipping Method">Shipping mode</option>
            </select>
          </label>
        </div>

        {loading ? (
          <div className="py-16 text-center text-ink-muted">
            <RefreshCw className="mr-2 inline h-4 w-4 animate-spin text-ink-faint" />
            Loading actions…
          </div>
        ) : error ? (
          <div role="alert" className="flex items-center justify-between gap-3 px-4 py-6 text-sm">
            <span className="text-risk-critical">Could not load actions: {error}</span>
            <button type="button" onClick={loadRecommendations} className="btn btn-secondary">
              Try again
            </button>
          </div>
        ) : filteredRecs.length === 0 ? (
          <p className="py-16 text-center text-ink-muted">No actions match these filters.</p>
        ) : (
          <ul className="divide-y divide-line">
            {filteredRecs.map((rec) => (
              <li key={rec.id} className="grid grid-cols-1 gap-x-6 gap-y-2 px-4 py-4 md:grid-cols-[9rem_1fr_auto]">
                <div className="flex items-start gap-2 md:flex-col md:gap-1">
                  <span className="flex items-center gap-1.5">
                    <span className={`h-2 w-2 rounded-[1px] ${priorityMark[rec.priority] ?? 'bg-ink-faint'}`} aria-hidden="true" />
                    <span className={`font-mono text-2xs font-medium uppercase tracking-wide ${priorityText[rec.priority] ?? 'text-ink-muted'}`}>
                      {rec.priority}
                    </span>
                  </span>
                  <span className="text-2xs text-ink-faint">
                    {rec.category} · {rec.impact_scope}
                  </span>
                </div>

                <div className="min-w-0">
                  <h3 className="text-[13px] font-semibold text-ink">{rec.title}</h3>
                  <p className="mt-1 text-xs leading-relaxed text-ink-muted">{rec.evidence}</p>
                  <p className="mt-2 border-l-2 border-accent pl-2.5 text-[13px] leading-relaxed text-ink">{rec.suggested_action}</p>
                </div>

                <div className="md:pt-0.5">
                  {rec.shipment_id && (
                    <button
                      type="button"
                      onClick={() => onNavigate('monitor', { orderId: rec.shipment_id })}
                      className="btn btn-secondary btn-sm"
                    >
                      Order <span className="font-mono">{rec.shipment_id}</span>
                      <ArrowRight className="h-3.5 w-3.5" />
                    </button>
                  )}
                </div>
              </li>
            ))}
          </ul>
        )}
      </section>

      <p className="text-xs leading-relaxed text-ink-faint">
        These are suggestions based on historical patterns, not instructions. There is no live inventory or carrier tracking, so
        check current carrier schedules before changing a delivery promise to a customer.
      </p>
    </div>
  );
};
