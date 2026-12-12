import React, { useEffect, useState } from 'react';
import { ArrowRight, Check, ChevronRight, RefreshCw, Search, X } from 'lucide-react';
import { ModelLimitationBanner } from '../components/common/ModelLimitationBanner';
import { RiskBadge } from '../components/common/RiskBadge';
import { StatCard } from '../components/common/StatCard';
import { fetchDashboardSummary, fetchRecommendations, fetchShipments, fetchShippingModeAnalytics } from '../services/api';
import { rateColor } from '../services/theme';
import { DashboardSummary, ModeMetric, RecommendationItem, ShipmentListItem } from '../types';

interface OverviewPageProps {
  onNavigate: (tab: string, context?: any) => void;
}

const PRIORITY_STYLE: Record<string, string> = {
  Critical: 'text-risk-critical',
  High: 'text-risk-high',
};

export const OverviewPage: React.FC<OverviewPageProps> = ({ onNavigate }) => {
  const [summary, setSummary] = useState<DashboardSummary | null>(null);
  const [modes, setModes] = useState<ModeMetric[]>([]);
  const [priorityShipments, setPriorityShipments] = useState<ShipmentListItem[]>([]);
  const [recommendations, setRecommendations] = useState<RecommendationItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const [searchQuery, setSearchQuery] = useState('');
  const [modeFilter, setModeFilter] = useState('all');

  useEffect(() => {
    loadOverviewData();
  }, []);

  const loadOverviewData = async () => {
    setLoading(true);
    setError(null);
    try {
      const [sumData, shipData, recData, modeMetrics] = await Promise.all([
        fetchDashboardSummary(),
        fetchShipments({ page: 1, pageSize: 8, minProbability: 0.5, sortBy: 'order_date', sortDir: 'desc' }),
        fetchRecommendations(4),
        fetchShippingModeAnalytics(),
      ]);
      setSummary(sumData);
      setModes(modeMetrics);
      setPriorityShipments(shipData.items);
      setRecommendations(recData.recommendations);
    } catch (err: any) {
      setError(err.message || 'Failed to load the overview');
    } finally {
      setLoading(false);
    }
  };

  const filteredShipments = priorityShipments.filter((s) => {
    const q = searchQuery.toLowerCase();
    const matchesSearch =
      q === '' ||
      String(s.order_id).includes(q) ||
      (s.order_city && s.order_city.toLowerCase().includes(q)) ||
      (s.market && s.market.toLowerCase().includes(q));
    const matchesMode = modeFilter === 'all' || s.shipping_mode === modeFilter;
    return matchesSearch && matchesMode;
  });

  const highRiskCount = summary
    ? (summary.risk_category_distribution['High Risk'] || 0) + (summary.risk_category_distribution['Critical Risk'] || 0)
    : null;
  const bestMode = modes.reduce<ModeMetric | null>(
    (best, m) => (best === null || m.delay_rate_pct < best.delay_rate_pct ? m : best),
    null
  );
  const modeData = [...modes]
    .sort((a, b) => a.scheduled_days - b.scheduled_days)
    .map((m) => ({
      mode: m.shipping_mode,
      delayed: m.delay_rate_pct,
      promise:
        m.scheduled_days === 0 ? 'Promised same day' : `Promised ${m.scheduled_days} day${m.scheduled_days === 1 ? '' : 's'}`,
      orders: m.total_orders,
    }));

  if (error) {
    return (
      <div role="alert" className="surface-card flex items-center justify-between gap-4 p-4 text-sm">
        <p className="text-risk-critical">Could not load the overview: {error}</p>
        <button type="button" onClick={loadOverviewData} className="btn btn-secondary">
          <RefreshCw className="h-4 w-4" /> Try again
        </button>
      </div>
    );
  }

  return (
    <div className="space-y-5">
      <ModelLimitationBanner />

      {/* KPI strip */}
      <section aria-label="Summary" className="stat-grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4">
        <StatCard
          title="Orders scored"
          value={summary ? summary.total_shipments.toLocaleString() : '—'}
          subtitle="Historical orders, scored at order time"
          accentColor="slate"
        />
        <StatCard
          title="High + critical"
          value={highRiskCount === null ? '—' : highRiskCount.toLocaleString()}
          subtitle="Predicted delay probability of 50% or more"
          accentColor="rose"
          footnote={
            summary && highRiskCount !== null
              ? `${((highRiskCount / summary.total_shipments) * 100).toFixed(1)}% of all orders`
              : undefined
          }
        />
        <StatCard
          title="Order value at risk"
          value={summary ? `$${(summary.value_at_risk_usd / 1e6).toFixed(1)}M` : '—'}
          subtitle="Value of high and critical risk orders"
          accentColor="amber"
          footnote={summary ? `Of $${(summary.total_revenue_usd / 1e6).toFixed(1)}M across all orders` : undefined}
        />
        <StatCard
          title="On-time rate"
          value={summary ? `${(100 - summary.historical_late_rate_pct).toFixed(1)}%` : '—'}
          subtitle="Orders delivered within the promised days"
          accentColor="emerald"
        />
      </section>

      {/* Priority queue */}
      <section className="surface-card overflow-hidden" aria-labelledby="queue-title">
        <div className="panel-header flex-col items-start sm:flex-row sm:items-center">
          <div>
            <h2 id="queue-title" className="panel-title">Priority queue</h2>
            <p className="text-xs text-ink-muted">Most recent orders rated high or critical risk.</p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <label className="relative">
              <span className="sr-only">Search the queue</span>
              <Search className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-ink-faint" />
              <input
                type="search"
                placeholder="Order, city or market"
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                className="input-saas w-48 py-1 pl-8"
              />
            </label>
            <label>
              <span className="sr-only">Shipping mode</span>
              <select value={modeFilter} onChange={(e) => setModeFilter(e.target.value)} className="input-saas py-1">
                <option value="all">All modes</option>
                <option value="Same Day">Same Day</option>
                <option value="First Class">First Class</option>
                <option value="Second Class">Second Class</option>
                <option value="Standard Class">Standard Class</option>
              </select>
            </label>
            <button type="button" onClick={() => onNavigate('monitor')} className="btn btn-ghost btn-sm">
              All shipments <ArrowRight className="h-3.5 w-3.5" />
            </button>
          </div>
        </div>

        <div className="overflow-x-auto">
          <table className="data-table">
            <thead>
              <tr>
                <th>Order</th>
                <th>Placed</th>
                <th>Mode</th>
                <th>Destination</th>
                <th className="text-right">Value</th>
                <th>Predicted risk</th>
                <th>Actual outcome</th>
                <th className="text-right"><span className="sr-only">Actions</span></th>
              </tr>
            </thead>
            <tbody>
              {loading ? (
                <tr>
                  <td colSpan={8} className="py-10 text-center text-ink-muted">
                    <RefreshCw className="mr-2 inline h-4 w-4 animate-spin text-ink-faint" />
                    Loading orders…
                  </td>
                </tr>
              ) : filteredShipments.length === 0 ? (
                <tr>
                  <td colSpan={8} className="py-10 text-center text-ink-muted">
                    No orders match this search.
                  </td>
                </tr>
              ) : (
                filteredShipments.map((s) => {
                  const isLate = s.late_delivery_risk === 1;
                  return (
                    <tr key={s.order_id} className="table-row-saas">
                      <td>
                        <button
                          type="button"
                          onClick={() => onNavigate('monitor', { orderId: s.order_id })}
                          className="font-mono font-medium text-ink hover:text-accent hover:underline"
                        >
                          {s.order_id}
                        </button>
                      </td>
                      <td className="whitespace-nowrap font-mono text-xs text-ink-muted tabular-nums">
                        {s.order_date ? s.order_date.substring(0, 10) : '—'}
                      </td>
                      <td className="whitespace-nowrap text-ink">{s.shipping_mode}</td>
                      <td className="max-w-[180px] truncate text-ink-muted">
                        {s.order_city || s.order_country || s.market || '—'}
                      </td>
                      <td className="text-right font-mono tabular-nums text-ink">
                        ${s.order_total_value?.toFixed(2) || '0.00'}
                        <span className="block text-2xs text-ink-faint">
                          {s.items_in_order || 1} item{(s.items_in_order || 1) > 1 ? 's' : ''}
                        </span>
                      </td>
                      <td>
                        {s.risk_category && (
                          <RiskBadge category={s.risk_category} probability={s.predicted_probability ?? undefined} showProbability />
                        )}
                      </td>
                      <td>
                        <span className={`inline-flex items-center gap-1 text-xs ${isLate ? 'text-risk-critical' : 'text-risk-low'}`}>
                          {isLate ? <X className="h-3.5 w-3.5" /> : <Check className="h-3.5 w-3.5" />}
                          {isLate ? 'Late' : 'On time'}
                        </span>
                      </td>
                      <td className="text-right">
                        <button
                          type="button"
                          onClick={() => onNavigate('assessment', { order: s })}
                          className="btn btn-ghost btn-sm"
                        >
                          Re-score
                        </button>
                      </td>
                    </tr>
                  );
                })
              )}
            </tbody>
          </table>
        </div>
      </section>

      <div className="grid grid-cols-1 gap-5 lg:grid-cols-5">
        {/* Delay rate by mode */}
        <section className="surface-card lg:col-span-3" aria-labelledby="mode-title">
          <div className="panel-header">
            <div>
              <h2 id="mode-title" className="panel-title">Late deliveries by shipping mode</h2>
              <p className="text-xs text-ink-muted">Share of historical orders that missed their promised date.</p>
            </div>
          </div>

          <div className="px-4 py-4">
            <div className="grid grid-cols-[minmax(0,7.5rem)_1fr_3.5rem] items-center gap-x-3 gap-y-3 text-[13px]">
              <span className="eyebrow">Mode</span>
              <span className="eyebrow">Late share</span>
              <span className="eyebrow text-right">Late</span>
              {modeData.map((d) => (
                <React.Fragment key={d.mode}>
                  <div className="min-w-0">
                    <div className="truncate font-medium text-ink">{d.mode}</div>
                    <div className="text-2xs text-ink-faint">{d.promise}</div>
                  </div>
                  <div
                    className="group relative h-5 rounded-sm bg-sunken"
                    title={`${d.mode}: ${d.delayed.toFixed(1)}% late of ${d.orders.toLocaleString()} orders. ${d.promise}.`}
                  >
                    <div
                      className="h-full rounded-r-sm transition-opacity group-hover:opacity-80"
                      style={{ width: `${d.delayed}%`, backgroundColor: rateColor(d.delayed) }}
                    />
                    <div className="pointer-events-none absolute inset-y-0 left-1/2 border-l border-dashed border-line-strong" aria-hidden="true" />
                  </div>
                  <span className="text-right font-mono tabular-nums text-ink">{d.delayed.toFixed(1)}%</span>
                </React.Fragment>
              ))}
            </div>
            <p className="mt-1 pl-[calc(7.5rem+0.75rem)] text-2xs text-ink-faint">Dashed line marks 50%.</p>
          </div>

          <p className="border-t border-line bg-sunken px-4 py-2.5 text-xs leading-relaxed text-ink-muted">
            First Class always took 2 days against a 1-day promise, so every order was late.
            {bestMode &&
              ` ${bestMode.shipping_mode} is the most reliable at ${bestMode.delay_rate_pct.toFixed(1)}% late, helped by its ${bestMode.scheduled_days}-day window.`}
          </p>
        </section>

        {/* Actions */}
        <section className="surface-card flex flex-col lg:col-span-2" aria-labelledby="actions-title">
          <div className="panel-header">
            <div>
              <h2 id="actions-title" className="panel-title">Recommended actions</h2>
              <p className="text-xs text-ink-muted">Decisions to make before dispatch.</p>
            </div>
          </div>

          <ul className="flex-1 divide-y divide-line">
            {recommendations.slice(0, 3).map((rec) => (
              <li key={rec.id}>
                <button
                  type="button"
                  onClick={() => onNavigate('recommendations')}
                  className="group flex w-full items-start gap-3 px-4 py-3 text-left transition-colors hover:bg-sunken"
                >
                  <div className="min-w-0 flex-1">
                    <div className="flex items-center gap-2 text-2xs">
                      <span className={`font-mono font-medium uppercase tracking-wide ${PRIORITY_STYLE[rec.priority] ?? 'text-ink-muted'}`}>
                        {rec.priority}
                      </span>
                      <span className="text-ink-faint">{rec.impact_scope}</span>
                    </div>
                    <p className="mt-0.5 line-clamp-2 text-[13px] font-medium text-ink">{rec.title}</p>
                    <p className="mt-0.5 line-clamp-2 text-xs leading-relaxed text-ink-muted">{rec.suggested_action}</p>
                  </div>
                  <ChevronRight className="mt-4 h-4 w-4 shrink-0 text-ink-faint group-hover:text-ink" />
                </button>
              </li>
            ))}
          </ul>

          <div className="border-t border-line px-4 py-2.5">
            <button type="button" onClick={() => onNavigate('recommendations')} className="link text-xs">
              View all actions
            </button>
          </div>
        </section>
      </div>
    </div>
  );
};
