import React, { useEffect, useState } from 'react';
import {
  AlertTriangle,
  ArrowRight,
  BarChart3,
  CheckCircle2,
  Clock,
  ExternalLink,
  Eye,
  Filter,
  Gauge,
  Package,
  RefreshCw,
  Search,
  ShieldAlert,
  Sparkles,
  TrendingDown,
  TrendingUp,
  Truck,
} from 'lucide-react';
import {
  Bar,
  BarChart,
  Cell,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { ModelLimitationBanner } from '../components/common/ModelLimitationBanner';
import { RiskBadge } from '../components/common/RiskBadge';
import { StatCard } from '../components/common/StatCard';
import { fetchDashboardSummary, fetchRecommendations, fetchShipments, fetchShippingModeAnalytics } from '../services/api';
import { DashboardSummary, ModeMetric, RecommendationItem, ShipmentListItem } from '../types';

interface OverviewPageProps {
  onNavigate: (tab: string, context?: any) => void;
}

export const OverviewPage: React.FC<OverviewPageProps> = ({ onNavigate }) => {
  const [summary, setSummary] = useState<DashboardSummary | null>(null);
  const [modes, setModes] = useState<ModeMetric[]>([]);
  const [priorityShipments, setPriorityShipments] = useState<ShipmentListItem[]>([]);
  const [recommendations, setRecommendations] = useState<RecommendationItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  // Search & filter for priority queue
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
      setError(err.message || 'Failed to load operational overview data');
    } finally {
      setLoading(false);
    }
  };

  // Filter priority shipments locally for immediate response
  const filteredShipments = priorityShipments.filter((s) => {
    const matchesSearch =
      searchQuery === '' ||
      String(s.order_id).includes(searchQuery) ||
      (s.order_city && s.order_city.toLowerCase().includes(searchQuery.toLowerCase())) ||
      (s.market && s.market.toLowerCase().includes(searchQuery.toLowerCase()));
    const matchesMode = modeFilter === 'all' || s.shipping_mode === modeFilter;
    return matchesSearch && matchesMode;
  });

  const highRiskCount = summary
    ? (summary.risk_category_distribution['High Risk'] || 0) +
      (summary.risk_category_distribution['Critical Risk'] || 0)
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
      onTime: Number((100 - m.delay_rate_pct).toFixed(1)),
      promise: m.scheduled_days === 0 ? 'the same day' : `${m.scheduled_days} day${m.scheduled_days === 1 ? '' : 's'}`,
    }));

  if (error) {
    return (
      <div role="alert" className="surface-card p-6 text-sm text-rose-300">
        <p>{error}</p>
        <button type="button" onClick={loadOverviewData} className="mt-3 text-xs font-medium text-sky-400 hover:underline">
          Try again
        </button>
      </div>
    );
  }

  return (
    <div className="space-y-6">
      {/* Contextual Notice */}
      <ModelLimitationBanner />

      {/* Operational Summary Strip */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <StatCard
          title="Assessed Shipments"
          value={summary ? summary.total_shipments.toLocaleString() : '—'}
          subtitle="Pre-dispatch historical orders"
          icon={Package}
          accentColor="brand"
          footnote="Dataset benchmark scope"
        />
        <StatCard
          title="High & Critical Risk"
          value={highRiskCount === null ? '—' : highRiskCount.toLocaleString()}
          subtitle="Predicted delay probability of 50% or more"
          icon={AlertTriangle}
          accentColor="rose"
          footnote="Requires dispatch review"
        />
        <StatCard
          title="Order Value at Risk"
          value={summary ? `$${(summary.value_at_risk_usd / 1e6).toFixed(1)}M` : '—'}
          subtitle="Total value of high and critical risk orders"
          icon={ShieldAlert}
          accentColor="amber"
          footnote={summary ? `Of $${(summary.total_revenue_usd / 1e6).toFixed(1)}M in all orders` : undefined}
        />
        <StatCard
          title="Historical On-Time Rate"
          value={summary ? `${(100 - summary.historical_late_rate_pct).toFixed(1)}%` : '—'}
          subtitle="Benchmark delivery performance"
          icon={CheckCircle2}
          accentColor="emerald"
          footnote="Excludes post-dispatch data"
        />
      </div>

      {/* Priority Shipment Queue */}
      <div className="surface-card p-5">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 pb-4 border-b border-white/5">
          <div>
            <h2 className="text-base font-semibold text-white tracking-tight flex items-center gap-2">
              <Clock className="w-4 h-4 text-sky-400" />
              Priority Shipment Queue
            </h2>
            <p className="text-xs text-slate-400 mt-0.5">
              The most recent orders the model rates as high or critical risk.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2.5">
            <div className="relative">
              <Search className="w-3.5 h-3.5 absolute left-2.5 top-1/2 -translate-y-1/2 text-slate-400" />
              <input
                type="text"
                placeholder="Search order, city..."
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                className="input-saas pl-8 py-1 text-xs w-44 sm:w-52"
              />
            </div>

            <select
              value={modeFilter}
              onChange={(e) => setModeFilter(e.target.value)}
              className="input-saas py-1 text-xs"
            >
              <option value="all">All Methods</option>
              <option value="First Class">First Class</option>
              <option value="Same Day">Same Day</option>
              <option value="Second Class">Second Class</option>
              <option value="Standard Class">Standard Class</option>
            </select>

            <button
              onClick={() => onNavigate('monitor')}
              className="text-xs font-medium text-sky-400 hover:text-sky-300 flex items-center gap-1 transition-colors pl-2"
            >
              <span>View All</span>
              <ArrowRight className="w-3.5 h-3.5" />
            </button>
          </div>
        </div>

        {/* Table View */}
        <div className="overflow-x-auto mt-2">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-white/5 text-slate-400 font-medium uppercase text-[10px] tracking-wider">
                <th className="py-3 px-3">Shipment Ref</th>
                <th className="py-3 px-3">Order Date</th>
                <th className="py-3 px-3">Shipping Method</th>
                <th className="py-3 px-3">Destination</th>
                <th className="py-3 px-3 text-right">Items & Value</th>
                <th className="py-3 px-3">Delay Risk</th>
                <th className="py-3 px-3">Historical Outcome</th>
                <th className="py-3 px-3 text-right">Actions</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-white/5">
              {loading ? (
                <tr>
                  <td colSpan={8} className="py-8 text-center text-slate-400">
                    <div className="flex items-center justify-center gap-2">
                      <RefreshCw className="w-4 h-4 animate-spin text-sky-400" />
                      <span>Loading priority shipment records...</span>
                    </div>
                  </td>
                </tr>
              ) : filteredShipments.length === 0 ? (
                <tr>
                  <td colSpan={8} className="py-8 text-center text-slate-400">
                    No shipments found matching criteria.
                  </td>
                </tr>
              ) : (
                filteredShipments.map((s) => {
                  const isLate = s.late_delivery_risk === 1;
                  return (
                    <tr key={s.order_id} className="table-row-saas">
                      <td className="py-3 px-3 font-mono font-medium text-white">
                        #{s.order_id}
                      </td>
                      <td className="py-3 px-3 text-slate-400">
                        {s.order_date ? s.order_date.substring(0, 10) : '—'}
                      </td>
                      <td className="py-3 px-3">
                        <span
                          className={`inline-flex items-center px-2 py-0.5 rounded text-[11px] font-medium ${
                            s.shipping_mode === 'First Class'
                              ? 'bg-rose-500/10 text-rose-300 border border-rose-500/20'
                              : s.shipping_mode === 'Same Day'
                              ? 'bg-amber-500/10 text-amber-300 border border-amber-500/20'
                              : 'bg-slate-800 text-slate-300'
                          }`}
                        >
                          {s.shipping_mode}
                        </span>
                      </td>
                      <td className="py-3 px-3 text-slate-300">
                        <span className="truncate block max-w-[160px]">
                          {s.order_city || s.order_country || s.market || 'Regional'}
                        </span>
                      </td>
                      <td className="py-3 px-3 text-right tabular-nums text-slate-300">
                        <span className="font-semibold text-white">
                          ${s.order_total_value?.toFixed(2) || '0.00'}
                        </span>
                        <span className="text-[10px] text-slate-500 block">
                          {s.items_in_order || 1} item{(s.items_in_order || 1) > 1 ? 's' : ''}
                        </span>
                      </td>
                      <td className="py-3 px-3">
                        {s.risk_category && (
                          <RiskBadge category={s.risk_category} probability={s.predicted_probability ?? undefined} showProbability size="sm" />
                        )}
                      </td>
                      <td className="py-3 px-3">
                        <span
                          className={`inline-flex items-center gap-1.5 px-2 py-0.5 rounded-full text-[10px] font-medium ${
                            isLate
                              ? 'bg-rose-500/10 text-rose-400 border border-rose-500/20'
                              : 'bg-emerald-500/10 text-emerald-400 border border-emerald-500/20'
                          }`}
                        >
                          <span
                            className={`w-1.5 h-1.5 rounded-full ${
                              isLate ? 'bg-rose-400' : 'bg-emerald-400'
                            }`}
                          />
                          {isLate ? 'Exceeded SLA' : 'Met SLA'}
                        </span>
                      </td>
                      <td className="py-3 px-3 text-right">
                        <div className="flex items-center justify-end gap-1.5">
                          <button
                            onClick={() => onNavigate('assessment', { order: s })}
                            className="rounded px-2 py-1 text-[11px] font-medium text-sky-400 hover:bg-sky-500/10 transition-colors"
                            title="Assess Risk with Pre-Dispatch Attributes"
                          >
                            Assess Risk
                          </button>
                          <button
                            onClick={() => onNavigate('monitor', { orderId: s.order_id })}
                            className="rounded p-1 text-slate-400 hover:text-white hover:bg-white/5 transition-colors"
                            title="View Details"
                          >
                            <Eye className="w-3.5 h-3.5" />
                          </button>
                        </div>
                      </td>
                    </tr>
                  );
                })
              )}
            </tbody>
          </table>
        </div>
      </div>

      {/* Two-Column Grid: Risk Overview & Actionable Guidance */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Left: Shipping Mode Reliability Comparison */}
        <div className="surface-card p-5">
          <div className="flex items-center justify-between pb-3 border-b border-white/5">
            <div>
              <h3 className="text-sm font-semibold text-white tracking-tight flex items-center gap-1.5">
                <BarChart3 className="w-4 h-4 text-sky-400" />
                Historical Delay Prevalence by Shipping Method
              </h3>
              <p className="text-[11px] text-slate-400 mt-0.5">
                Comparative delay percentage across fulfillment SLAs in the benchmark dataset.
              </p>
            </div>
          </div>

          <div className="h-64 mt-4">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={modeData} layout="vertical" margin={{ top: 5, right: 30, left: 40, bottom: 5 }}>
                <XAxis type="number" domain={[0, 100]} unit="%" tick={{ fill: '#94A3B8', fontSize: 11 }} />
                <YAxis dataKey="mode" type="category" tick={{ fill: '#CBD5E1', fontSize: 11 }} width={90} />
                <Tooltip
                  content={({ active, payload }) => {
                    if (active && payload && payload.length) {
                      const d = payload[0].payload;
                      return (
                        <div className="rounded-lg bg-slate-900 border border-white/10 p-2.5 text-xs shadow-xl">
                          <p className="font-semibold text-white mb-1">{d.mode}</p>
                          <p className="text-rose-400">Historical Delay Rate: {d.delayed}%</p>
                          <p className="text-emerald-400">On-Time Rate: {d.onTime}%</p>
                          <p className="text-[10px] text-slate-400 mt-1 italic border-t border-white/5 pt-1">
                            Promised in {d.promise}
                          </p>
                        </div>
                      );
                    }
                    return null;
                  }}
                />
                <Bar dataKey="delayed" name="Delayed (%)" fill="#F43F5E" radius={[0, 4, 4, 0]}>
                  {modeData.map((entry, index) => (
                    <Cell
                      key={`cell-${index}`}
                      fill={entry.mode === 'First Class' ? '#F43F5E' : entry.mode === 'Standard Class' ? '#38BDF8' : '#F59E0B'}
                    />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>

          <div className="rounded-md bg-black/20 p-2.5 border border-white/5 mt-2 text-[11px] text-slate-400">
            <span className="font-medium text-slate-300">Operational Takeaway:</span> First Class orders always took 2 days against a 1-day promise, so all of them were late. {bestMode && `${bestMode.shipping_mode} has the lowest delay rate (${bestMode.delay_rate_pct.toFixed(1)}%), helped by its ${bestMode.scheduled_days}-day window.`}
          </div>
        </div>

        {/* Right: Operational Recommendations Preview */}
        <div className="surface-card p-5">
          <div className="flex items-center justify-between pb-3 border-b border-white/5">
            <div>
              <h3 className="text-sm font-semibold text-white tracking-tight flex items-center gap-1.5">
                <AlertTriangle className="w-4 h-4 text-amber-400" />
                Recommended Operational Actions
              </h3>
              <p className="text-[11px] text-slate-400 mt-0.5">
                Prioritized human interventions to prevent SLA penalties before dispatch.
              </p>
            </div>
            <button
              onClick={() => onNavigate('recommendations')}
              className="text-xs font-medium text-sky-400 hover:text-sky-300 flex items-center gap-1"
            >
              <span>All Actions</span>
              <ArrowRight className="w-3.5 h-3.5" />
            </button>
          </div>

          <div className="mt-3 space-y-2.5">
            {recommendations.slice(0, 3).map((rec) => (
              <div
                key={rec.id}
                onClick={() => onNavigate('recommendations')}
                className="group p-3 rounded-lg bg-black/20 border border-white/5 hover:border-white/15 transition-all cursor-pointer"
              >
                <div className="flex items-center justify-between gap-2 mb-1">
                  <div className="flex min-w-0 items-center gap-2">
                    <span
                      className={`text-[10px] font-semibold px-2 py-0.5 rounded ${
                        rec.priority === 'Critical'
                          ? 'bg-rose-500/10 text-rose-400 border border-rose-500/20'
                          : rec.priority === 'High'
                          ? 'bg-amber-500/10 text-amber-400 border border-amber-500/20'
                          : 'bg-sky-500/10 text-sky-400 border border-sky-500/20'
                      }`}
                    >
                      {rec.priority}
                    </span>
                    <span className="text-xs font-semibold text-white group-hover:text-sky-400 transition-colors truncate">
                      {rec.title}
                    </span>
                  </div>
                  <span className="text-[10px] text-slate-500 shrink-0">
                    {rec.impact_scope}
                  </span>
                </div>
                <p className="text-[11px] text-slate-400 line-clamp-2 leading-relaxed">
                  {rec.suggested_action}
                </p>
              </div>
            ))}
          </div>

          <div className="mt-3.5 pt-3 border-t border-white/5 flex items-center justify-between text-xs text-slate-400">
            <span>Decision-support suggestions for dispatchers.</span>
            <button
              onClick={() => onNavigate('recommendations')}
              className="text-sky-400 hover:underline font-medium"
            >
              Open Recommendations Workspace &rarr;
            </button>
          </div>
        </div>
      </div>
    </div>
  );
};

