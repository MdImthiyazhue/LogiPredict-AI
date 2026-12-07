import React, { useEffect, useState } from 'react';
import {
  AlertCircle,
  AlertTriangle,
  ArrowRight,
  CheckCircle2,
  Clock,
  ExternalLink,
  Filter,
  HelpCircle,
  Info,
  Package,
  RefreshCw,
  ShieldAlert,
  Sparkles,
  Truck,
} from 'lucide-react';
import { ModelLimitationBanner } from '../components/common/ModelLimitationBanner';
import { fetchRecommendations } from '../services/api';
import { RecommendationItem, RecommendationsResponse } from '../types';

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

  return (
    <div className="space-y-6">
      {/* Contextual Notice */}
      <ModelLimitationBanner />

      {/* Header Overview Banner */}
      <div className="surface-card p-6 flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div>
          <div className="flex items-center gap-2 mb-1">
            <span className="text-[10px] uppercase font-mono tracking-wider text-amber-400 font-semibold bg-amber-500/10 px-2 py-0.5 rounded border border-amber-500/20">
              Decision Support Center
            </span>
          </div>
          <h2 className="text-lg font-semibold text-white tracking-tight">
            Operational Decision-Support Recommendations
          </h2>
          <p className="text-xs text-slate-400 mt-1 max-w-2xl leading-relaxed">
            Data-grounded suggestions derived from historical benchmark failure patterns and pre-dispatch attributes. Designed to assist dispatchers and logistics operations managers in reviewing carrier commitments before fulfillment.
          </p>
        </div>

        {/* Priority Counts */}
        <div className="flex items-center gap-3 shrink-0">
          <div className="text-center px-3 py-2 rounded-lg bg-black/30 border border-white/5">
            <span className="text-[10px] text-slate-400 block uppercase">Critical</span>
            <span className="text-lg font-bold font-mono text-rose-400">{data?.critical_count || 0}</span>
          </div>
          <div className="text-center px-3 py-2 rounded-lg bg-black/30 border border-white/5">
            <span className="text-[10px] text-slate-400 block uppercase">High</span>
            <span className="text-lg font-bold font-mono text-amber-400">{data?.high_count || 0}</span>
          </div>
          <div className="text-center px-3 py-2 rounded-lg bg-black/30 border border-white/5">
            <span className="text-[10px] text-slate-400 block uppercase">Preventive</span>
            <span className="text-lg font-bold font-mono text-sky-400">{data?.preventive_count || 0}</span>
          </div>
        </div>
      </div>

      {/* Filter Tabs */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-white/5 pb-2">
        <div className="flex flex-wrap items-center gap-1.5">
          <button
            onClick={() => setPriorityFilter('all')}
            className={`px-3 py-1.5 rounded-lg text-xs font-medium transition-colors ${
              priorityFilter === 'all'
                ? 'bg-sky-500/10 text-sky-400 border border-sky-500/20 font-semibold'
                : 'text-slate-400 hover:text-white hover:bg-white/5'
            }`}
          >
            All Priorities ({data?.total_recommendations || 0})
          </button>
          <button
            onClick={() => setPriorityFilter('Critical')}
            className={`px-3 py-1.5 rounded-lg text-xs font-medium transition-colors ${
              priorityFilter === 'Critical'
                ? 'bg-rose-500/10 text-rose-400 border border-rose-500/20 font-semibold'
                : 'text-slate-400 hover:text-white hover:bg-white/5'
            }`}
          >
            Critical Attention ({data?.critical_count || 0})
          </button>
          <button
            onClick={() => setPriorityFilter('High')}
            className={`px-3 py-1.5 rounded-lg text-xs font-medium transition-colors ${
              priorityFilter === 'High'
                ? 'bg-amber-500/10 text-amber-400 border border-amber-500/20 font-semibold'
                : 'text-slate-400 hover:text-white hover:bg-white/5'
            }`}
          >
            High-Priority ({data?.high_count || 0})
          </button>
          <button
            onClick={() => setPriorityFilter('Preventive')}
            className={`px-3 py-1.5 rounded-lg text-xs font-medium transition-colors ${
              priorityFilter === 'Preventive'
                ? 'bg-sky-500/10 text-sky-400 border border-sky-500/20 font-semibold'
                : 'text-slate-400 hover:text-white hover:bg-white/5'
            }`}
          >
            Preventive Policies ({data?.preventive_count || 0})
          </button>
          <button
            onClick={() => setPriorityFilter('General')}
            className={`px-3 py-1.5 rounded-lg text-xs font-medium transition-colors ${
              priorityFilter === 'General'
                ? 'bg-slate-700/50 text-slate-200 border border-white/10 font-semibold'
                : 'text-slate-400 hover:text-white hover:bg-white/5'
            }`}
          >
            General Monitoring ({data?.general_count || 0})
          </button>
        </div>

        <select
          value={categoryFilter}
          onChange={(e) => setCategoryFilter(e.target.value)}
          className="input-saas py-1 text-xs"
        >
          <option value="all">All Categories</option>
          <option value="SLA Alignment">SLA Alignment</option>
          <option value="Cutoff Compliance">Cutoff Compliance</option>
          <option value="Market Risk">Market Risk</option>
          <option value="Shipping Method">Shipping Method</option>
        </select>
      </div>

      {/* Recommendations Cards Grid */}
      {loading ? (
        <div className="surface-card p-16 text-center text-slate-400">
          <RefreshCw className="w-5 h-5 animate-spin mx-auto text-sky-400 mb-2" />
          <span>Generating operational recommendations...</span>
        </div>
      ) : error ? (
        <div className="surface-card p-6 text-center text-rose-400 text-xs">
          <span>{error}</span>
        </div>
      ) : filteredRecs.length === 0 ? (
        <div className="surface-card p-12 text-center text-slate-400">
          <p className="text-xs">No recommendations match the selected priority filter.</p>
        </div>
      ) : (
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          {filteredRecs.map((rec) => {
            const isCritical = rec.priority === 'Critical';
            const isHigh = rec.priority === 'High';
            return (
              <div
                key={rec.id}
                className="surface-card p-5 space-y-4 hover:border-white/15 transition-all flex flex-col justify-between"
              >
                <div className="space-y-3">
                  {/* Card Header */}
                  <div className="flex items-center justify-between gap-2">
                    <div className="flex items-center gap-2">
                      <span
                        className={`text-[10px] font-semibold px-2 py-0.5 rounded ${
                          isCritical
                            ? 'bg-rose-500/10 text-rose-400 border border-rose-500/20'
                            : isHigh
                            ? 'bg-amber-500/10 text-amber-400 border border-amber-500/20'
                            : 'bg-sky-500/10 text-sky-400 border border-sky-500/20'
                        }`}
                      >
                        {rec.priority}
                      </span>
                      <span className="text-[10px] font-medium text-slate-400 uppercase tracking-wider">
                        {rec.category}
                      </span>
                    </div>

                    <span className="text-[10px] px-2 py-0.5 rounded bg-black/20 text-slate-400 border border-white/5">
                      Scope: {rec.impact_scope}
                    </span>
                  </div>

                  {/* Title & Reference */}
                  <div>
                    <h3 className="text-sm font-semibold text-white tracking-tight">
                      {rec.title}
                    </h3>
                    {rec.shipment_id && (
                      <span className="text-[11px] text-sky-400 font-mono block mt-0.5">
                        Shipment Ref #{rec.shipment_id}
                      </span>
                    )}
                  </div>

                  {/* Evidence Section */}
                  <div className="rounded-lg bg-black/20 p-3 border border-white/5 text-xs text-slate-300 space-y-1">
                    <span className="text-[10px] font-semibold text-slate-400 uppercase block">
                      Empirical Evidence
                    </span>
                    <p className="text-[11px] text-slate-400 leading-relaxed">{rec.evidence}</p>
                  </div>

                  {/* Suggested Human Action */}
                  <div className="rounded-lg bg-sky-500/5 p-3 border border-sky-500/20 text-xs space-y-1">
                    <span className="text-[10px] font-semibold text-sky-400 uppercase block">
                      Suggested Human Action
                    </span>
                    <p className="text-[11px] text-slate-200 leading-relaxed font-medium">
                      {rec.suggested_action}
                    </p>
                  </div>
                </div>

                {/* Card Footer */}
                {rec.shipment_id && (
                  <div className="pt-3 border-t border-white/5 flex items-center justify-between text-xs">
                    <span className="text-[11px] text-slate-500">
                      Pre-dispatch decision support
                    </span>
                    <button
                      onClick={() => onNavigate('monitor', { orderId: rec.shipment_id })}
                      className="text-xs text-sky-400 hover:text-sky-300 font-medium flex items-center gap-1"
                    >
                      <span>Inspect Shipment Details</span>
                      <ArrowRight className="w-3.5 h-3.5" />
                    </button>
                  </div>
                )}
              </div>
            );
          })}
        </div>
      )}

      {/* Bottom Disclaimer */}
      <div className="p-4 rounded-lg bg-slate-900/60 border border-white/5 text-xs text-slate-400 flex items-start gap-2.5">
        <Info className="w-4 h-4 shrink-0 text-slate-500 mt-0.5" />
        <p className="leading-relaxed">
          <strong>Decision-Support Notice:</strong> The recommendations presented on this page are statistical decision-support suggestions for supply chain operations personnel. LogiPredict AI operates on historical benchmark data without live warehouse inventory or carrier GPS telemetry. Operational actions must be verified with active carrier schedules before modifying customer delivery promises.
        </p>
      </div>
    </div>
  );
};

