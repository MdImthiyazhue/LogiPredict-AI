import React, { useEffect, useState } from 'react';
import {
  AlertCircle,
  AlertTriangle,
  ArrowRight,
  CheckCircle2,
  Clock,
  Compass,
  DollarSign,
  Gauge,
  HelpCircle,
  Info,
  Layers,
  MapPin,
  Package,
  RotateCcw,
  ShieldAlert,
  Sparkles,
  TrendingDown,
  TrendingUp,
  Truck,
} from 'lucide-react';
import { ModelLimitationBanner } from '../components/common/ModelLimitationBanner';
import { RiskBadge } from '../components/common/RiskBadge';
import { predictSingle } from '../services/api';
import { useSettings } from '../services/settings';
import { FeatureContribution, PredictionInput, PredictionResponse } from '../types';

interface RiskAssessmentPageProps {
  initialOrderContext?: any;
}

export const RiskAssessmentPage: React.FC<RiskAssessmentPageProps> = ({ initialOrderContext }) => {
  // Pre-dispatch input form state
  const [formData, setFormData] = useState<PredictionInput>({
    shipping_mode: 'Standard Class',
    order_total_value: 180.0,
    gross_order_value: 195.0,
    total_quantity: 2,
    items_in_order: 2,
    order_hour: 14,
    order_time_of_day: 'afternoon',
    customer_segment: 'Consumer',
    market: 'LATAM',
    customer_country: 'EE. UU.',
    customer_state: 'CA',
    customer_city: 'Los Angeles',
    order_region: 'South America',
    order_country: 'Colombia',
    order_city: 'Bogota',
    type: 'PAYMENT',
    is_weekend: 0,
    save_to_history: true,
  });

  const { decisionThreshold } = useSettings();
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<PredictionResponse | null>(null);

  // If order context was passed from Monitor or Overview, populate inputs
  useEffect(() => {
    if (initialOrderContext) {
      setFormData((prev) => ({
        ...prev,
        order_id: initialOrderContext.order_id,
        shipping_mode: initialOrderContext.shipping_mode || prev.shipping_mode,
        order_total_value: initialOrderContext.order_total_value || prev.order_total_value,
        total_quantity: initialOrderContext.total_quantity || prev.total_quantity,
        items_in_order: initialOrderContext.items_in_order || prev.items_in_order,
        market: initialOrderContext.market || prev.market,
        customer_segment: initialOrderContext.customer_segment || prev.customer_segment,
        customer_city: initialOrderContext.customer_city || prev.customer_city,
        customer_state: initialOrderContext.customer_state || prev.customer_state,
        order_city: initialOrderContext.order_city || prev.order_city,
        order_hour: initialOrderContext.order_hour !== undefined ? initialOrderContext.order_hour : prev.order_hour,
      }));
    }
  }, [initialOrderContext]);

  // Presets for quick evaluation
  const loadPreset = (presetName: string) => {
    if (presetName === 'first-class-urgent') {
      setFormData({
        shipping_mode: 'First Class',
        order_total_value: 450.0,
        gross_order_value: 480.0,
        total_quantity: 3,
        items_in_order: 2,
        order_hour: 15,
        order_time_of_day: 'afternoon',
        customer_segment: 'Corporate',
        market: 'Europe',
        customer_country: 'EE. UU.',
        customer_state: 'NY',
        customer_city: 'New York',
        order_region: 'Western Europe',
        order_country: 'Francia',
        order_city: 'Paris',
        type: 'PAYMENT',
        is_weekend: 0,
        save_to_history: true,
      });
    } else if (presetName === 'same-day-morning') {
      setFormData({
        shipping_mode: 'Same Day',
        order_total_value: 120.0,
        gross_order_value: 120.0,
        total_quantity: 1,
        items_in_order: 1,
        order_hour: 9,
        order_time_of_day: 'morning',
        customer_segment: 'Consumer',
        market: 'USCA',
        customer_country: 'EE. UU.',
        customer_state: 'IL',
        customer_city: 'Chicago',
        order_region: 'US',
        order_country: 'Estados Unidos',
        order_city: 'Chicago',
        type: 'PAYMENT',
        is_weekend: 0,
        save_to_history: true,
      });
    } else if (presetName === 'same-day-afternoon') {
      setFormData({
        shipping_mode: 'Same Day',
        order_total_value: 120.0,
        gross_order_value: 120.0,
        total_quantity: 1,
        items_in_order: 1,
        order_hour: 14,
        order_time_of_day: 'afternoon',
        customer_segment: 'Consumer',
        market: 'USCA',
        customer_country: 'EE. UU.',
        customer_state: 'IL',
        customer_city: 'Chicago',
        order_region: 'US',
        order_country: 'Estados Unidos',
        order_city: 'Chicago',
        type: 'PAYMENT',
        is_weekend: 0,
        save_to_history: true,
      });
    } else if (presetName === 'standard-bulk') {
      setFormData({
        shipping_mode: 'Standard Class',
        order_total_value: 85.0,
        gross_order_value: 95.0,
        total_quantity: 4,
        items_in_order: 3,
        order_hour: 11,
        order_time_of_day: 'morning',
        customer_segment: 'Consumer',
        market: 'LATAM',
        customer_country: 'EE. UU.',
        customer_state: 'FL',
        customer_city: 'Miami',
        order_region: 'Central America',
        order_country: 'México',
        order_city: 'Mexico City',
        type: 'PAYMENT',
        is_weekend: 0,
        save_to_history: true,
      });
    }
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setLoading(true);
    setError(null);
    try {
      const res = await predictSingle(formData);
      setResult(res);
    } catch (err: any) {
      setError(err.message || 'Risk assessment failed');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-6">
      {/* Contextual Notice */}
      <ModelLimitationBanner />

      {/* Preset Selector */}
      <div className="surface-card p-4 flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2">
          <Sparkles className="w-4 h-4 text-sky-400" />
          <span className="text-xs font-semibold text-white">Load Operational Preset:</span>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => loadPreset('first-class-urgent')}
            className="px-2.5 py-1 rounded bg-black/20 hover:bg-white/10 text-[11px] text-slate-300 border border-white/5 transition-colors"
          >
            First Class (1-Day SLA)
          </button>
          <button
            type="button"
            onClick={() => loadPreset('same-day-morning')}
            className="px-2.5 py-1 rounded bg-black/20 hover:bg-white/10 text-[11px] text-slate-300 border border-white/5 transition-colors"
          >
            Same Day Morning (&lt;12 PM)
          </button>
          <button
            type="button"
            onClick={() => loadPreset('same-day-afternoon')}
            className="px-2.5 py-1 rounded bg-black/20 hover:bg-white/10 text-[11px] text-slate-300 border border-white/5 transition-colors"
          >
            Same Day Afternoon (&ge;12 PM)
          </button>
          <button
            type="button"
            onClick={() => loadPreset('standard-bulk')}
            className="px-2.5 py-1 rounded bg-black/20 hover:bg-white/10 text-[11px] text-slate-300 border border-white/5 transition-colors"
          >
            Standard Class Bulk
          </button>
        </div>
      </div>

      {/* Main Workspace: Input Form & Assessment Result */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        {/* Left Form: Pre-Dispatch Attributes (7 Cols) */}
        <form onSubmit={handleSubmit} className="lg:col-span-7 surface-card p-6 space-y-6">
          <div>
            <h2 className="text-base font-semibold text-white tracking-tight flex items-center gap-2">
              <Gauge className="w-4 h-4 text-sky-400" />
              Pre-Dispatch Shipment Attributes
            </h2>
            <p className="text-xs text-slate-400 mt-1">
              Enter approved order parameters available prior to warehouse fulfillment. Post-fulfillment metrics are strictly excluded to avoid data leakage.
            </p>
          </div>

          {/* Section 1: Shipment & SLA Parameters */}
          <div className="space-y-3 pt-2 border-t border-white/5">
            <h3 className="text-xs font-semibold text-sky-400 uppercase tracking-wider flex items-center gap-1.5">
              <Truck className="w-3.5 h-3.5" />
              1. Shipment & SLA Parameters
            </h3>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              <div>
                <label className="text-[11px] font-medium text-slate-400 block mb-1">
                  Shipping Method
                </label>
                <select
                  value={formData.shipping_mode}
                  onChange={(e) => setFormData({ ...formData, shipping_mode: e.target.value })}
                  className="input-saas w-full text-xs"
                >
                  <option value="Standard Class">Standard Class (4-day SLA)</option>
                  <option value="Second Class">Second Class (2-day SLA)</option>
                  <option value="First Class">First Class (1-day SLA)</option>
                  <option value="Same Day">Same Day (0-day SLA)</option>
                </select>
              </div>

              <div>
                <label className="text-[11px] font-medium text-slate-400 block mb-1">
                  Order Placement Hour (0 - 23)
                </label>
                <input
                  type="number"
                  min="0"
                  max="23"
                  value={formData.order_hour}
                  onChange={(e) => setFormData({ ...formData, order_hour: Number(e.target.value) })}
                  className="input-saas w-full text-xs"
                />
              </div>
            </div>
          </div>

          {/* Section 2: Destination & Routing */}
          <div className="space-y-3 pt-2 border-t border-white/5">
            <h3 className="text-xs font-semibold text-sky-400 uppercase tracking-wider flex items-center gap-1.5">
              <MapPin className="w-3.5 h-3.5" />
              2. Destination & Routing
            </h3>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              <div>
                <label className="text-[11px] font-medium text-slate-400 block mb-1">
                  Destination Market
                </label>
                <select
                  value={formData.market}
                  onChange={(e) => setFormData({ ...formData, market: e.target.value })}
                  className="input-saas w-full text-xs"
                >
                  <option value="LATAM">Latin America (LATAM)</option>
                  <option value="Europe">Europe</option>
                  <option value="Pacific Asia">Pacific Asia</option>
                  <option value="USCA">US & Canada</option>
                  <option value="Africa">Africa</option>
                </select>
              </div>

              <div>
                <label className="text-[11px] font-medium text-slate-400 block mb-1">
                  Destination City
                </label>
                <input
                  type="text"
                  value={formData.order_city || ''}
                  onChange={(e) => setFormData({ ...formData, order_city: e.target.value })}
                  placeholder="e.g. Bogota, Paris, Chicago"
                  className="input-saas w-full text-xs"
                />
              </div>

              <div>
                <label className="text-[11px] font-medium text-slate-400 block mb-1">
                  Customer State
                </label>
                <input
                  type="text"
                  value={formData.customer_state || ''}
                  onChange={(e) => setFormData({ ...formData, customer_state: e.target.value })}
                  placeholder="e.g. CA, NY, FL"
                  className="input-saas w-full text-xs"
                />
              </div>

              <div>
                <label className="text-[11px] font-medium text-slate-400 block mb-1">
                  Customer Segment
                </label>
                <select
                  value={formData.customer_segment}
                  onChange={(e) => setFormData({ ...formData, customer_segment: e.target.value })}
                  className="input-saas w-full text-xs"
                >
                  <option value="Consumer">Consumer</option>
                  <option value="Corporate">Corporate</option>
                  <option value="Home Office">Home Office</option>
                </select>
              </div>
            </div>
          </div>

          {/* Section 3: Commercial Basket Scale */}
          <div className="space-y-3 pt-2 border-t border-white/5">
            <h3 className="text-xs font-semibold text-sky-400 uppercase tracking-wider flex items-center gap-1.5">
              <DollarSign className="w-3.5 h-3.5" />
              3. Commercial Basket Scale
            </h3>
            <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
              <div>
                <label className="text-[11px] font-medium text-slate-400 block mb-1">
                  Net Order Value ($)
                </label>
                <input
                  type="number"
                  step="0.01"
                  min="1"
                  value={formData.order_total_value}
                  onChange={(e) => setFormData({ ...formData, order_total_value: Number(e.target.value) })}
                  className="input-saas w-full text-xs font-mono"
                />
              </div>

              <div>
                <label className="text-[11px] font-medium text-slate-400 block mb-1">
                  Total Item Units
                </label>
                <input
                  type="number"
                  min="1"
                  value={formData.total_quantity}
                  onChange={(e) => setFormData({ ...formData, total_quantity: Number(e.target.value) })}
                  className="input-saas w-full text-xs font-mono"
                />
              </div>

              <div>
                <label className="text-[11px] font-medium text-slate-400 block mb-1">
                  Unique SKUs
                </label>
                <input
                  type="number"
                  min="1"
                  value={formData.items_in_order}
                  onChange={(e) => setFormData({ ...formData, items_in_order: Number(e.target.value) })}
                  className="input-saas w-full text-xs font-mono"
                />
              </div>
            </div>
          </div>

          {/* Submit Action Bar */}
          <div className="pt-4 border-t border-white/5 flex items-center justify-between">
            <button
              type="button"
              onClick={() => loadPreset('standard-bulk')}
              className="text-xs text-slate-400 hover:text-white flex items-center gap-1 transition-colors"
            >
              <RotateCcw className="w-3.5 h-3.5" />
              <span>Reset Defaults</span>
            </button>

            <button
              type="submit"
              disabled={loading}
              className="rounded-lg bg-sky-500 hover:bg-sky-400 text-slate-950 font-semibold px-5 py-2.5 text-xs transition-colors shadow-sm disabled:opacity-50 flex items-center gap-2"
            >
              {loading ? (
                <>
                  <RotateCcw className="w-3.5 h-3.5 animate-spin" />
                  <span>Evaluating Risk...</span>
                </>
              ) : (
                <>
                  <Gauge className="w-3.5 h-3.5" />
                  <span>Assess Shipment Risk</span>
                </>
              )}
            </button>
          </div>
        </form>

        {/* Right Output: Professional Assessment Result (5 Cols) */}
        <div className="lg:col-span-5 space-y-4">
          {error && (
            <div className="p-4 rounded-lg bg-rose-500/10 border border-rose-500/20 text-xs text-rose-300 flex items-start gap-2.5">
              <AlertCircle className="w-4 h-4 shrink-0 text-rose-400 mt-0.5" />
              <div>
                <strong className="block font-semibold">Assessment Error</strong>
                <span>{error}</span>
              </div>
            </div>
          )}

          {result ? (
            <div className="surface-card p-6 space-y-5 border-white/10 shadow-xl">
              {/* Header Status */}
              <div className="flex items-center justify-between pb-4 border-b border-white/5">
                <div>
                  <span className="text-[10px] font-semibold uppercase tracking-wider text-slate-400 block">
                    Pre-Dispatch Risk Assessment
                  </span>
                  <h3 className="text-xl font-bold text-white tracking-tight mt-0.5">
                    {result.risk_category}
                  </h3>
                </div>
                <RiskBadge category={result.risk_category} size="lg" />
              </div>

              {/* Gauge & Probability */}
              <div className="space-y-2">
                <div className="flex items-baseline justify-between text-xs">
                  <span className="text-slate-400 font-medium">Estimated Delay Probability:</span>
                  <span className="text-2xl font-bold font-mono text-white">
                    {(result.predicted_probability * 100).toFixed(1)}%
                  </span>
                </div>

                {/* Probability Bar */}
                <div className="w-full bg-slate-800 h-2.5 rounded-full overflow-hidden relative">
                  <div
                    className={`h-full transition-all duration-500 ${
                      result.predicted_probability >= 0.75
                        ? 'bg-rose-500'
                        : result.predicted_probability >= decisionThreshold
                        ? 'bg-amber-500'
                        : 'bg-emerald-500'
                    }`}
                    style={{ width: `${Math.min(100, result.predicted_probability * 100)}%` }}
                  />
                  {/* Review threshold from Settings */}
                  <div
                    className="absolute top-0 bottom-0 w-0.5 bg-white/80"
                    style={{ left: `${decisionThreshold * 100}%` }}
                    title={`Review threshold (${Math.round(decisionThreshold * 100)}%)`}
                  />
                </div>

                <div className="flex items-center justify-between text-[10px] text-slate-500">
                  <span>0% (On-Time)</span>
                  <span className="text-slate-400">
                    {result.predicted_probability >= decisionThreshold ? 'Flagged for review' : 'Below review threshold'} (
                    {Math.round(decisionThreshold * 100)}%)
                  </span>
                  <span>100% (Delayed)</span>
                </div>
              </div>

              {/* Plain English Assessment */}
              <div className="rounded-lg bg-black/20 p-3.5 border border-white/5 text-xs text-slate-300 leading-relaxed">
                <p>{result.explanation_summary}</p>
              </div>

              {/* Contributing Risk Factors (SHAP Forces) */}
              <div className="space-y-2.5">
                <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
                  Top Contributing Risk Signals
                </h4>
                <div className="space-y-1.5">
                  {result.feature_contributions.slice(0, 4).map((fc, idx) => {
                    const isPositive = fc.direction === 'increases_risk';
                    return (
                      <div
                        key={idx}
                        className="p-2.5 rounded bg-black/20 border border-white/5 flex items-center justify-between text-xs"
                      >
                        <div className="flex items-center gap-2">
                          <span
                            className={`w-1.5 h-1.5 rounded-full ${
                              isPositive ? 'bg-rose-400' : 'bg-emerald-400'
                            }`}
                          />
                          <div>
                            <span className="text-white font-medium block">
                              {fc.feature_label}
                            </span>
                            <span className="text-[10px] text-slate-400">
                              {fc.description}
                            </span>
                          </div>
                        </div>
                        <span
                          className={`font-mono text-xs font-semibold ${
                            isPositive ? 'text-rose-400' : 'text-emerald-400'
                          }`}
                        >
                          {isPositive ? '+' : ''}
                          {fc.contribution.toFixed(2)}
                        </span>
                      </div>
                    );
                  })}
                </div>
              </div>

              {/* Suggested Operational Actions */}
              <div className="rounded-lg bg-sky-500/5 p-3.5 border border-sky-500/20 text-xs space-y-1.5">
                <span className="font-semibold text-sky-400 flex items-center gap-1.5">
                  <CheckCircle2 className="w-3.5 h-3.5" />
                  Suggested Dispatch Actions
                </span>
                <p className="text-[11px] text-slate-300 leading-normal">
                  {result.risk_category === 'Critical Risk' || result.risk_category === 'High Risk'
                    ? 'Review customer promise immediately. Consider expedited linehaul routing or notifying customer service of likely next-day fulfillment.'
                    : 'Standard dispatch schedule acceptable. Ensure routine warehouse staging and manifest release.'}
                </p>
              </div>
            </div>
          ) : (
            <div className="surface-card p-10 text-center text-slate-400 space-y-3">
              <div className="w-12 h-12 rounded-full bg-slate-800 flex items-center justify-center mx-auto text-slate-500">
                <Gauge className="w-6 h-6" />
              </div>
              <h3 className="text-sm font-semibold text-white">Ready for Risk Evaluation</h3>
              <p className="text-xs text-slate-400 max-w-sm mx-auto leading-relaxed">
                Configure the order attributes on the left and submit to generate a pre-dispatch delay probability and plain-language risk factors.
              </p>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};

