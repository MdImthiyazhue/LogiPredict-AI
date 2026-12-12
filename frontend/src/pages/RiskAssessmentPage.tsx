import React, { useEffect, useState } from 'react';
import { AlertCircle, Gauge, RotateCcw } from 'lucide-react';
import { ModelLimitationBanner } from '../components/common/ModelLimitationBanner';
import { RiskBadge, riskLevel } from '../components/common/RiskBadge';
import { predictSingle } from '../services/api';
import { useSettings } from '../services/settings';
import { PredictionInput, PredictionResponse } from '../types';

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

  const PRESETS = [
    { id: 'first-class-urgent', label: 'First Class, Paris' },
    { id: 'same-day-morning', label: 'Same Day, 9 AM' },
    { id: 'same-day-afternoon', label: 'Same Day, 2 PM' },
    { id: 'standard-bulk', label: 'Standard, bulk' },
  ];

  const level = result ? riskLevel(result.risk_category) : null;
  const flagged = result ? result.predicted_probability >= decisionThreshold : false;
  const drivers = result ? result.feature_contributions.slice(0, 5) : [];
  const maxAbs = Math.max(0.01, ...drivers.map((d) => Math.abs(d.contribution)));

  return (
    <div className="space-y-5">
      <ModelLimitationBanner />

      <div className="grid grid-cols-1 items-start gap-5 lg:grid-cols-12">
        {/* Order form */}
        <form onSubmit={handleSubmit} className="surface-card lg:col-span-7">
          <div className="panel-header">
            <div>
              <h2 className="panel-title">Order details</h2>
              <p className="text-xs text-ink-muted">Only what is known when the order is placed.</p>
            </div>
          </div>
          <div className="border-b border-line bg-sunken px-4 py-2">
            <div className="flex flex-wrap items-center gap-1.5">
              <span className="eyebrow mr-1">Load an example</span>
              {PRESETS.map((p) => (
                <button key={p.id} type="button" onClick={() => loadPreset(p.id)} className="btn btn-secondary btn-sm">
                  {p.label}
                </button>
              ))}
            </div>
          </div>

          <div className="space-y-5 p-4">
            <fieldset>
              <legend className="eyebrow mb-2">Shipping</legend>
              <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                <Field label="Shipping mode" htmlFor="f-mode">
                  <select
                    id="f-mode"
                    value={formData.shipping_mode}
                    onChange={(e) => setFormData({ ...formData, shipping_mode: e.target.value })}
                    className="input-saas w-full"
                  >
                    <option value="Standard Class">Standard Class · promised 4 days</option>
                    <option value="Second Class">Second Class · promised 2 days</option>
                    <option value="First Class">First Class · promised 1 day</option>
                    <option value="Same Day">Same Day · promised same day</option>
                  </select>
                </Field>
                <Field label="Hour order was placed" hint="0–23" htmlFor="f-hour">
                  <input
                    id="f-hour"
                    type="number"
                    min="0"
                    max="23"
                    value={formData.order_hour}
                    onChange={(e) => setFormData({ ...formData, order_hour: Number(e.target.value) })}
                    className="input-saas w-full font-mono"
                  />
                </Field>
              </div>
            </fieldset>

            <fieldset className="border-t border-line pt-4">
              <legend className="eyebrow float-left mb-2 w-full">Destination and customer</legend>
              <div className="clear-both grid grid-cols-1 gap-3 sm:grid-cols-2">
                <Field label="Market" htmlFor="f-market">
                  <select
                    id="f-market"
                    value={formData.market}
                    onChange={(e) => setFormData({ ...formData, market: e.target.value })}
                    className="input-saas w-full"
                  >
                    <option value="LATAM">Latin America</option>
                    <option value="Europe">Europe</option>
                    <option value="Pacific Asia">Pacific Asia</option>
                    <option value="USCA">US and Canada</option>
                    <option value="Africa">Africa</option>
                  </select>
                </Field>
                <Field label="Destination city" htmlFor="f-city">
                  <input
                    id="f-city"
                    type="text"
                    value={formData.order_city || ''}
                    onChange={(e) => setFormData({ ...formData, order_city: e.target.value })}
                    placeholder="Bogota"
                    className="input-saas w-full"
                  />
                </Field>
                <Field label="Customer state" htmlFor="f-state">
                  <input
                    id="f-state"
                    type="text"
                    value={formData.customer_state || ''}
                    onChange={(e) => setFormData({ ...formData, customer_state: e.target.value })}
                    placeholder="CA"
                    className="input-saas w-full"
                  />
                </Field>
                <Field label="Customer segment" htmlFor="f-seg">
                  <select
                    id="f-seg"
                    value={formData.customer_segment}
                    onChange={(e) => setFormData({ ...formData, customer_segment: e.target.value })}
                    className="input-saas w-full"
                  >
                    <option value="Consumer">Consumer</option>
                    <option value="Corporate">Corporate</option>
                    <option value="Home Office">Home Office</option>
                  </select>
                </Field>
              </div>
            </fieldset>

            <fieldset className="border-t border-line pt-4">
              <legend className="eyebrow float-left mb-2 w-full">Basket</legend>
              <div className="clear-both grid grid-cols-1 gap-3 sm:grid-cols-3">
                <Field label="Order value (USD)" htmlFor="f-value">
                  <input
                    id="f-value"
                    type="number"
                    step="0.01"
                    min="1"
                    value={formData.order_total_value}
                    onChange={(e) => setFormData({ ...formData, order_total_value: Number(e.target.value) })}
                    className="input-saas w-full font-mono"
                  />
                </Field>
                <Field label="Units" htmlFor="f-units">
                  <input
                    id="f-units"
                    type="number"
                    min="1"
                    value={formData.total_quantity}
                    onChange={(e) => setFormData({ ...formData, total_quantity: Number(e.target.value) })}
                    className="input-saas w-full font-mono"
                  />
                </Field>
                <Field label="Distinct products" htmlFor="f-skus">
                  <input
                    id="f-skus"
                    type="number"
                    min="1"
                    value={formData.items_in_order}
                    onChange={(e) => setFormData({ ...formData, items_in_order: Number(e.target.value) })}
                    className="input-saas w-full font-mono"
                  />
                </Field>
              </div>
            </fieldset>
          </div>

          <div className="flex items-center justify-between border-t border-line bg-sunken px-4 py-3">
            <button type="button" onClick={() => loadPreset('standard-bulk')} className="btn btn-ghost btn-sm">
              <RotateCcw className="h-3.5 w-3.5" />
              Reset
            </button>
            <button type="submit" disabled={loading} className="btn btn-primary">
              {loading ? <RotateCcw className="h-4 w-4 animate-spin" /> : <Gauge className="h-4 w-4" />}
              {loading ? 'Scoring…' : 'Score this order'}
            </button>
          </div>
        </form>

        {/* Result */}
        <div className="space-y-4 lg:sticky lg:top-[4.75rem] lg:col-span-5">
          {error && (
            <div role="alert" className="flex items-start gap-2.5 rounded-md border border-risk-critical/40 bg-risk-critical/5 p-3 text-xs">
              <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-risk-critical" />
              <div>
                <p className="font-medium text-ink">The order could not be scored</p>
                <p className="mt-0.5 text-ink-muted">{error}</p>
              </div>
            </div>
          )}

          {result && level ? (
            <section className="surface-card" aria-live="polite" aria-labelledby="result-title">
              <div className="px-4 pb-4 pt-3.5">
                <div className="flex items-start justify-between gap-3">
                  <div>
                    <h2 id="result-title" className="eyebrow">Delay probability</h2>
                    <p className="mt-1 font-mono text-[40px] font-medium leading-none tracking-tight text-ink tabular-nums">
                      {(result.predicted_probability * 100).toFixed(1)}
                      <span className="text-2xl text-ink-faint">%</span>
                    </p>
                  </div>
                  <div className="pt-1 text-right">
                    <RiskBadge category={result.risk_category} size="lg" />
                    <p className={`mt-1.5 text-xs ${flagged ? 'font-medium text-ink' : 'text-ink-muted'}`}>
                      {flagged ? 'Needs dispatcher review' : 'No review needed'}
                    </p>
                  </div>
                </div>

                {/* Probability scale with the review threshold from Settings */}
                <div className="mt-4">
                  <div className="relative h-2 rounded-sm bg-sunken">
                    <div
                      className={`h-full rounded-sm transition-[width] duration-500 ${level.fill}`}
                      style={{ width: `${Math.min(100, result.predicted_probability * 100)}%` }}
                    />
                    <div
                      className="absolute -bottom-1 -top-1 w-px bg-ink"
                      style={{ left: `${decisionThreshold * 100}%` }}
                      aria-hidden="true"
                    />
                  </div>
                  <div className="relative mt-1.5 h-4 font-mono text-2xs text-ink-faint">
                    <span className="absolute left-0">0%</span>
                    <span className="absolute -translate-x-1/2 text-ink-muted" style={{ left: `${decisionThreshold * 100}%` }}>
                      review at {Math.round(decisionThreshold * 100)}%
                    </span>
                    <span className="absolute right-0">100%</span>
                  </div>
                </div>

                <p className="mt-3 text-[13px] leading-relaxed text-ink-muted">{result.explanation_summary}</p>
              </div>

              {/* Drivers: diverging bars from a center line */}
              <div className="border-t border-line px-4 py-3.5">
                <div className="flex items-baseline justify-between">
                  <h3 className="text-[13px] font-semibold text-ink">What drives this score</h3>
                  <div className="flex items-center gap-3 text-2xs text-ink-muted">
                    <span className="flex items-center gap-1">
                      <span className="h-2 w-2 rounded-[1px] bg-risk-low" aria-hidden="true" /> Lowers
                    </span>
                    <span className="flex items-center gap-1">
                      <span className="h-2 w-2 rounded-[1px] bg-risk-critical" aria-hidden="true" /> Raises
                    </span>
                  </div>
                </div>
                <ul className="mt-3 space-y-3">
                  {drivers.map((fc, idx) => {
                    const raises = fc.direction === 'increases_risk';
                    const pct = (Math.abs(fc.contribution) / maxAbs) * 50;
                    return (
                      <li key={idx}>
                        <div className="flex items-baseline justify-between gap-3 text-xs">
                          <span className="font-medium text-ink">{fc.feature_label}</span>
                          <span className="font-mono text-ink-muted tabular-nums">
                            {raises ? '+' : '−'}
                            {Math.abs(fc.contribution).toFixed(2)}
                          </span>
                        </div>
                        <div className="relative mt-1 h-1.5 rounded-sm bg-sunken" title={fc.description}>
                          <div className="absolute inset-y-[-2px] left-1/2 w-px bg-line-strong" aria-hidden="true" />
                          <div
                            className={`absolute inset-y-0 ${raises ? 'left-1/2 rounded-r-sm bg-risk-critical' : 'right-1/2 rounded-l-sm bg-risk-low'}`}
                            style={{ width: `${pct}%` }}
                          />
                        </div>
                        <p className="mt-1 text-2xs text-ink-faint">{fc.description}</p>
                      </li>
                    );
                  })}
                </ul>
              </div>

              <div className="border-t border-line bg-sunken px-4 py-3 text-xs">
                <p className="font-medium text-ink">Suggested action</p>
                <p className="mt-0.5 leading-relaxed text-ink-muted">
                  {result.risk_category === 'Critical Risk' || result.risk_category === 'High Risk'
                    ? 'Review the delivery promise now. Consider faster linehaul routing, or tell customer service to expect next-day delivery.'
                    : 'The standard dispatch schedule is fine. Stage and release the order as usual.'}
                </p>
              </div>
            </section>
          ) : (
            <section className="surface-card px-6 py-10 text-center">
              <Gauge className="mx-auto h-6 w-6 text-ink-faint" aria-hidden="true" />
              <h2 className="mt-3 text-sm font-semibold text-ink">No score yet</h2>
              <p className="mx-auto mt-1 max-w-xs text-xs leading-relaxed text-ink-muted">
                Fill in the order, or load an example, then select <span className="font-medium text-ink">Score this order</span>. You’ll
                see the delay probability and what drives it.
              </p>
            </section>
          )}
        </div>
      </div>
    </div>
  );
};

const Field: React.FC<{ label: string; hint?: string; htmlFor: string; children: React.ReactNode }> = ({
  label,
  hint,
  htmlFor,
  children,
}) => (
  <div>
    <label htmlFor={htmlFor} className="mb-1 flex items-baseline justify-between text-xs font-medium text-ink-muted">
      {label}
      {hint && <span className="font-normal text-ink-faint">{hint}</span>}
    </label>
    {children}
  </div>
);
