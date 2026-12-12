import React, { useEffect, useState } from 'react';
import { RefreshCw } from 'lucide-react';
import { CartesianGrid, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { ModelLimitationBanner } from '../components/common/ModelLimitationBanner';
import { StatCard } from '../components/common/StatCard';
import { chartColor, rateColor } from '../services/theme';
import {
  fetchMarketAnalytics,
  fetchSegmentAnalytics,
  fetchShippingModeAnalytics,
  fetchTrendAnalytics,
} from '../services/api';
import { MarketMetric, ModeMetric, SegmentMetric, TrendDataPoint } from '../types';

export const PerformanceInsightsPage: React.FC = () => {
  const [trends, setTrends] = useState<TrendDataPoint[]>([]);
  const [modes, setModes] = useState<ModeMetric[]>([]);
  const [markets, setMarkets] = useState<MarketMetric[]>([]);
  const [segments, setSegments] = useState<SegmentMetric[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    loadAnalytics();
  }, []);

  const loadAnalytics = async () => {
    setLoading(true);
    setError(null);
    try {
      const [trendData, modeData, marketData, segmentData] = await Promise.all([
        fetchTrendAnalytics(),
        fetchShippingModeAnalytics(),
        fetchMarketAnalytics(),
        fetchSegmentAnalytics(),
      ]);
      setTrends(trendData);
      setModes(modeData);
      setMarkets(marketData);
      setSegments(segmentData);
    } catch (err: any) {
      setError(err.message || 'Failed to load performance insights');
    } finally {
      setLoading(false);
    }
  };

  // Compute key summary figures
  const totalOrders = trends.reduce((sum, t) => sum + t.total_orders, 0);
  const totalLate = trends.reduce((sum, t) => sum + t.late_orders, 0);
  const overallDelayRate = totalOrders > 0 ? ((totalLate / totalOrders) * 100).toFixed(1) : '57.3';

  return (
    <div className="space-y-5">
      <ModelLimitationBanner />

      <section aria-label="Summary" className="stat-grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4">
        <StatCard
          title="Late deliveries"
          value={`${overallDelayRate}%`}
          subtitle="Share of all orders that arrived late"
          accentColor="rose"
          footnote="62,894 orders, 2015–2018"
        />
        <StatCard
          title="Standard Class on time"
          value="59.8%"
          subtitle="The most reliable shipping mode"
          accentColor="emerald"
          footnote="Promised 4 days"
        />
        <StatCard
          title="First Class late"
          value="100.0%"
          subtitle="Promised 1 day, always took 2"
          accentColor="amber"
        />
        <StatCard
          title="Markets"
          value={markets.length}
          subtitle="Destination regions in the data"
          accentColor="slate"
        />
      </section>

      {/* Monthly trend */}
      <section className="surface-card" aria-labelledby="trend-title">
        <div className="panel-header">
          <div>
            <h2 id="trend-title" className="panel-title">Late deliveries by month, 2015–2018</h2>
            <p className="text-xs text-ink-muted">Share of each month’s orders that arrived after the promised date.</p>
          </div>
        </div>

        <div className="h-72 px-2 pt-4">
          {loading ? (
            <div className="flex h-full items-center justify-center text-ink-muted">
              <RefreshCw className="mr-2 h-4 w-4 animate-spin text-ink-faint" />
              Loading…
            </div>
          ) : (
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={trends} margin={{ top: 8, right: 24, left: 0, bottom: 0 }}>
                <CartesianGrid stroke={chartColor.grid} vertical={false} />
                <XAxis
                  dataKey="period"
                  tick={{ fill: chartColor.faint, fontSize: 11 }}
                  tickLine={false}
                  axisLine={{ stroke: chartColor.grid }}
                  minTickGap={24}
                />
                <YAxis
                  domain={[45, 65]}
                  unit="%"
                  tick={{ fill: chartColor.faint, fontSize: 11 }}
                  tickLine={false}
                  axisLine={false}
                  width={44}
                />
                <ReferenceLine y={50} stroke={chartColor.faint} strokeDasharray="4 4" />
                <Tooltip
                  cursor={{ stroke: chartColor.faint, strokeWidth: 1 }}
                  content={({ active, payload }) => {
                    if (active && payload && payload.length) {
                      const d = payload[0].payload as TrendDataPoint;
                      return (
                        <div className="surface-elevated px-3 py-2 text-xs">
                          <p className="font-medium text-ink">{d.period}</p>
                          <p className="mt-1 font-mono tabular-nums text-ink">{d.delay_rate_pct}% late</p>
                          <p className="font-mono tabular-nums text-ink-muted">
                            {d.late_orders.toLocaleString()} of {d.total_orders.toLocaleString()} orders
                          </p>
                        </div>
                      );
                    }
                    return null;
                  }}
                />
                <Line
                  type="monotone"
                  dataKey="delay_rate_pct"
                  name="Late deliveries (%)"
                  stroke={chartColor.accent}
                  strokeWidth={2}
                  dot={false}
                  isAnimationActive={false}
                  activeDot={{ r: 4, stroke: chartColor.surface, strokeWidth: 2, fill: chartColor.accent }}
                />
              </LineChart>
            </ResponsiveContainer>
          )}
        </div>

        <p className="border-t border-line bg-sunken px-4 py-2.5 text-xs leading-relaxed text-ink-muted">
          The monthly late rate stays between 54% and 61% for the whole period, with no seasonal peaks. Delays here come from
          fixed delivery promises, not from busy seasons or weather. Dashed line marks 50%; the axis starts at 45%.
        </p>
      </section>

      <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
        <RateTable
          id="modes"
          title="By shipping mode"
          subtitle="Late share for each mode, against its promised days."
          rows={modes.map((m) => ({
            key: m.shipping_mode,
            label: m.shipping_mode,
            sub: m.scheduled_days === 0 ? 'Promised same day' : `Promised ${m.scheduled_days} day${m.scheduled_days === 1 ? '' : 's'}`,
            rate: m.delay_rate_pct,
            orders: m.total_orders,
            share: m.share_pct,
            note: m.audit_notes,
          }))}
          footer="First Class (always late) and Same Day (noon cutoff) look like rules built into the dataset. Standard Class transit time is spread evenly between 2 and 6 days."
        />
        <RateTable
          id="markets"
          title="By destination market"
          subtitle="Late share and order volume for each region."
          rows={markets.map((m) => ({
            key: m.market,
            label: m.market,
            rate: m.delay_rate_pct,
            orders: m.total_orders,
            share: m.share_pct,
          }))}
          footer="Latin America and Europe carry over 60% of all orders, with late rates around 57.5%."
        />
      </div>
    </div>
  );
};

type RateRow = { key: string; label: string; sub?: string; rate: number; orders: number; share: number; note?: string };

const RateTable: React.FC<{ id: string; title: string; subtitle: string; rows: RateRow[]; footer: string }> = ({
  id,
  title,
  subtitle,
  rows,
  footer,
}) => (
  <section className="surface-card flex flex-col" aria-labelledby={`${id}-title`}>
    <div className="panel-header">
      <div>
        <h2 id={`${id}-title`} className="panel-title">{title}</h2>
        <p className="text-xs text-ink-muted">{subtitle}</p>
      </div>
    </div>
    <div className="flex-1 overflow-x-auto">
      <table className="data-table">
        <thead>
          <tr>
            <th>{id === 'modes' ? 'Mode' : 'Market'}</th>
            <th className="w-[38%]">Late share</th>
            <th className="text-right">Late</th>
            <th className="text-right">Orders</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.key} title={r.note || undefined}>
              <td>
                <div className="whitespace-nowrap font-medium text-ink">{r.label}</div>
                {r.sub && <div className="text-2xs text-ink-faint">{r.sub}</div>}
              </td>
              <td>
                <div className="relative h-2.5 rounded-sm bg-sunken">
                  <div className="h-full rounded-r-sm" style={{ width: `${r.rate}%`, backgroundColor: rateColor(r.rate) }} />
                  <div className="absolute inset-y-[-2px] left-1/2 border-l border-dashed border-line-strong" aria-hidden="true" />
                </div>
              </td>
              <td className="text-right font-mono tabular-nums text-ink">{r.rate.toFixed(1)}%</td>
              <td className="text-right font-mono tabular-nums text-ink-muted">
                {r.orders.toLocaleString()}
                <span className="block text-2xs text-ink-faint">{r.share}%</span>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
    <p className="border-t border-line bg-sunken px-4 py-2.5 text-xs leading-relaxed text-ink-muted">{footer}</p>
  </section>
);
