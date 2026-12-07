import React, { useEffect, useState } from 'react';
import {
  AlertTriangle,
  ArrowUpDown,
  Calendar,
  CheckCircle2,
  ChevronLeft,
  ChevronRight,
  Clock,
  Compass,
  Eye,
  Filter,
  Gauge,
  Globe,
  MapPin,
  Package,
  RefreshCw,
  Search,
  Tag,
  X,
} from 'lucide-react';
import { ModelLimitationBanner } from '../components/common/ModelLimitationBanner';
import { RiskBadge } from '../components/common/RiskBadge';
import { fetchShipmentDetail, fetchShipments } from '../services/api';
import { ShipmentDetail, ShipmentListItem } from '../types';

interface ShipmentMonitorPageProps {
  onNavigate: (tab: string, context?: any) => void;
  initialOrderId?: number | null;
}

export const ShipmentMonitorPage: React.FC<ShipmentMonitorPageProps> = ({
  onNavigate,
  initialOrderId,
}) => {
  const [shipments, setShipments] = useState<ShipmentListItem[]>([]);
  const [total, setTotal] = useState(0);
  const [page, setPage] = useState(1);
  const [pageSize, setPageSize] = useState(15);
  const [totalPages, setTotalPages] = useState(1);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  // Filters & sorting
  const [search, setSearch] = useState('');
  const [shippingMode, setShippingMode] = useState('all');
  const [market, setMarket] = useState('all');
  const [riskFilter, setRiskFilter] = useState(-1);
  const [sortBy, setSortBy] = useState('order_date');
  const [sortDir, setSortDir] = useState('desc');

  // Selected shipment detail modal
  const [selectedOrderId, setSelectedOrderId] = useState<number | null>(initialOrderId || null);
  const [detailLoading, setDetailLoading] = useState(false);
  const [detailData, setDetailData] = useState<ShipmentDetail | null>(null);

  useEffect(() => {
    loadShipments();
  }, [page, pageSize, shippingMode, market, riskFilter, sortBy, sortDir]);

  useEffect(() => {
    if (selectedOrderId) {
      loadDetail(selectedOrderId);
    }
  }, [selectedOrderId]);

  const loadShipments = async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await fetchShipments({
        page,
        pageSize,
        search: search.trim() || undefined,
        shippingMode: shippingMode !== 'all' ? shippingMode : undefined,
        market: market !== 'all' ? market : undefined,
        riskFilter: riskFilter !== -1 ? riskFilter : undefined,
        sortBy,
        sortDir,
      });
      setShipments(res.items);
      setTotal(res.total);
      setTotalPages(res.total_pages);
    } catch (err: any) {
      setError(err.message || 'Failed to load shipments');
    } finally {
      setLoading(false);
    }
  };

  const handleSearchSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    setPage(1);
    loadShipments();
  };

  const loadDetail = async (orderId: number) => {
    setDetailLoading(true);
    try {
      const data = await fetchShipmentDetail(orderId);
      setDetailData(data);
    } catch (err) {
      console.error('Failed to load shipment detail:', err);
    } finally {
      setDetailLoading(false);
    }
  };

  const toggleSort = (column: string) => {
    if (sortBy === column) {
      setSortDir(sortDir === 'asc' ? 'desc' : 'asc');
    } else {
      setSortBy(column);
      setSortDir('desc');
    }
    setPage(1);
  };

  return (
    <div className="space-y-5">
      {/* Search & Filter Header Bar */}
      <div className="surface-card p-4">
        <form onSubmit={handleSearchSubmit} className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-1 items-center gap-2 min-w-[260px] max-w-md">
            <div className="relative w-full">
              <Search className="w-4 h-4 absolute left-3 top-1/2 -translate-y-1/2 text-slate-400" />
              <input
                type="text"
                value={search}
                onChange={(e) => setSearch(e.target.value)}
                placeholder="Search by Order ID, City, or Region..."
                className="input-saas pl-9 py-2 w-full text-xs"
              />
            </div>
            <button
              type="submit"
              className="rounded-lg bg-sky-500/10 px-3 py-2 text-xs font-medium text-sky-400 border border-sky-500/20 hover:bg-sky-500/20 transition-colors"
            >
              Search
            </button>
          </div>

          <div className="flex flex-wrap items-center gap-2.5">
            {/* Mode Filter */}
            <select
              value={shippingMode}
              onChange={(e) => {
                setShippingMode(e.target.value);
                setPage(1);
              }}
              className="input-saas py-1.5 text-xs"
            >
              <option value="all">All Shipping Methods</option>
              <option value="Standard Class">Standard Class (4d)</option>
              <option value="Second Class">Second Class (2d)</option>
              <option value="First Class">First Class (1d)</option>
              <option value="Same Day">Same Day (0d)</option>
            </select>

            {/* Market Filter */}
            <select
              value={market}
              onChange={(e) => {
                setMarket(e.target.value);
                setPage(1);
              }}
              className="input-saas py-1.5 text-xs"
            >
              <option value="all">All Destination Markets</option>
              <option value="LATAM">Latin America (LATAM)</option>
              <option value="Europe">Europe</option>
              <option value="Pacific Asia">Pacific Asia</option>
              <option value="USCA">US & Canada</option>
              <option value="Africa">Africa</option>
            </select>

            {/* Outcome Filter */}
            <select
              value={riskFilter}
              onChange={(e) => {
                setRiskFilter(Number(e.target.value));
                setPage(1);
              }}
              className="input-saas py-1.5 text-xs"
            >
              <option value="-1">All Historical Outcomes</option>
              <option value="0">Met SLA (On-Time)</option>
              <option value="1">Exceeded SLA (Delayed)</option>
            </select>

            {/* Reset */}
            {(shippingMode !== 'all' || market !== 'all' || riskFilter !== -1 || search !== '') && (
              <button
                type="button"
                onClick={() => {
                  setSearch('');
                  setShippingMode('all');
                  setMarket('all');
                  setRiskFilter(-1);
                  setPage(1);
                }}
                className="text-xs text-slate-400 hover:text-white px-2 py-1 transition-colors"
              >
                Reset Filters
              </button>
            )}
          </div>
        </form>
      </div>

      {/* Main Table Surface */}
      <div className="surface-card overflow-hidden">
        <div className="px-5 py-3.5 border-b border-white/5 flex items-center justify-between">
          <div className="flex items-center gap-2">
            <span className="text-xs font-semibold text-white">
              Shipment Records
            </span>
            <span className="text-xs text-slate-400 tabular-nums">
              ({total.toLocaleString()} total found)
            </span>
          </div>

          <div className="text-xs text-slate-400 flex items-center gap-3">
            <span>Rows per page:</span>
            <select
              value={pageSize}
              onChange={(e) => {
                setPageSize(Number(e.target.value));
                setPage(1);
              }}
              className="input-saas py-1 px-2 text-xs"
            >
              <option value="15">15</option>
              <option value="25">25</option>
              <option value="50">50</option>
            </select>
          </div>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-white/5 text-slate-400 font-medium uppercase text-[10px] tracking-wider bg-white/[0.01]">
                <th
                  onClick={() => toggleSort('order_id')}
                  className="py-3 px-4 cursor-pointer hover:text-white select-none"
                >
                  <div className="flex items-center gap-1">
                    <span>Order #</span>
                    <ArrowUpDown className="w-3 h-3" />
                  </div>
                </th>
                <th
                  onClick={() => toggleSort('order_date')}
                  className="py-3 px-4 cursor-pointer hover:text-white select-none"
                >
                  <div className="flex items-center gap-1">
                    <span>Order Date</span>
                    <ArrowUpDown className="w-3 h-3" />
                  </div>
                </th>
                <th className="py-3 px-4">Shipping Method</th>
                <th className="py-3 px-4">Destination</th>
                <th
                  onClick={() => toggleSort('items_in_order')}
                  className="py-3 px-4 text-right cursor-pointer hover:text-white select-none"
                >
                  <div className="flex items-center justify-end gap-1">
                    <span>Units</span>
                    <ArrowUpDown className="w-3 h-3" />
                  </div>
                </th>
                <th
                  onClick={() => toggleSort('order_total_value')}
                  className="py-3 px-4 text-right cursor-pointer hover:text-white select-none"
                >
                  <div className="flex items-center justify-end gap-1">
                    <span>Order Value</span>
                    <ArrowUpDown className="w-3 h-3" />
                  </div>
                </th>
                <th className="py-3 px-4">Historical Outcome</th>
                <th className="py-3 px-4 text-right">Actions</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-white/5">
              {loading ? (
                <tr>
                  <td colSpan={8} className="py-12 text-center text-slate-400">
                    <div className="flex items-center justify-center gap-2">
                      <RefreshCw className="w-4 h-4 animate-spin text-sky-400" />
                      <span>Loading shipment records...</span>
                    </div>
                  </td>
                </tr>
              ) : shipments.length === 0 ? (
                <tr>
                  <td colSpan={8} className="py-12 text-center text-slate-400">
                    No shipments match the selected filter criteria.
                  </td>
                </tr>
              ) : (
                shipments.map((s) => {
                  const isLate = s.late_delivery_risk === 1;
                  return (
                    <tr key={s.order_id} className="table-row-saas">
                      <td className="py-3 px-4 font-mono font-medium text-white">
                        #{s.order_id}
                      </td>
                      <td className="py-3 px-4 text-slate-400 tabular-nums">
                        {s.order_date ? s.order_date.substring(0, 10) : '—'}
                      </td>
                      <td className="py-3 px-4">
                        <span
                          className={`inline-flex items-center px-2 py-0.5 rounded text-[11px] font-medium ${
                            s.shipping_mode === 'First Class'
                              ? 'bg-rose-500/10 text-rose-300 border border-rose-500/20'
                              : s.shipping_mode === 'Same Day'
                              ? 'bg-amber-500/10 text-amber-300 border border-amber-500/20'
                              : s.shipping_mode === 'Second Class'
                              ? 'bg-sky-500/10 text-sky-300 border border-sky-500/20'
                              : 'bg-slate-800 text-slate-300'
                          }`}
                        >
                          {s.shipping_mode}
                        </span>
                      </td>
                      <td className="py-3 px-4 text-slate-300">
                        <span className="truncate block max-w-[180px]">
                          {s.order_city ? `${s.order_city}, ` : ''}{s.market || 'Global'}
                        </span>
                      </td>
                      <td className="py-3 px-4 text-right tabular-nums text-slate-300">
                        {s.items_in_order || 1}
                      </td>
                      <td className="py-3 px-4 text-right tabular-nums font-semibold text-white">
                        ${s.order_total_value?.toFixed(2) || '0.00'}
                      </td>
                      <td className="py-3 px-4">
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
                      <td className="py-3 px-4 text-right">
                        <div className="flex items-center justify-end gap-2">
                          <button
                            onClick={() => onNavigate('assessment', { order: s })}
                            className="rounded px-2.5 py-1 text-[11px] font-medium text-sky-400 bg-sky-500/10 hover:bg-sky-500/20 transition-colors"
                          >
                            Assess Risk
                          </button>
                          <button
                            onClick={() => setSelectedOrderId(s.order_id)}
                            className="rounded p-1 text-slate-400 hover:text-white hover:bg-white/5 transition-colors"
                            title="Inspect Shipment Attributes"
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

        {/* Pagination Bar */}
        <div className="px-5 py-3.5 border-t border-white/5 flex items-center justify-between text-xs text-slate-400">
          <span>
            Page <strong className="text-white">{page}</strong> of{' '}
            <strong className="text-white">{totalPages}</strong>
          </span>

          <div className="flex items-center gap-1.5">
            <button
              onClick={() => setPage((p) => Math.max(1, p - 1))}
              disabled={page <= 1}
              className="rounded p-1.5 border border-white/10 hover:bg-white/5 disabled:opacity-30 disabled:cursor-not-allowed transition-colors"
            >
              <ChevronLeft className="w-3.5 h-3.5" />
            </button>
            <button
              onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
              disabled={page >= totalPages}
              className="rounded p-1.5 border border-white/10 hover:bg-white/5 disabled:opacity-30 disabled:cursor-not-allowed transition-colors"
            >
              <ChevronRight className="w-3.5 h-3.5" />
            </button>
          </div>
        </div>
      </div>

      {/* Shipment Detail Modal / Drawer */}
      {selectedOrderId && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 backdrop-blur-sm p-4">
          <div className="surface-card w-full max-w-2xl max-h-[85vh] overflow-y-auto p-6 relative border border-white/10 shadow-2xl">
            <button
              onClick={() => {
                setSelectedOrderId(null);
                setDetailData(null);
              }}
              className="absolute top-4 right-4 p-1.5 rounded-md text-slate-400 hover:text-white hover:bg-white/10 transition-colors"
            >
              <X className="w-4 h-4" />
            </button>

            {detailLoading ? (
              <div className="py-16 text-center text-slate-400">
                <RefreshCw className="w-5 h-5 animate-spin mx-auto text-sky-400 mb-2" />
                <span>Loading shipment record details...</span>
              </div>
            ) : detailData ? (
              <div className="space-y-5">
                <div>
                  <div className="flex items-center gap-2 mb-1">
                    <span className="text-xs uppercase font-mono tracking-wider text-slate-400">
                      Order Reference
                    </span>
                    <span className="text-xs px-2 py-0.5 rounded bg-slate-800 text-slate-300">
                      #{detailData.order_id}
                    </span>
                  </div>
                  <h3 className="text-lg font-semibold text-white">
                    {detailData.customer_city ? `${detailData.customer_city}, ` : ''}{detailData.customer_state || detailData.market}
                  </h3>
                  <p className="text-xs text-slate-400">
                    Order Date: {detailData.order_date ? detailData.order_date.substring(0, 10) : '—'}
                  </p>
                </div>

                {/* Attributes Grid */}
                <div className="grid grid-cols-2 sm:grid-cols-3 gap-3">
                  <div className="p-3 rounded-lg bg-black/30 border border-white/5">
                    <span className="text-[10px] text-slate-400 block uppercase">Shipping Method</span>
                    <span className="text-xs font-semibold text-white">{detailData.shipping_mode}</span>
                  </div>
                  <div className="p-3 rounded-lg bg-black/30 border border-white/5">
                    <span className="text-[10px] text-slate-400 block uppercase">Scheduled Window</span>
                    <span className="text-xs font-semibold text-white">{detailData.days_for_shipment_scheduled} Day(s)</span>
                  </div>
                  <div className="p-3 rounded-lg bg-black/30 border border-white/5">
                    <span className="text-[10px] text-slate-400 block uppercase">Commercial Value</span>
                    <span className="text-xs font-semibold text-white tabular-nums">${detailData.order_total_value?.toFixed(2)}</span>
                  </div>
                  <div className="p-3 rounded-lg bg-black/30 border border-white/5">
                    <span className="text-[10px] text-slate-400 block uppercase">Customer Segment</span>
                    <span className="text-xs font-semibold text-white">{detailData.customer_segment || 'Consumer'}</span>
                  </div>
                  <div className="p-3 rounded-lg bg-black/30 border border-white/5">
                    <span className="text-[10px] text-slate-400 block uppercase">Units in Order</span>
                    <span className="text-xs font-semibold text-white tabular-nums">{detailData.items_in_order || 1}</span>
                  </div>
                  <div className="p-3 rounded-lg bg-black/30 border border-white/5">
                    <span className="text-[10px] text-slate-400 block uppercase">Historical Outcome</span>
                    <span className={`text-xs font-semibold ${detailData.late_delivery_risk === 1 ? 'text-rose-400' : 'text-emerald-400'}`}>
                      {detailData.late_delivery_risk === 1 ? 'Exceeded SLA' : 'Met SLA'}
                    </span>
                  </div>
                </div>

                {detailData.model_prediction && (
                  <div className="p-3 rounded-lg bg-black/30 border border-white/5 text-xs">
                    <div className="flex items-center justify-between gap-3">
                      <span className="text-slate-400">Predicted delay probability</span>
                      <RiskBadge
                        category={detailData.model_prediction.risk_category}
                        probability={detailData.model_prediction.predicted_probability}
                        showProbability
                        size="sm"
                      />
                    </div>
                  </div>
                )}

                {/* Action button */}
                <div className="pt-3 border-t border-white/5 flex flex-wrap items-center justify-end gap-2">
                  <button
                    onClick={() => onNavigate('assistant', { orderId: detailData.order_id })}
                    className="rounded-lg bg-white/5 px-4 py-2 text-xs font-semibold text-slate-200 border border-white/10 hover:bg-white/10 transition-colors"
                  >
                    Ask the assistant
                  </button>
                  <button
                    onClick={() => {
                      setSelectedOrderId(null);
                      onNavigate('assessment', { order: detailData });
                    }}
                    className="rounded-lg bg-sky-500/10 px-4 py-2 text-xs font-semibold text-sky-400 border border-sky-500/20 hover:bg-sky-500/20 transition-colors"
                  >
                    Evaluate Risk in Workspace &rarr;
                  </button>
                </div>
              </div>
            ) : (
              <p className="text-xs text-rose-400">Failed to load shipment details.</p>
            )}
          </div>
        </div>
      )}
    </div>
  );
};

