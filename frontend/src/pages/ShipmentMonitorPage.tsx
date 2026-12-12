import React, { useEffect, useState } from 'react';
import { ArrowDown, ArrowUp, ArrowUpDown, Check, ChevronLeft, ChevronRight, RefreshCw, Search, X } from 'lucide-react';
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

  const closeDetail = () => {
    setSelectedOrderId(null);
    setDetailData(null);
  };

  useEffect(() => {
    if (!selectedOrderId) return;
    const onKey = (e: KeyboardEvent) => e.key === 'Escape' && closeDetail();
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [selectedOrderId]);

  const filtersActive = shippingMode !== 'all' || market !== 'all' || riskFilter !== -1 || search !== '';

  return (
    <div className="space-y-5">
      <section className="surface-card overflow-hidden" aria-label="Shipments">
        {/* Toolbar */}
        <form onSubmit={handleSearchSubmit} className="flex flex-wrap items-center gap-2 border-b border-line px-4 py-3">
          <label className="relative min-w-[220px] flex-1 sm:max-w-xs">
            <span className="sr-only">Search orders</span>
            <Search className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-ink-faint" />
            <input
              type="search"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Order ID, city or region"
              className="input-saas w-full pl-8"
            />
          </label>
          <button type="submit" className="btn btn-secondary">
            Search
          </button>

          <div className="mx-1 hidden h-5 w-px bg-line sm:block" aria-hidden="true" />

          <label>
            <span className="sr-only">Shipping mode</span>
            <select
              value={shippingMode}
              onChange={(e) => {
                setShippingMode(e.target.value);
                setPage(1);
              }}
              className="input-saas"
            >
              <option value="all">All modes</option>
              <option value="Standard Class">Standard Class</option>
              <option value="Second Class">Second Class</option>
              <option value="First Class">First Class</option>
              <option value="Same Day">Same Day</option>
            </select>
          </label>
          <label>
            <span className="sr-only">Market</span>
            <select
              value={market}
              onChange={(e) => {
                setMarket(e.target.value);
                setPage(1);
              }}
              className="input-saas"
            >
              <option value="all">All markets</option>
              <option value="LATAM">Latin America</option>
              <option value="Europe">Europe</option>
              <option value="Pacific Asia">Pacific Asia</option>
              <option value="USCA">US and Canada</option>
              <option value="Africa">Africa</option>
            </select>
          </label>
          <label>
            <span className="sr-only">Outcome</span>
            <select
              value={riskFilter}
              onChange={(e) => {
                setRiskFilter(Number(e.target.value));
                setPage(1);
              }}
              className="input-saas"
            >
              <option value="-1">Any outcome</option>
              <option value="0">On time</option>
              <option value="1">Late</option>
            </select>
          </label>
          {filtersActive && (
            <button
              type="button"
              onClick={() => {
                setSearch('');
                setShippingMode('all');
                setMarket('all');
                setRiskFilter(-1);
                setPage(1);
              }}
              className="btn btn-ghost btn-sm"
            >
              <X className="h-3.5 w-3.5" /> Clear
            </button>
          )}
          <span className="ml-auto font-mono text-xs text-ink-muted tabular-nums">{total.toLocaleString()} orders</span>
        </form>

        {error && (
          <p role="alert" className="border-b border-line bg-risk-critical/5 px-4 py-2 text-xs text-risk-critical">
            Could not load shipments: {error}
          </p>
        )}

        <div className="overflow-x-auto">
          <table className="data-table">
            <thead>
              <tr>
                <SortHeader column="order_id" label="Order" sortBy={sortBy} sortDir={sortDir} onSort={toggleSort} />
                <SortHeader column="order_date" label="Placed" sortBy={sortBy} sortDir={sortDir} onSort={toggleSort} />
                <th>Mode</th>
                <th>Destination</th>
                <SortHeader column="items_in_order" label="Units" align="right" sortBy={sortBy} sortDir={sortDir} onSort={toggleSort} />
                <SortHeader column="order_total_value" label="Value" align="right" sortBy={sortBy} sortDir={sortDir} onSort={toggleSort} />
                <th>Actual outcome</th>
                <th className="text-right"><span className="sr-only">Actions</span></th>
              </tr>
            </thead>
            <tbody>
              {loading ? (
                <tr>
                  <td colSpan={8} className="py-12 text-center text-ink-muted">
                    <RefreshCw className="mr-2 inline h-4 w-4 animate-spin text-ink-faint" />
                    Loading orders…
                  </td>
                </tr>
              ) : shipments.length === 0 ? (
                <tr>
                  <td colSpan={8} className="py-12 text-center text-ink-muted">
                    No orders match these filters.
                  </td>
                </tr>
              ) : (
                shipments.map((s) => {
                  const isLate = s.late_delivery_risk === 1;
                  return (
                    <tr key={s.order_id} className="table-row-saas">
                      <td>
                        <button
                          type="button"
                          onClick={() => setSelectedOrderId(s.order_id)}
                          className="font-mono font-medium text-ink hover:text-accent hover:underline"
                        >
                          {s.order_id}
                        </button>
                      </td>
                      <td className="whitespace-nowrap font-mono text-xs text-ink-muted tabular-nums">
                        {s.order_date ? s.order_date.substring(0, 10) : '—'}
                      </td>
                      <td className="whitespace-nowrap text-ink">{s.shipping_mode}</td>
                      <td className="max-w-[220px] truncate text-ink-muted">
                        {s.order_city ? `${s.order_city}, ` : ''}
                        {s.market || '—'}
                      </td>
                      <td className="text-right font-mono tabular-nums text-ink-muted">{s.items_in_order || 1}</td>
                      <td className="text-right font-mono tabular-nums text-ink">${s.order_total_value?.toFixed(2) || '0.00'}</td>
                      <td>
                        <span className={`inline-flex items-center gap-1 whitespace-nowrap text-xs ${isLate ? 'text-risk-critical' : 'text-risk-low'}`}>
                          {isLate ? <X className="h-3.5 w-3.5" /> : <Check className="h-3.5 w-3.5" />}
                          {isLate ? 'Late' : 'On time'}
                        </span>
                      </td>
                      <td className="whitespace-nowrap text-right">
                        <button type="button" onClick={() => onNavigate('assessment', { order: s })} className="btn btn-ghost btn-sm">
                          Re-score
                        </button>
                        <button
                          type="button"
                          onClick={() => setSelectedOrderId(s.order_id)}
                          className="btn btn-ghost btn-sm"
                          aria-label={`Details for order ${s.order_id}`}
                        >
                          Details
                        </button>
                      </td>
                    </tr>
                  );
                })
              )}
            </tbody>
          </table>
        </div>

        {/* Pagination */}
        <div className="flex flex-wrap items-center justify-between gap-3 border-t border-line px-4 py-2.5 text-xs text-ink-muted">
          <label className="flex items-center gap-2">
            Rows
            <select
              value={pageSize}
              onChange={(e) => {
                setPageSize(Number(e.target.value));
                setPage(1);
              }}
              className="input-saas px-2 py-1"
            >
              <option value="15">15</option>
              <option value="25">25</option>
              <option value="50">50</option>
            </select>
          </label>
          <div className="flex items-center gap-2">
            <span className="font-mono tabular-nums">
              Page {page} of {totalPages}
            </span>
            <button
              type="button"
              onClick={() => setPage((p) => Math.max(1, p - 1))}
              disabled={page <= 1}
              className="btn btn-secondary btn-sm"
              aria-label="Previous page"
            >
              <ChevronLeft className="h-3.5 w-3.5" />
            </button>
            <button
              type="button"
              onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
              disabled={page >= totalPages}
              className="btn btn-secondary btn-sm"
              aria-label="Next page"
            >
              <ChevronRight className="h-3.5 w-3.5" />
            </button>
          </div>
        </div>
      </section>

      {/* Order detail drawer */}
      {selectedOrderId && (
        <div className="fixed inset-0 z-50 flex justify-end bg-ink/30" onClick={closeDetail}>
          <aside
            role="dialog"
            aria-modal="true"
            aria-labelledby="detail-title"
            onClick={(e) => e.stopPropagation()}
            className="flex h-full w-full max-w-md flex-col border-l border-line bg-surface shadow-overlay"
          >
            <div className="flex h-14 shrink-0 items-center justify-between border-b border-line px-4">
              <div>
                <p className="eyebrow">Order</p>
                <h2 id="detail-title" className="font-mono text-[15px] font-medium text-ink">
                  {selectedOrderId}
                </h2>
              </div>
              <button type="button" onClick={closeDetail} className="btn btn-ghost btn-sm" aria-label="Close">
                <X className="h-4 w-4" />
              </button>
            </div>

            <div className="flex-1 overflow-y-auto">
              {detailLoading ? (
                <div className="py-16 text-center text-ink-muted">
                  <RefreshCw className="mx-auto mb-2 h-4 w-4 animate-spin text-ink-faint" />
                  Loading order…
                </div>
              ) : detailData ? (
                <>
                  <div className="border-b border-line px-4 py-4">
                    <p className="text-[15px] font-semibold text-ink">
                      {detailData.customer_city ? `${detailData.customer_city}, ` : ''}
                      {detailData.customer_state || detailData.market}
                    </p>
                    <p className="mt-0.5 text-xs text-ink-muted">
                      Placed {detailData.order_date ? detailData.order_date.substring(0, 10) : '—'}
                    </p>
                    {detailData.model_prediction && (
                      <div className="mt-3 flex items-center justify-between rounded border border-line bg-sunken px-3 py-2 text-xs">
                        <span className="text-ink-muted">Predicted risk</span>
                        <RiskBadge
                          category={detailData.model_prediction.risk_category}
                          probability={detailData.model_prediction.predicted_probability}
                          showProbability
                        />
                      </div>
                    )}
                  </div>

                  <dl className="divide-y divide-line text-[13px]">
                    {[
                      ['Shipping mode', detailData.shipping_mode],
                      [
                        'Promised',
                        `${detailData.days_for_shipment_scheduled} day${detailData.days_for_shipment_scheduled === 1 ? '' : 's'}`,
                      ],
                      ['Order value', `$${detailData.order_total_value?.toFixed(2)}`],
                      ['Customer segment', detailData.customer_segment || 'Consumer'],
                      ['Units', String(detailData.items_in_order || 1)],
                    ].map(([k, v]) => (
                      <div key={k} className="flex items-center justify-between px-4 py-2.5">
                        <dt className="text-ink-muted">{k}</dt>
                        <dd className="font-medium text-ink">{v}</dd>
                      </div>
                    ))}
                    <div className="flex items-center justify-between px-4 py-2.5">
                      <dt className="text-ink-muted">Actual outcome</dt>
                      <dd className={`font-medium ${detailData.late_delivery_risk === 1 ? 'text-risk-critical' : 'text-risk-low'}`}>
                        {detailData.late_delivery_risk === 1 ? 'Late' : 'On time'}
                      </dd>
                    </div>
                  </dl>
                </>
              ) : (
                <p className="px-4 py-6 text-xs text-risk-critical">Could not load this order.</p>
              )}
            </div>

            {detailData && (
              <div className="flex shrink-0 justify-end gap-2 border-t border-line bg-sunken px-4 py-3">
                <button
                  type="button"
                  onClick={() => onNavigate('assistant', { orderId: detailData.order_id })}
                  className="btn btn-secondary"
                >
                  Ask the assistant
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setSelectedOrderId(null);
                    onNavigate('assessment', { order: detailData });
                  }}
                  className="btn btn-primary"
                >
                  Re-score this order
                </button>
              </div>
            )}
          </aside>
        </div>
      )}
    </div>
  );
};

const SortHeader: React.FC<{
  column: string;
  label: string;
  align?: 'right';
  sortBy: string;
  sortDir: string;
  onSort: (column: string) => void;
}> = ({ column, label, align, sortBy, sortDir, onSort }) => {
  const active = sortBy === column;
  const Icon = !active ? ArrowUpDown : sortDir === 'asc' ? ArrowUp : ArrowDown;
  return (
    <th className={align === 'right' ? 'text-right' : ''} aria-sort={active ? (sortDir === 'asc' ? 'ascending' : 'descending') : 'none'}>
      <button
        type="button"
        onClick={() => onSort(column)}
        className={`inline-flex items-center gap-1 uppercase hover:text-ink ${active ? 'text-ink' : ''}`}
      >
        {label}
        <Icon className="h-3 w-3" />
      </button>
    </th>
  );
};
