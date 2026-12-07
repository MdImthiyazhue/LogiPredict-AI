import {
  BatchPredictionResponse,
  CopilotEvent,
  DashboardSummary,
  HealthStatus,
  KnowledgeDocument,
  KnowledgeSearchHit,
  KnowledgeStatus,
  MarketMetric,
  ModeMetric,
  ModelPerformanceReport,
  PredictionInput,
  PredictionResponse,
  RecommendationsResponse,
  SegmentMetric,
  ShipmentDetail,
  ShipmentListResponse,
  TrendDataPoint,
} from '../types';

const API_BASE = '/api';

export async function fetchHealth(): Promise<HealthStatus> {
  const res = await fetch(`${API_BASE}/health`);
  if (!res.ok) throw new Error(`Health check failed: ${res.statusText}`);
  return res.json();
}

export async function fetchDashboardSummary(): Promise<DashboardSummary> {
  const res = await fetch(`${API_BASE}/dashboard/summary`);
  if (!res.ok) throw new Error(`Failed to fetch dashboard summary: ${res.statusText}`);
  return res.json();
}

export async function fetchShipments(params: {
  page?: number;
  pageSize?: number;
  search?: string;
  shippingMode?: string;
  riskFilter?: number;
  market?: string;
  customerSegment?: string;
  minProbability?: number;
  sortBy?: string;
  sortDir?: string;
}): Promise<ShipmentListResponse> {
  const searchParams = new URLSearchParams();
  if (params.page) searchParams.set('page', params.page.toString());
  if (params.pageSize) searchParams.set('page_size', params.pageSize.toString());
  if (params.search) searchParams.set('search', params.search);
  if (params.shippingMode && params.shippingMode !== 'all') searchParams.set('shipping_mode', params.shippingMode);
  if (params.riskFilter !== undefined && params.riskFilter !== -1) searchParams.set('risk_filter', params.riskFilter.toString());
  if (params.market && params.market !== 'all') searchParams.set('market', params.market);
  if (params.customerSegment && params.customerSegment !== 'all') searchParams.set('customer_segment', params.customerSegment);
  if (params.minProbability !== undefined) searchParams.set('min_probability', params.minProbability.toString());
  if (params.sortBy) searchParams.set('sort_by', params.sortBy);
  if (params.sortDir) searchParams.set('sort_dir', params.sortDir);

  const res = await fetch(`${API_BASE}/shipments?${searchParams.toString()}`);
  if (!res.ok) throw new Error(`Failed to fetch shipments: ${res.statusText}`);
  return res.json();
}

export async function fetchShipmentDetail(orderId: number): Promise<ShipmentDetail> {
  const res = await fetch(`${API_BASE}/shipments/${orderId}`);
  if (!res.ok) throw new Error(`Failed to fetch shipment detail: ${res.statusText}`);
  return res.json();
}

export async function predictSingle(payload: PredictionInput): Promise<PredictionResponse> {
  const res = await fetch(`${API_BASE}/predict`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || 'Prediction failed');
  }
  return res.json();
}

export async function predictBatch(file: File): Promise<BatchPredictionResponse> {
  const formData = new FormData();
  formData.append('file', file);

  const res = await fetch(`${API_BASE}/predict/batch`, {
    method: 'POST',
    body: formData,
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || 'Batch scoring failed');
  }
  return res.json();
}

export async function fetchPredictionHistory(page = 1, pageSize = 20): Promise<{
  items: any[];
  total: number;
  page: number;
  page_size: number;
  total_pages: number;
}> {
  const res = await fetch(`${API_BASE}/predictions/history?page=${page}&page_size=${pageSize}`);
  if (!res.ok) throw new Error(`Failed to fetch prediction history: ${res.statusText}`);
  return res.json();
}

export async function fetchRecommendations(limit = 25): Promise<RecommendationsResponse> {
  const res = await fetch(`${API_BASE}/recommendations?limit=${limit}`);
  if (!res.ok) throw new Error(`Failed to fetch recommendations: ${res.statusText}`);
  return res.json();
}

export async function fetchTrendAnalytics(): Promise<TrendDataPoint[]> {
  const res = await fetch(`${API_BASE}/analytics/trends`);
  if (!res.ok) throw new Error(`Failed to fetch trend analytics: ${res.statusText}`);
  return res.json();
}

export async function fetchShippingModeAnalytics(): Promise<ModeMetric[]> {
  const res = await fetch(`${API_BASE}/analytics/shipping-modes`);
  if (!res.ok) throw new Error(`Failed to fetch mode analytics: ${res.statusText}`);
  return res.json();
}

export async function fetchMarketAnalytics(): Promise<MarketMetric[]> {
  const res = await fetch(`${API_BASE}/analytics/markets`);
  if (!res.ok) throw new Error(`Failed to fetch market analytics: ${res.statusText}`);
  return res.json();
}

export async function fetchSegmentAnalytics(): Promise<SegmentMetric[]> {
  const res = await fetch(`${API_BASE}/analytics/segments`);
  if (!res.ok) throw new Error(`Failed to fetch segment analytics: ${res.statusText}`);
  return res.json();
}

export async function fetchModelInfo(): Promise<any> {
  const res = await fetch(`${API_BASE}/model/info`);
  if (!res.ok) throw new Error(`Failed to fetch model info: ${res.statusText}`);
  return res.json();
}

export async function fetchModelPerformance(): Promise<ModelPerformanceReport> {
  const res = await fetch(`${API_BASE}/model/performance`);
  if (!res.ok) throw new Error(`Failed to fetch model performance report: ${res.statusText}`);
  return res.json();
}

async function errorMessage(res: Response, fallback: string): Promise<string> {
  const body = await res.json().catch(() => null);
  return typeof body?.detail === 'string' ? body.detail : fallback;
}

/** Ask the copilot and receive its progress, text and final answer as they are produced. */
export async function streamCopilot(
  payload: {
    message: string;
    history: Array<{ role: string; content: string }>;
    context_order_id?: number | null;
  },
  onEvent: (event: CopilotEvent) => void,
  signal: AbortSignal
): Promise<void> {
  const res = await fetch(`${API_BASE}/copilot/stream`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
    signal,
  });
  if (!res.ok || !res.body) throw new Error(await errorMessage(res, 'The assistant is not reachable.'));

  const reader = res.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = '';
  let finished = false;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += value;
    const frames = buffer.split('\n\n');
    buffer = frames.pop() ?? '';
    for (const frame of frames) {
      if (!frame.startsWith('data: ')) continue;
      const event: CopilotEvent = JSON.parse(frame.slice(6));
      if (event.type === 'error') throw new Error(event.message);
      if (event.type === 'final') finished = true;
      onEvent(event);
    }
  }
  if (!finished) throw new Error('The connection closed before the answer was complete.');
}

export async function fetchKnowledgeStatus(): Promise<KnowledgeStatus> {
  const res = await fetch(`${API_BASE}/knowledge/status`);
  if (!res.ok) throw new Error(await errorMessage(res, 'Failed to load the knowledge base status.'));
  return res.json();
}

export async function fetchKnowledgeDocuments(): Promise<KnowledgeDocument[]> {
  const res = await fetch(`${API_BASE}/knowledge/documents`);
  if (!res.ok) throw new Error(await errorMessage(res, 'Failed to load the documents.'));
  return res.json();
}

export async function searchKnowledge(query: string): Promise<KnowledgeSearchHit[]> {
  const res = await fetch(`${API_BASE}/knowledge/search?${new URLSearchParams({ q: query, k: '5' })}`);
  if (!res.ok) throw new Error(await errorMessage(res, 'Search failed.'));
  return res.json();
}

export async function uploadKnowledgeDocument(file: File): Promise<KnowledgeDocument> {
  const formData = new FormData();
  formData.append('file', file);
  const res = await fetch(`${API_BASE}/knowledge/documents`, { method: 'POST', body: formData });
  if (!res.ok) throw new Error(await errorMessage(res, 'Upload failed.'));
  return res.json();
}

export async function deleteKnowledgeDocument(name: string): Promise<void> {
  const res = await fetch(`${API_BASE}/knowledge/documents/${encodeURIComponent(name)}`, { method: 'DELETE' });
  if (!res.ok) throw new Error(await errorMessage(res, 'Delete failed.'));
}
