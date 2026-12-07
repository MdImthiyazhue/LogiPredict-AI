export type RiskCategory = 'Low Risk' | 'Moderate Risk' | 'High Risk' | 'Critical Risk';

export interface HealthStatus {
  status: 'healthy' | 'degraded';
  app_name: string;
  version: string;
  database: {
    status: string;
    engine: 'sqlite' | 'postgresql' | null;
    host: string | null;
    port: number | null;
    name: string | null;
    shipments: number;
  };
  model: {
    status: string;
    champion: string;
    iterations: number;
    depth: number;
    test_roc_auc: number;
  };
  copilot: CopilotStatus;
  knowledge_base: KnowledgeStatus;
}

export interface CopilotStatus {
  mode: 'llm' | 'offline';
  provider: string;
  label: string;
  model: string | null;
  reason: string;
}

export interface KnowledgeStatus {
  ready: boolean;
  chunks: number;
  retrieval: string;
  embedding_model: string;
  reranker_model: string | null;
  error: string | null;
}

export interface KnowledgeDocument {
  source: string;
  title: string;
  chunks: number;
  characters: number;
  uploaded: boolean;
}

export interface KnowledgeSearchHit {
  source: string;
  title: string;
  section: string;
  text: string;
  score: number;
  similarity: number | null;
}

export interface DashboardSummary {
  total_shipments: number;
  total_delayed: number;
  total_ontime: number;
  historical_late_rate_pct: number;
  total_revenue_usd: number;
  average_order_value_usd: number;
  average_profit_margin_pct: number;
  shipping_mode_distribution: Record<string, number>;
  risk_category_distribution: Record<string, number>;
  value_at_risk_usd: number;
  market_distribution: Record<string, number>;
  recent_shipments: Array<{
    order_id: number;
    order_date: string;
    shipping_mode: string;
    market: string;
    order_total_value: number;
    late_delivery_risk: number;
    customer_segment: string;
  }>;
  dataset_scope_note: string;
}

export interface ShipmentListItem {
  order_id: number;
  order_date: string;
  shipping_mode: string;
  days_for_shipment_scheduled: number;
  items_in_order: number;
  total_quantity: number;
  order_total_value: number;
  customer_segment?: string;
  market?: string;
  order_region?: string;
  order_country?: string;
  order_city?: string;
  late_delivery_risk: number;
  predicted_probability?: number | null;
  risk_category?: RiskCategory | null;
}

export interface ShipmentListResponse {
  items: ShipmentListItem[];
  total: number;
  page: number;
  page_size: number;
  total_pages: number;
}

export interface FeatureContribution {
  feature: string;
  feature_label: string;
  feature_value: any;
  contribution: number;
  direction: 'increases_risk' | 'decreases_risk';
  percentage_influence: number;
  description: string;
}

export interface ShipmentDetail {
  order_id: number;
  order_date: string;
  late_delivery_risk: number;
  shipping_mode: string;
  days_for_shipment_scheduled: number;
  items_in_order: number;
  total_quantity: number;
  order_total_value: number;
  gross_order_value: number;
  total_discount?: number;
  average_item_price?: number;
  average_discount_rate?: number;
  total_order_profit?: number;
  unique_categories?: number;
  unique_departments?: number;
  unique_products?: number;
  order_year?: number;
  order_month?: number;
  order_quarter?: number;
  order_day?: number;
  order_dayofweek?: number;
  order_hour?: number;
  is_weekend?: number;
  order_time_of_day?: string;
  is_expedited_shipping?: number;
  is_multi_item_order?: number;
  average_quantity_per_item?: number;
  effective_discount_ratio?: number;
  order_profit_margin?: number;
  is_domestic_destination?: number;
  is_same_state?: number;
  customer_country?: string;
  customer_state?: string;
  customer_city?: string;
  customer_zipcode?: string;
  customer_segment?: string;
  market?: string;
  order_region?: string;
  order_country?: string;
  order_state?: string;
  order_city?: string;
  type?: string;
  latitude?: number;
  longitude?: number;
  model_prediction?: {
    predicted_probability: number;
    predicted_class: number;
    risk_category: RiskCategory;
    decision_threshold: number;
    top_features: FeatureContribution[];
    historical_match: boolean;
  };
}

export interface PredictionInput {
  order_id?: number;
  shipping_mode: string;
  days_for_shipment_scheduled?: number;
  order_total_value: number;
  gross_order_value?: number;
  total_discount?: number;
  total_quantity: number;
  items_in_order?: number;
  average_item_price?: number;
  average_discount_rate?: number;
  total_order_profit?: number;
  order_profit_margin?: number;
  order_hour: number;
  order_time_of_day?: string;
  customer_segment: string;
  market: string;
  order_region?: string;
  order_country?: string;
  order_city?: string;
  customer_country?: string;
  customer_state?: string;
  customer_city?: string;
  customer_zipcode?: string;
  type?: string;
  is_weekend?: number;
  save_to_history?: boolean;
}

export interface PredictionResponse {
  prediction_id: string;
  order_id?: number;
  predicted_class: number;
  predicted_probability: number;
  risk_category: RiskCategory;
  decision_threshold: number;
  base_value_log_odds: number;
  base_value_probability: number;
  explanation_summary: string;
  feature_contributions: FeatureContribution[];
  model_name: string;
  model_limitation_notice: string;
}

export interface BatchPredictionRow {
  row_index: number;
  order_id?: number;
  shipping_mode: string;
  predicted_probability?: number;
  predicted_class?: number;
  risk_category?: RiskCategory;
  status: 'success' | 'error';
  error_message?: string;
}

export interface BatchPredictionResponse {
  batch_id: string;
  total_rows: number;
  valid_rows: number;
  invalid_rows: number;
  risk_distribution: Record<string, number>;
  mean_delay_probability: number;
  results: BatchPredictionRow[];
  model_name: string;
}

export interface TrendDataPoint {
  period: string;
  year: number;
  month: number;
  total_orders: number;
  late_orders: number;
  delay_rate_pct: number;
  revenue_usd: number;
}

export interface ModeMetric {
  shipping_mode: string;
  scheduled_days: number;
  total_orders: number;
  late_orders: number;
  delay_rate_pct: number;
  share_pct: number;
  average_order_value: number;
  within_subgroup_auc?: number | null;
  audit_notes: string;
}

export interface MarketMetric {
  market: string;
  total_orders: number;
  late_orders: number;
  delay_rate_pct: number;
  total_revenue_usd: number;
  share_pct: number;
}

export interface SegmentMetric {
  customer_segment: string;
  total_orders: number;
  late_orders: number;
  delay_rate_pct: number;
  total_revenue_usd: number;
  share_pct: number;
}

export interface ModelPerformanceReport {
  model_name: string;
  algorithm: string;
  status: string;
  test_metrics: Record<string, any>;
  subgroup_metrics: Array<{
    dimension: string;
    value: string;
    sample_size: number;
    prevalence_pct: number;
    accuracy: number;
    precision: number;
    recall: number;
    roc_auc?: number | null;
    brier: number;
  }>;
  confusion_matrix: Record<string, any>;
  roc_curve_points: Array<{ fpr: number; tpr: number }>;
  pr_curve_points: Array<{ recall: number; precision: number }>;
  calibration_curve_points: Array<{ mean_predicted_value: number; fraction_of_positives: number }>;
  key_audit_findings: string[];
}

export interface DataReference {
  number: number;
  title: string;
  source_type: 'document' | 'database' | 'shipment' | 'prediction';
  content: string;
  link?: string | null;
}

export interface AgentStep {
  tool: string;
  label: string;
  args: Record<string, unknown>;
  ok: boolean;
  sources: number;
  sql?: string | null;
  duration_ms: number;
}

export interface ChatResponse {
  reply: string;
  query_executed?: string | null;
  data_references: DataReference[];
  steps: AgentStep[];
  suggested_followups: string[];
  mode: 'llm_agent' | 'offline' | 'offline_fallback';
  model?: string | null;
  notice?: string | null;
  disclaimer: string;
}

export type CopilotEvent =
  | { type: 'tool_start'; id: string; name: string; label: string; args: Record<string, unknown> }
  | { type: 'tool_end'; id: string; ok: boolean; sources: number }
  | { type: 'token'; text: string }
  | { type: 'reset' }
  | { type: 'final'; response: ChatResponse }
  | { type: 'error'; message: string };

export interface ChatMessage {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  response?: ChatResponse;
}

export interface RecommendationItem {
  id: string;
  priority: 'Critical' | 'High' | 'Preventive' | 'General';
  title: string;
  category: string;
  shipment_id?: number | null;
  evidence: string;
  suggested_action: string;
  impact_scope: 'Single Order' | 'Lane' | 'Policy';
  details?: Record<string, any>;
}

export interface RecommendationsResponse {
  total_recommendations: number;
  critical_count: number;
  high_count: number;
  preventive_count: number;
  general_count: number;
  recommendations: RecommendationItem[];
  disclaimer: string;
}

export interface AppSettings {
  decisionThreshold: number;
  showHistoricalBadges: boolean;
}
