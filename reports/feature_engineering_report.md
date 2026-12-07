# LogiPredict AI — Pre-Delivery Feature Engineering Report

**Pipeline Stage:** Phase 2.3 Feature Engineering & Taxonomy Classification  
**Guiding Principle:** STRICT PRE-DELIVERY PREDICTOR ELIGIBILITY (Zero Target Leakage)  
**Status:** Completed Successfully  

---

## 1. Feature Engineering Overview

All engineered features are strictly computable at order placement before warehouse dispatch or transit execution occurs. No post-dispatch timestamps or durations were utilized.

| Feature Group | Features Added / Included | Engineering Description |
| :--- | :--- | :--- |
| **Temporal Features** | `order_year`, `order_month`, `order_quarter`, `order_day`, `order_dayofweek`, `order_hour`, `is_weekend`, `order_time_of_day` | Extracted from `order_date` to capture annual seasonality, weekly cycles, and diurnal ordering surges. |
| **Shipping SLA Features** | `days_for_shipment_scheduled`, `shipping_mode`, `is_expedited_shipping` | Captures promised delivery windows (0, 1, 2, 4 days) and expedited carrier tiers (First Class / Same Day). |
| **Commercial Basket Features** | `items_in_order`, `total_quantity`, `order_total_value`, `gross_order_value`, `total_discount`, `average_item_price`, `average_discount_rate`, `total_order_profit`, `unique_categories`, `unique_departments`, `unique_products` | Summarizes parcel scale, multi-SKU diversity, and pricing complexity. |
| **Derived Commercial Ratios** | `average_quantity_per_item`, `effective_discount_ratio`, `order_profit_margin`, `is_multi_item_order` | Relative item bulkiness, promotional depth, and margin efficiency. |
| **Geographical Features** | `customer_country`, `customer_state`, `customer_city`, `customer_zipcode`, `order_region`, `order_country`, `order_state`, `order_city`, `market`, `latitude`, `longitude`, `is_domestic_destination`, `is_same_state` | Origin billing vs. destination delivery territory. *Note: `latitude` and `longitude` are verified origin store coordinates.* |

---

## 2. Definitive Feature Taxonomy & Modeling Roles

```
TOTAL ORDER-LEVEL ATTRIBUTES (44 Columns)
 ├── Target Variable (1): late_delivery_risk
 ├── Intermediate Identifier (1): order_id (Preserved for validation/traceability; EXCLUDED from ML)
 ├── Numerical Predictors (28): days_for_shipment_scheduled, items_in_order, order_total_value, ...
 ├── Low-Cardinality Categoricals (6): shipping_mode, customer_segment, market, type, ...
 └── High-Cardinality Categoricals (7): order_region, order_country, order_state, order_city, ...
```

### Detailed Taxonomy Breakdown:

1. **Target Variable**:
   - `late_delivery_risk` (Binary: 1 = Late, 0 = On-time / Early).
2. **Intermediate Traceability Identifier**:
   - `order_id` (Preserved for auditability, joins, and validation; strictly excluded from feature matrix).
3. **Low-Cardinality Categoricals (One-Hot Encoded in Phase 3)**:
   - `shipping_mode` (4 levels)
   - `customer_segment` (3 levels)
   - `market` (5 levels)
   - `type` (4 levels)
   - `order_time_of_day` (4 levels)
   - `customer_country` (2 levels)
4. **High-Cardinality Categoricals (Target / Frequency Encoded in Phase 3)**:
   - `order_region` (23 global zones)
   - `order_country` (164 countries)
   - `order_state` (1,089 states)
   - `order_city` (3,597 cities)
   - `customer_state` (46 states)
   - `customer_city` (563 cities)
   - `customer_zipcode` (995 postal codes)

---

## 3. Categorical Encoding Governance & Anti-Leakage Safeguard

A modular `CategoricalFeatureTransformer` has been implemented:
- **Strict Fitting Rule**: Encoders (Frequency & Smoothed Target Encodings) learn summary statistics **exclusively from the chronological training set**.
- **No Test/Validation Leakage**: Target statistics from validation or test data are never seen by the encoder during training.
- **Raw Feature Retention**: Cleaned raw categorical strings are preserved in the feature datasets (`train.csv`, `validation.csv`, `test.csv`) so that downstream Phase 3 model pipelines (e.g. CatBoost/LightGBM native categorical handling or scikit-learn pipelines) have full flexibility.
