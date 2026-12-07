# LogiPredict AI — Data Cleaning Audit Report (Phase 2.1)

**Pipeline Version:** 1.0.0  
**Status:** Completed Successfully  
**Source Dataset:** `data/raw/DataCoSupplyChainDataset.csv`  
**Output Dataset:** `data/processed/cleaned_shipments.csv`  

---

## 1. Executive Summary & Processing Metrics

| Metric | Raw Value | Cleaned Value | Delta / Impact |
| :--- | :--- | :--- | :--- |
| **Row Count** | 180,519 | 172,762 | -7,757 (-4.30%) |
| **Column Count** | 53 | 32 | -21 columns pruned |
| **Canceled Records Removed** | — | 7,754 | Non-fulfilled orders excluded |
| **Invalid Records Removed** | — | 3 | Corrupted address records purged |
| **Missing Values Remaining** | 336,209 | **0** | **100% Complete (0 missing values)** |
| **Target Variable** | `Late_delivery_risk` | `late_delivery_risk` | Binary validated (0, 1) |

---

## 2. Records Filtered & Delivery Outcome Validation

Orders with unfulfilled or invalid transit outcomes were removed to ensure the model trains strictly on completed shipments:

1. **Canceled and Fraudulent Shipments**:
   - Total removed: **7,754 records** (consisting of 3,692 `CANCELED` and 4,062 `SUSPECTED_FRAUD` order statuses, matching 7,754 `Shipping canceled` delivery statuses).
   - *Rationale*: These orders were canceled prior to fulfillment or withheld for security review. They never underwent physical delivery transit and thus have no valid delay outcome.
2. **Corrupted Address Records**:
   - Total removed: **3 records** (Row indices 35704, 46440, 82511).
   - *Rationale*: Malformed address entries where `Customer Zipcode` was null while `Customer State` contained numeric postal codes (`95758`, `91732`) and `Customer City` contained `'CA'`. Purging these 3 corrupted rows eliminates all remaining nulls.

### Target Class Distribution (Post-Cleaning):
- **Class 1 (Late Delivery)**: 98,976 records (**57.29%**)
- **Class 0 (On-Time / Early Delivery)**: 73,786 records (**42.71%**)
- **Total Valid Training Records**: 172,762

---

## 3. Pruned Columns & Decontamination Rationales

A total of **21 columns** were systematically removed across six functional categories:

| Category | Columns Removed | Count | Technical Justification |
| :--- | :--- | :--- | :--- |
| **1. Redundant 100% Duplicates** | `Order Customer Id`, `Benefit per order`, `Sales per customer`, `Product Category Id`, `Product Card Id`, `Product Price` | 6 | Byte-for-byte duplicate columns identified during Phase 1 EDA. Dropped to eliminate multicollinearity and memory bloat. |
| **2. Constant, Masked & Empty** | `Customer Email`, `Customer Password`, `Product Status`, `Product Description` | 4 | Zero mathematical variance. `Product Description` was 100% null; emails and passwords were uniform `'XXXXXXXXX'`; status was constant `0`. |
| **3. Non-Generalizable PII** | `Customer Fname`, `Customer Lname`, `Customer Street`, `Product Image` | 4 | High-cardinality personal identifiers and web URLs that risk privacy and cause memorization rather than learning. |
| **4. Database Identifiers** | `Order Item Id`, `Customer Id` | 2 | Arbitrary system primary keys dropped from the ML feature set. (*Note: `Order Id` is preserved separately as an intermediate identifier for aggregation*). |
| **5. High-Missingness Features** | `Order Zipcode` | 1 | 86.24% missing. Cannot be reliably imputed for international destinations. Granular routing is captured via `order_country`, `order_state`, and `order_city`. |
| **6. Severe Data Leakage Safeguards** | `Days for shipping (real)`, `shipping date (DateOrders)`, `Delivery Status`, `Order Status` | 4 | **Critical**: Recorded post-dispatch or post-delivery. Using actual shipping duration, fulfillment timestamps, or final delivery status directly leaks the target. |

---

## 4. Retained Features & Nomenclature Standardization

All retained columns have been normalized to **`snake_case`**, with data types standardized for machine learning consumption:

| Cleaned Column Name | Original Column Name | Standardized Dtype | Role in Pipeline |
| :--- | :--- | :--- | :--- |
| `order_id` | `Order Id` | `int64` | **Intermediate Identifier** (for Phase 2.2 aggregation) |
| `late_delivery_risk` | `Late_delivery_risk` | `int64` | **Target Variable** (Binary: 0 or 1) |
| `shipping_mode` | `Shipping Mode` | `object` / `string` | Predictor (Carrier SLA Class) |
| `days_for_shipment_scheduled` | `Days for shipment (scheduled)` | `int64` | Predictor (Committed Transit Days: 0, 1, 2, 4) |
| `order_date` | `order date (DateOrders)` | `datetime64[ns]` | Predictor (Order Placement Timestamp) |
| `type` | `Type` | `object` / `string` | Predictor (Payment Method: DEBIT, TRANSFER, etc.) |
| `customer_segment` | `Customer Segment` | `object` / `string` | Predictor (Consumer, Corporate, Home Office) |
| `customer_country` | `Customer Country` | `object` / `string` | Predictor (Billing Country) |
| `customer_state` | `Customer State` | `object` / `string` | Predictor (Billing State) |
| `customer_city` | `Customer City` | `object` / `string` | Predictor (Billing City) |
| `customer_zipcode` | `Customer Zipcode` | `object` / `string` | Predictor (Standardized 5-digit postal code) |
| `latitude` | `Latitude` | `float64` | Predictor (Store Geocoordinate) |
| `longitude` | `Longitude` | `float64` | Predictor (Store Geocoordinate) |
| `market` | `Market` | `object` / `string` | Predictor (Destination Market: LATAM, Europe, etc.) |
| `order_region` | `Order Region` | `object` / `string` | Predictor (23 Global Destination Zones) |
| `order_country` | `Order Country` | `object` / `string` | Predictor (Destination Country: 164 countries) |
| `order_state` | `Order State` | `object` / `string` | Predictor (Destination State) |
| `order_city` | `Order City` | `object` / `string` | Predictor (Destination City) |
| `department_id` | `Department Id` | `int64` | Predictor (Product Department ID) |
| `department_name` | `Department Name` | `object` / `string` | Predictor (Product Department Name) |
| `category_id` | `Category Id` | `int64` | Predictor (Product Category ID) |
| `category_name` | `Category Name` | `object` / `string` | Predictor (Product Category Name) |
| `product_name` | `Product Name` | `object` / `string` | Predictor (Product Title) |
| `order_item_cardprod_id` | `Order Item Cardprod Id` | `int64` | Predictor (RFID Hardware System Code) |
| `order_item_quantity` | `Order Item Quantity` | `int64` | Predictor (Line Item Quantity: 1 to 5) |
| `order_item_product_price` | `Order Item Product Price` | `float64` | Predictor (Unit Catalog Price) |
| `order_item_discount` | `Order Item Discount` | `float64` | Predictor (Discount Monetary Value) |
| `order_item_discount_rate` | `Order Item Discount Rate` | `float64` | Predictor (Discount Percentage: 0.0 to 0.25) |
| `sales` | `Sales` | `float64` | Predictor (Gross Sales before discount) |
| `order_item_total` | `Order Item Total` | `float64` | Predictor (Net Item Amount) |
| `order_profit_per_order` | `Order Profit Per Order` | `float64` | Predictor (Net Item Margin/Earnings) |
| `order_item_profit_ratio` | `Order Item Profit Ratio` | `float64` | Predictor (Profit to Sales Ratio) |

---

## 5. Missing Value Audit (Before vs. After)

| Column | Raw Missing Count | Raw Missing % | Cleaned Missing Count | Cleaned Missing % | Resolution Action |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `Product Description` | 180,519 | 100.00% | — | — | Column completely removed |
| `Order Zipcode` | 155,679 | 86.24% | — | — | Column completely removed |
| `Customer Lname` | 8 | 0.004% | — | — | Column removed (PII) |
| `Customer Zipcode` | 3 | 0.002% | 0 | **0.00%** | Corrupted rows purged; zero-padded string format |
| **All 32 Cleaned Columns** | — | — | **0** | **0.00%** | **Pristine 100% completeness achieved** |

---

## 6. Remaining Data Quality Considerations & Human Review Items

1. **High Cardinality in Geographic Destinations**:
   - `order_city` contains 3,597 unique cities; `order_state` contains 1,089 states.
   - *Recommendation for Phase 2.2*: Apply Target Encoding with smoothing or Out-Of-Fold Frequency Encoding. Do not use One-Hot Encoding on these columns.
2. **Customer Zip Code Utility**:
   - `customer_zipcode` contains 995 unique 5-digit strings. While preserved and formatted cleanly, `customer_state`, `customer_city`, `latitude`, and `longitude` provide superior continuous/lower-cardinality spatial representation.
   - *Recommendation*: Evaluate model feature importance in Phase 3 before including `customer_zipcode` directly in linear baselines.
3. **Negative Profit Margins**:
   - `order_profit_per_order` has values as low as -\$4,200.00 for deeply discounted clearance sales. These are valid commercial transactions, but tree models should be checked for sensitivity to extreme financial outliers.
4. **First Class Carrier Systemic Failure**:
   - First Class shipments consistently take 2 days despite a 1-day promise, yielding a 95.3% delay rate. This reflects a business SLA misconfiguration by the carrier or retailer rather than stochastic transit anomalies.
