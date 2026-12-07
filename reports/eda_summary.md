# LogiPredict AI — Intelligent Shipment Risk Prediction & Logistics Copilot
## Phase 1: Comprehensive Exploratory Data Analysis (EDA) & Data Leakage Audit Report

**Author:** LogiPredict AI Data Science & Logistics Engineering Team  
**Date:** March 2026  
**Document Version:** 1.0.0  
**Phase:** Phase 1 — Data Collection, Data Hygiene, and Pipeline Development  

---

### Table of Contents
1. [Executive Summary](#1-executive-summary)
2. [Dataset Inventory & Architectural Purpose](#2-dataset-inventory--architectural-purpose)
3. [Data Quality & Hygiene Audit](#3-data-quality--hygiene-audit)
4. [Shipment & Operational Fulfillment Landscape](#4-shipment--operational-fulfillment-landscape)
5. [In-Depth Root-Cause Delay Analysis](#5-in-depth-root-cause-delay-analysis)
6. [Feature Taxonomy & Data Leakage Prevention Framework](#6-feature-taxonomy--data-leakage-prevention-framework)
7. [Multi-Dataset Relational Mapping & Project Scope Boundary](#7-multi-dataset-relational-mapping--project-scope-boundary)
8. [Strategic Preprocessing & Machine Learning Roadmap (Phase 2)](#8-strategic-preprocessing--machine-learning-roadmap-phase-2)

---

### 1. Executive Summary

The primary objective of **LogiPredict AI** is to build an intelligent, predictive logistics risk system that identifies high-risk shipment delays **before delivery execution begins**, explains risk factors via SHAP interpretability, and powers an LLM-driven operational copilot.

This Phase 1 report documents the exploratory data analysis, quality assessment, and feature taxonomy across the three raw project datasets located in `data/raw/`. 

```
                                      LOGISTIC RISK PREDICTION HORIZON
                                                      |
    [ Pre-Order / Basket Setup ]   [ Fulfillment Setup ] | [ Carrier Transit ]    [ Physical Delivery ]
    --------------------------------------------------+------------------------------------------------
    • Customer Demographics        • Shipping Mode     | • Carrier Dispatches   • Actual Shipping Days (Leakage)
    • Destination Country / Region • Scheduled Days    | • Tracking Scans       • Delivery Status (Leakage)
    • Order Timestamp & Season     • Origin Store      | • Waypoint Telemetry   • Late_delivery_risk (Target)
                                                      |
                                             STRICT CUTOFF LINE
```

#### Key Highlights & Executive Findings:
1. **Target Class Imbalance & Baseline**: Across 180,519 order-item records, **54.83%** of shipments experienced a late delivery (`Late_delivery_risk = 1`), while 45.17% arrived on-time, ahead of schedule, or were canceled.
2. **Deterministic Shipping Mode Squeeze**: The single strongest driver of delays is the selected `Shipping Mode`. Scheduled transit commitments are deterministic lookup values:
   - **First Class**: 95.32% delay rate (scheduled for 1 day, but universally requires 2 days for all completed deliveries).
   - **Second Class**: 76.63% delay rate (scheduled for 2 days, but actual transit ranges uniformly between 2 and 6 days).
   - **Standard Class**: 38.07% delay rate (scheduled for 4 days, providing sufficient operational buffer).
   - **Same Day**: 45.74% delay rate (scheduled for 0 days, with 47.8% spilling into day 1).
3. **Severe Data Leakage Risk**: Post-fulfillment variables (`Days for shipping (real)`, `shipping date (DateOrders)`, `Delivery Status`, and post-delivery `Order Status`) directly reveal transit duration and delivery outcomes. Including them in training yields artificial 100% accuracy while rendering models useless in live operations.
4. **Data Redundancy & Hygiene**: Six pairs of columns in `DataCoSupplyChainDataset.csv` are 100% identical duplicates. `Product Description` is 100% null. `Customer Email` and `Customer Password` are masked constants. `Order Zipcode` has 86.24% missingness.
5. **Decoupled Access Logs**: `tokenized_access_logs.csv` shares zero join keys (`Order Id`, `Customer Id`) with transactional records, covers only 5 months vs. 36 months of order data, and represents pre-purchase browsing hits. It is formally **excluded** from the shipment delay prediction scope.

---

### 2. Dataset Inventory & Architectural Purpose

Three raw datasets were ingested and profiled using Python 3.11, Pandas, and NumPy:

| Dataset Name | File Format | Encoding | Row Count | Column Count | Memory Footprint (Deep) | Primary Granularity | Business Relevance & Role |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`DataCoSupplyChainDataset.csv`** | CSV | `latin1` | 180,519 | 53 | 332.64 MB | `Order Item Id` (Item-level order row) | **Core Ground-Truth Asset**: Primary source for customer, geographic, product, pricing, transit, and delay outcome records. |
| **`DescriptionDataCoSupplyChain.csv`** | CSV | `latin1` | 52 | 2 | 0.003 MB | `FIELDS` (Field metadata name) | **Metadata Reference**: Data dictionary defining field meanings, units, and expected categorical values. |
| **`tokenized_access_logs.csv`** | CSV | `utf-8` | 469,977 | 8 | 155.82 MB | Web Access Hit (Clickstream event) | **Storefront Web Logs**: Captures browsing activity (IP, URL, timestamp, product). Unlinked to physical order fulfillment. |

#### Granularity Profiling:
- **Total rows in supply chain dataset**: 180,519
- **Unique `Order Item Id`**: 180,519 (100.0% unique; each record corresponds to a single line item of a customer basket).
- **Unique `Order Id`**: 65,752 (average basket density of **2.75 items per order**, with orders ranging from 1 to 5 items).
- **Unique `Customer Id`**: 20,652 (average of **3.18 orders per customer** over the 3-year observation window).

---

### 3. Data Quality & Hygiene Audit

#### 3.1 Missing Value Audit
A systematic null-value scan across all columns revealed that data completeness is exceptionally high across primary operational columns, but exhibits critical structural voids in specific fields:

| Column Name | Dataset | Missing Count | Missing Percentage (%) | Data Science Implication |
| :--- | :--- | :--- | :--- | :--- |
| `Product Description` | `DataCoSupplyChainDataset` | 180,519 | **100.00%** | Completely empty column across all rows. Must be dropped unconditionally. |
| `Order Zipcode` | `DataCoSupplyChainDataset` | 155,679 | **86.24%** | International shipments largely omit zip codes. Zip-level modeling is unviable without high error; drop or impute using City/State. |
| `Customer Lname` | `DataCoSupplyChainDataset` | 8 | **0.004%** | Negligible missingness. Customer name is PII and will be excluded regardless. |
| `Customer Zipcode` | `DataCoSupplyChainDataset` | 3 | **0.002%** | Negligible missingness in billing store zip code. Can be imputed via mode or dropped. |
| *All remaining 49 columns* | `DataCoSupplyChainDataset` | 0 | **0.00%** | Zero missing values across all operational, financial, and logistics attributes. |
| *All 8 columns* | `tokenized_access_logs` | 0 | **0.00%** | Pristine completeness in web clickstream logs. |

#### 3.2 Duplicate Record Analysis
- **Exact Row Duplicates**: Zero identical duplicate rows exist in `DataCoSupplyChainDataset.csv`. In `tokenized_access_logs.csv`, 3,249 exact duplicates (0.69%) exist due to repeated identical web polling hits.
- **Identical Column Pairs (100% Redundancy)**:
  Six column pairs exhibit byte-for-byte identity across all 180,519 rows:
  1. `Order Customer Id` $\equiv$ `Customer Id` (Customer database identifier).
  2. `Benefit per order` $\equiv$ `Order Profit Per Order` (Net earnings per transaction).
  3. `Sales per customer` $\equiv$ `Order Item Total` (Total item price after applied discounts).
  4. `Category Id` $\equiv$ `Product Category Id` (Numeric classification code for product categories).
  5. `Order Item Cardprod Id` $\equiv$ `Product Card Id` (Product RFID/hardware system identifier).
  6. `Order Item Product Price` $\equiv$ `Product Price` (Catalog unit price before discount).

#### 3.3 Zero-Variance, Constant, and Masked Attributes
Four fields contain zero mathematical entropy and provide zero predictive variance:
- `Customer Email`: Masked as a uniform literal string `'XXXXXXXXX'`.
- `Customer Password`: Masked as a uniform literal string `'XXXXXXXXX'`.
- `Product Status`: Constant integer `0` for all 180,519 items (all items active).
- `Product Description`: Completely null.

#### 3.4 Data Types & Formatting Inconsistencies
- **Datetime Strings**: `order date (DateOrders)` and `shipping date (DateOrders)` are formatted as arbitrary string timestamps (`M/D/YYYY H:MM`) without ISO standardization. Must be parsed into `datetime64[ns]`.
- **Zip Code Storage**: `Customer Zipcode` and `Order Zipcode` are stored as `float64` due to pandas numeric upcasting in the presence of NaNs, stripping leading zeros from US territorial postal codes (e.g., Puerto Rico zip `00725` stored as `725.0`).
- **Encoding & Accents**: `DataCoSupplyChainDataset.csv` requires Latin-1 (`ISO-8859-1`) encoding due to Spanish diacritics in city names (`Caguas`, `Mayagüez`, `México`, `San Germán`).

#### 3.5 Outliers & Domain Boundaries
- `Benefit per order` spans from **-\$4,200.00 to +\$911.80** (mean \$21.97, median \$31.52). Negative values reflect orders where promotional discounts or shipping overhead exceeded item margins.
- `Order Item Discount Rate` strictly spans **0.00 to 0.25** (stepped at 1% increments from 0% to 25%).
- `Order Item Quantity` strictly ranges from **1 to 5 units** per line item.
- `Latitude` (-33.9 to 48.8) and `Longitude` (-158.0 to 115.3) represent origin store coordinates.

---

### 4. Shipment & Operational Fulfillment Landscape

#### 4.1 Fulfillment Outcomes Breakdown
Fulfillment outcomes are captured across two primary fields: `Delivery Status` (4 discrete classes) and `Late_delivery_risk` (binary indicator).

| Delivery Status | Shipment Count | Share (%) | Late Delivery Risk = 0 | Late Delivery Risk = 1 | Operational Interpretation |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Late delivery** | 98,977 | **54.83%** | 0 | 98,977 (100%) | Carrier exceeded scheduled delivery commitment. |
| **Advance shipping** | 41,592 | **23.04%** | 41,592 (100%) | 0 | Carrier arrived 1 to 2 days ahead of scheduled commitment. |
| **Shipping on time** | 32,196 | **17.84%** | 32,196 (100%) | 0 | Carrier arrived exactly on the committed day. |
| **Shipping canceled** | 7,754 | **4.30%** | 7,754 (100%) | 0 | Order was canceled (`CANCELED`: 3,692) or flagged (`SUSPECTED_FRAUD`: 4,062). |
| **Total** | **180,519** | **100.0%** | **81,542 (45.17%)** | **98,977 (54.83%)** | Baseline target class ratio is 54.83% positive. |

![Delivery Status Distribution](figures/01_delivery_status_distribution.png)

#### 4.2 Shipping Mode Utilization
Supply chain operations utilize four shipping tiers:
1. **Standard Class**: 107,752 shipments (**59.69%** share).
2. **Second Class**: 35,216 shipments (**19.51%** share).
3. **First Class**: 27,814 shipments (**15.41%** share).
4. **Same Day**: 9,737 shipments (**5.39%** share).

#### 4.3 Geographic Origin & Destination Distribution
The supply chain operates from US domestic facilities shipping to a vast international footprint:
- **Origin Customer Demographics**: Customers are located in two jurisdictions:
  - **Puerto Rico (`PR`)**: 69,373 shipments (**38.43%**).
  - **Continental United States**: 111,146 shipments (**61.57%**), led by California (29,223), New York (11,327), Texas (9,103), and Illinois (7,631).
- **Destination Global Markets**:
  - **LATAM**: 51,594 shipments (**28.58%**)
  - **Europe**: 50,252 shipments (**27.84%**)
  - **Pacific Asia**: 41,260 shipments (**22.86%**)
  - **USCA** (US & Canada): 25,799 shipments (**14.29%**)
  - **Africa**: 11,614 shipments (**6.43%**)
- **Top 5 Destination Countries**: United States (24,840), France (13,222), Mexico (13,172), Germany (9,564), Australia (8,497).

![Geographic Distribution](figures/07_geographic_distribution.png)

#### 4.4 Product Category Distribution
Top fulfillment categories by item volume:
1. **Cleats**: 24,551 items (13.60%)
2. **Men's Footwear**: 22,246 items (12.32%)
3. **Women's Apparel**: 21,035 items (11.65%)
4. **Indoor/Outdoor Games**: 19,298 items (10.69%)
5. **Fishing**: 17,325 items (9.60%)
6. **Water Sports**: 15,540 items (8.61%)
7. **Camping & Hiking**: 13,729 items (7.61%)
8. **Cardio Equipment**: 12,487 items (6.92%)

#### 4.5 Temporal Ordering Dynamics
- **Date Span**: Continuous operational history from **January 1, 2015 00:00** through **January 31, 2018 23:38** (with shipments resolving through February 6, 2018).
- **Day of Week Stability**: Order generation is virtually uniform across all seven days of the week (~25,500 to ~25,950 orders per day), indicating constant 24/7 e-commerce intake.
- **Hourly Distribution**: Order volume remains consistent at ~7,500 items per hourly block (0 to 23).
- **Annual Trend**: 2015 (62,650 items), 2016 (62,550 items), 2017 (53,196 items), January 2018 (2,123 items).

![Temporal Patterns](figures/08_temporal_patterns.png)

---

### 5. In-Depth Root-Cause Delay Analysis

#### 5.1 The Shipping Mode Bottleneck
Investigating `Late_delivery_risk` across shipping tiers uncovered a critical operational failure mode:

| Shipping Mode | Total Shipments | Late Shipments | Delay Rate (%) | Scheduled Days | Real Days (Mean) | Scheduled vs. Real Duration Mechanics |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **First Class** | 27,814 | 26,513 | **95.32%** | **1.0** | **2.00** | Committed in 1 day; completed orders **always require exactly 2 days**. 100% of delivered orders fail SLA! |
| **Second Class** | 35,216 | 26,987 | **76.63%** | **2.0** | **3.99** | Committed in 2 days; real transit spans 2 to 6 days uniformly. 80% of transit bins breach SLA. |
| **Same Day** | 9,737 | 4,454 | **45.74%** | **0.0** | **0.48** | Committed same day (0 days); 52.2% achieve 0 days, 47.8% slip to 1 day. |
| **Standard Class** | 107,752 | 41,023 | **38.07%** | **4.0** | **4.00** | Committed in 4 days; real transit spans 2 to 6 days uniformly. Only 5 and 6 day transit breaches SLA (~40%). |

![Delay Rate by Shipping Mode](figures/02_delay_rate_by_shipping_mode.png)

#### 5.2 Deterministic Coupling: Scheduled Days vs. Shipping Mode
Cross-tabulation proves that `Days for shipment (scheduled)` is **not an independent continuous transit calculation**, but an immutable lookup mapping of `Shipping Mode`:

$$\text{Days for shipment (scheduled)} = \begin{cases} 
0 & \text{if Shipping Mode} = \text{Same Day} \\
1 & \text{if Shipping Mode} = \text{First Class} \\
2 & \text{if Shipping Mode} = \text{Second Class} \\
4 & \text{if Shipping Mode} = \text{Standard Class}
\end{cases}$$

Every single order in the dataset adheres to this mapping with zero exceptions.

#### 5.3 Actual Shipping Transit Duration Dynamics
`Days for shipping (real)` takes discrete values from 0 to 6 days:
- For **First Class**, real transit is an invariant **2 days** (100% of 27,814 shipments).
- For **Same Day**, real transit is either **0 days** (5,080 shipments) or **1 day** (4,657 shipments).
- For **Second Class**, real transit is uniformly distributed across 2, 3, 4, 5, and 6 days (~7,000 shipments per day).
- For **Standard Class**, real transit is uniformly distributed across 2, 3, 4, 5, and 6 days (~21,500 shipments per day).

![Scheduled vs Real Days Heatmap](figures/03_scheduled_vs_real_days_heatmap.png)

#### 5.4 Transit Delta Analysis ($Days_{real} - Days_{scheduled}$)
Computing the operational transit delta $\Delta = \text{Days for shipping (real)} - \text{Days for shipment (scheduled)}$:
- $\Delta < 0$ (**Advance Shipping**): 41,592 shipments (23.04%). Occurs exclusively in Standard Class taking 2 or 3 days ($\Delta = -2, -1$).
- $\Delta = 0$ (**On-Time Delivery**): 32,196 shipments (17.84%). Standard Class taking 4 days, Second Class taking 2 days, or Same Day taking 0 days.
- $\Delta > 0$ (**Late Delivery**): 98,977 shipments (54.83%). Occurs whenever transit exceeds scheduled commitment ($\Delta = +1, +2, +3, +4$).
- Canceled shipments: 7,754 shipments (4.30%).

![Shipping Duration Delta Distribution](figures/05_shipping_duration_delta.png)

#### 5.5 Geographic & Product Category Variance
- **Destination Regions**: Delay rates across all 23 global order regions remain remarkably tight, ranging from **48.80%** (Canada) to **57.96%** (Central Africa), with Europe, LATAM, and Asia clustering between 54.0% and 55.8%.
- **Product Categories**: Top categories exhibit almost identical delay rates (~54.5% to 55.1%). Delays are systemic to network fulfillment operations rather than specific SKU handling issues.

![Delay Rate Across Order Regions](figures/04_delay_rate_by_region.png)
![Top Categories Volume and Delay](figures/06_top_categories_volume_and_delay.png)

#### 5.6 Numerical Correlation Structure
Evaluating Pearson correlations against `Late_delivery_risk`:
- `Days for shipping (real)`: $r = +0.401$ (Leakage: actual duration).
- `Days for shipment (scheduled)`: $r = -0.369$ (Valid predictor: tighter SLA = higher risk).
- `Sales per customer` / `Order Item Total`: $r = -0.004$ (No linear relationship).
- `Order Profit Per Order`: $r = -0.004$ (No linear relationship).
- `Product Price`: $r = -0.002$ (No linear relationship).
- `Order Item Discount Rate`: $r = +0.0004$ (No linear relationship).
- `Order Item Quantity`: $r = -0.0001$ (No linear relationship).

![Correlation Matrix](figures/09_feature_correlation_matrix.png)

---

### 6. Feature Taxonomy & Data Leakage Prevention Framework

#### 6.1 The Data Leakage Imperative
In logistics production systems, **delay risk predictions must be rendered at order dispatch or scheduling**. If an input feature incorporates information recorded during or after transit, the model suffers from **target leakage**.

![Data Leakage Flowchart](figures/10_data_leakage_flowchart.png)

#### 6.2 Definitive Feature Classification Taxonomy

All 53 dataset attributes are categorized below:

| Category | Column Name | Modeling Decision | Justification & Risk Analysis |
| :--- | :--- | :--- | :--- |
| **Primary Target** | `Late_delivery_risk` | **TARGET** | Binary classification label ($1 = \text{Late}, 0 = \text{Not Late}$). |
| **Alternative Target** | `Delivery Status` | **ALT TARGET** | Multi-class label (`Late delivery`, `Advance shipping`, `Shipping on time`, `Shipping canceled`). |
| **Data Leakage (Post-Transit)** | `Days for shipping (real)` | **EXCLUDE** | Direct measurement of transit duration recorded upon final arrival. |
| **Data Leakage (Post-Transit)** | `shipping date (DateOrders)` | **EXCLUDE** | Exact timestamp of warehouse fulfillment departure; computing difference with order date leaks actual duration. |
| **Data Leakage (Target Mirror)** | `Delivery Status` | **EXCLUDE** | If predicting `Late_delivery_risk`, including `Delivery Status` is a circular trivial identity. |
| **Data Leakage (Post-Fulfillment)**| `Order Status` | **EXCLUDE / CAUTION** | Post-order outcomes (`CANCELED`, `SUSPECTED_FRAUD`, `COMPLETE`, `CLOSED`) reflect post-delivery resolution. |
| **Valid Pre-Delivery Predictor** | `Shipping Mode` | **INCLUDE** | Selected carrier tier (Standard, First, Second, Same Day). Core driver. |
| **Valid Pre-Delivery Predictor** | `Days for shipment (scheduled)` | **INCLUDE** | Committed transit SLA (0, 1, 2, 4 days). |
| **Valid Pre-Delivery Predictor** | `Customer Segment` | **INCLUDE** | Account tier: Consumer, Corporate, Home Office. |
| **Valid Pre-Delivery Predictor** | `Customer City` / `State` / `Country`| **INCLUDE** | Origin store / customer billing geography. |
| **Valid Pre-Delivery Predictor** | `Market` | **INCLUDE** | Continental macroeconomic market (LATAM, Europe, Pacific Asia, USCA, Africa). |
| **Valid Pre-Delivery Predictor** | `Order Region` | **INCLUDE** | 23 global destination zones. |
| **Valid Pre-Delivery Predictor** | `Order Country` | **INCLUDE** | Destination country (164 countries). |
| **Valid Pre-Delivery Predictor** | `Order State` / `Order City` | **INCLUDE** | Granular destination logistics attributes (requires target encoding). |
| **Valid Pre-Delivery Predictor** | `Department Name` / `Department Id` | **INCLUDE** | High-level product catalog division (11 departments). |
| **Valid Pre-Delivery Predictor** | `Category Name` / `Category Id` | **INCLUDE** | Product line category (50 categories). |
| **Valid Pre-Delivery Predictor** | `Order Item Quantity` | **INCLUDE** | Line item unit count. |
| **Valid Pre-Delivery Predictor** | `Order Item Product Price` | **INCLUDE** | Catalog unit price. |
| **Valid Pre-Delivery Predictor** | `Order Item Discount` / `Rate` | **INCLUDE** | Commercial promotional discounts. |
| **Valid Pre-Delivery Predictor** | `Sales` | **INCLUDE** | Gross line item price before discount. |
| **Valid Pre-Delivery Predictor** | `Type` | **INCLUDE** | Payment transaction mode (DEBIT, TRANSFER, CASH, PAYMENT). |
| **Valid Pre-Delivery Predictor** | `order date (DateOrders)` | **ENGINEER** | Pre-order timestamp: Extract month, day of week, hour, quarter. |
| **Valid Pre-Delivery Predictor** | `Latitude` / `Longitude` | **ENGINEER** | Origin store geocoordinates for routing distance proxies. |
| **Requires Investigation** | `Order Zipcode` | **IMPUTE / DROP** | 86.24% missingness. Impute from City/State or drop entirely. |
| **Redundant / Duplicate** | `Order Customer Id` | **DROP** | 100% duplicate of `Customer Id`. |
| **Redundant / Duplicate** | `Benefit per order` | **DROP** | 100% duplicate of `Order Profit Per Order`. |
| **Redundant / Duplicate** | `Sales per customer` | **DROP** | 100% duplicate of `Order Item Total`. |
| **Redundant / Duplicate** | `Product Category Id` | **DROP** | 100% duplicate of `Category Id`. |
| **Redundant / Duplicate** | `Product Card Id` | **DROP** | 100% duplicate of `Order Item Cardprod Id`. |
| **Redundant / Duplicate** | `Product Price` | **DROP** | 100% duplicate of `Order Item Product Price`. |
| **Zero Variance / Masked** | `Customer Email` | **DROP** | Constant masked string (`XXXXXXXXX`). |
| **Zero Variance / Masked** | `Customer Password` | **DROP** | Constant masked string (`XXXXXXXXX`). |
| **Zero Variance / Empty** | `Product Status` | **DROP** | Constant integer `0`. |
| **Zero Variance / Empty** | `Product Description` | **DROP** | 100% missing (NaN). |
| **Non-Generalizable / PII** | `Customer Fname` / `Lname` / `Street`| **DROP** | High-cardinality PII strings. |
| **Non-Generalizable / URL** | `Product Image` | **DROP** | Web image URL string. |
| **Database Identifier** | `Order Id` / `Order Item Id` / `Customer Id` | **DROP** | Arbitrary sequential keys; risk of memorization. |

---

### 7. Multi-Dataset Relational Mapping & Project Scope Boundary

#### 7.1 Cross-Referencing Metadata (`DescriptionDataCoSupplyChain.csv`)
Cross-referencing the official 52-row data dictionary against `DataCoSupplyChainDataset.csv` (53 columns) revealed:
- **Case Sensitivity Discrepancy**: Data dictionary specifies `Shipping date (DateOrders)` (capital `S`), whereas the dataset stores `shipping date (DateOrders)` (lowercase `s`).
- **Missing Metadata Field**: `Order Zipcode` is present in the transactional dataset, but completely absent from the data dictionary.

#### 7.2 Systematic Evaluation of `tokenized_access_logs.csv`
A thorough relational schema and join audit was performed to determine whether web access logs should be included in the delay prediction model:

```
[ DataCoSupplyChainDataset ]                   [ tokenized_access_logs ]
  • Order Id (65,752)                            • ip (Visitor IP)
  • Order Item Id (180,519)                      • url (HTTP request URL)
  • Customer Id (20,652)                         • Date (Sept 2017 - Jan 2018)
  • Order Date (Jan 2015 - Jan 2018)             • Hour (0 - 23)
  • Shipping Mode, Real/Scheduled Days           • Product (76 unique)
  • Delivery Status & Late_delivery_risk         • Category & Department
         |                                              |
         +------------------ NO JOIN KEYS --------------+
```

1. **Zero Shared Primary/Foreign Keys**: The access logs contain **no `Order Id`, `Customer Id`, `Account Id`, or `Transaction Id`**. They capture anonymous web visitor IPs (`ip`) and visited URLs (`url`).
2. **Disconnected Temporal Horizons**:
   - `DataCoSupplyChainDataset`: Covers **36 months** (January 2015 – January 2018).
   - `tokenized_access_logs`: Covers only **5 months** (September 2017 – January 2018).
   - More than 85% of transactional orders have no contemporaneous web server activity.
3. **Decoupled Business Process**: Web clickstream events represent customer browsing and browsing drop-off prior to order completion. In contrast, shipment delay risk is governed by physical post-order fulfillment: warehouse sorting, carrier SLA adherence, customs clearance, and delivery route congestion.
4. **Conclusion & Scope Boundary**: **`tokenized_access_logs.csv` MUST be formally EXCLUDED from the shipment delay prediction pipeline.** Retaining it would introduce arbitrary aggregations, severe noise, and artificial distortion.

---

### 8. Strategic Preprocessing & Machine Learning Roadmap (Phase 2)

Based on the findings of this Phase 1 EDA, the following engineering steps are recommended for Phase 2:

```
Phase 1: Exploratory Data Analysis & Quality Audit [COMPLETED]
   │
   ▼
Phase 2: Data Pipeline & Preprocessing Engine [NEXT]
   ├── 1. Data Cleaning & Pruning (Drop 6 duplicate pairs, 4 constant cols, PII)
   ├── 2. Imputation Strategy (Drop or impute Order Zipcode via City/State)
   ├── 3. Temporal Feature Engineering (Extract calendar components from Order Date)
   ├── 4. Categorical Encoding (Target/Frequency Encoding for City/State; OHE for Mode/Market)
   ├── 5. Order-Level Aggregation (Basket item counts, total value, route proxy)
   └── 6. Time-Based Splitting (Train: 2015–2016, Val: H1 2017, Test: H2 2017–2018)
   │
   ▼
Phase 3: Machine Learning Model Development & SHAP Interpretability
   ├── Baseline Models: Logistic Regression, Random Forest
   ├── Gradient Boosted Trees: LightGBM, XGBoost, CatBoost
   └── Explainability: SHAP Summary & Force Plots for Operational Copilot
```

#### Detailed Preprocessing Guidelines:
1. **Deduplication & Dimensionality Reduction**:
   - Drop the 6 redundant column duplicates (`Order Customer Id`, `Benefit per order`, `Sales per customer`, `Product Category Id`, `Product Card Id`, `Product Price`).
   - Drop the 4 constant/empty columns (`Customer Email`, `Customer Password`, `Product Status`, `Product Description`).
   - Drop high-cardinality PII strings (`Customer Fname`, `Customer Lname`, `Customer Street`, `Product Image`).
2. **Strict Data Leakage Guardrails**:
   - Exclude `Days for shipping (real)`, `shipping date (DateOrders)`, `Delivery Status`, and post-fulfillment `Order Status` from all training feature matrices.
3. **Temporal Feature Engineering**:
   - Decompose `order date (DateOrders)` into:
     - `order_month` (1 to 12) & `order_quarter` (1 to 4) for seasonality.
     - `order_dayofweek` (0 to 6) & `is_weekend` (binary).
     - `order_hour` (0 to 23) & `order_time_of_day` (Morning, Afternoon, Evening, Night).
4. **Categorical Encoding Strategy**:
   - **Low-Cardinality Features** (One-Hot Encoding): `Shipping Mode` (4), `Customer Segment` (3), `Market` (5), `Type` (4).
   - **Medium-to-High Cardinality Features** (Target Encoding / Out-of-Fold Frequency Encoding): `Order Region` (23), `Order Country` (164), `Order State` (1,089), `Order City` (3,597), `Category Name` (50).
5. **Geographic & Basket Feature Synthesis**:
   - Construct an order consolidation feature (`items_in_order` and `order_total_value`) by grouping `Order Id` across line items.
   - Engineer origin-to-destination routing proxy features using customer location vs. order destination.
6. **Time-Aware Validation Split (No Random Splitting)**:
   - In real-world logistics, past data predicts future shipments. Standard random k-fold cross-validation causes temporal leakage.
   - Recommended Split:
     - **Training Set**: January 1, 2015 – December 31, 2016 (~125,000 items, 69.4% share).
     - **Validation Set**: January 1, 2017 – June 30, 2017 (~27,000 items, 15.0% share).
     - **Test Set**: July 1, 2017 – January 31, 2018 (~28,000 items, 15.6% share).
7. **Evaluation Metrics**:
   - Due to the ~55/45 class balance, **ROC-AUC**, **PR-AUC**, **F1-Score**, and **Cost-Weighted Brier Score** should be prioritized to balance false positives (cost of premature expediting) against false negatives (cost of missed delays and SLA penalties).

---
*End of Report — LogiPredict AI Phase 1 EDA Summary*

