# LogiPredict AI — Phase 2.7 Dataset & Source Integrity Audit Report

**Project:** LogiPredict AI — Intelligent Shipment Risk Prediction & Logistics Copilot  
**Audit Milestone:** Phase 2.7 (Pre-Modeling Dataset & Feature Integrity Audit)  
**Author:** Senior Data Engineer & Machine Learning Engineer  
**Date:** 2026-11-03  
**Status:** COMPLETE — AUTHORITATIVE RECONCILIATION & AUDIT VERIFIED  

---

## 1. Executive Summary & Audit Mandate

Prior to commencing Phase 3 (Machine Learning Model Development and Baseline Experimentation), a comprehensive, mathematically rigorous integrity audit was conducted across all generated feature stores, split partitions, intermediate artifacts, and raw source datasets.

### Primary Audit Objectives:
1. **Order Count Reconciliation:** Trace and prove the transition from 65,752 raw orders to 62,894 modeling orders with line-item precision.
2. **Feature Count Reconciliation:** Authoritatively resolve discrepancies between 27 vs. 28 numerical predictors, 41 vs. 42 candidate predictors, and 44 partition columns.
3. **Order Profit Validity & Semantics:** Empirically investigate `order_profit_per_order`, determine whether it reflects line-item or basket-level profit, evaluate aggregation functions (`first` vs. `mean` vs. `sum`), and assess prediction-time feasibility.
4. **Prediction-Time Feature Audit:** Audit every candidate predictor for real-time checkout availability and post-order leakage risk, assigning binding decisions (`KEEP`, `REMOVE`, `INVESTIGATE`).
5. **Chronological Split Audit:** Recalculate partition volumes, chronological boundaries, and class balances directly from disk, reconciling conflicting percentages in previous reports.

### Key Audit Conclusions at a Glance:
* **Order Count:** The discrepancy between 65,752 raw orders and 62,894 final orders is 100% reconciled: exactly **2,858 orders** (7,757 line items) were eliminated during Phase 2.1 cleaning (2,855 canceled/fraudulent orders + 3 malformed address orders). Zero orders were lost during order-level aggregation.
* **Feature Count:** All three split files (`train.csv`, `validation.csv`, `test.csv`) contain **44 identical columns** and **0 missing values**. The 44 columns consist of 1 identifier (`order_id`), 1 target (`late_delivery_risk`), 1 raw timestamp (`order_date`), and **41 engineered predictors** (28 numerical, 6 low-cardinality categorical, 7 high-cardinality categorical). The reported "27 numerical features" was an off-by-one label typo in the Markdown header of `reports/pipeline_report.md`.
* **Profit Feature Semantics:** In the DataCo dataset, `Order Profit Per Order` is a **misnomer**; it records profit at the **line-item level**, not repeated order profit. Summing across basket items (`sum()`) is mathematically valid ($ \sum \text{line\_item\_profit} = \text{total\_order\_profit} $). However, profit margin fluctuates wildly across identical products (-2.75 to +0.50), has zero correlation with shipping delays ($r = -0.009$), and represents post-order accounting allocations. Both `total_order_profit` and `order_profit_margin` are classified as **REMOVE** for baseline modeling.
* **Feature Pruning Decision:** Of the 44 columns, **35 features are approved for modeling (KEEP)**, **6 columns are excluded (REMOVE)** (`order_id`, `late_delivery_risk`, `order_date`, `order_year`, `total_order_profit`, `order_profit_margin`), and **3 high-cardinality features are flagged for advanced target encoding or pruning (INVESTIGATE)** (`order_state`, `order_city`, `customer_zipcode`).
* **Chronological Split:** Partition percentages in `data/features/split_summary.json` are verified to five decimal places. The draft figures in the executive summary diagram of `reports/pipeline_report.md` (57.28%, 57.03%, 57.61%) are reconciled to the true delay rates: Train = **57.39%**, Validation = **56.66%**, Test = **57.57%**.

---

## 2. Order Count Reconciliation

### 2.1 Problem Statement
Historical documentation referenced **65,752 unique orders** in the raw dataset, whereas the processed pipeline output (`order_level_shipments.csv`, `train.csv`, `validation.csv`, `test.csv`) totals **62,894 orders**.

### 2.2 Forensic Reconciliation
A granular comparison between `data/raw/DataCoSupplyChainDataset.csv`, `data/processed/cleaned_shipments.csv`, and `data/processed/order_level_shipments.csv` establishes the exact accounting:

$$\begin{aligned}
\text{Raw Dataset Line Items} &= 180,519 \\
\text{Raw Unique Orders } (\text{Order Id}) &= 65,752 \\
\text{Purged Canceled \& Fraud Line Items} &= 7,754 \quad (\text{Unique Orders: } 2,855) \\
\text{Purged Malformed Line Items} &= 3 \quad (\text{Unique Orders: } 3) \\
\hline
\text{Cleaned Dataset Line Items} &= 172,762 \\
\text{Cleaned Unique Orders } (\text{order\_id}) &= 62,894 \\
\text{Aggregated Order Dataset} &= 62,894 \quad (\text{100\% Retention})
\end{aligned}$$

```
Raw Orders (65,752)
 ├── Canceled / Suspected Fraud Orders Purged (-2,855)
 │     ├── SUSPECTED_FRAUD: 1,488 orders (4,062 line items)
 │     └── CANCELED: 1,367 orders (3,692 line items)
 ├── Malformed Customer Address Records Purged (-3)
 │     ├── Order ID 71024 (1 line item)
 │     ├── Order ID 73618 (1 line item)
 │     └── Order ID 70493 (1 line item)
 └── Cleaned & Modeled Unique Orders = 62,894
```

### 2.3 Key Verification Findings:
1. **Zero Mixed Orders:** In the raw dataset, every order purged under fraud or cancellation rules had 100% of its line items marked as canceled or suspected fraud. There were zero orders with mixed legitimate and canceled items.
2. **Address Corruption Details:** The three purged address records (`order_id` 71024, 73618, 70493) were single-item orders where `Customer Zipcode` was NaN and `Customer State` contained numeric postal codes (`91732`, `95758`, `93635`), failing schema validation in Phase 2.1.
3. **Zero Aggregation Loss:** When aggregating `cleaned_shipments.csv` (172,762 line items) to `order_level_shipments.csv` (62,894 orders), exactly 62,894 unique orders were consolidated. Not a single order was dropped during basket consolidation.

---

## 3. Feature Count Reconciliation

### 3.1 Problem Statement
The Phase 2 pipeline report listed "Numerical Predictors (27)" in an ASCII hierarchy header, while other sections referenced 28 numerical features, 41 predictors, 42 predictors, and 44 split columns.

### 3.2 Partition Schema Verification
Direct programmatic inspection of `data/features/train.csv`, `data/features/validation.csv`, and `data/features/test.csv` confirms:
1. **Identical Schema:** All three splits contain exactly **44 columns** in identical sequence.
2. **Zero Nulls:** All three splits contain **0 missing values** across all 44 columns.
3. **Exact Categorization:**

| Feature Category | Count | Column Names |
| :--- | :---: | :--- |
| **Identifier** | 1 | `order_id` |
| **Target Variable** | 1 | `late_delivery_risk` |
| **Raw Timestamp** | 1 | `order_date` |
| **Numerical Predictors** | **28** | `days_for_shipment_scheduled`, `items_in_order`, `total_quantity`, `order_total_value`, `gross_order_value`, `total_discount`, `average_item_price`, `average_discount_rate`, `total_order_profit`, `unique_categories`, `unique_departments`, `unique_products`, `order_year`, `order_month`, `order_quarter`, `order_day`, `order_dayofweek`, `order_hour`, `is_weekend`, `is_expedited_shipping`, `is_multi_item_order`, `average_quantity_per_item`, `effective_discount_ratio`, `order_profit_margin`, `is_domestic_destination`, `is_same_state`, `latitude`, `longitude` |
| **Low-Cardinality Categoricals** | **6** | `shipping_mode`, `customer_segment`, `market`, `type`, `order_time_of_day`, `customer_country` |
| **High-Cardinality Categoricals** | **7** | `order_region`, `order_country`, `order_state`, `order_city`, `customer_state`, `customer_city`, `customer_zipcode` |
| **Total Columns in Splits** | **44** | $\mathbf{1 + 1 + 1 + 28 + 6 + 7 = 44}$ |

### 3.3 Root Cause of Previous Discrepancies
* **"27 vs 28 Numerical Features":** The header in Section 6 of `reports/pipeline_report.md` read `├── Numerical Predictors (27):`. However, counting the feature names explicitly enumerated directly under that header reveals **28 distinct feature names**. The "27" was an off-by-one clerical label typo.
* **"41 vs 42 Predictor Features":**
  * **41 Features:** Active engineered features excluding identifiers, targets, and raw timestamps ($28 \text{ numerical} + 6 \text{ low-cardinality} + 7 \text{ high-cardinality} = 41$).
  * **42 Features:** Includes the raw ISO timestamp string `order_date` along with the 41 engineered features ($41 + 1 = 42$).
  * **44 Columns:** Total CSV columns ($42 \text{ candidate features} + 1 \text{ target } [y] + 1 \text{ identifier } [\text{order\_id}] = 44$).

The authoritative reference dataset is published in [feature_inventory.csv](feature_inventory.csv).

---

## 4. Order Profit Validity & Semantics

### 4.1 Problem Statement
Does `Order Profit Per Order` in the line-item dataset contain the consolidated profit of the entire order (repeated across items), or does it contain the profit of that specific line item? Is summing (`sum()`) mathematically valid? Could profit be known at order placement?

### 4.2 Empirical Analysis of Line Items
We evaluated multi-item orders in `data/processed/cleaned_shipments.csv` (43,915 multi-item orders):

```
Unique values of order_profit_per_order per order:
  1 unique value:  18,979 orders (all single-item orders)
  2 unique values: 10,950 orders (multi-item orders)
  3 unique values: 10,896 orders (multi-item orders)
  4 unique values: 11,202 orders (multi-item orders)
  5 unique values: 10,867 orders (multi-item orders)
```

In 99.8% of multi-item orders, `order_profit_per_order` takes distinct values across line items.

#### Mathematical Verification of Line Item Relationship:
For every line item $i$:
$$\text{Calculated Item Profit}_i = \text{order\_item\_total}_i \times \text{order\_item\_profit\_ratio}_i$$

Comparing `order_profit_per_order` to $\text{Calculated Item Profit}$:
* Mean absolute difference: **\$0.21** (due to floating-point rounding of discount ratios).
* Exact match within rounding tolerance: **100.0%**.

#### Comparison of Aggregations (`order_id` 15006, 5 line items):
| Aggregation Method | Result Value | Interpretation | Validity |
| :--- | :---: | :--- | :--- |
| `first()` | \$16.68 | Profit of 1st line item only | **Mathematically Invalid** for basket |
| `mean()` | \$63.42 | Average profit per line item | **Descriptive Only** |
| `sum()` | **\$317.09** | $16.68 + 72.54 + 40.39 + 98.38 + 89.10$ | **Mathematically Valid** total basket profit |

$$\text{total\_order\_profit} = \sum_{i=1}^{N} \text{order\_item\_profit}_i \quad \checkmark$$
$$\text{order\_profit\_margin} = \frac{\text{total\_order\_profit}}{\text{order\_total\_value}} \quad \checkmark$$

### 4.3 Prediction-Time Feasibility & Leakage Audit
While `total_order_profit` is mathematically valid as a historical accounting metric, it presents critical operational and leakage risks if used as an ML predictor:

1. **Synthetic / Post-Allocation Profit Ratios:** An analysis of identical products reveals that `order_item_profit_ratio` is not a fixed catalog margin. For example, the top-selling product ("Field & Stream Sportsman 16 Gun Fire Safe", \$59.99 list price) exhibits **67 distinct profit ratios** ranging from **-2.75 to +0.50**.
2. **Post-Fulfillment Accounting Adjustments:** Large negative profit values (e.g. -\$395.97 on a \$239.98 order) reflect post-shipment carrier freight deductions, damage claims, or return provisions that cannot possibly be known at the instant of order placement.
3. **Near-Zero Delay Correlation:** Empirical correlation between `total_order_profit` and `late_delivery_risk` is virtually zero ($r = -0.00938$); correlation for `order_profit_margin` is $r = -0.00996$. Profit is not a causal driver of carrier transit delays.
4. **Train / Serving Skew Risk:** At checkout in a live e-commerce API, net accounting profit post-carrier settlement is unavailable. Conditioning a model on post-settlement margin creates fatal production failure.

### 4.4 Authoritative Recommendation:
* **`total_order_profit`**: **REMOVE** from primary feature matrix $X$.
* **`order_profit_margin`**: **REMOVE** from primary feature matrix $X$.
* Retain exclusively in offline financial analytics and potential post-hoc cost-benefit decision thresholding.

---

## 5. Prediction-Time Feature Audit & Action Decisions

Every feature in the master dataset was audited against real-world e-commerce checkout data availability and post-order leakage risks. The authoritative audit is compiled in [prediction_time_feature_audit.csv](prediction_time_feature_audit.csv).

```
Audit Decision Summary (44 Total Columns):
 ├── KEEP (35 Features): Approved for Baseline Machine Learning Feature Matrix
 ├── REMOVE (6 Features): Excluded due to target identity, primary key, or temporal leakage
 └── INVESTIGATE (3 Features): High-cardinality features requiring target encoding or smoothing
```

### 5.1 Category Decisions Breakdown

#### A. Target, Identifier, and Raw Timestamps (REMOVE - 3 Columns)
1. `order_id`: **REMOVE**. Primary key identifier. Must not enter $X$ to prevent ID memorization.
2. `late_delivery_risk`: **REMOVE**. Ground truth label; separated into target vector $y$.
3. `order_date`: **REMOVE**. Raw datetime string; decomposed into 8 numerical temporal predictors.

#### B. Accounting & Financial Derivatives (REMOVE - 2 Features)
4. `total_order_profit`: **REMOVE**. Post-order financial settlement; non-causal ($r = -0.009$).
5. `order_profit_margin`: **REMOVE**. Derivative of profit; risks production serving skew.

#### C. Temporal Overfitting Risk (REMOVE - 1 Feature)
6. `order_year`: **REMOVE**. Severe covariate shift. Train contains 2015–2016; Validation contains 2017; Test contains 2017–2018; Production will be future years. Decision trees split on year will memorize historical artifacts that cannot generalize.

#### D. Core SLA & Shipping Commitments (KEEP - 2 Features)
7. `shipping_mode`: **KEEP**. Primary contractual tier chosen by customer.
8. `days_for_shipment_scheduled`: **KEEP**. Promised transit window (0, 1, 2, 4 days).  
   > *Collinearity Note:* `days_for_shipment_scheduled` is 100% deterministic given `shipping_mode` (Same Day = 0, First Class = 1, Second Class = 2, Standard Class = 4). Tree-based algorithms (LightGBM, XGBoost) natively handle collinearity, but linear models should use one or the other.

#### E. Basket Complexity & Commercial Attributes (KEEP - 13 Features)
9. `items_in_order`, `total_quantity`, `is_multi_item_order`, `average_quantity_per_item`: Warehouse picking and packing bulk indicators.
10. `order_total_value`, `gross_order_value`, `total_discount`, `average_item_price`, `average_discount_rate`, `effective_discount_ratio`: Commercial basket scale and pricing concessions.
11. `unique_categories`, `unique_departments`, `unique_products`: Basket SKU heterogeneity.

#### F. Cyclical & Calendar Features (KEEP - 7 Features)
12. `order_month`, `order_quarter`, `order_day`, `order_dayofweek`, `order_hour`, `is_weekend`, `order_time_of_day`: Cyclical calendar and diurnal dispatch cut-off features.

#### G. Low-Cardinality Contextual Attributes (KEEP - 4 Features)
13. `customer_segment` (3 classes), `market` (5 classes), `type` (4 payment methods), `customer_country` (2 classes): Stable customer and operational context.

#### H. Geographic Routing Attributes (KEEP - 7 Features)
14. `is_domestic_destination`, `is_same_state`: High-level domestic vs. cross-border customs flags.
15. `latitude`, `longitude`: Origin dispatch facility spatial coordinates.
16. `order_region` (23 classes): Destination macro-region (0.0% unseen in val/test).
17. `order_country` (164 classes): Destination sovereign state (0.0% unseen in val/test).
18. `customer_state` (44 classes), `customer_city` (562 classes): Origin hub municipality (0.0% unseen).

#### I. High-Cardinality Fields Requiring Mitigation (INVESTIGATE - 3 Features)
19. `order_state` (1,062 train classes): **INVESTIGATE**. 3.7% unseen in validation. Requires out-of-fold target encoding with hierarchical fallback to `order_region`.
20. `order_city` (3,491 train classes): **INVESTIGATE**. 5.0% unseen in validation. Extreme sparsity; recommend frequency encoding or dropping in baseline models.
21. `customer_zipcode` (995 train classes): **INVESTIGATE**. High-cardinality postal codes near-duplicate `latitude`, `longitude`, and `customer_city`. Recommend dropping to avoid synthetic cardinality.

---

## 6. Chronological Split Audit & Reconciliation

### 6.1 Direct Recalculation from Split CSV Files
All split metrics were re-computed directly from `data/features/train.csv`, `data/features/validation.csv`, and `data/features/test.csv`:

| Partition Split | Time Horizon Span | Order Count | Volume Share | Late Deliveries ($y=1$) | On-Time ($y=0$) | Observed Delay Rate |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Train Set** | 2015-01-01 00:00 to 2016-12-31 23:51 | 39,950 | 63.52% | 22,928 | 17,022 | **57.3917%** |
| **Validation Set** | 2017-01-01 00:33 to 2017-06-30 23:25 | 9,876 | 15.70% | 5,596 | 4,280 | **56.6626%** |
| **Test Set** | 2017-07-01 00:07 to 2018-01-31 23:38 | 13,068 | 20.78% | 7,523 | 5,545 | **57.5681%** |
| **Master Corpus** | **2015-01-01 00:00 to 2018-01-31 23:38** | **62,894** | **100.00%** | **36,047** | **26,847** | **57.3138%** |

### 6.2 Reconciliation of Documentation Discrepancies
* **Executive Summary Discrepancy:** The text diagram in Section 1 of `reports/pipeline_report.md` cited delay rates of `57.28%`, `57.03%`, and `57.61%`.
* **Authoritative Truth:** Section 7 of `reports/pipeline_report.md` and the machine-readable configuration in `data/features/split_summary.json` contain the exact, mathematically verified percentages:
  * Train: **57.39%**
  * Validation: **56.66%**
  * Test: **57.57%**
* `data/features/split_summary.json` is verified to be 100% compliant with ground truth data.

### 6.3 Leakage Verification Results
1. **Order ID Overlap:** Exactly **0 duplicate order IDs** exist across Train, Validation, and Test partitions.
2. **Temporal Overlap:** Exactly **0 overlapping days** exist across partitions.
3. **Monotonicity:** All three partitions are verified to be strictly non-decreasing in chronological order (`pd.to_datetime(split['order_date']).is_monotonic_increasing == True`).
4. **Boundary Gaps:** 
   * Train max timestamp: `2016-12-31 23:51:00`
   * Val min timestamp: `2017-01-01 00:33:00` (Gap = 0.029 days / 42 minutes)
   * Val max timestamp: `2017-06-30 23:25:00`
   * Test min timestamp: `2017-07-01 00:07:00` (Gap = 0.029 days / 42 minutes)

---

## 7. Authoritative Deliverable Files

The following audit artifacts have been generated in the workspace:

1. **[reports/phase_2_7_integrity_audit.md](phase_2_7_integrity_audit.md)**: This comprehensive audit report.
2. **[reports/feature_inventory.csv](feature_inventory.csv)**: Complete feature catalog (44 rows) listing feature names, data types, category taxonomy, train/val/test cardinality, null counts, and sample values.
3. **[reports/prediction_time_feature_audit.csv](prediction_time_feature_audit.csv)**: Pre-modeling operational audit (44 rows) detailing calculation methods, checkout availability, post-order leakage risk, and explicit `KEEP` / `REMOVE` / `INVESTIGATE` recommendations.
4. **[data/features/split_summary.json](../data/features/split_summary.json)**: Ground-truth partition metadata and leakage metrics.
5. **[tests/test_integrity_audit.py](../tests/test_integrity_audit.py)**: Automated pytest suite verifying all audit invariants.

---

## 8. Prescribed Recommendations for Phase 3 Modeling

1. **Baseline Feature Matrix ($X_{35}$):**
   * Train models on the 35 verified pre-delivery features (`KEEP`).
   * Explicitly exclude `order_id`, `late_delivery_risk`, `order_date`, `order_year`, `total_order_profit`, and `order_profit_margin`.
2. **High-Cardinality Strategy:**
   * For Tree Models (LightGBM / CatBoost): Use native categorical handling for `order_region`, `order_country`, `customer_state`, `customer_city`.
   * For `order_state` and `order_city`: Apply out-of-fold target encoding with empirical Bayes smoothing, or drop `order_city` in initial baselines.
   * Drop `customer_zipcode` in favor of continuous `latitude` and `longitude`.
3. **Evaluation Protocol:**
   * Train strictly on Train Set (2015–2016).
   * Tune hyperparameters exclusively on Validation Set (H1 2017).
   * Evaluate generalization on Test Set (H2 2017 – Jan 2018) only once per final candidate model architecture.

