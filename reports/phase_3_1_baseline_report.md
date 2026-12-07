# PHASE 3.1 BASELINE MACHINE LEARNING REPORT
## LogiPredict AI — Intelligent Shipment Risk Prediction & Logistics Copilot

**Author:** LogiPredict AI Machine Learning Engineering Team  
**Date:** November 5, 2026  
**Status:** Completed & Validated  
**Artifact Directory:** `models/`  
**Figures Directory:** `reports/figures/`  
**Related Source Files:**
- [`src/models/baseline.py`](../src/models/baseline.py)
- [`src/models/logistic_regression.py`](../src/models/logistic_regression.py)
- [`src/evaluation/metrics.py`](../src/evaluation/metrics.py)
- [`scripts/train_baseline.py`](../scripts/train_baseline.py)
- [`tests/test_baseline.py`](../tests/test_baseline.py)

---

## 1. Executive Summary

Phase 3.1 establishes the foundational machine learning baseline for **LogiPredict AI**, predicting shipment delivery delays at the exact moment of order placement before warehouse fulfillment or dispatch.

A non-learning **DummyClassifier baseline** (`strategy="most_frequent"`) was benchmarked against a production-grade **scikit-learn Pipeline** combining a strict preprocessor (`ColumnTransformer` with `StandardScaler` and `OneHotEncoder`) and **L2-regularized Logistic Regression**. All transformations and model fits were conducted **strictly and exclusively on historical training data** (2015–2016), evaluated on chronological validation data (H1 2017), with the final test partition (H2 2017–2018) maintained in **absolute isolation**.

### Key Experimental Findings
- **Statistically Meaningful Predictive Power:** The tuned Logistic Regression model achieves a Validation **ROC-AUC of 0.7432** and **PR-AUC of 0.8332**, substantially outperforming the DummyClassifier baseline (ROC-AUC 0.5000, PR-AUC 0.5666).
- **High-Precision Default Operating Point ($T=0.50$):** At threshold 0.50, the model delivers **86.06% Precision** with **57.36% Recall** (Accuracy: 70.58%, F1: 0.6884, Balanced Accuracy: 72.61%). Out of 3,730 orders flagged as late, 3,210 were genuine delays.
- **Optimal F1 Operating Point ($T=0.45$):** At threshold 0.45, the model balances risk capture with **75.32% Precision**, **65.92% Recall**, and peak **F1-score of 0.7031**.
- **Dominant Operational Risk Associations:** The primary statistical delay predictors are contractual fulfillment SLAs (`shipping_mode_First Class` log-odds $+2.898$, Odds Ratio $18.14$; `is_expedited_shipping` $+0.771$, Odds Ratio $2.16$), contrasted against buffer-rich fulfillment modes (`shipping_mode_Same Day` $-2.544$, Odds Ratio $0.079$; `shipping_mode_Standard Class` $-0.991$, Odds Ratio $0.371$). Note that these coefficients represent observational associations within the dataset rather than established physical causation.

```
Validation Performance Comparison:
Dummy Classifier:     [Accuracy: 56.66% | ROC-AUC: 0.5000 | PR-AUC: 0.5666 | F1: 0.7234 (trivial)]
Logistic Regression:  [Accuracy: 70.58% | ROC-AUC: 0.7432 | PR-AUC: 0.8332 | F1: 0.6884 | Prec: 86.06%]
Lift over Baseline:   [+13.92% Acc      | +0.2432 ROC-AUC | +0.2666 PR-AUC | +29.40% Precision]
```

---

## 2. Problem Formulation & Prediction-Time Contract

### 2.1 Prediction Objective
The target variable is `late_delivery_risk`, a binary ground-truth label:
$$\text{Target} = y \in \{0, 1\}$$
- **Class 0 (On-Time / Early):** Realized shipping duration was strictly less than or equal to scheduled delivery days ($\Delta_{\text{days}} \le 0$).
- **Class 1 (Late Delivery):** Realized shipping duration exceeded scheduled delivery days ($\Delta_{\text{days}} > 0$).

### 2.2 Point of Inference & Zero-Leakage Guarantee
The model is constrained to operate strictly at **order placement time** ($\tau_{\text{order}}$), prior to warehouse allocation, inventory picking, packing, or carrier dispatch.
- **Guaranteed Excluded Features:**
  - `days_for_shipping_real`: Directly reveals post-delivery duration.
  - `delivery_status`: Categorical outcome of delivery (`Late delivery`, `Shipping on time`, etc.).
  - Shipping dates (`shipping_date_dateorders`, `shipping_year`, `shipping_month`, etc.).
  - Target variable `late_delivery_risk` itself.
- **Intermediate Identifiers Excluded:** `order_id` (used solely for aggregation tracking).
- **Post-Delivery Target Leakage Excluded:** `total_order_profit`, `order_profit_margin` (which reflect post-delivery returns and accounting reconciliation).
- **High Cardinality / Ambiguous Predictors Excluded:** `order_state`, `order_city`, `customer_zipcode` (contain $1,000+$ unseen geographical categories that would overfit linear weights without geo-hierarchical pooling).

---

## 3. Dataset Splitting & Strict Test Isolation

### 3.1 Chronological Partitions
To simulate realistic real-world deployment and prevent temporal lookahead bias, records are split strictly chronologically based on `order_date`:

| Dataset Split | Date Range | Row Count | Negative Class ($y=0$) | Positive Class ($y=1$) | Late Rate (%) | Role in Phase 3.1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Train** | 2015-01-01 to 2016-12-31 | 39,950 | 17,022 | 22,928 | 57.39% | Pipeline fitting & hyperparameter tuning |
| **Validation** | 2017-01-01 to 2017-06-30 | 9,876 | 4,280 | 5,596 | 56.66% | Threshold tuning & baseline benchmarking |
| **Test** | 2017-07-01 to 2018-01-31 | 13,068 | 5,545 | 7,523 | 57.57% | **HELD OUT / UNTOUCHED** (metadata from split_summary.json) |
| **Total** | — | 62,894 | 26,847 | 36,047 | 57.31% | Production Universe |

### 3.2 Test Set Isolation Verification
The file [`data/features/test.csv`](../data/features/test.csv) was **neither loaded, parsed, transformed, nor referenced** anywhere during Phase 3.1. This invariant is enforced by automated assertions in [`scripts/train_baseline.py`](../scripts/train_baseline.py) and verified by [`tests/test_baseline.py::test_test_dataset_remains_isolated`](../tests/test_baseline.py).

---

## 4. Feature Selection & Taxonomy

Following the Phase 2.7 integrity audit, exactly **35 approved predictors** were utilized:

### 4.1 Numerical Predictors (25 Features)
1. `items_in_order`: Count of distinct items in order.
2. `total_quantity`: Sum of units across order items.
3. `order_total_value`: Net financial value after discounts.
4. `gross_order_value`: Gross monetary value before discounts.
5. `total_discount`: Monetary discount sum.
6. `average_item_price`: Weighted average price per unit.
7. `average_discount_rate`: Mean promotional discount rate.
8. `unique_categories`: Number of unique product categories.
9. `unique_departments`: Number of unique product departments.
10. `unique_products`: Number of distinct SKUs in order.
11. `days_for_shipment_scheduled`: Contractual delivery SLA promised to customer (days).
12. `latitude`: Store geographic origin latitude.
13. `longitude`: Store geographic origin longitude.
14. `order_month`: Calendar month of placement ($1\dots 12$).
15. `order_quarter`: Calendar quarter ($1\dots 4$).
16. `order_day`: Day of month ($1\dots 31$).
17. `order_dayofweek`: Day of week ($0 = \text{Monday}\dots 6 = \text{Sunday}$).
18. `order_hour`: Hour of order placement ($0\dots 23$).
19. `is_weekend`: Binary flag for Saturday/Sunday.
20. `is_expedited_shipping`: Binary indicator for First Class / Same Day shipping.
21. `is_multi_item_order`: Binary flag indicating order complexity ($>1$ item).
22. `average_quantity_per_item`: Average units per line item.
23. `effective_discount_ratio`: $\text{total\_discount} / \text{gross\_order\_value}$.
24. `is_domestic_destination`: Binary flag indicating origin and destination in same country.
25. `is_same_state`: Binary flag indicating origin and destination in same state.

### 4.2 Categorical Predictors (10 Features)
1. `shipping_mode`: Contractual carrier tier (`Standard Class`, `First Class`, `Second Class`, `Same Day`).
2. `customer_segment`: Market segment (`Consumer`, `Corporate`, `Home Office`).
3. `customer_country`: Customer nationality (`EE. UU.`, `Puerto Rico`).
4. `customer_state`: Customer billing state (US/PR states).
5. `customer_city`: Customer billing municipality.
6. `market`: Global trade theatre (`Europe`, `LATAM`, `Pacific Asia`, `USCA`, `Africa`).
7. `order_region`: Granular geographic sales region ($23$ macro-regions).
8. `order_country`: Destination country ($164$ sovereign nations).
9. `type`: Payment / transaction mechanism (`PAYMENT`, `TRANSFER`, `DEBIT`, `CASH`).
10. `order_time_of_day`: Circadian placement window (`Morning`, `Afternoon`, `Evening`, `Night`).

---

## 5. Data Preprocessing & ColumnTransformer

To eliminate data leakage, the feature transformation pipeline was constructed using `sklearn.compose.ColumnTransformer` and encapsulated within a `sklearn.pipeline.Pipeline`:

```
Raw Predictors (35)
  ├── 25 Numerical Features  ──> [ StandardScaler ] ─────────────────────┐
  │                                                                      ▼
  └── 10 Categorical Features ──> [ OneHotEncoder(handle_unknown='ignore') ] ──> Concatenated Sparse Vector (840-dim)
                                                                                  │
                                                                                  ▼
                                                                     [ LogisticRegression(C=0.1) ]
```

### Key Engineering Safeguards
1. **Fit-Transform Isolation:** The scaler parameters (mean $\mu$, variance $\sigma^2$) and encoder category registries were computed **exclusively on the 39,950 training rows**. Validation data is strictly passed through `.transform()`.
2. **Handling Unseen Categorical Levels:** `OneHotEncoder(handle_unknown='ignore', sparse_output=False)` guarantees that novel destination cities, countries, or regions encountered in future periods do not crash the pipeline. Unseen levels are encoded as all-zero vectors.
3. **Dimensionality:** The 10 categorical columns expand into 815 binary indicator columns, resulting in an 840-dimensional encoded feature space.

---

## 6. Baseline Benchmark (DummyClassifier)

A non-learning baseline model was trained using `sklearn.dummy.DummyClassifier(strategy="most_frequent")`.
- **Strategy:** Because the training set possesses a majority positive rate of $57.39\%$, the DummyClassifier unconditionally predicts $\hat{y} = 1$ for every transaction.
- **Train Performance:** Accuracy = $57.39\%$, Precision = $0.5739$, Recall = $1.0000$, F1 = $0.7293$, ROC-AUC = $0.5000$.
- **Validation Performance:** Accuracy = $56.66\%$, Precision = $0.5666$, Recall = $1.0000$, F1 = $0.7234$, ROC-AUC = $0.5000$, PR-AUC = $0.5666$.

### Structural Flaws of the Naive Baseline
- **Zero Specificity:** Specificity = $0.0000$, False Positive Rate = $1.0000$. The baseline incorrectly flags all 4,280 on-time validation shipments as late.
- **Operational Non-Viability:** In a production supply chain, flagging 100% of shipments triggers unwarranted carrier expediting fees, customer panic alerts, and warehouse disruption.

---

## 7. Logistic Regression Pipeline & Hyperparameter Tuning

We evaluated inverse regularization parameter $C \in \{0.001, 0.01, 0.1, 1.0, 10.0\}$ across both unweighted (`class_weight=None`) and balanced (`class_weight='balanced'`) penalty regimes on the validation set:

| Regularization ($C$) | Class Weight | Val Accuracy | Val Balanced Acc | Val Precision | Val Recall | Val F1-Score | Val ROC-AUC | Val PR-AUC |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0.001 | None | 0.6941 | 0.7119 | 0.8300 | 0.5786 | 0.6819 | 0.7391 | 0.8319 |
| 0.010 | None | 0.7052 | 0.7247 | 0.8538 | 0.5790 | 0.6900 | 0.7391 | 0.8308 |
| **0.100** | **None** | **0.7058** | **0.7261** | **0.8606** | **0.5736** | **0.6884** | **0.7432** | **0.8332** |
| 1.000 | None | 0.6959 | 0.7122 | 0.8232 | 0.5901 | 0.6874 | 0.7412 | 0.8315 |
| 10.000 | None | 0.6955 | 0.7107 | 0.8163 | 0.5970 | 0.6896 | 0.7401 | 0.8304 |
| 0.001 | balanced | 0.6941 | 0.7119 | 0.8300 | 0.5786 | 0.6819 | 0.7395 | 0.8322 |
| 0.010 | balanced | 0.7123 | 0.7351 | 0.8873 | 0.5640 | 0.6896 | 0.7388 | 0.8306 |
| 0.100 | balanced | 0.6964 | 0.7210 | 0.8814 | 0.5365 | 0.6670 | 0.7426 | 0.8328 |
| 1.000 | balanced | 0.6925 | 0.7152 | 0.8620 | 0.5445 | 0.6674 | 0.7407 | 0.8312 |
| 10.000 | balanced | 0.6915 | 0.7135 | 0.8555 | 0.5481 | 0.6681 | 0.7393 | 0.8300 |

### Selected Configuration
- **Optimal Hyperparameters:** $C = 0.1$, `class_weight = None`, `penalty = 'l2'`, `solver = 'lbfgs'`, `max_iter = 1000`.
- **Rationale:** $C=0.1$ achieved the highest discrimination capacity (**ROC-AUC: 0.7432**, **PR-AUC: 0.8332**) while imposing moderate L2 shrinkage that curbs coefficient inflation across the 815 one-hot categorical features.

---

## 8. Comprehensive Model Evaluation & Comparison

| Model / Split | Threshold | Accuracy | Precision | Recall | F1-Score | Balanced Acc | ROC-AUC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Dummy Baseline (Train)** | 0.50 | 0.5739 | 0.5739 | 1.0000 | 0.7293 | 0.5000 | 0.5000 | 0.5739 |
| **Dummy Baseline (Val)** | 0.50 | 0.5666 | 0.5666 | 1.0000 | 0.7234 | 0.5000 | 0.5000 | 0.5666 |
| **Logistic Regression (Train, T=0.50)** | 0.50 | 0.7159 | 0.8778 | 0.5866 | 0.7033 | 0.7383 | 0.7710 | 0.8525 |
| **Logistic Regression (Val, T=0.50)** | 0.50 | 0.7058 | 0.8606 | 0.5736 | 0.6884 | 0.7261 | 0.7432 | 0.8332 |
| **Logistic Regression (Val, T=0.45)** | 0.45 | 0.6845 | 0.7532 | 0.6592 | 0.7031 | 0.6884 | 0.7432 | 0.8332 |

### Train vs. Validation Generalization Analysis
- Training Accuracy: $71.59\%$ vs. Validation Accuracy: $70.58\%$ ($\Delta = 1.01\%$).
- Training ROC-AUC: $0.7710$ vs. Validation ROC-AUC: $0.7432$ ($\Delta = 0.0278$).
- Training PR-AUC: $0.8525$ vs. Validation PR-AUC: $0.8332$ ($\Delta = 0.0193$).

The minimal gap between training and out-of-time validation metrics indicates strong empirical generalization across this specific chronological partition. However, this does not constitute mathematical proof of the absence of overfitting across all sub-cohorts, rare categories, or future temporal regimes (which will be rigorously tested on the held-out test partition). L2 regularization ($C=0.1$) acts to constrain coefficient variance, maintaining stable aggregate performance across validation time horizons.

---

## 9. Confusion Matrix & Error Breakdown

Evaluation on the 9,876 validation orders yields the following confusion matrix breakdown:

### 9.1 Dummy Baseline vs. Logistic Regression ($T=0.50$)

```
                   DUMMY BASELINE (VAL)                      LOGISTIC REGRESSION (T=0.50, VAL)
                Predicted 0      Predicted 1                  Predicted 0      Predicted 1
Actual 0 (On-Time)    0 (0.0%)     4,280 (100.0%)          3,760 (87.9%)       520 (12.1%)
Actual 1 (Late)       0 (0.0%)     5,596 (100.0%)          2,386 (42.6%)     3,210 (57.4%)
```

### 9.2 Error Cost Trade-Off Analysis
1. **False Positives ($FP = 520$, $FPR = 12.15\%$):**
   - Shipments predicted to be late that actually arrive on time.
   - **Operational Impact:** Low/Controlled. Incurring unnecessary proactive monitoring or expedited carrier alerts for only 520 shipments out of 4,280 on-time orders (compared to 4,280 false alarms under the Dummy baseline).
2. **False Negatives ($FN = 2,386$, $FNR = 42.64\%$):**
   - Shipments predicted to be on time that actually arrive late.
   - **Operational Impact:** Late delivery without prior warning, resulting in missed customer expectations and reactive dispute handling.
   - **Remediation:** Lowering the operating threshold to $0.45$ recovers 479 additional delayed shipments, reducing false negatives from 2,386 to 1,907.

---

## 10. ROC & Precision-Recall Curve Analysis

### 10.1 Receiver Operating Characteristic (ROC)
- **Validation ROC-AUC:** **0.7432**
- Demonstrates strong discriminative capability across all threshold permutations.
- At threshold 0.50, the True Positive Rate (Recall) is $57.36\%$ with a False Positive Rate of only $12.15\%$, representing an operating point substantially superior to the line of no-discrimination.

### 10.2 Precision-Recall (PR) Curve
- **Validation PR-AUC:** **0.8332**
- **Baseline Prevalence:** $56.66\%$ (represented by the horizontal dashed no-skill line).
- Across the high-confidence recall domain ($[0.0, 0.55]$), the model sustains precision in excess of $85\%$, confirming that when LogiPredict flags a shipment as high-risk, the probability of an actual delay is extraordinarily high.

---

## 11. Threshold Sensitivity & Operating Point Selection

To guide operational deployment, we evaluated model performance across decision thresholds $T \in [0.20, 0.80]$:

| Threshold ($T$) | Accuracy | Balanced Acc | Precision | Recall | F1-Score | Specificity | False Positives | False Negatives | Operational Fit |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 0.20 | 0.5666 | 0.5000 | 0.5666 | 1.0000 | 0.7234 | 0.0000 | 4,280 | 0 | Naive majority (all late) |
| 0.30 | 0.5708 | 0.5067 | 0.5700 | 0.9877 | 0.7228 | 0.0257 | 4,170 | 69 | Maximum recall |
| 0.40 | 0.6332 | 0.6104 | 0.6458 | 0.7809 | 0.7069 | 0.4397 | 2,398 | 1,226 | Balanced coverage |
| **0.45** | **0.6845** | **0.6884** | **0.7532** | **0.6592** | **0.7031** | **0.7175** | **1,209** | **1,907** | **Optimal F1-Score Operating Point** |
| **0.50** | **0.7058** | **0.7261** | **0.8606** | **0.5736** | **0.6884** | **0.8785** | **520** | **2,386** | **Default / High-Precision Point** |
| 0.55 | 0.6973 | 0.7215 | 0.8793 | 0.5400 | 0.6691 | 0.9028 | 416 | 2,574 | High-cost intervention |
| 0.60 | 0.6943 | 0.7192 | 0.8813 | 0.5322 | 0.6636 | 0.9061 | 402 | 2,618 | Conservative alerts |
| 0.70 | 0.6936 | 0.7187 | 0.8818 | 0.5304 | 0.6624 | 0.9068 | 399 | 2,628 | Extremely conservative |
| 0.80 | 0.6425 | 0.6784 | 0.9115 | 0.4087 | 0.5643 | 0.9481 | 222 | 3,309 | Extreme precision |

### Deployment Strategy Recommendations
1. **Default Mode ($T = 0.50$): Proactive Customer Notification**
   - Used when automated notification or premium courier re-routing carries moderate cost.
   - Precision: **86.06%**. 8.6 out of 10 automated notifications sent to customers are justified.
2. **Aggressive Risk Mitigation ($T = 0.45$): Critical Enterprise Accounts**
   - Used for VIP clients or enterprise SLA fulfillment contracts where late delivery penalties are severe.
   - Precision: **75.32%**, Recall: **65.92%**, F1: **0.7031**.

---

## 12. Feature Importance & Coefficient Interpretation

Logistic regression models the log-odds of late delivery as a linear combination of standardized and one-hot encoded features:
$$\log\left(\frac{P(\text{Late})}{1 - P(\text{Late})}\right) = \beta_0 + \sum_{i=1}^{840} \beta_i x_i$$
$$\text{Odds Ratio (OR)} = \exp(\beta_i)$$

> [!NOTE] Observational Association vs. Physical Causation
> Logistic regression coefficients reflect adjusted conditional statistical associations (log-odds changes) within historical observational data and do not establish direct physical or operational causation. While shipping mode contracts directly define SLA margins, localized positive or negative coefficients (such as specific customer cities) describe historical statistical risk adjustments rather than verified physical mechanisms (such as terminal bottlenecks or warehouse delays), which would require unobserved ground telemetry to establish causally.

### 12.1 Top 10 Risk-Increasing Drivers (Positive Coefficients)

| Rank | Feature Name | Coefficient ($\beta$) | Odds Ratio ($\exp(\beta)$) | Operational Context / Empirical Association |
| :---: | :--- | :---: | :---: | :--- |
| 1 | `shipping_mode_First Class` | **+2.8982** | **18.14** | Tight 1-day contractual SLA leaves minimal buffer for transit variance. |
| 2 | `shipping_mode_Second Class` | **+0.8368** | **2.31** | 2-day delivery SLA experiences higher risk of exceeding schedule. |
| 3 | `is_expedited_shipping` | **+0.7712** | **2.16** | Priority processing flag correlated with aggressive delivery commitments. |
| 4 | `customer_city_Victorville` | **+0.4539** | **1.57** | Historical orders to this destination show elevated delay odds. |
| 5 | `customer_city_Tustin` | **+0.4234** | **1.53** | Historical orders to this destination show elevated delay odds. |
| 6 | `customer_city_Denton` | **+0.4145** | **1.51** | Historical orders to this destination show elevated delay odds. |
| 7 | `customer_city_Orlando` | **+0.3660** | **1.44** | Historical orders to this destination show elevated delay odds. |
| 8 | `customer_city_Peoria` | **+0.3557** | **1.43** | Historical orders to this destination show elevated delay odds. |
| 9 | `customer_city_Bellflower` | **+0.3377** | **1.40** | Historical orders to this destination show elevated delay odds. |
| 10 | `customer_city_West Chester` | **+0.3220** | **1.38** | Historical orders to this destination show elevated delay odds. |

### 12.2 Top 10 Risk-Decreasing Drivers (Negative Coefficients)

| Rank | Feature Name | Coefficient ($\beta$) | Odds Ratio ($\exp(\beta)$) | Operational Context / Empirical Association |
| :---: | :--- | :---: | :---: | :--- |
| 1 | `shipping_mode_Same Day` | **-2.5441** | **0.079** | Dedicated courier handling strongly correlates with punctual arrival. |
| 2 | `shipping_mode_Standard Class`| **-0.9915** | **0.371** | Generous 4-day scheduled window provides ample buffer to absorb delays. |
| 3 | `customer_city_Chula Vista` | **-0.5630** | **0.569** | Historical orders to this destination show reduced delay odds. |
| 4 | `customer_city_Jamaica` | **-0.4728** | **0.623** | Historical orders to this destination show reduced delay odds. |
| 5 | `customer_city_Hamilton` | **-0.3751** | **0.687** | Historical orders to this destination show reduced delay odds. |
| 6 | `customer_city_Costa Mesa` | **-0.3617** | **0.696** | Historical orders to this destination show reduced delay odds. |
| 7 | `customer_city_El Paso` | **-0.3496** | **0.705** | Historical orders to this destination show reduced delay odds. |
| 8 | `order_country_Kenia` | **-0.3428** | **0.710** | International routing with generous delivery buffers. |
| 9 | `customer_city_Tallahassee` | **-0.3339** | **0.716** | Historical orders to this destination show reduced delay odds. |
| 10 | `order_country_Finlandia` | **-0.3320** | **0.717** | Historical orders to this destination show reduced delay odds. |

### 12.3 Key Operational Takeaway: The SLA Paradox
The strongest predictor of delay in the logistics dataset is not shipment distance or package volume, but **contractual delivery SLA tightness**. Standard Class shipments have a 4-day scheduled window, allowing carriers to absorb rail and road delays. In contrast, First Class shipments require 1-day delivery; any minor sorting delay at origin instantly breaches the SLA, resulting in an Odds Ratio of $18.14$.

---

## 13. Diagnostic Visualizations Catalog

Six publication-grade figures were generated in [`reports/figures/`](figures):

1. **[`01_baseline_confusion_matrix.png`](figures/01_baseline_confusion_matrix.png):** Side-by-side comparison of Dummy Baseline and Logistic Regression ($T=0.50$) confusion matrices on the validation set, showing sample counts and normalized percentages.
2. **[`02_baseline_roc_curve.png`](figures/02_baseline_roc_curve.png):** ROC curve illustrating the $\text{AUC} = 0.7432$ trajectory, the $\text{AUC} = 0.50$ random baseline, and the operating point at threshold $0.50$ ($\text{FPR} = 0.1215, \text{TPR} = 0.5736$).
3. **[`03_baseline_pr_curve.png`](figures/03_baseline_pr_curve.png):** Precision-Recall curve highlighting $\text{PR-AUC} = 0.8332$, the prevalence line ($0.5666$), and high-precision regime ($>85\%$).
4. **[`04_baseline_threshold_tuning.png`](figures/04_baseline_threshold_tuning.png):** Multi-metric trajectory of Precision, Recall, F1-Score, and Balanced Accuracy across thresholds $0.20$ to $0.80$, highlighting $T=0.50$ (default) and $T=0.45$ (optimal F1).
5. **[`05_model_comparison_baseline.png`](figures/05_model_comparison_baseline.png):** Grouped bar chart comparing Dummy Baseline vs. Logistic Regression across all core classification metrics.
6. **[`06_logistic_regression_coefficients.png`](figures/06_logistic_regression_coefficients.png):** Horizontal diverging bar chart illustrating the top 10 risk-increasing and top 10 risk-decreasing coefficients.

---

## 14. Limitations of the Baseline Model

While Logistic Regression provides a robust, interpretable, and reproducible benchmark, it exhibits key architectural limitations:
1. **Linear Additivity Assumption:** Logistic Regression assumes log-odds change monotonically with individual features. It cannot natively capture complex non-linear interactions (e.g., how shipping mode vulnerability varies across weather seasons or holiday shopping volume surges) without manual interaction engineering.
2. **Sensitivity to Sparse High-Cardinality One-Hot Encoding:** One-hot encoding produces 840 features. Rare customer cities and destination countries receive noisy coefficient estimates that require heavy regularization to prevent overfitting.
3. **Suboptimal Recall at Standard Threshold:** At threshold 0.50, recall is $57.36\%$, leaving $42.64\%$ of delayed shipments undetected.
4. **Absence of Tree-Based Decision Boundaries:** Real-world logistics constraints operate on step functions (e.g., cutoff times: orders placed after 15:00 miss same-day outbound trucks), which decision trees capture naturally.

---

## 15. Phase 3.2 Machine Learning Roadmap

Phase 3.2 will build directly upon this verified baseline by introducing non-linear tree-based ensemble algorithms:

```
Phase 3.1: Linear Baseline (Completed)
  ├── DummyClassifier (Benchmark: ROC-AUC 0.5000)
  └── Logistic Regression Pipeline (Achieved: ROC-AUC 0.7432, PR-AUC 0.8332)
                               │
                               ▼
Phase 3.2: Advanced Ensemble Modeling (Next Step)
  ├── Random Forest Classifier (Bagging & Feature Subsampling)
  ├── LightGBM / XGBoost / CatBoost (Gradient Boosted Trees)
  ├── Bayesian Hyperparameter Optimization (Optuna)
  ├── Probability Calibration (Isotonic & Sigmoid Regression)
  └── Explainability & Feature Attribution (TreeSHAP)
```

### Specific Phase 3.2 Deliverables:
1. **Tree Ensembles:** Train and compare Random Forest, LightGBM, and XGBoost on the identical 35 KEEP features.
2. **Target Benchmark:** Exceed the Phase 3.1 baseline ($\text{ROC-AUC} > 0.78$, $\text{Recall} > 65\%$ at $\text{Precision} \ge 80\%$).
3. **SHAP Integration:** Compute TreeSHAP summary plots, beeswarm plots, and force plots for individual order risk explanation.
4. **Final Test Set Evaluation:** Benchmark the winning production champion model against `data/features/test.csv`.

