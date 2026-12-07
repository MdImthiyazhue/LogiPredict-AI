# PHASE 3.2 ADVANCED MODEL BENCHMARK REPORT
## LogiPredict AI — Intelligent Shipment Risk Prediction & Logistics Copilot

**Author:** LogiPredict AI Machine Learning Engineering Team  
**Date:** November 5, 2026  
**Status:** Completed & Validated  
**Artifact Directory:** `models/`  
**Figures Directory:** `reports/figures/`  
**Related Source Files:**
- [`src/models/advanced_models.py`](../src/models/advanced_models.py)
- [`src/evaluation/advanced_metrics.py`](../src/evaluation/advanced_metrics.py)
- [`scripts/train_advanced_models.py`](../scripts/train_advanced_models.py)
- [`tests/test_advanced_models.py`](../tests/test_advanced_models.py)

---

## 1. Objective and Methodology

### 1.1 Objective
Phase 3.2 determines whether non-linear tree-based ensemble algorithms (Random Forest, XGBoost, LightGBM, CatBoost) outperform the linear baseline established in Phase 3.1 (L2-regularized Logistic Regression) for predicting shipment delivery delays (`late_delivery_risk`) strictly at **order placement time** ($\tau_{\text{order}}$).

### 1.2 Evaluation Methodology
* **Evaluation Criteria:** Models are benchmarked across discrimination metrics (**ROC-AUC**, **PR-AUC**), decision metrics (**F1-Score**, **Balanced Accuracy**, **Accuracy**, **Precision**, **Recall**), probabilistic calibration (**Brier Score**), computational efficiency (**Training Duration**, **Inference Latency** per 1,000 samples), and interpretability (**TreeSHAP**).
* **Strict Temporal Isolation:** All feature preprocessing, ordinal encoding, and hyperparameter searches were fitted **exclusively on the 39,950 training orders** (2015–2016). Model selection and threshold tuning were conducted strictly on the **9,876 chronological validation orders** (H1 2017). The **13,068 test orders** (H2 2017–2018) remained strictly held out and untouched.

---

## 2. Dataset and Feature Details

### 2.1 Chronological Partitions

| Partition Split | Time Span | Total Orders | Late Deliveries ($y=1$) | On-Time Deliveries ($y=0$) | Delay Rate (%) | Role in Phase 3.2 |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Train Set** | 2015-01-01 to 2016-12-31 | 39,950 | 22,928 | 17,022 | 57.39% | Pipeline fitting & Optuna hyperparameter tuning |
| **Validation Set** | 2017-01-01 to 2017-06-30 | 9,876 | 5,596 | 4,280 | 56.66% | Model benchmarking, calibration & threshold tuning |
| **Test Set** | 2017-07-01 to 2018-01-31 | 13,068 | 7,523 | 5,545 | 57.57% | **HELD OUT / UNTOUCHED** |

### 2.2 Feature Taxonomy & Leakage Invariants
Exactly the **35 approved KEEP predictors** from Phase 2.7 were utilized:
* **25 Numerical Features:** `items_in_order`, `total_quantity`, `order_total_value`, `gross_order_value`, `total_discount`, `average_item_price`, `average_discount_rate`, `unique_categories`, `unique_departments`, `unique_products`, `days_for_shipment_scheduled`, `latitude`, `longitude`, `order_month`, `order_quarter`, `order_day`, `order_dayofweek`, `order_hour`, `is_weekend`, `is_expedited_shipping`, `is_multi_item_order`, `average_quantity_per_item`, `effective_discount_ratio`, `is_domestic_destination`, `is_same_state`.
* **10 Categorical Features:** `shipping_mode`, `customer_segment`, `customer_country`, `customer_state`, `customer_city`, `market`, `order_region`, `order_country`, `type`, `order_time_of_day`.
* **9 Excluded Columns:** Identifiers (`order_id`), timestamps (`order_date`, `order_year`), post-dispatch financial columns (`total_order_profit`, `order_profit_margin`), the target itself (`late_delivery_risk`), and unpooled high-cardinality geographic features (`order_state`, `order_city`, `customer_zipcode`).
* **Zero Leakage Guarantee:** Post-dispatch transit features (`days_for_shipping_real`, `delivery_status`, shipping dates) were completely excluded.

---

## 3. Model Preprocessing & Configurations

Each algorithm utilized an architecture tailored to its structural strengths:

1. **Random Forest (`RandomForestClassifier`):**
   * Preprocessor: `ColumnTransformer` with `OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)` on 10 categoricals, `passthrough` on 25 numericals.
   * Architecture: Ensemble of bagged decision trees with bootstrap sampling.
2. **XGBoost (`XGBClassifier`):**
   * Preprocessor: Identical `OrdinalEncoder` preprocessor.
   * Architecture: Gradient boosted trees with `tree_method='hist'` for optimized binning and sub-second batch training.
3. **LightGBM (`LGBMClassifier`):**
   * Preprocessor: Identical `OrdinalEncoder` preprocessor.
   * Architecture: Leaf-wise tree growth (`num_leaves=34`) with histogram-based split finding.
4. **CatBoost (`CatBoostModelWrapper`):**
   * Preprocessor: Native categorical feature handling (`cat_features=CATEGORICAL_FEATURES`).
   * Architecture: Symmetric (oblivious) decision trees with ordered target statistics and random permutations, bypassing manual dummy encoding.
5. **Logistic Regression (Phase 3.1 Baseline):**
   * Preprocessor: `ColumnTransformer` with `StandardScaler` on numericals and `OneHotEncoder(handle_unknown='ignore')` on categoricals (840-dimensional space).
   * Architecture: L2-regularized linear model ($C=0.1$, L-BFGS solver).

---

## 4. Hyperparameter Search Methodology

Hyperparameter optimization was executed using **Optuna (Tree-structured Parzen Estimator, TPE)** maximizing **Validation ROC-AUC**:

| Model | Hyperparameter Search Space | Optimal Selected Parameters | Optuna Trials | Tuning Duration |
| :--- | :--- | :--- | :---: | :---: |
| **Random Forest** | `n_estimators` $\in [100, 150, 200]$<br>`max_depth` $\in [6, 14]$<br>`min_samples_split` $\in [2, 10]$<br>`min_samples_leaf` $\in [1, 5]$ | `n_estimators`: 150<br>`max_depth`: 11<br>`min_samples_split`: 3<br>`min_samples_leaf`: 1 | 8 | 17.89s |
| **XGBoost** | `n_estimators` $\in [100, 150, 200]$<br>`max_depth` $\in [4, 8]$<br>`learning_rate` $\in [0.03, 0.15]$<br>`subsample` $\in [0.7, 0.95]$<br>`colsample_bytree` $\in [0.7, 0.95]$ | `n_estimators`: 100<br>`max_depth`: 4<br>`learning_rate`: 0.1429<br>`subsample`: 0.9081<br>`colsample_bytree`: 0.7531 | 10 | 6.70s |
| **LightGBM** | `n_estimators` $\in [100, 150, 200]$<br>`max_depth` $\in [4, 8]$<br>`num_leaves` $\in [15, 63]$<br>`learning_rate` $\in [0.03, 0.15]$<br>`subsample` $\in [0.7, 0.95]$<br>`colsample_bytree` $\in [0.7, 0.95]$ | `n_estimators`: 150<br>`max_depth`: 5<br>`num_leaves`: 34<br>`learning_rate`: 0.0464<br>`subsample`: 0.9072<br>`colsample_bytree`: 0.7892 | 10 | 6.08s |
| **CatBoost** | `iterations` $\in [100, 150, 200]$<br>`depth` $\in [4, 8]$<br>`learning_rate` $\in [0.03, 0.15]$<br>`l2_leaf_reg` $\in [1.0, 10.0]$ | `iterations`: 150<br>`depth`: 7<br>`learning_rate`: 0.0495<br>`l2_leaf_reg`: 5.6806 | 8 | 45.58s |

---

## 5. Comprehensive Validation Results & Model Comparison

All models were evaluated on the 9,876 validation observations at the default threshold $T = 0.50$:

| Model | ROC-AUC | PR-AUC | F1-Score | Accuracy | Precision | Recall | Balanced Acc | Brier Score | Train Time (s) | Latency (ms/1k) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 🏆 **CatBoost** | **0.7738** | **0.8523** | **0.7012** | **0.7206** | **0.8898** | **0.5786** | **0.7425** | **0.1767** | 45.58 | 4.04 |
| 🥈 **XGBoost** | 0.7724 | 0.8516 | 0.7025 | 0.7198 | 0.8818 | 0.5838 | 0.7407 | 0.1776 | 6.70 | **3.27** |
| 🥉 **LightGBM** | 0.7707 | 0.8508 | 0.7016 | 0.7203 | 0.8872 | 0.5802 | 0.7419 | 0.1772 | **6.08** | 4.40 |
| **Random Forest** | 0.7696 | 0.8499 | 0.7016 | 0.7207 | 0.8892 | 0.5793 | 0.7425 | 0.1776 | 17.89 | 5.75 |
| **Logistic Regression (Baseline)** | 0.7432 | 0.8332 | 0.6884 | 0.7058 | 0.8606 | 0.5736 | 0.7261 | 0.1903 | 2.45 | 16.64 |

### Confusion Matrix Breakdown ($T=0.50$, Validation $N=9,876$)

| Model | True Positives ($TP$) | True Negatives ($TN$) | False Positives ($FP$) | False Negatives ($FN$) | False Positive Rate ($FPR$) | Specificity |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 🏆 **CatBoost** | **3,238** | **3,879** | **401** | **2,358** | **9.37%** | **90.63%** |
| **Random Forest** | 3,242 | 3,876 | 404 | 2,354 | 9.44% | 90.56% |
| **LightGBM** | 3,247 | 3,868 | 412 | 2,349 | 9.63% | 90.37% |
| **XGBoost** | 3,267 | 3,842 | 438 | 2,329 | 10.23% | 89.77% |
| **Logistic Regression (Baseline)** | 3,210 | 3,760 | 520 | 2,386 | 12.15% | 87.85% |

---

## 6. Comparison with Logistic Regression Baseline

All four advanced tree models strictly outperform the Phase 3.1 Logistic Regression baseline across all primary predictive and operational criteria:

1. **Discrimination Lift:**
   * CatBoost achieves a **$+0.0306$ ROC-AUC lift** ($0.7738$ vs. $0.7432$) and **$+0.0191$ PR-AUC lift** ($0.8523$ vs. $0.8332$).
   * Even the fastest gradient booster (LightGBM) achieves $+0.0275$ ROC-AUC lift.
2. **False Alarm Reduction:**
   * Logistic Regression incurred 520 False Positives on the validation set ($12.15\%$ false positive rate).
   * CatBoost reduces False Positives to **401** ($9.37\%$ false positive rate), representing a **$22.9\%$ relative reduction in false alarms**.
   * Out of every 10 orders CatBoost flags as delayed at threshold 0.50, **8.9 are genuine delays** (Precision: $88.98\%$).
3. **Inference Latency Advantage:**
   * Logistic Regression required $16.64$ ms per 1,000 samples due to the sparse matrix operations over 840 one-hot encoded dummy dimensions.
   * Tree models operate on 35 compact features, reducing latency by **$74\%$–$80\%$** ($3.27$ ms for XGBoost, $4.04$ ms for CatBoost).

---

## 7. Constrained Threshold Optimization

To adapt model inference to distinct supply-chain operational priorities, decision thresholds were evaluated across $T \in [0.20, 0.80]$ for the champion model (CatBoost):

| Threshold ($T$) | Accuracy | Balanced Acc | Precision | Recall | F1-Score | False Positives ($FP$) | False Negatives ($FN$) | Operational Regime |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 0.20 | 0.5932 | 0.5306 | 0.5821 | 1.0000 | 0.7358 | 4,018 | 0 | Blanket carrier expediting |
| 0.35 | 0.5937 | 0.5313 | 0.5824 | 0.9995 | **0.7360** | 4,010 | 3 | **Peak F1 Threshold** |
| 0.40 | 0.6483 | 0.6201 | 0.6477 | 0.8318 | 0.7283 | 2,532 | 941 | High-recall monitoring |
| **0.42** | **0.7092** | **0.7212** | **0.8140** | **0.6310** | **0.7109** | **807** | **2,065** | **Optimal Constrained Operating Point** |
| 0.45 | 0.7202 | 0.7419 | 0.8882 | 0.5792 | 0.7011 | 408 | 2,355 | Balanced high-precision |
| **0.50** | **0.7206** | **0.7425** | **0.8898** | **0.5786** | **0.7012** | **401** | **2,358** | **Default Production Point** |
| 0.60 | 0.7206 | 0.7425 | 0.8898 | 0.5786 | 0.7012 | 401 | 2,358 | Stable conservative tier |
| 0.80 | 0.6625 | 0.6971 | 0.9294 | 0.4376 | 0.5951 | 186 | 3,147 | Extreme confidence alerts |

### Target Constraint Evaluation
1. **Best F1-Score:** Achieved at threshold **$T = 0.35$** ($\text{F1} = 0.7360$, $\text{Precision} = 58.24\%$, $\text{Recall} = 99.95\%$). Captures virtually all delayed orders, but incurs high false alarms ($FP = 4,010$).
2. **Best Recall subject to $\text{Precision} \ge 80\%$:** Achieved at threshold **$T = 0.42$** ($\text{Recall} = \mathbf{63.10\%}$, $\text{Precision} = \mathbf{81.40\%}$, $\text{F1} = 0.7109$).
3. **Best Precision subject to $\text{Recall} \ge 60\%$:** Achieved at threshold **$T = 0.42$** ($\text{Precision} = \mathbf{81.40\%}$, $\text{Recall} = \mathbf{63.10\%}$).

**Operational Trade-Off Insight:** Threshold $T = 0.42$ represents the ideal business compromise for proactive interventions. Compared to the default $0.50$ threshold, shifting to $T=0.42$ captures **293 additional delayed shipments** (increasing recall from $57.86\%$ to $63.10\%$) while sustaining precision well above the $80\%$ operational threshold ($81.40\%$).

---

## 8. Calibration Analysis (Reliability Diagram)

Probability calibration measures how closely predicted probabilities mirror empirical event frequencies:
$$\text{Brier Score} = \frac{1}{N} \sum_{i=1}^N (P_i - y_i)^2$$

* **Baseline Logistic Regression:** Brier Score = **0.1903**. Tended to output clustered probabilities around the training mean, underestimating uncertainty at the extremes.
* **CatBoost:** Brier Score = **0.1767** (a $7.1\%$ calibration improvement).
* **LightGBM:** Brier Score = **0.1772**.
* **XGBoost & Random Forest:** Brier Score = **0.1776**.

As depicted in [`reports/figures/12_advanced_calibration_curves.png`](figures/12_advanced_calibration_curves.png), CatBoost and LightGBM trace the diagonal line of perfect calibration closely across the entire probability range $[0.1, 0.9]$, confirming that CatBoost probability outputs can be interpreted directly as well-calibrated percentage risks.

---

## 9. Feature Importance & TreeSHAP Interpretation

TreeSHAP values were computed on a representative stratified validation sample ($N=600$) using `shap.TreeExplainer`:

### Top 10 Predictive Features (CatBoost TreeSHAP)

| Rank | Feature Name | Mean Absolute SHAP ($|\phi|$) | Operational Association Description |
| :---: | :--- | :---: | :--- |
| 1 | `shipping_mode` | **1.3936** | Dominant driver. First Class significantly increases delay odds; Same Day and Standard Class lower delay odds. |
| 2 | `days_for_shipment_scheduled` | **0.2944** | Scheduled delivery SLA. 1-day schedules experience severe delay risk; 4-day schedules absorb variance. |
| 3 | `is_expedited_shipping` | **0.2412** | Indicator for premium fast shipping, tightly coupled with ambitious carrier transit promises. |
| 4 | `order_hour` | **0.2218** | **Non-linear operational cutoff.** Orders placed in late afternoon/evening miss same-day outbound trucks. |
| 5 | `order_time_of_day` | **0.0435** | Circadian placement window capturing multi-shift warehouse handoff dynamics. |
| 6 | `average_discount_rate` | **0.0138** | Promotional volume proxy; heavy promotional discounts correlate with warehouse picking backlogs. |
| 7 | `order_total_value` | **0.0137** | Financial scale; high-value multi-line orders require more complex multi-item verification. |
| 8 | `total_discount` | **0.0093** | Promotional intensity proxy. |
| 9 | `latitude` | **0.0092** | Origin store geography reflecting local carrier network density. |
| 10 | `longitude` | **0.0091** | Origin store spatial coordinates. |

### Key Discovery: The Non-Linear Order Hour Cutoff
In Phase 3.1, the linear logistic regression model failed to assign significant weight to `order_hour` because its relationship with delay is non-linear. TreeSHAP reveals that `order_hour` is the **4th most important predictor** in the dataset ($|\phi| = 0.2218$). As illustrated in the SHAP dependence plot ([`reports/figures/14_champion_shap_dependence.png`](figures/14_champion_shap_dependence.png)), orders placed before 14:00 experience negative delay log-odds, whereas orders placed after 15:00 experience a sharp step-function increase in delay probability due to missing daily carrier departure windows.

> [!NOTE] Associational Interpretation Guardrail
> All SHAP values quantify conditional additive contributions to the model's log-odds output within this dataset. They reflect historical statistical associations, not verified causal mechanisms. For example, high promotional discount rates correlate with higher delay odds in historical records, but this does not prove that discounts cause courier delay.

---

## 10. Diagnostic Visualizations Catalog

The following benchmark figures were generated in [`reports/figures/`](figures):

1. **[`07_advanced_model_comparison_roc.png`](figures/07_advanced_model_comparison_roc.png):** Multi-model ROC comparison highlighting CatBoost ($0.7738$), XGBoost ($0.7724$), LightGBM ($0.7707$), Random Forest ($0.7696$), and Baseline ($0.7432$).
2. **[`08_advanced_model_comparison_pr.png`](figures/08_advanced_model_comparison_pr.png):** Multi-model Precision-Recall curves illustrating substantial separation above the no-skill baseline ($0.5666$).
3. **[`09_advanced_models_metrics_benchmark.png`](figures/09_advanced_models_metrics_benchmark.png):** Grouped bar chart across ROC-AUC, PR-AUC, F1-Score, Accuracy, and Balanced Accuracy.
4. **[`10_advanced_models_confusion_matrices.png`](figures/10_advanced_models_confusion_matrices.png):** Five-panel confusion matrix benchmark at $T=0.50$ showing false alarm reduction in tree ensembles.
5. **[`11_advanced_threshold_tuning_champion.png`](figures/11_advanced_threshold_tuning_champion.png):** Threshold sensitivity curves for CatBoost illustrating optimal operating points ($T=0.35$ peak F1, $T=0.42$ constrained).
6. **[`12_advanced_calibration_curves.png`](figures/12_advanced_calibration_curves.png):** Reliability diagram comparing probability calibration across all five algorithms.
7. **[`13_champion_shap_summary.png`](figures/13_champion_shap_summary.png):** SHAP summary beeswarm plot demonstrating directional impacts of top features.
8. **[`14_champion_shap_dependence.png`](figures/14_champion_shap_dependence.png):** SHAP dependence plot for `shipping_mode` and `order_hour`.

---

## 11. Limitations and Overfitting Assessment

1. **Categorical Sparsity in High-Cardinality Fields:** While CatBoost handles categorical levels through ordered target statistics, rare geographic classes (e.g. municipal destinations with $<5$ observations) receive shrinkage toward global base rates.
2. **Generalization Across Temporal Regimes:** Validation data represents H1 2017. Although tree models demonstrate consistent performance with low variance, long-term concept drift (e.g., nationwide carrier contract changes) could alter the relationship between `shipping_mode` and delay risk.
3. **Absence of Real-Time Telemetry:** The model predicts strictly at order placement. It does not observe real-time weather alerts, port strikes, or road network congestion that arise after dispatch.

---

## 12. Recommended Model for Production Deployment

### Champion Selection: **CatBoost Classifier**
* **Primary Recommendation:** CatBoost is selected as the production champion model.
* **Justification:**
  1. **Top Performance:** Highest validation **ROC-AUC (0.7738)** and **PR-AUC (0.8523)** among all evaluated algorithms.
  2. **Superior Precision:** Highest precision at default threshold (**88.98%**), minimizing costly false alarm interventions.
  3. **Best Calibration:** Lowest Brier Score (**0.1767**), ensuring probabilities reflect true empirical delay likelihoods.
  4. **Efficient Production Latency:** Evaluates 1,000 orders in **4.04 ms**, well within real-time e-commerce checkout SLA requirements ($<50$ ms).
  5. **Strong Native Categorical Encoding:** Eliminates fragile sparse dummy transformations, reducing inference pipeline maintenance overhead.

### Recommended Operational Decision Threshold
* **Standard Automated Notification:** Operate at **$T = 0.50$** (Precision: $88.98\%$, Recall: $57.86\%$).
* **Proactive VIP / SLA Guarantee Re-Routing:** Operate at **$T = 0.42$** (Precision: $81.40\%$, Recall: $63.10\%$, F1: $0.7109$).

