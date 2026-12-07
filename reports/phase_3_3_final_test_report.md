# PHASE 3.3 FINAL INDEPENDENT TEST EVALUATION REPORT
## LogiPredict AI — Intelligent Shipment Risk Prediction & Logistics Copilot

**Author:** LogiPredict AI Machine Learning Engineering Team  
**Evaluation Date:** November 5, 2026  
**Evaluation Stage:** Final Independent Evaluation (Phase 3.3)  
**Evaluated Artifacts:**
- Champion Model: [`models/catboost_champion.joblib`](../models/catboost_champion.joblib)
- Benchmark Metadata: [`models/phase_3_2_benchmark_metadata.json`](../models/phase_3_2_benchmark_metadata.json)
- Comparison Baseline: [`models/baseline_logistic_regression.joblib`](../models/baseline_logistic_regression.joblib)
- Independent Test Set: [`data/features/test.csv`](../data/features/test.csv)
**Execution Script:** [`scripts/evaluate_test_set.py`](../scripts/evaluate_test_set.py)  
**Test Suite:** [`tests/test_final_evaluation.py`](../tests/test_final_evaluation.py)

---

## 1. Executive Summary & Experiment Freeze

### 1.1 Objective & Experiment Freeze
Phase 3.3 executes the final, independent evaluation of the **CatBoost Champion** on the previously held-out chronological test partition (`data/features/test.csv`).

To guarantee scientific validity and prevent test leakage:
* **Frozen Model Artifacts:** The CatBoost champion model ([`models/catboost_champion.joblib`](../models/catboost_champion.joblib)) and Phase 3.1 Logistic Regression baseline ([`models/baseline_logistic_regression.joblib`](../models/baseline_logistic_regression.joblib)) were **strictly frozen**. Neither model was retrained, fine-tuned, or re-calibrated.
* **Frozen Decision Thresholds:** Decision thresholds were fixed to the two pre-selected values determined during Phase 3.2 validation:
  1. **$T = 0.50$:** Standard automated notification threshold.
  2. **$T = 0.42$:** Constrained higher-recall threshold (optimizing recall subject to precision $\ge 80\%$).
* **No Post-Hoc Threshold Optimization:** No new threshold was searched or selected using test labels.

### 1.2 Core Evaluation Findings
* **Temporal Stability:** The CatBoost champion demonstrated consistent generalization across the independent test partition (H2 2017 to early 2018), achieving a Test **ROC-AUC of 0.7790** (vs. Validation $0.7738$, $\Delta = +0.0052$) and **PR-AUC of 0.8605** (vs. Validation $0.8523$, $\Delta = +0.0082$).
* **High Operational Precision ($T=0.50$):** CatBoost achieved **89.84% Precision** at the default threshold, correctly flagging 4,450 genuine delayed shipments while limiting false alarms to 503 orders across 13,068 shipments ($9.07\%$ False Positive Rate).
* **Controlled Intervention Operating Point ($T=0.42$):** Shifting to the pre-selected threshold of $0.42$ expanded test recall from $59.15\%$ to **$64.00\%$** (capturing 4,815 delays, an additional 365 shipments) while sustaining **82.06% Precision** and peak **F1 of 0.7191**.
* **Superiority over Baseline on Key Decision Metrics:** On the identical test partition, CatBoost outperformed the Phase 3.1 Logistic Regression baseline across primary discriminative and precision metrics ($+0.0194$ ROC-AUC, $+0.0151$ PR-AUC, $+3.61\%$ Precision, $-213$ False Positives, and $-29.7\%$ relative false alarm reduction). However, Logistic Regression achieved a marginally higher recall at the default $0.50$ threshold ($59.60\%$ vs. $59.15\%$, capturing 34 additional delayed shipments) because its linear boundary classified a small fraction of Standard Class shipments as positive, whereas CatBoost classified all Standard Class shipments as negative at $T=0.50$.

---

## 2. Test Dataset Verification

The independent test dataset ([`data/features/test.csv`](../data/features/test.csv)) was verified against the authoritative ground truth established in Phase 2.7 ([`reports/phase_2_7_integrity_audit.md`](phase_2_7_integrity_audit.md)) and [`data/features/split_summary.json`](../data/features/split_summary.json):

| Dimension | Expected / Authoritative Value | Observed Value in `test.csv` | Verification Status |
| :--- | :---: | :---: | :---: |
| **Total Order Count** | 13,068 | **13,068** | Verified (100% Match) |
| **Late Deliveries ($y=1$)** | 7,523 | **7,523** | Verified (100% Match) |
| **On-Time Deliveries ($y=0$)** | 5,545 | **5,545** | Verified (100% Match) |
| **Observed Delay Rate (%)** | 57.5681% | **57.5681%** (57.57%) | Verified (100% Match) |
| **Missing Values (Nulls)** | 0 | **0** | Verified (Zero Nulls) |
| **Approved Predictor Columns** | 35 | **35** | Verified (All 35 Present) |
| **Excluded / Leakage Columns** | 0 in modeling input | **0 in modeling input** | Verified (Zero Leakage) |

---

## 3. Final Independent Test Evaluation Results

Performance was evaluated on all 13,068 test orders. Metrics are reported in [`reports/phase_3_3_test_metrics.csv`](phase_3_3_test_metrics.csv):

| Model & Threshold | ROC-AUC | PR-AUC | Accuracy | Precision | Recall | F1-Score | Balanced Acc | Brier Score | FPR | FNR | Latency (ms/1k) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 🏆 **CatBoost Champion ($T=0.50$)** | **0.7790** | **0.8605** | **0.7264** | **0.8984** | **0.5915** | **0.7134** | **0.7504** | **0.1735** | **9.07%** | 40.85% | **4.40** |
| 🎯 **CatBoost Champion ($T=0.42$)** | **0.7790** | **0.8605** | **0.7122** | **0.8206** | **0.6400** | **0.7191** | **0.7251** | **0.1735** | 18.99% | **36.00%** | **4.40** |
| 📊 **Logistic Regression Baseline ($T=0.50$)** | 0.7596 | 0.8454 | 0.7127 | 0.8623 | 0.5960 | 0.7049 | 0.7335 | 0.1867 | 12.91% | 40.40% | 7.59 |

### 3.1 Confusion Matrix Breakdown on Test Partition ($N=13,068$)

```
             CatBoost (T=0.50)                    CatBoost (T=0.42)               Logistic Regression (T=0.50)
         Pred 0           Pred 1              Pred 0           Pred 1              Pred 0           Pred 1
Act 0   5,042 (90.9%)     503 (9.1%)         4,492 (81.0%)   1,053 (19.0%)        4,829 (87.1%)     716 (12.9%)
Act 1   3,073 (40.9%)   4,450 (59.1%)        2,708 (36.0%)   4,815 (64.0%)        3,039 (40.4%)   4,484 (59.6%)
```

* **False Positives at $T=0.50$:** CatBoost incurred **503 False Positives** compared to **716** for Logistic Regression, avoiding **213 unnecessary escalations** ($29.7\%$ false alarm reduction).
* **Recall Comparison at $T=0.50$:** Logistic Regression achieved slightly higher recall ($59.60\%$, 4,484 captured delays) than CatBoost ($59.15\%$, 4,450 captured delays, $\Delta = -34$ orders). This occurs because Logistic Regression's linear decision boundary classified 333 Standard Class shipments as positive (148 True Positives, 185 False Positives), whereas CatBoost's tree ensembles assigned all Standard Class shipments probabilities below $0.50$. CatBoost compensated with substantially higher precision ($89.84\%$ vs. $86.23\%$) and lower overall false alarms.
* **False Negatives at $T=0.42$:** Shifting to the pre-selected threshold of $0.42$ reduced False Negatives from **3,073 down to 2,708**, capturing **365 additional delayed shipments**.

---

## 4. Generalization Analysis: Validation vs. Test Partitions

A primary objective of Phase 3.3 is determining whether the champion model experienced temporal degradation between the validation partition (H1 2017) and the independent test partition (H2 2017 to early 2018).

### 4.1 Chronological Generalization Comparison (CatBoost, $T=0.50$)

| Evaluation Metric | Validation Set (H1 2017, N=9,876) | Test Set (H2 2017-H1 2018, N=13,068) | Absolute Delta ($\Delta$) | Generalization Direction |
| :--- | :---: | :---: | :---: | :---: |
| **ROC-AUC** | 0.7738 | **0.7790** | **+0.0052** | Stable / Slight Improvement |
| **PR-AUC** | 0.8523 | **0.8605** | **+0.0082** | Stable / Slight Improvement |
| **Accuracy** | 0.7206 | **0.7264** | **+0.0058** | Stable / Slight Improvement |
| **Precision** | 0.8898 | **0.8984** | **+0.0086** | Stable / Slight Improvement |
| **Recall** | 0.5786 | **0.5915** | **+0.0129** | Stable / Slight Improvement |
| **F1-Score** | 0.7012 | **0.7134** | **+0.0122** | Stable / Slight Improvement |
| **Balanced Accuracy** | 0.7425 | **0.7504** | **+0.0079** | Stable / Slight Improvement |
| **Brier Score** | 0.1767 | **0.1735** | **-0.0032** | Improved Calibration |
| **False Positive Rate (FPR)** | 9.37% | **9.07%** | **-0.30%** | Reduced False Alarms |
| **False Negative Rate (FNR)** | 42.14% | **40.85%** | **-1.29%** | Reduced Missed Delays |

### 4.2 Analysis of Generalization Stability
1. **No Observed Performance Degradation Between Validation and Test Periods:** The validation-to-test transition reveals no deterioration in discrimination or calibration. In fact, ROC-AUC ($0.7790$ vs. $0.7738$), PR-AUC ($0.8605$ vs. $0.8523$), and Precision ($89.84\%$ vs. $88.98\%$) remained steady or slightly higher, reflecting stable underlying distributions across the 2017–2018 horizon within the benchmark dataset. However, metric stability across chronological splits in a static benchmark dataset reflects distribution consistency within the benchmark, rather than ruling out susceptibility to underlying data-generation artifacts.
2. **Probability Calibration Retention:** Brier score remained consistent ($0.1735$ test vs. $0.1767$ val), proving that the probability calibration curves observed during validation did not degrade on out-of-time data.
3. **Epistemological Guardrail:** While these metrics demonstrate that CatBoost generalized well across this historical chronological split, empirical stability on a single historical partition does not constitute mathematical "proof" of permanent invariance against future distribution shifts or market regime changes.

---

## 5. Granular Subgroup Evaluation

To audit equity and operational reliability across customer and logistics segments, performance was disaggregated across four primary dimensions ([`reports/phase_3_3_subgroup_analysis.csv`](phase_3_3_subgroup_analysis.csv)):

### 5.1 Shipping Mode Breakdown

| Shipping Mode | Test Orders ($N$) | Share (%) | True Late Rate (%) | Accuracy | Precision | Recall | F1-Score | Subgroup ROC-AUC | Brier Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **First Class** | 1,973 | 15.10% | 100.00% | 1.0000 | 1.0000 | 1.0000 | 1.0000 | N/A* | 0.0000 |
| **Same Day** | 731 | 5.59% | 53.90% | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0015 |
| **Second Class** | 2,586 | 19.79% | 80.55% | 0.8055 | 0.8055 | 1.0000 | 0.8923 | 0.5138 | 0.1569 |
| **Standard Class** | 7,778 | 59.52% | 39.51% | 0.6049 | 0.0000 | 0.0000 | 0.0000 | 0.5045 | 0.2393 |

*\*ROC-AUC is mathematically undefined for First Class because the test partition contains zero negative (on-time) samples (prevalence = 100%). Specificity is likewise undefined ($0/0$).*

#### Structural Subgroup Insights: The Shipping Mode Divergence
* **First Class ($N = 1,973$, $15.1\%$ of test set):** Exhibits $100.00\%$ delay prevalence because in the cleaned DataCo dataset, `days_for_shipping_real` is identically 2 days while `days_for_shipment_scheduled` is 1 day for all completed shipments. Because $2 > 1$, every shipment is late by definition. CatBoost predicted delay probabilities $\ge 0.9936$ for all instances, yielding $100\%$ precision and recall. Because the negative class is empty ($N_0 = 0$), specificity and ROC-AUC are mathematically undefined.
* **Same Day ($N = 731$, $5.6\%$ of test set):** Displays $53.90\%$ delay prevalence with $1.0000$ accuracy, precision, and recall. This is mathematically driven by the synthetic data-generation rule in DataCo: orders placed before 12:00 PM (`order_hour < 12`, `morning`/`night`) have actual transit days of 0 ($100\%$ on-time), while orders placed at or after 12:00 PM (`order_hour >= 12`, `afternoon`/`evening`) have transit days of 1 ($100\%$ late). The tree model splits precisely on this cutoff, resulting in near-zero probabilities ($<0.05$) for morning orders and high probabilities ($>0.95$) for afternoon/evening orders (Brier score $0.0015$).
* **Second Class ($N = 2,586$, $19.8\%$ of test set):** Scheduled for 2 days with an observed delay prevalence of $80.55\%$. CatBoost assigns probabilities $\ge 0.7412$ to all Second Class orders, predicting $100\%$ as late at $T=0.50$ (Recall $100\%$, Precision $80.55\%$). However, within Second Class, the model exhibits a subgroup ROC-AUC of only $0.5138$, indicating near-zero discriminative capacity between on-time and late Second Class orders.
* **Standard Class ($N = 7,778$, $59.5\%$ of test set):** Standard Class shipments possess a 4-day scheduled window, resulting in a base delay rate of $39.51\%$.
  * At default threshold $T = 0.50$, predicted delay probabilities cluster narrowly between $0.3194$ and $0.4683$ (mean $0.4009$ for late vs. $0.4008$ for on-time). Because the maximum predicted probability is $0.4683$, zero shipments cross the $0.50$ threshold, producing a recall of $0.0\%$ (accuracy matches the on-time rate of $60.49\%$). Within Standard Class, the model exhibits a subgroup ROC-AUC of only $0.5045$ (random guess level).
  * **Remediation via Threshold $T=0.42$:** Lowering the operating threshold to $0.42$ captures $11.88\%$ of Standard Class delays (365 of 3,073) with $39.89\%$ precision (365 TP, 550 FP).

### 5.2 Customer Segment Breakdown

| Customer Segment | Test Orders ($N$) | Share (%) | True Late Rate (%) | Accuracy | Precision | Recall | F1-Score | Subgroup ROC-AUC | Brier Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Consumer** | 6,771 | 51.81% | 57.32% | 0.7252 | 0.9014 | 0.5844 | 0.7091 | 0.7749 | 0.1742 |
| **Corporate** | 3,935 | 30.11% | 57.31% | 0.7324 | 0.8923 | 0.6062 | 0.7219 | 0.7832 | 0.1730 |
| **Home Office** | 2,362 | 18.07% | 58.72% | 0.7197 | 0.9006 | 0.5876 | 0.7112 | 0.7845 | 0.1726 |

* **Aggregate Metric Parity Across Customer Segments:** Performance metrics across Consumer, Corporate, and Home Office are virtually identical (ROC-AUC: $0.7749$–$0.7845$; Precision: $89.2\%$–$90.1\%$; Brier score: $0.1726$–$0.1742$). This statistical parity arises primarily because all three customer tiers share virtually identical distributions of shipping modes (approx. $59\%$ Standard Class, $20\%$ Second Class, $15\%$ First Class, $6\%$ Same Day). Subgroup parity in aggregate metrics demonstrates demographic consistency in error rates on this dataset, but does not constitute formal proof of the absence of systemic algorithmic bias across unmeasured dimensions, intersectional cohorts, or operational intervention impacts.

### 5.3 Order Time of Day Breakdown

| Time of Day Window | Test Orders ($N$) | Share (%) | True Late Rate (%) | Accuracy | Precision | Recall | F1-Score | Subgroup ROC-AUC | Brier Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Afternoon** | 3,266 | 24.99% | 59.55% | 0.7174 | 0.8955 | 0.5949 | 0.7149 | 0.7608 | 0.1780 |
| **Evening** | 3,285 | 25.14% | 60.58% | 0.7269 | 0.9094 | 0.6101 | 0.7302 | 0.7727 | 0.1724 |
| **Morning** | 3,252 | 24.89% | 54.83% | 0.7291 | 0.8855 | 0.5810 | 0.7017 | 0.7881 | 0.1732 |
| **Night** | 3,265 | 24.98% | 55.28% | 0.7320 | 0.9022 | 0.5778 | 0.7045 | 0.7889 | 0.1705 |

* **Temporal Stability:** Evenly split across all four 6-hour windows (~$25.0\%$ each). Late rates are slightly elevated in afternoon/evening ($59.6\%$–$60.6\%$) compared to morning/night ($54.8\%$–$55.3\%$), reflecting afternoon carrier cutoff dynamics. Model precision remains consistently high ($88.6\%$–$90.9\%$) across all windows.

### 5.4 Global Market Breakdown

| Geographic Market | Test Orders ($N$) | Share (%) | True Late Rate (%) | Accuracy | Precision | Recall | F1-Score | Subgroup ROC-AUC | Brier Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Europe** | 7,689 | 58.84% | 57.28% | 0.7294 | 0.9001 | 0.5933 | 0.7152 | 0.7796 | 0.1727 |
| **Pacific Asia** | 5,379 | 41.16% | 57.98% | 0.7221 | 0.8961 | 0.5890 | 0.7108 | 0.7774 | 0.1747 |

* **Regional Balance:** Orders in the test set were distributed across Europe ($58.8\%$) and Pacific Asia ($41.2\%$). Performance is identical across both theatres (ROC-AUC $0.7796$ vs. $0.7774$, Precision $90.01\%$ vs. $89.61\%$).

---

## 6. Diagnostic Visualizations Catalog

The following test figures were generated in [`reports/figures/`](figures):

1. **[`15_final_test_confusion_matrix.png`](figures/15_final_test_confusion_matrix.png):** Side-by-side confusion matrix heatmaps comparing CatBoost ($T=0.50$), CatBoost ($T=0.42$), and Baseline Logistic Regression ($T=0.50$) on all 13,068 test orders.
2. **[`16_validation_vs_test_comparison.png`](figures/16_validation_vs_test_comparison.png):** Paired comparative bar chart demonstrating validation-to-test stability across ROC-AUC, PR-AUC, Accuracy, Precision, Recall, F1, and Balanced Accuracy.
3. **[`17_test_roc_curve.png`](figures/17_test_roc_curve.png):** Test set ROC curve for CatBoost ($\text{AUC} = 0.7790$) vs. Logistic Regression ($\text{AUC} = 0.7596$) with operating markers at thresholds $0.50$ and $0.42$.
4. **[`18_test_precision_recall_curve.png`](figures/18_test_precision_recall_curve.png):** Test set Precision-Recall curve highlighting CatBoost ($\text{PR-AUC} = 0.8605$) vs. Baseline ($\text{PR-AUC} = 0.8454$) against the test prevalence baseline ($57.57\%$).

---

## 7. Model Integrity & Governance Verification

The evaluation pipeline executed under strict automated governance checks:
1. **Model Non-Modification:** Verified that `models/catboost_champion.joblib` and `models/baseline_logistic_regression.joblib` were loaded directly without retraining or weight modifications.
2. **Metadata Consistency:** Confirmed that `models/phase_3_2_benchmark_metadata.json` hyperparameters (`iterations: 150`, `depth: 7`) match the loaded CatBoost model attributes.
3. **Reproducibility Test Suite:** [`tests/test_final_evaluation.py`](../tests/test_final_evaluation.py) passed all 5 test cases, confirming deterministic reproduction of metrics and preservation of artifacts.
4. **Project Test Suite Status:** All 75 tests across the codebase passed cleanly with zero regressions.

---

## 8. Final Verdict & Deployment Assessment

### Formal Classification:
# **Acceptable Temporal Generalization with Limitations**

### Rationale for Verdict
1. **Why "Acceptable Temporal Generalization":**
   * **No Temporal Degradation:** Across the chronological transition into the held-out test partition (H2 2017 to early 2018), CatBoost maintained its discriminative ability without metric drop-off (Test ROC-AUC: **0.7790** vs. Val: $0.7738$; Test PR-AUC: **0.8605** vs. Val: $0.8523$).
   * **High Positive Predictive Value:** At the primary operating threshold ($T=0.50$), precision reached **89.84%**, ensuring that operational escalations or proactive alerts are highly actionable.
   * **Superiority Over Baseline:** Outperformed Logistic Regression by $+0.0194$ ROC-AUC, $+0.0151$ PR-AUC, $+3.61\%$ Precision, and reduced false alarms by $29.7\%$.
   * **Calibrated Probabilities:** Brier score of **0.1735** confirms reliable probability estimation across the test horizon.

2. **Why "With Limitations":**
   * **Shipping Mode Imbalance on Standard Class:** Standard Class shipments ($59.5\%$ of test orders) experience lower base delay rates ($39.5\%$), and their delay probabilities cluster below $0.50$. Consequently, at threshold $0.50$, Standard Class delay sensitivity is low unless the threshold is lowered to $T=0.42$.
   * **Geographic Market Concentration:** The test partition contains orders concentrated primarily in Europe and Pacific Asia; other regional markets (e.g. LATAM, USCA) were not represented in the H2 2017–2018 test split.
   * **Observational Dataset Scope:** The model was evaluated on a static historical dataset. It does not observe real-time transit telemetry (e.g. carrier GPS pings, live terminal congestion, or severe weather disruption) that arises after order placement.

> [!CAUTION] Production Deployment Disclaimer
> This verdict certifies that CatBoost demonstrates acceptable temporal generalization **on this public historical dataset experiment**. It does **not** constitute certification for an unmonitored live logistics deployment. Any prospective real-world deployment would require live canary monitoring, shadow evaluation, drift detection, and integration with real-time transit telematics.

