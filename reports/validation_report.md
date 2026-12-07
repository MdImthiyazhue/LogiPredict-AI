# LogiPredict AI — Phase 2 Data Validation & Leakage Audit Report

**Validation Status:** ALL CHECKS PASSED  
**Audit Scope:** Structural Hygiene, Logistics Business Constraints, Automated Leakage Assertions  

---

## 1. Structural Integrity Audit

| Check Description | Assertion Condition | Result |
| :--- | :--- | :--- |
| **Order ID Uniqueness** | `order_id.duplicated().sum() == 0` | **PASSED (0 duplicates)** |
| **Null Value Completeness** | `df.isnull().sum().sum() == 0` | **PASSED (0 nulls)** |
| **Target Variable Type** | `late_delivery_risk in {0, 1}` | **PASSED (Binary)** |
| **Total Order Records** | Single row per order constraint | **PASSED (62,894 orders)** |

---

## 2. Business Logic & Physical Rule Audit

| Rule Description | Domain Constraint | Result |
| :--- | :--- | :--- |
| **Line Item Counts** | `items_in_order > 0` | **PASSED** |
| **Total Order Quantities** | `total_quantity > 0` | **PASSED** |
| **Shipping Service Modes** | `shipping_mode in {Standard, Second, First, Same Day}` | **PASSED** |
| **Scheduled Delivery Commitments** | `days_for_shipment_scheduled in {0, 1, 2, 4}` | **PASSED** |
| **Order Timestamps** | Valid ISO datetime parsing within 2015–2018 | **PASSED** |

---

## 3. Automated Data Leakage Assertions

The pipeline enforces an automated runtime assertion that raises an error if prohibited post-dispatch features, intermediate identifiers, or the target label itself enter the predictor matrix:

Prohibited columns:
- days_for_shipping_real
- shipping_date
- delivery_status
- order_status
- order_id
- late_delivery_risk

- **Leakage Check Result**: **PASSED (0 prohibited columns present)**
