# LogiPredict AI — Order-Level Aggregation & Consistency Report

**Pipeline Stage:** Phase 2.1 $\rightarrow$ Phase 2.2 Transition  
**Architecture Principle:** ONE ROW = ONE ORDER = ONE SHIPMENT RISK PREDICTION  
**Status:** Verification & Aggregation Completed Successfully  

---

## 1. Executive Summary

In Phase 1 and 2.1, the operational dataset was maintained at the line-item level (`Order Item Id`), where each order could span multiple records. For real-world logistics risk prediction, the unit of analysis is the **entire shipment package / customer order**.

Before aggregating, we executed a strict attribute consistency audit across all multi-item orders. Every record sharing an `order_id` was verified to have identical target labels, shipping classes, scheduled commitments, order timestamps, and origin/destination locations.

| Operational Metric | Value |
| :--- | :--- |
| **Input Cleaned Line-Item Records** | 172,762 |
| **Initial Unique Order Count** | 62,894 |
| **Average Basket Item Density** | 2.75 items / order |
| **Orders with Inconsistent Target or Shipment Info** | **0** (0.00%) |
| **Final Verified Order-Level Records** | **62,894** |
| **Consistency Verification Rate** | **100.0%** |

---

## 2. Order Consistency Audit

The consistency validation audited 17 key attributes per order:
- Target label: `late_delivery_risk`
- Carrier commitment: `shipping_mode`, `days_for_shipment_scheduled`
- Order timestamp: `order_date`
- Origin demographics & store: `customer_country`, `customer_state`, `customer_city`, `customer_zipcode`, `latitude`, `longitude`
- Destination logistics: `order_region`, `order_country`, `order_state`, `order_city`, `market`
- Payment & account: `type`, `customer_segment`

### Finding:
**Zero contradictory orders were found across all 62,894 orders.** Every line item belonging to a customer order shares identical target outcomes, committed transit SLAs, customer locations, and destination routing coordinates. No majority-voting heuristics were required.

---

## 3. Order-Level Aggregation Methodology

Aggregations were computed to summarize customer basket complexity and commercial scale:

| Consolidated Feature Name | Source Column(s) | Aggregation Operation | Business Justification |
| :--- | :--- | :--- | :--- |
| `items_in_order` | `order_item_quantity` | `count()` | Total distinct line items per shipment |
| `total_quantity` | `order_item_quantity` | `sum()` | Total physical product units in parcel |
| `order_total_value` | `order_item_total` | `sum()` | Net invoiced order amount |
| `gross_order_value` | `sales` | `sum()` | Gross catalog value before discounts |
| `total_discount` | `order_item_discount` | `sum()` | Total promotional discount monetary value |
| `average_item_price` | `order_item_product_price` | `mean()` | Average catalog unit price of items |
| `average_discount_rate` | `order_item_discount_rate` | `mean()` | Average discount percentage applied |
| `total_order_profit` | `order_profit_per_order` | `sum()` | Consolidated commercial profit margin |
| `unique_categories` | `category_name` | `nunique()` | Distinct product categories in parcel |
| `unique_departments` | `department_name` | `nunique()` | Distinct product departments in parcel |
| `unique_products` | `product_name` | `nunique()` | Distinct SKUs in parcel |
| `shipping_mode` | `shipping_mode` | `first()` | Verified common carrier shipping tier |
| `days_for_shipment_scheduled` | `days_for_shipment_scheduled`| `first()` | Verified common committed transit SLA |
| `order_date` | `order_date` | `first()` | Verified common order placement timestamp |
| `customer_country / state / city` | `customer_*` | `first()` | Verified common origin store/billing geography |
| `order_region / country / state / city` | `order_*` | `first()` | Verified common destination routing geography |
| `late_delivery_risk` | `late_delivery_risk` | `first()` | **Ground-Truth Target Label** |
| `order_id` | `order_id` | `first()` | **Preserved Traceability Identifier** |

---

## 4. Target Class Balance at the Order Level

- **Class 1 (Late Delivery Risk)**: 36,047 orders (**57.31%**)
- **Class 0 (On-Time / Early Delivery)**: 26,847 orders (**42.69%**)
- **Total Shipment Orders**: 62,894

The order-level target balance (57.31% Late vs. 42.69% On-time) perfectly mirrors the item-level baseline (57.29% vs. 42.71%), confirming that no selection bias was introduced during consolidation.
