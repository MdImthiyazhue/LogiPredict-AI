# Shipment Operations Guide

This guide summarises what the 62,894 historical orders (1 January 2015 to 31 January 2018) show about delivery reliability, and how to act on it before dispatch. Figures come from the DataCo Supply Chain dataset after cancelled orders were removed. They describe past orders, not live carrier performance or a contractual carrier policy.

## Shipping modes at a glance

| Shipping mode | Promised days | Orders | Delay rate | Days actually taken |
|---|---|---|---|---|
| Same Day | 0 | 3,407 | 48.4% | 0 if placed before 12:00, otherwise 1 |
| First Class | 1 | 9,601 | 100.0% | Always 2 |
| Second Class | 2 | 12,256 | 80.0% | Evenly spread over 2 to 6 |
| Standard Class | 4 | 37,630 | 39.8% | Evenly spread over 2 to 6 |

An order is "late" when the days taken exceed the days promised. A mode with a longer promise therefore has a lower delay rate even if it is not faster.

### Why do some reports show lower delay rates?

The early data exploration and cleaning reports quote 95.3% for First Class, 76.6% for Second Class, 45.7% for Same Day and 38.1% for Standard Class. Those figures count line items and include cancelled and suspected fraud orders, which were never delivered. The rates in the table above count completed orders only and are the ones to use.

## Why is every First Class order late?

First Class promises delivery in 1 day, but every completed First Class order took exactly 2 days. All 9,601 orders were therefore late. The problem is the promise, not unpredictable transit: quoting 2 days would have made every one of them on time.

## Why are half of Same Day orders late?

There is a cutoff at 12:00. All 1,759 Same Day orders placed before noon arrived the same day, and all 1,648 placed from noon onwards arrived the next day. No other attribute made a difference.

## Which shipping mode should I choose?

- **Order placed before noon and needed today:** Same Day. Every one of the 1,759 Same Day orders placed before 12:00 arrived on time.
- **Needed tomorrow, or placed after noon and needed as fast as possible:** Same Day placed from 12:00 onwards arrives the next day. That is faster than First Class, but it will count as late, so tell the customer to expect next-day delivery.
- **Delivery in exactly two days is acceptable:** First Class. It is predictable, always taking 2 days, but never meets its 1-day promise.
- **Delivery within a week is acceptable:** Standard Class. Second Class took just as long, so choosing it brought no speed benefit in this dataset.

## What delivery date should I quote?

- **Same Day before 12:00:** today.
- **Same Day from 12:00 onwards:** tomorrow.
- **First Class:** 2 days.
- **Second Class and Standard Class:** 4 days is met by about 60% of orders, 5 days by about 80%, and 6 days by all of them.

## Checklist before dispatching a high-value order

1. Check the order's predicted delay probability and the factors behind it.
2. Confirm that the promised window is realistic for the shipping mode, using the dates above.
3. If the order is First Class, or Same Day placed after noon, correct the promised date before dispatch. These orders are almost certain to miss it.
4. If the order is Second Class, expect about a 4 in 5 chance of missing the 2-day promise and contact the customer early.
5. If the order is Standard Class, do not rely on the model to separate safe orders from risky ones. Use carrier tracking instead.

## How risk tiers are defined

The champion CatBoost model gives each order a delay probability from 0 to 1.

| Tier | Delay probability |
|---|---|
| Low Risk | Below 35% |
| Moderate Risk | 35% to below 50% |
| High Risk | 50% to below 75% |
| Critical Risk | 75% and above |

An order is flagged as "predicted late" at a probability of 0.50 or more. A lower review threshold of 0.42 raises test recall from 59.2% to 64.0% and lowers precision from 89.8% to 82.1%.

## When not to trust the prediction

- **Within Standard Class and Second Class** the model cannot tell which orders will be late. Its ROC-AUC inside these groups is 0.50 and 0.51, the same as guessing.
- **For live operations** the model has no carrier scans, GPS, weather or traffic data. It only sees what is known when the order is placed.
- **Markets and customer segments** barely affect delay. Delay rates range from 56.5% (Africa) to 57.7% (Pacific Asia) across markets and from 57.2% to 57.7% across segments. Shipping mode and order hour matter far more.

## Glossary

- **SLA (service level agreement):** the number of days promised for the shipping mode.
- **Delay probability:** the model's estimate that an order will miss its promised window.
- **SHAP contribution:** how much one attribute pushed a single prediction up or down.
- **ROC-AUC:** how well the model ranks late orders above on-time ones. 0.5 is guessing and 1.0 is perfect.
- **Precision:** of the orders flagged as late, the share that really were late.
- **Recall:** of the orders that really were late, the share the model flagged.
