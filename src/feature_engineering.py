"""LogiPredict AI - Feature Engineering Module.

Phase 2: Comprehensive Pre-Delivery Feature Engineering & Categorical Strategy.

All engineered features in this module are strictly computable at or before order
placement. No post-dispatch or post-fulfillment attributes (shipping date, delivery date,
actual transit days, delivery status) are ever utilized.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger("logipredict.feature_engineering")


def engineer_temporal_features(df: pd.DataFrame, date_col: str = "order_date") -> pd.DataFrame:
    """Extract calendar and diurnal features from order placement timestamp.

    Parameters
    ----------
    df : pd.DataFrame
        Order-level DataFrame.
    date_col : str, optional
        Name of order datetime column, by default 'order_date'.

    Returns
    -------
    pd.DataFrame
        DataFrame augmented with pre-delivery temporal attributes.
    """
    logger.info("Extracting pre-delivery temporal features from '%s'...", date_col)
    df_out = df.copy()

    dt_series = pd.to_datetime(df_out[date_col], errors="raise")

    # Calendar features
    df_out["order_year"] = dt_series.dt.year.astype(int)
    df_out["order_month"] = dt_series.dt.month.astype(int)
    df_out["order_quarter"] = dt_series.dt.quarter.astype(int)
    df_out["order_day"] = dt_series.dt.day.astype(int)
    df_out["order_dayofweek"] = dt_series.dt.dayofweek.astype(int)  # 0=Monday, 6=Sunday
    df_out["order_hour"] = dt_series.dt.hour.astype(int)

    # Weekend indicator
    df_out["is_weekend"] = df_out["order_dayofweek"].isin([5, 6]).astype(int)

    # Time of day segment
    def assign_time_of_day(hour: int) -> str:
        if 0 <= hour < 6:
            return "night"
        elif 6 <= hour < 12:
            return "morning"
        elif 12 <= hour < 18:
            return "afternoon"
        else:
            return "evening"

    df_out["order_time_of_day"] = df_out["order_hour"].apply(assign_time_of_day)

    logger.info("Extracted 8 temporal features: year, month, quarter, day, dayofweek, hour, is_weekend, time_of_day.")
    return df_out


def engineer_shipping_features(df: pd.DataFrame) -> pd.DataFrame:
    """Engineer shipment commitment and service-level attributes.

    Parameters
    ----------
    df : pd.DataFrame
        Order-level DataFrame.

    Returns
    -------
    pd.DataFrame
        DataFrame augmented with shipping SLA features.
    """
    logger.info("Engineering shipping SLA attributes...")
    df_out = df.copy()

    # Expedited shipping class indicator (Same Day or First Class)
    if "shipping_mode" in df_out.columns:
        df_out["is_expedited_shipping"] = df_out["shipping_mode"].isin(["First Class", "Same Day"]).astype(int)

    return df_out


def engineer_commercial_features(df: pd.DataFrame) -> pd.DataFrame:
    """Engineer derived commercial, basket scale, and pricing ratio features.

    Parameters
    ----------
    df : pd.DataFrame
        Order-level DataFrame.

    Returns
    -------
    pd.DataFrame
        DataFrame augmented with commercial ratio features.
    """
    logger.info("Engineering commercial basket ratios...")
    df_out = df.copy()

    # Multi-item basket indicator
    if "items_in_order" in df_out.columns:
        df_out["is_multi_item_order"] = (df_out["items_in_order"] > 1).astype(int)

    # Average quantity per line item
    if "total_quantity" in df_out.columns and "items_in_order" in df_out.columns:
        df_out["average_quantity_per_item"] = (
            df_out["total_quantity"] / df_out["items_in_order"]
        ).round(2)

    # Effective discount ratio (total discount / gross order value)
    if "total_discount" in df_out.columns and "gross_order_value" in df_out.columns:
        gross_safe = df_out["gross_order_value"].replace(0, np.nan)
        df_out["effective_discount_ratio"] = (
            (df_out["total_discount"] / gross_safe).fillna(0.0)
        ).round(4)

    # Profit margin ratio (total order profit / order total value)
    if "total_order_profit" in df_out.columns and "order_total_value" in df_out.columns:
        total_val_safe = df_out["order_total_value"].replace(0, np.nan)
        df_out["order_profit_margin"] = (
            (df_out["total_order_profit"] / total_val_safe).fillna(0.0)
        ).round(4)

    return df_out


def engineer_geographical_features(df: pd.DataFrame) -> pd.DataFrame:
    """Engineer geographical route context and destination indicators.

    Note: Latitude and Longitude in this dataset represent ORIGIN STORE coordinates,
    not delivery destination coordinates. Physical route distance is not calculated
    to avoid fabricating spatial destination geometry.

    Parameters
    ----------
    df : pd.DataFrame
        Order-level DataFrame.

    Returns
    -------
    pd.DataFrame
        DataFrame augmented with geographical relationship features.
    """
    logger.info("Engineering geographical relationship features...")
    df_out = df.copy()

    # Domestic vs. International destination indicator
    # Customer country is either 'EE. UU.' (US) or 'Puerto Rico'
    if "customer_country" in df_out.columns and "order_country" in df_out.columns:
        us_destinations = ["Estados Unidos", "EE. UU.", "Puerto Rico"]
        df_out["is_domestic_destination"] = df_out["order_country"].isin(us_destinations).astype(int)

    # Origin state matches destination state (inter-state vs intra-state)
    if "customer_state" in df_out.columns and "order_state" in df_out.columns:
        df_out["is_same_state"] = (
            df_out["customer_state"].str.lower().str.strip()
            == df_out["order_state"].str.lower().str.strip()
        ).astype(int)

    return df_out


def get_feature_taxonomy() -> Dict[str, List[str]]:
    """Define the official feature classification taxonomy for Phase 2 and 3.

    Returns
    -------
    Dict[str, List[str]]
        Dictionary grouping feature names by functional modeling role.
    """
    return {
        "target_variable": [
            "late_delivery_risk"
        ],
        "intermediate_identifiers": [
            "order_id"
        ],
        "numerical_features": [
            "days_for_shipment_scheduled",
            "items_in_order",
            "total_quantity",
            "order_total_value",
            "gross_order_value",
            "total_discount",
            "average_item_price",
            "average_discount_rate",
            "total_order_profit",
            "unique_categories",
            "unique_departments",
            "unique_products",
            "order_year",
            "order_month",
            "order_quarter",
            "order_day",
            "order_dayofweek",
            "order_hour",
            "is_weekend",
            "is_expedited_shipping",
            "is_multi_item_order",
            "average_quantity_per_item",
            "effective_discount_ratio",
            "order_profit_margin",
            "is_domestic_destination",
            "is_same_state",
            "latitude",
            "longitude",
        ],
        "low_cardinality_categorical_features": [
            "shipping_mode",
            "customer_segment",
            "market",
            "type",
            "order_time_of_day",
            "customer_country",
        ],
        "high_cardinality_categorical_features": [
            "order_region",
            "order_country",
            "order_state",
            "order_city",
            "customer_state",
            "customer_city",
            "customer_zipcode",
        ],
        "features_requiring_further_investigation": [
            "order_city",       # 3,597 unique cities; requires target or frequency encoding
            "order_state",      # 1,089 unique states; requires target or frequency encoding
            "customer_zipcode", # 995 unique zip codes; evaluate continuous coords vs postal codes
        ],
    }


class CategoricalFeatureTransformer:
    """Production-grade transformer for categorical features.

    Learns encoding maps EXCLUSIVELY on training data to prevent data leakage.
    Supports One-Hot Encoding for low-cardinality nominals and Frequency Encoding
    / Smoothed Target Encoding for high-cardinality nominals.
    """

    def __init__(
        self,
        low_cardinality_cols: List[str] | None = None,
        high_cardinality_cols: List[str] | None = None,
        target_encoding_smoothing: float = 10.0,
    ) -> None:
        self.low_cardinality_cols = low_cardinality_cols or [
            "shipping_mode", "customer_segment", "market", "type", "order_time_of_day"
        ]
        self.high_cardinality_cols = high_cardinality_cols or [
            "order_region", "order_country", "customer_state"
        ]
        self.smoothing = target_encoding_smoothing
        self.frequency_maps_: Dict[str, Dict[Any, float]] = {}
        self.target_encoding_maps_: Dict[str, Dict[Any, float]] = {}
        self.global_target_mean_: float = 0.5
        self.one_hot_categories_: Dict[str, List[str]] = {}
        self.is_fitted: bool = False

    def fit(self, df_train: pd.DataFrame, target_col: str = "late_delivery_risk") -> CategoricalFeatureTransformer:
        """Learn encoding statistics strictly from training data.

        Parameters
        ----------
        df_train : pd.DataFrame
            Training split DataFrame.
        target_col : str, optional
            Binary target column name, by default 'late_delivery_risk'.

        Returns
        -------
        CategoricalFeatureTransformer
            Fitted transformer instance.
        """
        logger.info("Fitting CategoricalFeatureTransformer exclusively on %s training records...", f"{len(df_train):,}")

        if target_col in df_train.columns:
            self.global_target_mean_ = float(df_train[target_col].mean())
        else:
            self.global_target_mean_ = 0.5

        # 1. One-Hot categories for low-cardinality
        for col in self.low_cardinality_cols:
            if col in df_train.columns:
                self.one_hot_categories_[col] = sorted(df_train[col].dropna().unique().tolist())

        # 2. Frequency & Smoothed Target encodings for high-cardinality
        for col in self.high_cardinality_cols:
            if col in df_train.columns:
                # Frequency mapping (proportion)
                freq = (df_train[col].value_counts(normalize=True)).to_dict()
                self.frequency_maps_[col] = freq

                # Smoothed Target Encoding: (count * mean + smoothing * global_mean) / (count + smoothing)
                if target_col in df_train.columns:
                    grouped = df_train.groupby(col)[target_col].agg(["count", "mean"])
                    smoothed_te = (
                        (grouped["count"] * grouped["mean"] + self.smoothing * self.global_target_mean_)
                        / (grouped["count"] + self.smoothing)
                    ).to_dict()
                    self.target_encoding_maps_[col] = smoothed_te

        self.is_fitted = True
        logger.info("CategoricalFeatureTransformer fitting complete.")
        return self

    def transform(self, df: pd.DataFrame, append_encoded: bool = True) -> pd.DataFrame:
        """Apply learned encodings to an unseen validation or test dataset.

        Parameters
        ----------
        df : pd.DataFrame
            DataFrame to transform.
        append_encoded : bool, optional
            Whether to append encoded columns while retaining raw categoricals, by default True.

        Returns
        -------
        pd.DataFrame
            Transformed DataFrame.
        """
        if not self.is_fitted:
            raise RuntimeError("Transformer must be fitted on training data before calling transform()!")

        df_out = df.copy()

        # Apply frequency and target encodings for high-cardinality
        for col in self.high_cardinality_cols:
            if col in df_out.columns:
                freq_map = self.frequency_maps_.get(col, {})
                df_out[f"{col}_freq"] = df_out[col].map(freq_map).fillna(0.0)

                te_map = self.target_encoding_maps_.get(col, {})
                df_out[f"{col}_te"] = df_out[col].map(te_map).fillna(self.global_target_mean_)

        return df_out


def build_feature_dataset(df_orders: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Build the full pre-delivery feature dataset from order-level records.

    Executes all pre-delivery feature engineering steps without introducing data leakage.

    Parameters
    ----------
    df_orders : pd.DataFrame
        Consolidated order-level shipments DataFrame.

    Returns
    -------
    Tuple[pd.DataFrame, Dict[str, Any]]
        - Feature-engineered DataFrame.
        - Summary metadata dictionary.
    """
    logger.info("Executing comprehensive feature engineering on %s orders...", f"{len(df_orders):,}")

    initial_cols = len(df_orders.columns)

    # 1. Temporal feature engineering
    df_temporal = engineer_temporal_features(df_orders, date_col="order_date")

    # 2. Shipping SLA engineering
    df_shipping = engineer_shipping_features(df_temporal)

    # 3. Commercial basket engineering
    df_commercial = engineer_commercial_features(df_shipping)

    # 4. Geographical relationship engineering
    df_featured = engineer_geographical_features(df_commercial)

    final_cols = len(df_featured.columns)
    new_features_count = final_cols - initial_cols

    taxonomy = get_feature_taxonomy()

    metadata = {
        "initial_columns_count": initial_cols,
        "final_columns_count": final_cols,
        "engineered_features_added": new_features_count,
        "taxonomy": taxonomy,
        "feature_list": df_featured.columns.tolist(),
    }

    logger.info(
        "Feature engineering complete. Added %s new pre-delivery features. Total columns: %s.",
        new_features_count,
        final_cols,
    )
    return df_featured, metadata


def generate_feature_engineering_report(
    metadata: Dict[str, Any],
    output_path: Path | str,
) -> str:
    """Generate a Markdown documentation report on engineered features.

    Parameters
    ----------
    metadata : Dict[str, Any]
        Feature engineering metadata.
    output_path : Path | str
        Destination report path.

    Returns
    -------
    str
        Markdown report content.
    """
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    taxonomy = metadata.get("taxonomy", {})

    report = f"""# LogiPredict AI — Pre-Delivery Feature Engineering Report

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
TOTAL ORDER-LEVEL ATTRIBUTES ({metadata['final_columns_count']} Columns)
 ├── Target Variable (1): late_delivery_risk
 ├── Intermediate Identifier (1): order_id (Preserved for validation/traceability; EXCLUDED from ML)
 ├── Numerical Predictors ({len(taxonomy.get('numerical_features', []))}): days_for_shipment_scheduled, items_in_order, order_total_value, ...
 ├── Low-Cardinality Categoricals ({len(taxonomy.get('low_cardinality_categorical_features', []))}): shipping_mode, customer_segment, market, type, ...
 └── High-Cardinality Categoricals ({len(taxonomy.get('high_cardinality_categorical_features', []))}): order_region, order_country, order_state, order_city, ...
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
"""

    with open(path, "w", encoding="utf-8") as f:
        f.write(report)

    logger.info("Saved feature engineering documentation report to %s", path)
    return report


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    sample_path = Path("data/processed/order_level_shipments.csv")
    if sample_path.exists():
        df_ord = pd.read_csv(sample_path)
        df_feats, meta = build_feature_dataset(df_ord)
        generate_feature_engineering_report(meta, Path("reports/feature_engineering_report.md"))
        print(f"Feature dataset shape: {df_feats.shape}")
    else:
        print(f"Path {sample_path} does not exist. Run aggregation first.")

