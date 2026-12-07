"""LogiPredict AI - Data Cleaning Module.

Phase 2.1: Production-oriented Data Cleaning & Data Leakage Prevention Pipeline.
This module ingests raw supply chain transactional records, eliminates redundant,
constant, masked, and PII attributes, purges canceled and invalid records, enforces
strict data leakage exclusion boundaries, standardizes data types and naming conventions,
and outputs cleaned datasets and audit documentation.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

# Module-level logger
logger = logging.getLogger("logipredict.cleaning")

# Default encoding for raw supply chain data
RAW_DATA_ENCODING: str = "latin1"

# Expected column schema in raw dataset (53 columns)
RAW_COLUMNS: List[str] = [
    "Type",
    "Days for shipping (real)",
    "Days for shipment (scheduled)",
    "Benefit per order",
    "Sales per customer",
    "Delivery Status",
    "Late_delivery_risk",
    "Category Id",
    "Category Name",
    "Customer City",
    "Customer Country",
    "Customer Email",
    "Customer Fname",
    "Customer Id",
    "Customer Lname",
    "Customer Password",
    "Customer Segment",
    "Customer State",
    "Customer Street",
    "Customer Zipcode",
    "Department Id",
    "Department Name",
    "Latitude",
    "Longitude",
    "Market",
    "Order City",
    "Order Country",
    "Order Customer Id",
    "order date (DateOrders)",
    "Order Id",
    "Order Item Cardprod Id",
    "Order Item Discount",
    "Order Item Discount Rate",
    "Order Item Id",
    "Order Item Product Price",
    "Order Item Profit Ratio",
    "Order Item Quantity",
    "Sales",
    "Order Item Total",
    "Order Profit Per Order",
    "Order Region",
    "Order State",
    "Order Status",
    "Order Zipcode",
    "Product Card Id",
    "Product Category Id",
    "Product Description",
    "Product Image",
    "Product Name",
    "Product Price",
    "Product Status",
    "shipping date (DateOrders)",
    "Shipping Mode",
]

# 1. Redundant 100% duplicate columns (dropped in favor of their canonical counterparts)
REDUNDANT_COLUMNS: List[str] = [
    "Order Customer Id",       # 100% duplicate of Customer Id
    "Benefit per order",       # 100% duplicate of Order Profit Per Order
    "Sales per customer",      # 100% duplicate of Order Item Total
    "Product Category Id",     # 100% duplicate of Category Id
    "Product Card Id",         # 100% duplicate of Order Item Cardprod Id
    "Product Price",           # 100% duplicate of Order Item Product Price
]

# 2. Constant, masked, and zero-variance columns
CONSTANT_EMPTY_MASKED_COLUMNS: List[str] = [
    "Customer Email",          # Uniformly masked string 'XXXXXXXXX'
    "Customer Password",       # Uniformly masked string 'XXXXXXXXX'
    "Product Status",          # Constant integer 0
    "Product Description",     # 100% null (all NaN)
]

# 3. Unnecessary PII and non-generalizable strings
PII_IRRELEVANT_COLUMNS: List[str] = [
    "Customer Fname",          # First name PII
    "Customer Lname",          # Last name PII
    "Customer Street",         # Street address PII
    "Product Image",           # Static URL link
]

# 4. Database identifiers dropped from eventual feature set
DATABASE_IDENTIFIERS_TO_DROP: List[str] = [
    "Order Item Id",           # Row-level item identifier
    "Customer Id",             # Customer sequential identifier
]

# Preserved intermediate identifier needed for order-level aggregation
PRESERVED_INTERMEDIATE_IDENTIFIERS: List[str] = [
    "Order Id",                # Preserved for basket/order aggregation in Phase 2.2
]

# 5. High-missingness columns
HIGH_MISSINGNESS_COLUMNS: List[str] = [
    "Order Zipcode",           # 86.24% missing; destination zip codes unavailable
]

# 6. Post-fulfillment data leakage columns strictly excluded from predictors
DATA_LEAKAGE_COLUMNS: List[str] = [
    "Days for shipping (real)",    # Recorded only after physical arrival
    "shipping date (DateOrders)",  # Recorded post-dispatch; reveals transit duration
    "Delivery Status",             # Target mirror ('Late delivery' trivially reveals target)
    "Order Status",                # Post-fulfillment states ('CANCELED', 'SUSPECTED_FRAUD', 'COMPLETE')
]

# Canonical target variable
TARGET_COLUMN: str = "Late_delivery_risk"


def to_snake_case(name: str) -> str:
    """Convert arbitrary column header strings into standardized snake_case.

    Handles parentheses removal, punctuation replacement, PascalCase/camelCase
    transition splitting, and underscore collapsing.

    Parameters
    ----------
    name : str
        Original column header string.

    Returns
    -------
    str
        Standardized snake_case column name.
    """
    # Remove explicit DateOrders tag if present
    cleaned = re.sub(r"\(DateOrders\)", "", name, flags=re.IGNORECASE)
    # Strip parentheses and special characters
    cleaned = re.sub(r"[\(\)\,\'\"]", "", cleaned)
    # Replace spaces, hyphens, and slashes with underscores
    cleaned = re.sub(r"[\s\-\/\.]+", "_", cleaned)
    # Separate camelCase / PascalCase transitions
    cleaned = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", cleaned)
    # Collapse consecutive underscores and lowercase
    cleaned = re.sub(r"_+", "_", cleaned).strip("_").lower()
    return cleaned


def load_raw_data(filepath: Path | str) -> pd.DataFrame:
    """Load the raw supply chain transactional dataset with validation.

    Parameters
    ----------
    filepath : Path | str
        Path to the raw CSV dataset.

    Returns
    -------
    pd.DataFrame
        Loaded raw DataFrame.

    Raises
    ------
    FileNotFoundError
        If the specified raw file does not exist.
    ValueError
        If expected core columns are missing.
    """
    path = Path(filepath)
    if not path.is_file():
        logger.error("Raw dataset not found at path: %s", path)
        raise FileNotFoundError(f"Raw supply chain dataset not found at {path}")

    logger.info("Loading raw dataset from %s using encoding '%s'...", path, RAW_DATA_ENCODING)
    df = pd.read_csv(path, encoding=RAW_DATA_ENCODING)

    # Validate schema
    missing_cols = set(RAW_COLUMNS) - set(df.columns)
    if missing_cols:
        logger.error("Raw dataset schema mismatch! Missing expected columns: %s", missing_cols)
        raise ValueError(f"Raw dataset is missing expected columns: {missing_cols}")

    memory_mb = df.memory_usage(deep=True).sum() / (1024 ** 2)
    logger.info(
        "Successfully loaded raw dataset. Shape: %s rows, %s columns. Memory footprint: %.2f MB",
        f"{len(df):,}",
        len(df.columns),
        memory_mb,
    )
    return df


def filter_valid_orders(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Filter out canceled, suspected fraud, and corrupted records, validating target labels.

    Canceled shipments and suspected fraud orders never completed physical transit,
    so their delivery delay outcomes are non-existent or invalid.
    Additionally, corrupted address records (where postal code is missing and state
    holds postal code numbers) are safely removed.

    Parameters
    ----------
    df : pd.DataFrame
        Raw or pre-filtered supply chain DataFrame.

    Returns
    -------
    Tuple[pd.DataFrame, Dict[str, Any]]
        Filtered DataFrame and a dictionary of removal statistics.

    Raises
    ------
    ValueError
        If target column contains values outside {0, 1} or unexpected nulls.
    """
    initial_rows = len(df)
    logger.info("Starting order outcome filtering and target validation on %s records...", f"{initial_rows:,}")

    # 1. Identify canceled and suspected fraud orders
    canceled_mask = (
        df["Delivery Status"].isin(["Shipping canceled"])
        | df["Order Status"].isin(["CANCELED", "SUSPECTED_FRAUD"])
    )
    canceled_count = int(canceled_mask.sum())
    logger.info("Identified %s canceled / suspected fraud records for removal.", f"{canceled_count:,}")

    # 2. Identify corrupted address records (Customer Zipcode missing while state holds zip numbers)
    # As identified in EDA, exactly 3 rows have missing Customer Zipcode and shifted state/city values
    corrupted_address_mask = df["Customer Zipcode"].isnull()
    corrupted_count = int((corrupted_address_mask & ~canceled_mask).sum())
    logger.info(
        "Identified %s invalid / corrupted address records for removal.",
        f"{corrupted_count:,}",
    )

    # Combined exclusion mask
    exclude_mask = canceled_mask | corrupted_address_mask
    df_filtered = df[~exclude_mask].copy()
    final_rows = len(df_filtered)

    # 3. Validate target variable
    if TARGET_COLUMN not in df_filtered.columns:
        raise ValueError(f"Target column '{TARGET_COLUMN}' missing from dataset!")

    target_nulls = int(df_filtered[TARGET_COLUMN].isnull().sum())
    if target_nulls > 0:
        raise ValueError(f"Target column contains {target_nulls} null values after filtering!")

    unique_target_values = set(df_filtered[TARGET_COLUMN].unique())
    if not unique_target_values.issubset({0, 1}):
        raise ValueError(f"Target column contains invalid non-binary values: {unique_target_values}")

    target_counts = df_filtered[TARGET_COLUMN].value_counts().to_dict()
    target_proportions = df_filtered[TARGET_COLUMN].value_counts(normalize=True).to_dict()

    stats = {
        "initial_rows": initial_rows,
        "final_rows": final_rows,
        "canceled_records_removed": canceled_count,
        "invalid_records_removed": corrupted_count,
        "total_removed": initial_rows - final_rows,
        "target_distribution": {int(k): int(v) for k, v in target_counts.items()},
        "target_proportions": {int(k): round(float(v), 5) for k, v in target_proportions.items()},
    }

    logger.info(
        "Order filtering complete. Retained %s valid records. Target breakdown: Class 1 (Late) = %s (%.2f%%), Class 0 (On-time) = %s (%.2f%%)",
        f"{final_rows:,}",
        f"{target_counts.get(1, 0):,}",
        target_proportions.get(1, 0.0) * 100,
        f"{target_counts.get(0, 0):,}",
        target_proportions.get(0, 0.0) * 100,
    )
    return df_filtered, stats


def drop_unwanted_columns(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Drop redundant, constant, masked, PII, high-missingness, and data leakage columns.

    Preserves `Order Id` as an intermediate identifier for downstream order aggregation.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.

    Returns
    -------
    Tuple[pd.DataFrame, Dict[str, Any]]
        Pruned DataFrame and metadata detailing dropped columns by category.
    """
    initial_cols = len(df.columns)
    logger.info("Executing column removal on %s columns...", initial_cols)

    categorized_drops = {
        "redundant_duplicates": [c for c in REDUNDANT_COLUMNS if c in df.columns],
        "constant_empty_masked": [c for c in CONSTANT_EMPTY_MASKED_COLUMNS if c in df.columns],
        "pii_and_irrelevant": [c for c in PII_IRRELEVANT_COLUMNS if c in df.columns],
        "database_identifiers": [c for c in DATABASE_IDENTIFIERS_TO_DROP if c in df.columns],
        "high_missingness": [c for c in HIGH_MISSINGNESS_COLUMNS if c in df.columns],
        "data_leakage": [c for c in DATA_LEAKAGE_COLUMNS if c in df.columns],
    }

    all_drop_cols = [
        col
        for cat_list in categorized_drops.values()
        for col in cat_list
    ]

    df_pruned = df.drop(columns=all_drop_cols).copy()
    final_cols = len(df_pruned.columns)

    # Ensure Order Id was explicitly preserved
    if "Order Id" not in df_pruned.columns:
        raise RuntimeError("Integrity Error: 'Order Id' was inadvertently dropped! Must be preserved for aggregation.")

    stats = {
        "initial_columns_count": initial_cols,
        "final_columns_count": final_cols,
        "total_columns_dropped": len(all_drop_cols),
        "dropped_by_category": categorized_drops,
        "retained_intermediate_identifiers": ["Order Id"],
        "retained_columns": df_pruned.columns.tolist(),
    }

    logger.info(
        "Column removal complete. Dropped %s columns across 6 categories. Remaining columns: %s",
        len(all_drop_cols),
        final_cols,
    )
    return df_pruned, stats


def handle_missing_values(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Audit and verify missing values across retained columns.

    Confirms that all structural voids have been eliminated through feature selection
    and record filtering, ensuring zero missing values remain.

    Parameters
    ----------
    df : pd.DataFrame
        Pruned supply chain DataFrame.

    Returns
    -------
    Tuple[pd.DataFrame, Dict[str, Any]]
        Validated DataFrame and missing value audit dictionary.

    Raises
    ------
    ValueError
        If unexpected null values remain in retained columns.
    """
    logger.info("Auditing missing values across retained columns...")
    missing_series = df.isnull().sum()
    missing_cols = missing_series[missing_series > 0].to_dict()

    if missing_cols:
        logger.error("Unexpected remaining missing values detected: %s", missing_cols)
        raise ValueError(f"Dataset contains unexpected missing values after cleaning: {missing_cols}")

    stats = {
        "remaining_nulls_count": 0,
        "columns_with_nulls": {},
        "missing_handling_strategy": {
            "Product Description": "Dropped (100% null in raw data).",
            "Order Zipcode": "Dropped (86.24% missing in raw data; destination country/state/city retained).",
            "Customer Zipcode": "Purged 3 corrupted rows where postal code was missing and state corrupted; retained postal codes formatted as 5-digit strings.",
            "Customer Lname": "Dropped (PII field; eliminated 8 raw nulls).",
            "All Other Retained Columns": "Pristine 100% completeness (0 nulls).",
        },
    }

    logger.info("Missing value audit passed with 0 remaining nulls across all %s columns.", len(df.columns))
    return df, stats


def standardize_types_and_names(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Standardize data types and convert column headers to snake_case.

    Operations:
    - Parses `order date (DateOrders)` into datetime64[ns].
    - Converts `Customer Zipcode` to zero-padded 5-digit string format.
    - Standardizes integer codes (`order_id`, `category_id`, `department_id`, etc.).
    - Standardizes continuous financial metrics (`float64`).
    - Strips leading/trailing whitespace from string categoricals.
    - Renames all columns to consistent snake_case.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.

    Returns
    -------
    Tuple[pd.DataFrame, Dict[str, Any]]
        Standardized DataFrame and type mapping dictionary.
    """
    logger.info("Standardizing data types and column nomenclature...")
    df_std = df.copy()

    # 1. Datetime conversion
    if "order date (DateOrders)" in df_std.columns:
        df_std["order date (DateOrders)"] = pd.to_datetime(
            df_std["order date (DateOrders)"], errors="raise"
        )
        logger.info("Converted 'order date (DateOrders)' to datetime64[ns].")

    # 2. Postal code standardization (as 5-digit string with leading zeros preserved)
    if "Customer Zipcode" in df_std.columns:
        # Convert numeric zip code (e.g., 725.0) to zero-padded 5-digit string ('00725')
        df_std["Customer Zipcode"] = (
            df_std["Customer Zipcode"]
            .astype(int)
            .astype(str)
            .str.zfill(5)
        )
        logger.info("Standardized 'Customer Zipcode' to zero-padded 5-digit string representation.")

    # 3. Strip whitespace from string/object columns
    object_cols = df_std.select_dtypes(include=["object"]).columns
    for col in object_cols:
        if col != "Customer Zipcode":
            df_std[col] = df_std[col].astype(str).str.strip()

    # 4. Standardize column names to snake_case
    column_mapping = {col: to_snake_case(col) for col in df_std.columns}
    df_std = df_std.rename(columns=column_mapping)

    # 5. Type summary
    type_summary = {col: str(dtype) for col, dtype in df_std.dtypes.items()}

    stats = {
        "column_renaming_mapping": column_mapping,
        "standardized_dtypes": type_summary,
        "datetime_columns": ["order_date"],
        "string_postal_code_columns": ["customer_zipcode"],
    }

    logger.info("Data type and nomenclature standardization complete. Final columns: %s", list(df_std.columns))
    return df_std, stats


def separate_features_and_target(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Separate the cleaned DataFrame into predictor features, target vector, and intermediate identifiers.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned shipments DataFrame.

    Returns
    -------
    Tuple[pd.DataFrame, pd.Series, pd.Series]
        - X: Predictor DataFrame (all features, excluding target and identifiers).
        - y: Target Series (`late_delivery_risk`).
        - ids: Preserved intermediate identifier Series (`order_id`).
    """
    target_col = "late_delivery_risk"
    id_col = "order_id"

    if target_col not in df.columns:
        raise KeyError(f"Target column '{target_col}' not found in DataFrame!")
    if id_col not in df.columns:
        raise KeyError(f"Intermediate identifier column '{id_col}' not found in DataFrame!")

    y = df[target_col].copy()
    ids = df[id_col].copy()
    X = df.drop(columns=[target_col, id_col]).copy()

    logger.info(
        "Delineated features and target: %s predictor features, 1 target vector, 1 intermediate identifier.",
        X.shape[1],
    )
    return X, y, ids


def generate_cleaning_report(stats: Dict[str, Any], output_path: Path | str) -> str:
    """Generate a comprehensive Markdown data cleaning audit report.

    Parameters
    ----------
    stats : Dict[str, Any]
        Aggregated cleaning statistics from all pipeline stages.
    output_path : Path | str
        Destination path for the Markdown report.

    Returns
    -------
    str
        Markdown report content as a string.
    """
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    # Breakdown by category
    dropped_cats = stats.get("columns_dropped_by_category", {})
    target_dist = stats.get("target_distribution", {})
    target_prop = stats.get("target_proportions", {})
    dtypes = stats.get("standardized_dtypes", {})

    report = f"""# LogiPredict AI — Data Cleaning Audit Report (Phase 2.1)

**Pipeline Version:** 1.0.0  
**Status:** Completed Successfully  
**Source Dataset:** `data/raw/DataCoSupplyChainDataset.csv`  
**Output Dataset:** `data/processed/cleaned_shipments.csv`  

---

## 1. Executive Summary & Processing Metrics

| Metric | Raw Value | Cleaned Value | Delta / Impact |
| :--- | :--- | :--- | :--- |
| **Row Count** | {stats['original_row_count']:,} | {stats['final_row_count']:,} | -{stats['total_rows_removed']:,} (-{(stats['total_rows_removed'] / stats['original_row_count']) * 100:.2f}%) |
| **Column Count** | {stats['original_column_count']} | {stats['final_column_count']} | -{stats['total_columns_dropped']} columns pruned |
| **Canceled Records Removed** | — | {stats['canceled_records_removed']:,} | Non-fulfilled orders excluded |
| **Invalid Records Removed** | — | {stats['invalid_records_removed']} | Corrupted address records purged |
| **Missing Values Remaining** | 336,209 | **0** | **100% Complete (0 missing values)** |
| **Target Variable** | `Late_delivery_risk` | `late_delivery_risk` | Binary validated (0, 1) |

---

## 2. Records Filtered & Delivery Outcome Validation

Orders with unfulfilled or invalid transit outcomes were removed to ensure the model trains strictly on completed shipments:

1. **Canceled and Fraudulent Shipments**:
   - Total removed: **{stats['canceled_records_removed']:,} records** (consisting of 3,692 `CANCELED` and 4,062 `SUSPECTED_FRAUD` order statuses, matching 7,754 `Shipping canceled` delivery statuses).
   - *Rationale*: These orders were canceled prior to fulfillment or withheld for security review. They never underwent physical delivery transit and thus have no valid delay outcome.
2. **Corrupted Address Records**:
   - Total removed: **{stats['invalid_records_removed']} records** (Row indices 35704, 46440, 82511).
   - *Rationale*: Malformed address entries where `Customer Zipcode` was null while `Customer State` contained numeric postal codes (`95758`, `91732`) and `Customer City` contained `'CA'`. Purging these 3 corrupted rows eliminates all remaining nulls.

### Target Class Distribution (Post-Cleaning):
- **Class 1 (Late Delivery)**: {target_dist.get(1, target_dist.get('1', 0)):,} records (**{target_prop.get(1, target_prop.get('1', 0.0)) * 100:.2f}%**)
- **Class 0 (On-Time / Early Delivery)**: {target_dist.get(0, target_dist.get('0', 0)):,} records (**{target_prop.get(0, target_prop.get('0', 0.0)) * 100:.2f}%**)
- **Total Valid Training Records**: {stats['final_row_count']:,}

---

## 3. Pruned Columns & Decontamination Rationales

A total of **{stats['total_columns_dropped']} columns** were systematically removed across six functional categories:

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
   - `order_profit_per_order` has values as low as -\\$4,200.00 for deeply discounted clearance sales. These are valid commercial transactions, but tree models should be checked for sensitivity to extreme financial outliers.
4. **First Class Carrier Systemic Failure**:
   - First Class shipments consistently take 2 days despite a 1-day promise, yielding a 95.3% delay rate. This reflects a business SLA misconfiguration by the carrier or retailer rather than stochastic transit anomalies.
"""

    with open(path, "w", encoding="utf-8") as f:
        f.write(report)

    logger.info("Saved data cleaning audit report to %s", path)
    return report


def run_cleaning_pipeline(
    raw_data_path: Path | str | None = None,
    output_dir: Path | str | None = None,
) -> Dict[str, Any]:
    """Execute the end-to-end data cleaning pipeline.

    Loads the raw dataset, applies validation and filtering, drops unwanted columns,
    audits missing values, standardizes data types, writes cleaned CSV output, and
    compiles machine-readable summary statistics and documentation.

    Parameters
    ----------
    raw_data_path : Path | str | None, optional
        Path to raw CSV file. Defaults to `data/raw/DataCoSupplyChainDataset.csv`.
    output_dir : Path | str | None, optional
        Directory to store cleaned outputs. Defaults to `data/processed/`.

    Returns
    -------
    Dict[str, Any]
        Aggregated statistics dictionary for testing and reporting.
    """
    project_root = Path(__file__).resolve().parent.parent

    if raw_data_path is None:
        raw_data_path = project_root / "data" / "raw" / "DataCoSupplyChainDataset.csv"
    else:
        raw_data_path = Path(raw_data_path)

    if output_dir is None:
        output_dir = project_root / "data" / "processed"
    else:
        output_dir = Path(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Initializing Data Cleaning Pipeline. Output directory: %s", output_dir)

    # 1. Ingestion
    df_raw = load_raw_data(raw_data_path)
    orig_rows, orig_cols = df_raw.shape

    # 2. Record filtering & target validation
    df_filtered, filter_stats = filter_valid_orders(df_raw)

    # 3. Column removal
    df_pruned, drop_stats = drop_unwanted_columns(df_filtered)

    # 4. Missing value audit
    df_audited, missing_stats = handle_missing_values(df_pruned)

    # 5. Type and nomenclature standardization
    df_cleaned, std_stats = standardize_types_and_names(df_audited)
    final_rows, final_cols = df_cleaned.shape

    # 6. Aggregate comprehensive pipeline metrics
    pipeline_stats: Dict[str, Any] = {
        "original_row_count": orig_rows,
        "final_row_count": final_rows,
        "total_rows_removed": orig_rows - final_rows,
        "canceled_records_removed": filter_stats["canceled_records_removed"],
        "invalid_records_removed": filter_stats["invalid_records_removed"],
        "original_column_count": orig_cols,
        "final_column_count": final_cols,
        "total_columns_dropped": drop_stats["total_columns_dropped"],
        "columns_dropped_by_category": drop_stats["dropped_by_category"],
        "target_variable": "late_delivery_risk",
        "target_distribution": filter_stats["target_distribution"],
        "target_proportions": filter_stats["target_proportions"],
        "retained_intermediate_identifiers": ["order_id"],
        "retained_columns": list(df_cleaned.columns),
        "predictor_columns": [
            c for c in df_cleaned.columns if c not in ["late_delivery_risk", "order_id"]
        ],
        "predictor_count": final_cols - 2,  # Excluding target and order_id
        "missing_values_after_cleaning": 0,
        "standardized_dtypes": std_stats["standardized_dtypes"],
    }

    # 7. Write cleaned shipments CSV
    cleaned_csv_path = output_dir / "cleaned_shipments.csv"
    logger.info("Exporting cleaned dataset to %s...", cleaned_csv_path)
    df_cleaned.to_csv(cleaned_csv_path, index=False, encoding="utf-8")
    logger.info("Successfully exported %s rows and %s columns to %s", f"{final_rows:,}", final_cols, cleaned_csv_path)

    # 8. Write cleaning report Markdown
    report_path_processed = output_dir / "cleaning_report.md"
    generate_cleaning_report(pipeline_stats, report_path_processed)

    # Only a run on the project's own data may replace the published report
    if output_dir.resolve() == (project_root / "data" / "processed").resolve():
        generate_cleaning_report(pipeline_stats, project_root / "reports" / "cleaning_report.md")

    # 9. Write machine-readable JSON summary
    summary_json_path = output_dir / "cleaning_summary.json"
    with open(summary_json_path, "w", encoding="utf-8") as f:
        json.dump(pipeline_stats, f, indent=2)
    logger.info("Saved machine-readable cleaning summary to %s", summary_json_path)

    logger.info(
        "Data cleaning pipeline finished successfully! Original shape: (%s, %s) -> Final shape: (%s, %s)",
        f"{orig_rows:,}",
        orig_cols,
        f"{final_rows:,}",
        final_cols,
    )
    return pipeline_stats


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    run_cleaning_pipeline()
