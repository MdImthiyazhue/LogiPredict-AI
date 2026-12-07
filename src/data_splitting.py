"""LogiPredict AI - Chronological Data Splitting Module.

Phase 2: Temporal Train/Validation/Test Partitioning.

In logistics machine learning systems, evaluating models via random cross-validation
causes severe temporal data leakage because future shipments leak into past training.
This module partitions order-level data into non-overlapping chronological horizons:
- TRAIN: January 1, 2015 – December 31, 2016 (24 months)
- VALIDATION: January 1, 2017 – June 30, 2017 (6 months)
- TEST: July 1, 2017 – January 31, 2018 (7 months)
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, Tuple

import pandas as pd

logger = logging.getLogger("logipredict.data_splitting")

# Strict temporal partition boundaries
TRAIN_START: str = "2015-01-01"
TRAIN_END: str = "2016-12-31 23:59:59"

VAL_START: str = "2017-01-01"
VAL_END: str = "2017-06-30 23:59:59"

TEST_START: str = "2017-07-01"
TEST_END: str = "2018-01-31 23:59:59"


def chronological_split(
    df: pd.DataFrame,
    date_col: str = "order_date",
    target_col: str = "late_delivery_risk",
    order_id_col: str = "order_id",
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Partition dataset into chronological Train, Validation, and Test splits.

    Ensures zero temporal overlap and guarantees that no order appears in multiple splits.

    Parameters
    ----------
    df : pd.DataFrame
        Order-level feature dataset.
    date_col : str, optional
        Order timestamp column name, by default 'order_date'.
    target_col : str, optional
        Target variable column name, by default 'late_delivery_risk'.
    order_id_col : str, optional
        Order identifier column name, by default 'order_id'.

    Returns
    -------
    Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Any]]
        - train_df, val_df, test_df
        - split_summary dictionary
    """
    logger.info("Executing chronological partitioning on %s order records...", f"{len(df):,}")

    dt_series = pd.to_datetime(df[date_col], errors="raise")

    # Boolean filters for each temporal window
    train_mask = (dt_series >= TRAIN_START) & (dt_series <= TRAIN_END)
    val_mask = (dt_series >= VAL_START) & (dt_series <= VAL_END)
    test_mask = (dt_series >= TEST_START) & (dt_series <= TEST_END)

    train_df = df[train_mask].sort_values(by=date_col).copy()
    val_df = df[val_mask].sort_values(by=date_col).copy()
    test_df = df[test_mask].sort_values(by=date_col).copy()

    total_orders = len(df)
    train_len = len(train_df)
    val_len = len(val_df)
    test_len = len(test_df)
    sum_splits = train_len + val_len + test_len

    if sum_splits != total_orders:
        unassigned_count = total_orders - sum_splits
        logger.warning("Detected %s orders outside defined chronological bounds!", unassigned_count)

    # 1. Assert no order overlap across splits
    train_ids = set(train_df[order_id_col])
    val_ids = set(val_df[order_id_col])
    test_ids = set(test_df[order_id_col])

    overlap_train_val = train_ids.intersection(val_ids)
    overlap_val_test = val_ids.intersection(test_ids)
    overlap_train_test = train_ids.intersection(test_ids)

    if overlap_train_val or overlap_val_test or overlap_train_test:
        err_msg = (
            f"Integrity Error: Overlapping order IDs found across splits! "
            f"Train-Val: {len(overlap_train_val)}, Val-Test: {len(overlap_val_test)}, Train-Test: {len(overlap_train_test)}"
        )
        logger.error(err_msg)
        raise ValueError(err_msg)

    # 2. Assert no temporal overlap
    train_max_date = str(train_df[date_col].max())
    val_min_date = str(val_df[date_col].min())
    val_max_date = str(val_df[date_col].max())
    test_min_date = str(test_df[date_col].min())
    test_max_date = str(test_df[date_col].max())

    if val_min_date <= train_max_date:
        raise ValueError(f"Temporal leak detected! Val min date ({val_min_date}) <= Train max date ({train_max_date})")
    if test_min_date <= val_max_date:
        raise ValueError(f"Temporal leak detected! Test min date ({test_min_date}) <= Val max date ({val_max_date})")

    # 3. Compute target distribution per split
    def get_target_stats(split_df: pd.DataFrame) -> Dict[str, Any]:
        if target_col not in split_df.columns:
            return {}
        counts = split_df[target_col].value_counts().to_dict()
        props = split_df[target_col].value_counts(normalize=True).to_dict()
        return {
            "counts": {int(k): int(v) for k, v in counts.items()},
            "proportions": {int(k): round(float(v), 5) for k, v in props.items()},
            "delay_rate_pct": round(float(props.get(1, 0.0)) * 100, 2),
        }

    summary = {
        "total_orders": total_orders,
        "splits": {
            "train": {
                "start_date": str(train_df[date_col].min()),
                "end_date": train_max_date,
                "order_count": train_len,
                "share_pct": round((train_len / total_orders) * 100, 2),
                "target_distribution": get_target_stats(train_df),
            },
            "validation": {
                "start_date": val_min_date,
                "end_date": val_max_date,
                "order_count": val_len,
                "share_pct": round((val_len / total_orders) * 100, 2),
                "target_distribution": get_target_stats(val_df),
            },
            "test": {
                "start_date": test_min_date,
                "end_date": test_max_date,
                "order_count": test_len,
                "share_pct": round((test_len / total_orders) * 100, 2),
                "target_distribution": get_target_stats(test_df),
            },
        },
        "leakage_verification": {
            "zero_order_overlap": True,
            "zero_temporal_overlap": True,
            "train_val_temporal_gap_days": round(
                (pd.to_datetime(val_min_date) - pd.to_datetime(train_max_date)).total_seconds() / 86400, 2
            ),
            "val_test_temporal_gap_days": round(
                (pd.to_datetime(test_min_date) - pd.to_datetime(val_max_date)).total_seconds() / 86400, 2
            ),
        },
    }

    logger.info(
        "Chronological splitting PASSED. Train: %s orders (%.2f%%, %.1f%% late) | Val: %s orders (%.2f%%, %.1f%% late) | Test: %s orders (%.2f%%, %.1f%% late)",
        f"{train_len:,}",
        (train_len / total_orders) * 100,
        summary["splits"]["train"]["target_distribution"]["delay_rate_pct"],
        f"{val_len:,}",
        (val_len / total_orders) * 100,
        summary["splits"]["validation"]["target_distribution"]["delay_rate_pct"],
        f"{test_len:,}",
        (test_len / total_orders) * 100,
        summary["splits"]["test"]["target_distribution"]["delay_rate_pct"],
    )

    return train_df, val_df, test_df, summary


def save_splits(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    summary: Dict[str, Any],
    output_dir: Path | str,
) -> Dict[str, Path]:
    """Save the partitioned splits and summary JSON metadata.

    Parameters
    ----------
    train_df : pd.DataFrame
        Training split.
    val_df : pd.DataFrame
        Validation split.
    test_df : pd.DataFrame
        Test split.
    summary : Dict[str, Any]
        Splitting summary dictionary.
    output_dir : Path | str
        Destination directory (e.g. data/features/).

    Returns
    -------
    Dict[str, Path]
        Dictionary of created file paths.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_path = out_dir / "train.csv"
    val_path = out_dir / "validation.csv"
    test_path = out_dir / "test.csv"
    summary_path = out_dir / "split_summary.json"

    logger.info("Saving chronological splits to %s...", out_dir)
    train_df.to_csv(train_path, index=False, encoding="utf-8")
    val_df.to_csv(val_path, index=False, encoding="utf-8")
    test_df.to_csv(test_path, index=False, encoding="utf-8")

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    logger.info("Successfully exported train.csv, validation.csv, test.csv, and split_summary.json")

    return {
        "train": train_path,
        "validation": val_path,
        "test": test_path,
        "summary": summary_path,
    }


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    sample_path = Path("data/processed/order_level_shipments.csv")
    if sample_path.exists():
        df_ord = pd.read_csv(sample_path)
        tr, va, te, summ = chronological_split(df_ord)
        save_splits(tr, va, te, summ, Path("data/features"))
    else:
        print(f"Path {sample_path} does not exist.")

